"""Thin adapter around the pinned Dinomaly2 submodule (task #17; reused by #20/#21).

The upstream script ``dinomaly_2D.py`` builds the model inline inside ``train()`` and has no
importable constructor, no checkpoint saving and no standalone inference, so this module repeats
those few lines with the **upstream classes and functions** (never edited, never patched) and adds
timing and memory measurement around them. Every place where it differs from upstream is listed in
``DEVIATIONS`` so reports can print the list instead of paraphrasing it.

``torch`` is imported inside the functions: this module imports without the ``dl`` dependency
group (CPU CI), and only the Modal image runs the functions.

Defaults below are the **upstream CLI defaults** of ``dinomaly_2D.py`` (commit ``d03187a``), with
the line they come from; they are not our frozen protocol (the frozen values live in the YAML
config and are passed in by the caller).

``schedule_iters`` (upstream ``--total_iters``) sizes the warm-up/decay schedule only. Because
upstream's ``--lr_decay_ratio`` defaults to 1.0, the schedule is a 100-step warm-up followed by a
**constant** rate, so a run that stops early is not cut off in the middle of a decay.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

from project1.core.contracts import MAP_GRID
from project1.ops.run_checks import summarize_seconds

# dataset.py get_data_transforms(): ImageNet statistics, applied after ToTensor.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# dinomaly_2D.py train(): batch_size = 16 (hard-coded).
BATCH_SIZE = 16
# dinomaly_2D.py argparse defaults.
DROPOUT = 0.4  # --dropout
LL_RATIO = 0.9  # --ll_ratio
LL_FACTOR = 0.1  # --ll_factor
SCHEDULE_ITERS = 40000  # --total_iters
WARMUP_ITERS = 100  # WarmupCosineScheduler(warmup_epochs=100)
LOSS_RAMP_ITERS = 1000  # p = min(ll_ratio * it / 1000, ll_ratio)
GRAD_CLIP_NORM = 0.1
GAUSSIAN_KERNEL, GAUSSIAN_SIGMA = 5, 4  # utils.evaluation_batch; owner decision 2026-11-25
WARMUP_STEPS_SKIPPED = 10  # first steps excluded from the timing summary (cuDNN/allocator warm-up)
# Post-processing of the anomaly map at every resolution (owner decision 2026-11-25, plan section
# 14): upstream utils.evaluation_batch(..., resize_mask=256) [P], i.e. cal_anomaly_maps at the input
# size, bilinear (align_corners=False) to MAP_GRID x MAP_GRID, then the Gaussian blur.
MAP_POSTPROCESSING: dict[str, object] = {
    "grid": MAP_GRID,
    "resize_mode": "bilinear",
    "align_corners": False,
    "gaussian_kernel": GAUSSIAN_KERNEL,
    "gaussian_sigma": GAUSSIAN_SIGMA,
}
# Aggregation name -> fraction of the map's pixels averaged (top k, k = floor(n * fraction); None =
# the single maximum pixel). Plan 7.1, 7.6; upstream int(n * ratio) [P]; floor [A]. The keys must
# equal the config's `aggregations` (the inference job stops otherwise); the rule itself is in
# project1.inference.
AGGREGATION_RULES: dict[str, float | None] = {"top_1pct": 0.01, "top_0.1pct": 0.001, "max": None}
INFER_WARMUP_CALLS = 1  # [A]: un-timed calls on the first image before the timed ones

# backbone name -> (embed_dim, num_heads, target_layers), dinomaly_2D.py lines 135-146.
BACKBONE_SPECS: dict[str, tuple[int, int, list[int]]] = {
    "dinov2reg_vit_small_14": (384, 6, [2, 3, 4, 5, 6, 7, 8, 9]),
    "dinov2reg_vit_base_14": (768, 12, [2, 3, 4, 5, 6, 7, 8, 9]),
}


@dataclass(frozen=True)
class Deviation:
    """One place where this adapter or its job differs from upstream's ``dinomaly_2D.py``."""

    topic: str
    upstream: str  # what upstream does ([P]: file:line of the pinned commit)
    this_run: str  # what the adapter / job does instead


# The single source of the deviation list: ``project1.smoke_report`` renders it into the report.
# Line numbers refer to the pinned upstream commit (``third_party/Dinomaly2``).
DEVIATIONS: tuple[Deviation, ...] = (
    Deviation(
        "Training length",
        "`--total_iters` default 40000 (`dinomaly_2D.py:278`).",
        "`steps` is a job argument (300 in the smoke runs); the optimiser and schedule objects "
        "are built for 40000 steps (`SCHEDULE_ITERS`), so the first steps are those of a "
        "40000-step run. Round 0 will train 10000 steps (owner decision D2, #20/#23); that length "
        "is not exercised by these runs.",
    ),
    Deviation(
        "Learning rate",
        "`WarmupCosineScheduler(final_ratio=args.lr_decay_ratio, warmup_epochs=100)` "
        "(`dinomaly_2D.py:177-178`) with `--lr_decay_ratio` default 1.0 (`:279`): after the "
        "100-step linear warm-up the rate is constant (2e-3; 2e-4 for the first bottleneck "
        "layer) whatever the total number of steps.",
        "The same: `final_ratio=1.0`, warm-up 100 steps (`WARMUP_ITERS`); the rate does not "
        "decay in a run of any length. The paper's text says the rate cosine-anneals to 2e-4 "
        "(section IV-A, Implementation Details), which the repo default does not do; nothing "
        "was changed here.",
    ),
    Deviation(
        "Loose-loss ramp",
        "The share of discarded regions `p = min(0.9 * it / 1000, 0.9)` "
        "(`dinomaly_2D.py:192-193`).",
        "The same formula, so a run shorter than 1000 steps stops before `p` reaches 0.9.",
    ),
    Deviation(
        "Input preprocessing",
        "`Resize((448, 448))` (torchvision default, bilinear) + `CenterCrop(392)` + ImageNet "
        "mean/std (`dataset.py:24-37`; README `--image_size 448 --crop_size 392`).",
        "Plain Pillow bicubic resize of the whole image to the frozen resolution, no crop, no "
        "augmentation (our `CastingDataset`, #16); ImageNet mean/std applied on the GPU.",
    ),
    Deviation(
        "Training data and batching",
        "One `ImageFolder` per class concatenated, batch 16, shuffled, `drop_last`, 4 workers "
        "(`dinomaly_2D.py:67,89`).",
        "All good train images of the three Casting classes in one multi-class model, batch 16, "
        "shuffled, `drop_last`, 4 workers; `persistent_workers=True` (set in the job; only "
        "changes data wait).",
    ),
    Deviation(
        "Seed and cuDNN flags",
        "`setup_seed(1)` hard-coded (`dinomaly_2D.py:64`): cuDNN deterministic, benchmark off.",
        "Our per-run seed (job argument, logged); the same cuDNN flags.",
    ),
    Deviation(
        "CUDA launch mode",
        "`CUDA_LAUNCH_BLOCKING=1` set in `__main__` (`dinomaly_2D.py:251`).",
        "Not set: speeds are those of normal asynchronous CUDA, so upstream's script would be "
        "slower than these measurements.",
    ),
    Deviation(
        "Device",
        "`--cuda` default 3 (`dinomaly_2D.py:280`).",
        "The single GPU of the container.",
    ),
    Deviation(
        "Gradient clipping",
        "`nn.utils.clip_grad_norm` (deprecated alias), max norm 0.1 (`dinomaly_2D.py:201`).",
        "`clip_grad_norm_`, the same function, max norm 0.1.",
    ),
    Deviation(
        "Evaluation and checkpoints",
        "`evaluation_batch` every 5000 steps with upstream's own metrics "
        "(`dinomaly_2D.py:207-236`); both `torch.save` lines are commented out (`:208`, `:245`); "
        "no published weights.",
        "No evaluation in the loop and no metric computed anywhere (the project uses "
        "`project1.metrics`, #22); no checkpoint is saved by the smoke test.",
    ),
    Deviation(
        "Anomaly map and image score (inference)",
        "`evaluation_batch(..., max_ratio=0.01, resize_mask=256)` (`dinomaly_2D.py:216`): the "
        "map from `cal_anomaly_maps` is resized to 256 x 256 BEFORE the 5x5, sigma-4 Gaussian "
        "blur, and the image score is the mean of the top 1% of those 256 x 256 pixels "
        "(`utils.py:156-178`).",
        "The same post-processing at 392, 644 and 1022 px (owner decision 2026-11-25, plan "
        "section 14; #21): `cal_anomaly_maps` at the input size, bilinear "
        "(`align_corners=False`) to 256 x 256, then the 5x5 sigma-4 blur (`MAP_POSTPROCESSING`); "
        "the 256 x 256 map is stored (float32) and every image score is computed on it. The "
        "smoke tests of #17/#18 ran before this decision and skipped the resize to 256, so their "
        "scores are not comparable with these. The mask is not resized here (no metric).",
    ),
    Deviation(
        "Score aggregation",
        "One image score: mean of the top 1% of pixels (`max_ratio=0.01`), k = `int(n * ratio)`.",
        "Three scores per image, one per frozen aggregation (`AGGREGATION_RULES`: top 1%, top "
        "0.1%, max = the top pixel), each the mean of the top k = floor(65536 x fraction) pixels "
        "of the 256 x 256 map. In the score file they are recomputed in float64 from the stored "
        "float32 map (`project1.inference`), so they can differ from a float32 GPU mean in the "
        "last digits; the GPU values are only timed.",
    ),
    Deviation(
        "Model construction",
        "Built inline inside `train()`; no importable constructor (`dinomaly_2D.py:106-171`).",
        "The same lines repeated in `build_model` with the upstream classes and defaults "
        "(`--lc 2 --la 1 --cr 1`, dropout 0.4, 8 decoder blocks); only the small and base "
        "backbones are wired.",
    ),
)


def add_upstream_to_path(upstream_dir: str | Path) -> None:
    """Make the upstream modules (``models``, ``utils``, ``optimizers``) importable."""
    path = str(upstream_dir)
    if path not in sys.path:
        sys.path.insert(0, path)


def seed_everything(seed: int) -> None:
    """Same calls as upstream ``setup_seed`` but with our per-run seed."""
    import random

    import numpy as np
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class BuiltModel:
    """The Dinomaly model and the parts that are trained (encoder is frozen)."""

    model: object
    bottleneck: object
    decoder: object
    trainable: object  # nn.ModuleList([bottleneck, decoder])
    backbone: str
    upstream_dir: str
    n_trainable: int
    n_encoder: int


ATTN_IMPLS = ("eager", "sdpa")  # k2b A1m flag; eager = upstream ``Attention.forward`` (default)
SDPA_PARITY_TOLERANCE = 1e-4  # [A] max |diff| of the en/de feature maps, eager vs sdpa, fp32


def _sdpa_attention_forward(self, x):
    """Upstream DINOv2 ``Attention.forward`` with softmax(QK^T)V done by
    ``torch.nn.functional.scaled_dot_product_attention`` (k2b A1m). Same qkv/proj layers, same
    scale (``self.scale`` = ``head_dim ** -0.5``), no dropout (upstream ``attn_drop`` p = 0)."""
    import torch.nn.functional as F

    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scale)
    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    return self.proj_drop(x)


def set_encoder_attention(encoder: object, impl: str) -> int:
    """Switch every encoder block's attention between upstream eager and SDPA; returns the count.

    ``sdpa`` binds :func:`_sdpa_attention_forward` as an instance attribute of each block's
    ``attn`` module; ``eager`` removes it, so the upstream class method runs again. Upstream code is
    never edited. Only the encoder (frozen, under ``no_grad``) is touched; the decoder keeps its
    linear attention.
    """
    import types

    if impl not in ATTN_IMPLS:
        raise ValueError(f"attention implementation must be one of {ATTN_IMPLS}, got {impl!r}")
    n = 0
    for blk in encoder.blocks:
        attn = blk.attn
        if attn.attn_drop.p != 0.0:
            raise RuntimeError("encoder attention dropout is not 0; SDPA wrapper not valid")
        if impl == "sdpa":
            attn.forward = types.MethodType(_sdpa_attention_forward, attn)
        elif "forward" in attn.__dict__:
            del attn.forward
        n += 1
    return n


def attention_parity(built: BuiltModel, x: object) -> dict:
    """Max |diff| of the model's encoder and decoder feature maps, eager vs SDPA, on input ``x``
    (normalised, eval mode, no grad). Leaves the encoder in SDPA mode."""
    import torch

    built.model.eval()
    with torch.no_grad():
        set_encoder_attention(built.model.encoder, "eager")
        en_a, de_a = built.model(x)
        set_encoder_attention(built.model.encoder, "sdpa")
        en_b, de_b = built.model(x)
    en = max(float((a - b).abs().max()) for a, b in zip(en_a, en_b, strict=True))
    de = max(float((a - b).abs().max()) for a, b in zip(de_a, de_b, strict=True))
    return {
        "max_abs_diff_encoder": en,
        "max_abs_diff_decoder": de,
        "tolerance": SDPA_PARITY_TOLERANCE,
        "within": max(en, de) <= SDPA_PARITY_TOLERANCE,
        "input_shape": list(x.shape),
    }


def build_model(
    upstream_dir: str | Path,
    backbone: str,
    weights_dir: str,
    device: str,
    attn_impl: str = "eager",
) -> BuiltModel:
    """Build Dinomaly with the upstream defaults (``dinomaly_2D.py``) for ``backbone``.

    Loads the DINOv2-with-registers weights through the repo's own ``vit_encoder.load`` (cached in
    ``weights_dir``). Raises ``KeyError`` for a backbone outside ``BACKBONE_SPECS``.
    ``attn_impl="sdpa"`` (k2b A1m) switches the encoder attention (:func:`set_encoder_attention`);
    the default ``"eager"`` builds exactly the upstream model.
    """
    from functools import partial

    import torch.nn as nn

    embed_dim, num_heads, target_layers = BACKBONE_SPECS[backbone]
    add_upstream_to_path(upstream_dir)
    from models import vit_encoder
    from models.uad import Dinomaly
    from models.vision_transformer import Block as VitBlock
    from models.vision_transformer import LinearAttention2

    encoder = vit_encoder.load(backbone, WEIGHTS_DIR=weights_dir)
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]  # --lc 2 (default)
    bottleneck = nn.ModuleList(
        [
            nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(p=DROPOUT)),
            nn.Sequential(
                nn.Linear(256, embed_dim * 4),
                nn.GELU(),
                nn.Dropout(p=DROPOUT),
                nn.Linear(embed_dim * 4, embed_dim),
                nn.Dropout(p=DROPOUT),
            ),
        ]
    )
    decoder = nn.ModuleList(
        [
            VitBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
                attn=partial(LinearAttention2, eps=1e-8),  # --la 1 (default)
            )
            for _ in range(8)
        ]
    )
    model = Dinomaly(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=target_layers,
        remove_class_token=False,
        fuse_layer_encoder=groups,
        fuse_layer_decoder=groups,
        context_aware_recenter=True,  # --cr 1 (default)
    ).to(device)
    model.init_weights()
    if attn_impl != "eager":
        set_encoder_attention(encoder, attn_impl)
    trainable = nn.ModuleList([bottleneck, decoder])
    return BuiltModel(
        model=model,
        bottleneck=bottleneck,
        decoder=decoder,
        trainable=trainable,
        backbone=backbone,
        upstream_dir=str(upstream_dir),
        n_trainable=sum(p.numel() for p in trainable.parameters() if p.requires_grad),
        n_encoder=sum(p.numel() for p in encoder.parameters()),
    )


def _mib(n_bytes: float) -> float:
    return n_bytes / 2**20


def train_steps(
    built: BuiltModel,
    loader: object,
    device: str,
    *,
    steps: int,
    schedule_iters: int = SCHEDULE_ITERS,
    log_every: int = 50,
    log=print,
) -> dict:
    """Run ``steps`` optimisation steps exactly as ``dinomaly_2D.py`` ``train()`` does.

    ``loader`` yields dicts with an ``"image"`` tensor ``(B, 3, R, R)`` in [0, 1] (our dataset);
    normalization with the ImageNet statistics happens here, on the GPU. Stops at the first
    non-finite loss and says so in the result (``nonfinite_step``); nothing is worked around.

    Returns plain Python types: per-step losses, timing summaries (seconds), peak memory (MiB).
    ``step_seconds`` is the time from "batch available" to "weights updated and GPU idle";
    ``data_wait_seconds`` is the time spent waiting for the next batch from the loader.
    """
    import torch
    import torch.nn as nn

    add_upstream_to_path(built.upstream_dir)
    from optimizers import StableAdamW
    from utils import WarmupCosineScheduler, global_cosine_hm_percent

    model, bottleneck, decoder = built.model, built.bottleneck, built.decoder
    optimizer = StableAdamW(
        [
            {"params": bottleneck[0].parameters(), "lr": 2e-4},
            {"params": bottleneck[1].parameters()},
            {"params": decoder.parameters()},
        ],
        lr=2e-3,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        amsgrad=False,
        eps=1e-10,
    )
    scheduler = WarmupCosineScheduler(
        optimizer, final_ratio=1.0, total_epochs=schedule_iters, warmup_epochs=WARMUP_ITERS
    )
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    model.train()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    losses: list[float] = []
    step_s: list[float] = []
    data_s: list[float] = []
    nonfinite_step: int | None = None
    loader_iter = iter(loader)
    t_wait = time.perf_counter()
    for it in range(steps):
        try:
            batch = next(loader_iter)
        except StopIteration:  # next epoch
            loader_iter = iter(loader)
            batch = next(loader_iter)
        t_got = time.perf_counter()
        data_s.append(t_got - t_wait)

        img = (batch["image"].to(device, non_blocking=True) - mean) / std
        en, de = model(img)
        p = min(LL_RATIO * it / LOSS_RAMP_ITERS, LL_RATIO)
        loss = global_cosine_hm_percent(en, de, p=p, factor=LL_FACTOR)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(built.trainable.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()
        value = loss.item()  # synchronises with the GPU
        scheduler.step()
        torch.cuda.synchronize(device)
        step_s.append(time.perf_counter() - t_got)
        losses.append(value)
        if value != value or value in (float("inf"), float("-inf")):
            nonfinite_step = it
            log(f"step {it}: NON-FINITE loss {value}; stopping")
            break
        if (it + 1) % log_every == 0 or it == 0:
            log(f"step {it + 1}/{steps}: loss {value:.4f}, step {step_s[-1]:.3f}s")
        t_wait = time.perf_counter()

    skip = min(WARMUP_STEPS_SKIPPED, max(len(step_s) - 1, 0))
    return {
        "steps": len(losses),
        "steps_requested": steps,
        "batch_size": int(batch["image"].shape[0]),
        "losses": losses,
        "loss_all_finite": nonfinite_step is None,
        "nonfinite_step": nonfinite_step,
        "warmup_steps_skipped": skip,
        "step_seconds": summarize_seconds(step_s, skip=skip),
        "data_wait_seconds": summarize_seconds(data_s, skip=skip),
        "peak_alloc_mib": _mib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved(device)),
        "n_trainable_params": built.n_trainable,
        "n_encoder_params": built.n_encoder,
    }


def infer_images(
    built: BuiltModel,
    dataset: object,
    indices: list[int],
    device: str,
    *,
    resolution: int,
    keep_maps: bool = False,
) -> dict:
    """Post-processed anomaly map and image scores of ``dataset[i]`` (``i`` in ``indices``).

    One image at a time (batch 1). Per image: forward, ``cal_anomaly_maps`` at ``resolution``,
    then ``MAP_POSTPROCESSING`` (bilinear to ``MAP_GRID``, Gaussian blur), then one score per
    ``AGGREGATION_RULES`` entry (mean of the top k pixels, k from ``project1.inference``).
    ``INFER_WARMUP_CALLS`` un-timed calls on the first image come first; each image is then timed
    from "tensor on the GPU" to "the image scores on the CPU". File reading and the device-to-host
    copy of the map are not timed. Peak memory (allocated) is measured from the first call on.
    No label is read and no metric is computed.

    Returns a summary (plain Python types) with ``seconds`` (per image, in ``indices`` order) and
    ``scores`` (one ``{aggregation: float}`` per image, the timed float32 GPU values); with
    ``keep_maps`` also ``maps``, a float32 ``(len(indices), MAP_GRID, MAP_GRID)`` numpy array.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from project1.pipeline.inference import top_k_count

    add_upstream_to_path(built.upstream_dir)
    from utils import cal_anomaly_maps, get_gaussian_kernel

    post = MAP_POSTPROCESSING
    grid = int(post["grid"])
    ks = {name: top_k_count(grid * grid, f) for name, f in AGGREGATION_RULES.items()}
    k_max = max(ks.values())
    model = built.model
    model.zero_grad(set_to_none=True)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    kernel = get_gaussian_kernel(
        kernel_size=post["gaussian_kernel"], sigma=post["gaussian_sigma"]
    ).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def run(index: int) -> tuple[object, dict[str, float], float]:
        item = dataset.get_arrays(index)
        x = torch.from_numpy(item["image"]).unsqueeze(0).to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            en, de = model((x - mean) / std)
            amap, _ = cal_anomaly_maps(en, de, resolution)
            amap = F.interpolate(
                amap, size=grid, mode=post["resize_mode"], align_corners=post["align_corners"]
            )
            amap = kernel(amap)
            top = torch.topk(amap.flatten(1), k_max, dim=1, sorted=True).values[0]
            values = torch.stack([top[:k].mean() for k in ks.values()]).cpu()  # synchronises
        seconds = time.perf_counter() - t0
        return amap, dict(zip(ks, values.tolist(), strict=True)), seconds

    for _ in range(INFER_WARMUP_CALLS):
        run(indices[0])  # warm-up, not timed
    maps = np.empty((len(indices), grid, grid), dtype=np.float32) if keep_maps else None
    shapes_ok, finite, mins, maxs, scores, seconds = True, True, [], [], [], []
    for row, i in enumerate(indices):
        amap, values, sec = run(i)
        shapes_ok &= tuple(amap.shape) == (1, 1, grid, grid)
        finite &= bool(torch.isfinite(amap).all()) and all(v == v for v in values.values())
        mins.append(float(amap.min()))
        maxs.append(float(amap.max()))
        if maps is not None:
            maps[row] = amap[0, 0].cpu().numpy()
        scores.append(values)
        seconds.append(sec)
    out = {
        "n_images": len(indices),
        "expected_map_shape": [1, 1, grid, grid],
        "map_shapes_ok": shapes_ok,
        "outputs_all_finite": finite,
        "map_min": min(mins),
        "map_max": max(maxs),
        "scores": scores,
        "seconds": seconds,
        "seconds_per_image": summarize_seconds(seconds),
        "warmup_calls": INFER_WARMUP_CALLS,
        "peak_alloc_mib": _mib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved(device)),
    }
    if maps is not None:
        out["maps"] = maps
    return out


def infer_group_maps(
    built: BuiltModel,
    dataset: object,
    indices: list[int],
    device: str,
    *,
    resolution: int,
) -> dict:
    """Per-group maps at the token grid plus the default post-processed map (k2b phase B).

    The same forward pass as :func:`infer_images` (``built.model`` on the normalised image, batch
    1, eval mode), then the upstream ``cal_anomaly_maps`` twice:

    * at ``resolution`` -> ``MAP_POSTPROCESSING`` (bilinear to ``MAP_GRID``, 5 x 5 sigma-4 blur),
      exactly the lines of :func:`infer_images`; this is the default map whose scores must match
      the earlier attempts of the run;
    * at the token grid side ``s`` (``en[0].shape[-1]``, 46 at 644 px). Bilinear resizing with
      ``align_corners=True`` to the same size is the identity, so this returns the raw
      ``1 - cosine`` map of each fused layer group: S1 = group ``[0, 1, 2, 3]`` (shallow),
      S2 = group ``[4, 5, 6, 7]`` (deep), and their mean (upstream fusion) as the combined map.

    Returns plain types plus ``group_maps`` float32 ``(n, 3, s, s)`` (channels S1, S2, combined)
    and ``maps`` float32 ``(n, MAP_GRID, MAP_GRID)`` (default map), ``scores`` (float32 GPU
    values per ``AGGREGATION_RULES``), ``seconds`` per image and peak memory. No metric, no label.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from project1.pipeline.inference import top_k_count

    add_upstream_to_path(built.upstream_dir)
    from utils import cal_anomaly_maps, get_gaussian_kernel

    post = MAP_POSTPROCESSING
    grid = int(post["grid"])
    ks = {name: top_k_count(grid * grid, f) for name, f in AGGREGATION_RULES.items()}
    k_max = max(ks.values())
    model = built.model
    model.zero_grad(set_to_none=True)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    kernel = get_gaussian_kernel(
        kernel_size=post["gaussian_kernel"], sigma=post["gaussian_sigma"]
    ).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    maps = np.empty((len(indices), grid, grid), dtype=np.float32)
    group_maps = None
    scores, seconds = [], []
    for row, i in enumerate(indices):
        item = dataset.get_arrays(i)
        x = torch.from_numpy(item["image"]).unsqueeze(0).to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            en, de = model((x - mean) / std)
            amap, _ = cal_anomaly_maps(en, de, resolution)
            amap = F.interpolate(
                amap, size=grid, mode=post["resize_mode"], align_corners=post["align_corners"]
            )
            amap = kernel(amap)
            top = torch.topk(amap.flatten(1), k_max, dim=1, sorted=True).values[0]
            values = torch.stack([top[:k].mean() for k in ks.values()]).cpu()
            side = int(en[0].shape[-1])
            combined, per_group = cal_anomaly_maps(en, de, side)
            if len(per_group) != 2:
                raise RuntimeError(f"expected 2 layer groups, got {len(per_group)}")
            stack = torch.cat([per_group[0], per_group[1], combined], dim=1)[0].cpu().numpy()
        seconds.append(time.perf_counter() - t0)
        if group_maps is None:
            group_maps = np.empty((len(indices), 3, side, side), dtype=np.float32)
        group_maps[row] = stack
        maps[row] = amap[0, 0].cpu().numpy()
        scores.append(dict(zip(ks, values.tolist(), strict=True)))
    return {
        "n_images": len(indices),
        "token_grid": int(group_maps.shape[-1]),
        "group_channels": ["S1", "S2", "combined"],
        "outputs_all_finite": bool(np.isfinite(maps).all() and np.isfinite(group_maps).all()),
        "group_maps": group_maps,
        "maps": maps,
        "scores": scores,
        "seconds": seconds,
        "seconds_per_image": summarize_seconds(seconds),
        "peak_alloc_mib": _mib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved(device)),
    }


def infer_tiled_group_maps(
    built: BuiltModel,
    dataset: object,
    indices: list[int],
    device: str,
    *,
    crop: int,
    origins: list[int],
) -> dict:
    """k2b A2m inference: overlapping native tiles, per-tile group maps, stitched default map.

    ``dataset`` returns the **native** image (``NativeCropDataset(mode="full")``). Per image, the
    ``len(origins) ** 2`` tiles of side ``crop`` (origins per axis, row-major y then x) go through
    the model as one batch (eval mode). Per tile, upstream ``cal_anomaly_maps`` at the token grid
    gives S1, S2 and their mean (stored, float32 ``(n, T, 3, s, s)``), and at ``crop`` gives the
    mean-fused map, which is stitched into the native frame by the **mean over the covering
    tiles**; that native map then takes the default path (bilinear to ``MAP_GRID``, 5 x 5 sigma-4
    blur) and is returned as ``maps``. Frozen S1 maps are built offline from ``group_maps``
    (``project1.analysis.k2b_sweep``). Pixels covered by no tile would keep 0, the lowest score;
    the tiles here cover every pixel (the minimum cover count is returned).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from project1.pipeline.inference import top_k_count

    add_upstream_to_path(built.upstream_dir)
    from utils import cal_anomaly_maps, get_gaussian_kernel

    post = MAP_POSTPROCESSING
    grid = int(post["grid"])
    ks = {name: top_k_count(grid * grid, f) for name, f in AGGREGATION_RULES.items()}
    k_max = max(ks.values())
    model = built.model
    model.zero_grad(set_to_none=True)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    kernel = get_gaussian_kernel(
        kernel_size=post["gaussian_kernel"], sigma=post["gaussian_sigma"]
    ).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    tiles = [(y, x) for y in origins for x in origins]

    maps = np.empty((len(indices), grid, grid), dtype=np.float32)
    group_maps = None
    scores, seconds = [], []
    min_cover = None
    for row, i in enumerate(indices):
        item = dataset.get_arrays(i)
        full = torch.from_numpy(item["image"]).unsqueeze(0).to(device)
        native = int(full.shape[-1])
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            batch = torch.cat([full[..., y : y + crop, x : x + crop] for y, x in tiles])
            en, de = model((batch - mean) / std)
            fused, _ = cal_anomaly_maps(en, de, crop)
            total = torch.zeros((1, 1, native, native), device=device)
            count = torch.zeros((1, 1, native, native), device=device)
            for t, (y, x) in enumerate(tiles):
                total[..., y : y + crop, x : x + crop] += fused[t : t + 1]
                count[..., y : y + crop, x : x + crop] += 1
            cover = int(count.min())
            stitched = torch.where(count > 0, total / count.clamp(min=1), torch.zeros_like(total))
            amap = F.interpolate(
                stitched, size=grid, mode=post["resize_mode"], align_corners=post["align_corners"]
            )
            amap = kernel(amap)
            top = torch.topk(amap.flatten(1), k_max, dim=1, sorted=True).values[0]
            values = torch.stack([top[:k].mean() for k in ks.values()]).cpu()
            side = int(en[0].shape[-1])
            combined, per_group = cal_anomaly_maps(en, de, side)
            if len(per_group) != 2:
                raise RuntimeError(f"expected 2 layer groups, got {len(per_group)}")
            stack = torch.cat([per_group[0], per_group[1], combined], dim=1).cpu().numpy()
        seconds.append(time.perf_counter() - t0)
        min_cover = cover if min_cover is None else min(min_cover, cover)
        if group_maps is None:
            group_maps = np.empty((len(indices), len(tiles), 3, side, side), dtype=np.float32)
        group_maps[row] = stack
        maps[row] = amap[0, 0].cpu().numpy()
        scores.append(dict(zip(ks, values.tolist(), strict=True)))
    return {
        "n_images": len(indices),
        "token_grid": int(group_maps.shape[-1]),
        "group_channels": ["S1", "S2", "combined"],
        "tiles": [list(t) for t in tiles],
        "crop": crop,
        "min_tiles_covering_a_pixel": min_cover,
        "outputs_all_finite": bool(np.isfinite(maps).all() and np.isfinite(group_maps).all()),
        "group_maps": group_maps,
        "maps": maps,
        "scores": scores,
        "seconds": seconds,
        "seconds_per_image": summarize_seconds(seconds),
        "peak_alloc_mib": _mib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved(device)),
    }
