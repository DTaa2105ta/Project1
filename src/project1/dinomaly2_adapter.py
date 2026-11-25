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

from project1.smoke_test import summarize_seconds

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
# utils.evaluation_batch(..., max_ratio=0.01): image score = mean of the top 1% pixels.
UPSTREAM_TOP_RATIO = 0.01
GAUSSIAN_KERNEL, GAUSSIAN_SIGMA = 5, 4  # utils.evaluation_batch
WARMUP_STEPS_SKIPPED = 10  # first steps excluded from the timing summary (cuDNN/allocator warm-up)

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
        "`cal_anomaly_maps` at the input size, then the same 5x5 sigma-4 blur and the top-1% mean "
        "at that size, with no resize to 256. The blur therefore covers a smaller part of the "
        "image and the score averages a different number of pixels, so these scores are not "
        "comparable with upstream's. The post-processing for round 0 is not decided here (#21).",
    ),
    Deviation(
        "Score aggregation",
        "One image score: mean of the top 1% of pixels (`max_ratio=0.01`).",
        "The same single score; our frozen aggregations (top 1%, top 0.1%, max) and the "
        "anomaly-map file format belong to #21/#47.",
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


def build_model(
    upstream_dir: str | Path, backbone: str, weights_dir: str, device: str
) -> BuiltModel:
    """Build Dinomaly with the upstream defaults (``dinomaly_2D.py``) for ``backbone``.

    Loads the DINOv2-with-registers weights through the repo's own ``vit_encoder.load`` (cached in
    ``weights_dir``). Raises ``KeyError`` for a backbone outside ``BACKBONE_SPECS``.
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
    built: BuiltModel, dataset: object, indices: list[int], device: str, *, resolution: int
) -> dict:
    """Anomaly map and image score for ``dataset[i]`` (``i`` in ``indices``), one image at a time.

    One un-timed warm-up call on the first image, then each image is timed from "tensor on the
    GPU" to "image score on the CPU" (forward, map, blur, score; file reading is not included).
    Peak memory is measured after the training state is freed. No label is read and no metric is
    computed: the function only checks that outputs are finite and have the expected shape.
    """
    import torch

    add_upstream_to_path(built.upstream_dir)
    from utils import cal_anomaly_maps, get_gaussian_kernel

    model = built.model
    model.zero_grad(set_to_none=True)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    kernel = get_gaussian_kernel(kernel_size=GAUSSIAN_KERNEL, sigma=GAUSSIAN_SIGMA).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def run(index: int) -> tuple[tuple[int, ...], bool, float, float, float, float]:
        item = dataset.get_arrays(index)
        x = torch.from_numpy(item["image"]).unsqueeze(0).to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            en, de = model((x - mean) / std)
            amap, _ = cal_anomaly_maps(en, de, resolution)
            amap = kernel(amap)
            flat = amap.flatten(1)
            k = int(flat.shape[1] * UPSTREAM_TOP_RATIO)
            score = torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(dim=1)
            score_value = float(score.item())  # synchronises
        seconds = time.perf_counter() - t0
        finite = bool(torch.isfinite(amap).all()) and score_value == score_value
        return (
            tuple(amap.shape),
            finite,
            score_value,
            float(amap.min()),
            float(amap.max()),
            seconds,
        )

    run(indices[0])  # warm-up, not timed
    shapes, finites, mins, maxs, scores, seconds = [], [], [], [], [], []
    for i in indices:
        shape, finite, score, lo, hi, sec = run(i)
        shapes.append(shape)
        finites.append(finite)
        scores.append(score)
        mins.append(lo)
        maxs.append(hi)
        seconds.append(sec)
    expected = (1, 1, resolution, resolution)
    return {
        "n_images": len(indices),
        "expected_map_shape": list(expected),
        "map_shapes_ok": all(s == expected for s in shapes),
        "outputs_all_finite": all(finites),
        "map_min": min(mins),
        "map_max": max(maxs),
        "score_min": min(scores),
        "score_max": max(scores),
        "seconds_per_image": summarize_seconds(seconds),
        "warmup_calls": 1,
        "peak_alloc_mib": _mib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved(device)),
    }
