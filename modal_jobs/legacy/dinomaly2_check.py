"""Task #15: check job for the Dinomaly2 Modal image.

Run from the repo root (after ``uv run modal setup``; see docs/modal-guide.md, part 2)::

    uv run modal run modal_jobs/dinomaly2_check.py

What it does
------------
1. Locally, before anything is built or billed: checks that ``third_party/Dinomaly2`` is present,
   at the commit pinned in the superproject, and unedited (``project1.dinomaly2_check``). Fails
   with a one-line message and exit code 1 otherwise.
2. Builds the image from ``pyproject.toml`` + ``uv.lock`` (group ``dl``, no dev group) and copies
   the submodule into it (``/opt/Dinomaly2``, no ``.git``).
3. On a GPU: prints Python/torch/torchvision/CUDA versions, imports the Dinomaly2 modules, downloads
   the DINOv2-with-registers weights the repo uses (through the repo's own ``vit_encoder.load``)
   onto a Volume, builds the model with the repo's default config, and runs one forward pass.
4. Prints the weights record, image sizes, and the GPU cost estimate.

The upstream code is not edited and not patched on disk. The only intervention is a wrapper around
``vit_encoder.download_cached_file`` in this process, to record the URL and whether a download
happened. No credentials live here.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import modal

from project1.analysis.dinomaly2_check import (
    JOB_TIMEOUT_S,
    SUBMODULE_PATH,
    check_submodule,
    cost_line,
    download_complete,
    render_weights_report,
)
from project1.analysis.volume_counts import GPU_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = "/opt/Dinomaly2"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_VOLUME = "project1-backbones"
# The repo's default backbone (dinomaly_2D.py ``--backbone`` default) and its weights directory.
BACKBONE = "dinov2reg_vit_small_14"
MODULES = ("dinomaly_2D", "dataset", "utils", "optimizers", "models.uad", "models.vit_encoder")


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


# Only on the machine that runs `modal run` (the container has no .git). Done at import time so
# that a missing or unpinned submodule stops the run before any image build or GPU time.
if modal.is_local():
    _pin = check_submodule(REPO_ROOT)
    if not _pin.ok:
        _fail(" ".join(_pin.problems))
else:
    _pin = None

app = modal.App("project1-dinomaly2-check")
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), groups=["dl"], extra_options="--no-dev")
    .add_local_dir(
        REPO_ROOT / SUBMODULE_PATH,
        UPSTREAM_DIR,
        ignore=["**/.git", "**/.idea", "**/__pycache__"],
    )
    .add_local_python_source("project1")
)


def _du_mib(path: str) -> int | None:
    import subprocess

    res = subprocess.run(["du", "-sm", path], capture_output=True, text=True)
    return int(res.stdout.split()[0]) if res.returncode == 0 and res.stdout else None


def _remote_size(url: str) -> int | None:
    """Content-Length the server announces for ``url`` (HEAD request), or None."""
    import urllib.request

    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            length = r.headers.get("Content-Length")
        return int(length) if length else None
    except Exception:
        return None


@app.function(
    gpu=GPU_NAME, timeout=JOB_TIMEOUT_S, image=image, volumes={WEIGHTS_MOUNT: weights_volume}
)
def check(expected_commit: str) -> dict:
    """Runs on the GPU container. Never raises on a failed check: returns ``problems`` instead."""
    import hashlib
    import importlib
    import platform
    import subprocess
    import traceback

    t0 = time.monotonic()
    problems: list[str] = []
    # Return only plain Python types: the local side has no torch and cannot unpickle its objects.
    out: dict = {"expected_commit": expected_commit, "problems": problems}

    # --- versions and GPU -------------------------------------------------------------------
    import cv2
    import numpy
    import timm
    import torch
    import torchvision

    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    arch = f"sm_{cap[0]}{cap[1]}" if cap else None
    out["versions"] = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()),
        "timm": str(timm.__version__),
        "numpy": str(numpy.__version__),
        "opencv": str(cv2.__version__),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if cap else None,
        "gpu_arch": arch,
        "torch_arch_list": [str(a) for a in torch.cuda.get_arch_list()],
    }
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    out["nvidia_smi"] = smi.stdout.strip() or f"failed: {smi.stderr.strip()}"
    if not cap:
        problems.append("torch.cuda.is_available() is False: no usable GPU in the container")
    elif arch not in torch.cuda.get_arch_list():
        problems.append(f"GPU arch {arch} is not in this torch build's arch list")

    # --- imports of the Dinomaly2 code --------------------------------------------------------
    sys.path.insert(0, UPSTREAM_DIR)
    imported: dict[str, str] = {}
    for name in MODULES:
        try:
            importlib.import_module(name)
            imported[name] = "ok"
        except Exception as exc:  # report every failure, not just the first
            imported[name] = f"FAILED: {exc!r}"
            problems.append(f"import {name} failed: {exc!r}")
            traceback.print_exc()
    out["imports"] = imported
    if problems:
        out["seconds"] = time.monotonic() - t0
        return out

    from models import vit_encoder
    from models.uad import Dinomaly
    from models.vision_transformer import Block as VitBlock
    from models.vision_transformer import LinearAttention2

    # --- weights: the repo's own loader, recording what it downloads --------------------------
    weights_dir = f"{WEIGHTS_MOUNT}/backbones/weights"
    seen: dict = {}
    original = vit_encoder.download_cached_file

    def recording(url, *args, **kwargs):
        target = Path(kwargs.get("WEIGHTS_DIR", weights_dir)) / Path(url).name
        seen["url"] = url
        seen["existed_before"] = target.exists()
        seen["path"] = str(target)
        return original(url, *args, **kwargs)

    vit_encoder.download_cached_file = recording
    try:
        encoder = vit_encoder.load(BACKBONE, WEIGHTS_DIR=weights_dir)
    except Exception as exc:
        traceback.print_exc()
        problems.append(f"downloading/loading the {BACKBONE} weights failed: {exc!r}")
        out["seconds"] = time.monotonic() - t0
        return out
    finally:
        vit_encoder.download_cached_file = original
    weights_volume.commit()  # persist for later jobs

    path = Path(seen["path"])
    size = path.stat().st_size
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    # The repo loads with strict=False; re-load to see what it silently ignored.
    state = torch.load(path, map_location="cpu")
    incompat = encoder.load_state_dict(state, strict=False)
    remote = _remote_size(seen["url"])
    out["weights"] = {
        "file_name": path.name,
        "size_bytes": size,
        "remote_size_bytes": remote,
        "download_complete": download_complete(size, remote),
        "downloaded_now": not seen["existed_before"],
        "url": seen["url"],
        "sha256": sha.hexdigest(),
        "path": str(path),
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
    }
    if out["weights"]["download_complete"] is False:
        problems.append("downloaded weights differ in size from the server's Content-Length")
    if incompat.missing_keys or incompat.unexpected_keys:
        problems.append("weights do not match the encoder: missing/unexpected keys (see report)")

    # --- model constructor with the repo's default config (dinomaly_2D.py, small backbone) ----
    import torch.nn as nn

    embed_dim, num_heads = 384, 6
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]  # --lc 2, the default
    bottleneck = nn.ModuleList(
        [
            nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(p=0.4)),
            nn.Sequential(
                nn.Linear(256, embed_dim * 4),
                nn.GELU(),
                nn.Dropout(p=0.4),
                nn.Linear(embed_dim * 4, embed_dim),
                nn.Dropout(p=0.4),
            ),
        ]
    )
    from functools import partial

    decoder = nn.ModuleList(
        [
            VitBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
                attn=partial(LinearAttention2, eps=1e-8),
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
        context_aware_recenter=True,
    ).to("cuda")
    model.init_weights()
    out["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # One forward pass at 392 px, train mode (as in training), to prove the code runs on this GPU.
    model.train()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(2, 3, 392, 392, device="cuda")
    en, de = model(x)
    torch.cuda.synchronize()
    finite = all(bool(torch.isfinite(t).all()) for t in [*en, *de])
    out["forward"] = {
        "input": list(x.shape),
        "encoder_out": [list(t.shape) for t in en],
        "decoder_out": [list(t.shape) for t in de],
        "all_finite": finite,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    if not finite:
        problems.append("forward pass produced NaN/Inf")

    # --- image size ---------------------------------------------------------------------------
    out["sizes_mib"] = {
        "python_env": _du_mib(sys.prefix),
        "upstream_code": _du_mib(UPSTREAM_DIR),
    }
    out["seconds"] = time.monotonic() - t0
    return out


@app.local_entrypoint()
def main() -> None:
    assert _pin is not None and _pin.ok  # guaranteed by the import-time check above
    print(f"Dinomaly2 submodule pinned at {_pin.recorded} (checked out, clean).")

    t0 = time.monotonic()
    res = check.remote(_pin.recorded)
    wall = time.monotonic() - t0

    v = res["versions"]
    print("\n== Versions in the container ==")
    for key in ("python", "python_executable", "torch", "torchvision", "torch_cuda", "cudnn"):
        print(f"{key:18}: {v[key]}")
    for key in ("timm", "numpy", "opencv", "gpu", "gpu_arch", "torch_arch_list"):
        print(f"{key:18}: {v[key]}")
    print(f"nvidia-smi        : {res['nvidia_smi']}")

    print("\n== Imports ==")
    for name, status in res["imports"].items():
        print(f"{name:20}: {status}")

    if "weights" in res:
        print("\n== DINOv2-with-registers weights ==\n")
        print(render_weights_report(res["weights"]))
    if "forward" in res:
        print(f"\n== Model ==\ntrainable params: {res['trainable_params']:,}")
        print(f"forward: {res['forward']}")
    if "sizes_mib" in res:
        print(f"\nsizes (MiB, inside the container): {res['sizes_mib']}")

    # In-container time is a lower bound of the bill; wall time (cold start, image pull) an upper
    # bound. Image build time is not GPU time and is not included.
    print()
    print(cost_line(res["seconds"], "in-container"))
    print(cost_line(wall, "wall-clock"))

    if res["problems"]:
        _fail("; ".join(res["problems"]))
    print("\nOK: Dinomaly2 imports, weights are on the Volume, model built, forward pass finite.")
