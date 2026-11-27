"""K2b phase B: re-infer the dev images of one checkpoint and keep the per-group maps.

Run from the repo root (Windows: ``PYTHONUTF8=1``)::

    uv run modal run modal_jobs/infer_groups.py --run-id <run-id> --dry-run   # local checks only
    uv run modal run modal_jobs/infer_groups.py --run-id <run-id>             # one launch

Same checks and the same model loading as ``modal_jobs/infer.py`` (task #21), but the forward pass
is ``adapter.infer_group_maps``. The launch writes a **new** attempt
``outputs/<run-id>/attempt-<n>/`` (``n = next_attempt``; the contract writer refuses any existing
file) with the four contract files (default 256 x 256 maps and scores, exactly as #21) plus
``group_maps.npy`` (float32 ``(n_images, 3, s, s)``: S1, S2, combined at the token grid) and
``group_maps_index.json`` (image ids and channel names). It then compares its scores with the
previous attempt (``compare_attempts``, ``RUN_TOLERANCE``) and logs one MLflow ``inference`` run,
so attempt numbering stays the same in MLflow and on the Volume.

Dev images only (``CastingDataset(..., "dev")``, ``assert_dev_only``); no training; the holdout
is never opened (the job reports the access log count, expected 0).

Budget: ``ISSUE_CAP_USD`` over at most ``MAX_LAUNCHES`` launches; the Modal timeout of a launch is
its share of the cap divided by the L4 price per second. Each launch writes
``reports/k2b/results/<run-id>.groups-launch-<k>.json``.

K2b phase C (Amendment 2): the k2b flags are read from the checkpoint (``crop``, ``attn_impl``,
written by ``modal_jobs/train.py`` only when set). With no flag the job is exactly the phase B job
(the K1 parity re-run). ``crop`` set (arm A2m): the dev images are read at native size
(``NativeCropDataset(mode="full")``) and scored with overlapping tiles
(``adapter.infer_tiled_group_maps``, origins ``tile_origins(native, crop, TILE_STRIDE)``);
``group_maps.npy`` is then ``(n, T, 3, s, s)``. ``attn_impl`` = ``sdpa`` (arm A1m): the encoder
attention uses SDPA. ``K2B_INFER_CAP_USD`` sets the phase C share (default: the phase B
cap); ``--arm`` adds the MLflow tags ``experiment``, ``arm``, ``backbone``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

from project1.core.contracts import RUNS_VOLUME, checkpoint_dir, next_attempt, output_dir
from project1.core.contracts.paths import RUN_METADATA_FILE
from project1.model import dinomaly2_adapter as adapter
from project1.ops.cost import (
    CPU_CORES,
    MEMORY_GIB,
    can_launch,
    cost_usd,
    gib,
    load_results,
    price_per_second,
    sha256_file,
    timeout_for,
)
from project1.ops.git import git_state
from project1.ops.submodule import SUBMODULE_PATH, check_submodule
from project1.ops.tracking import MLFLOW_MOUNT, MLFLOW_VOLUME, RUNS_DIR
from project1.pipeline.inference import RUN_TOLERANCE

GPU = "L4"  # the GPU of K1's inference attempts 1 and 2 (parity needs the same GPU type)
ISSUE_CAP_USD = 3.00  # k2b phase B cap (owner, 2026-11-28)
# k2b phase C: the share of the $15 phase cap given to this job, read at import so that the Modal
# timeout below follows it (unset = the phase B cap).
CAP_ENV_VAR = "K2B_INFER_CAP_USD"
JOB_CAP_USD = float(os.environ.get(CAP_ENV_VAR) or ISSUE_CAP_USD)
MAX_LAUNCHES = 2
ALLOC_ENV_VAR = "PYTORCH_CUDA_ALLOC_CONF"
CUDA_ALLOC_CONF = "expandable_segments:True"
SUBSET = "dev"
RUNS_MOUNT = "/runs"
RUN_KIND = "inference"
GROUP_MAPS_FILE = "group_maps.npy"
GROUP_INDEX_FILE = "group_maps_index.json"
TILE_STRIDE = 259  # k2b.md section 3: 518 px tiles, stride 259

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_DIR = REPO_ROOT / "reports" / "k2b" / "results"
K1_RECORDS = REPO_ROOT / "reports" / "infer_dev" / "results"

UPSTREAM_DIR = "/opt/Dinomaly2"
REMOTE_DIR = "/opt/project1"
REMOTE_CONFIG = f"{REMOTE_DIR}/round0.yaml"
REMOTE_HASH = f"{REMOTE_DIR}/round0.sha256"
REMOTE_SPLIT = f"{REMOTE_DIR}/split.json"
DATA_MOUNT = "/data"
DATA_VOLUME = "hssiad-casting"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_VOLUME = "project1-backbones"
WEIGHTS_DIR = f"{WEIGHTS_MOUNT}/backbones/weights"


def job_timeout_s(cap_usd: float = JOB_CAP_USD) -> int:
    return timeout_for(GPU, cap_usd / MAX_LAUNCHES, ceiling_s=10**9)


def launch_records(run_id: str) -> list[dict]:
    records = load_results(RESULTS_DIR) if RESULTS_DIR.is_dir() else []
    return [r for r in records if r.get("run_id") == run_id]


def projected_usd(run_id: str) -> tuple[float | None, str]:
    """[H] projection: the wall time of the latest earlier inference launch of this run-id."""
    earlier = [
        r
        for r in (load_results(K1_RECORDS) if K1_RECORDS.is_dir() else [])
        if r.get("run_id") == run_id and r.get("ok") and r.get("gpu") == GPU
    ]
    if not earlier:
        return None, "no earlier launch of this run-id on this GPU"
    walls = [r["wall_seconds"] for r in earlier]
    return cost_usd(
        max(walls), GPU
    ), f"max wall of {len(walls)} earlier launch(es): {max(walls):.0f} s"


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


app = modal.App("project1-k2b-infer-groups")
data_volume = modal.Volume.from_name(DATA_VOLUME)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME)
runs_volume = modal.Volume.from_name(RUNS_VOLUME)
mlflow_volume = modal.Volume.from_name(MLFLOW_VOLUME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), groups=["dl"], extra_options="--no-dev")
    .env({ALLOC_ENV_VAR: CUDA_ALLOC_CONF})
    .add_local_dir(
        REPO_ROOT / SUBMODULE_PATH,
        UPSTREAM_DIR,
        ignore=["**/.git", "**/.idea", "**/__pycache__"],
    )
    .add_local_python_source("project1")
    .add_local_file(CONFIG_PATH, REMOTE_CONFIG)
    .add_local_file(HASH_PATH, REMOTE_HASH)
    .add_local_file(SPLIT_PATH, REMOTE_SPLIT)
)


def _run(params: dict) -> dict:
    """Body of the job. Never raises: failures come back as ``problems``."""
    import hashlib
    import os
    import traceback

    import numpy as np

    t0 = time.monotonic()
    out: dict = {"params": params, "problems": [], "ok": False}
    problems: list[str] = out["problems"]
    run_id = params["run_id"]
    try:
        import torch

        from project1.core.config import config_hash, load_config
        from project1.core.contracts import (
            InferenceMetadata,
            ProvenanceBase,
            assert_dev_only,
            dev_count,
            read_scores,
            read_train_metadata,
        )
        from project1.core.contracts.scores import SCORES_FILE
        from project1.core.data import DEFAULT_HOLDOUT_LOG, CastingDataset
        from project1.core.split import verify_file
        from project1.ops.tracking import open_store, track_run
        from project1.pipeline.inference import (
            compare_attempts,
            read_back,
            scores_for,
            write_attempt,
        )

        device = "cuda"
        if not torch.cuda.is_available():
            problems.append("torch.cuda.is_available() is False")
            return out
        out["gpu_name"] = torch.cuda.get_device_name(0)
        if os.environ.get(ALLOC_ENV_VAR) != CUDA_ALLOC_CONF:
            problems.append(f"{ALLOC_ENV_VAR} differs in the container")
            return out
        config = load_config(Path(REMOTE_CONFIG))
        info = {
            "config_hash": config_hash(config),
            "split_hash": verify_file(Path(REMOTE_SPLIT)),
        }
        if info["config_hash"] != Path(REMOTE_HASH).read_text(encoding="utf-8").strip():
            problems.append("config hash differs from the frozen hash")
            return out
        if info != {k: params[k] for k in info}:
            problems.append("the hashes in the container differ from those of the launch")
            return out
        data_volume.reload()
        runs_volume.reload()
        split_file = Path(DATA_MOUNT) / "split.json"
        if hashlib.sha256(split_file.read_bytes()).hexdigest() != params["split_file_sha256"]:
            problems.append("split.json on the data Volume differs from the local one")
            return out
        meta = read_train_metadata(
            checkpoint_dir(run_id, root=RUNS_MOUNT) / RUN_METADATA_FILE,
            config_hash=info["config_hash"],
            split_hash=info["split_hash"],
        )
        if meta.submodule_commit != params["submodule_commit"]:
            problems.append("the checkpoint was trained with another Dinomaly2 commit")
            return out
        model_path = Path(RUNS_MOUNT) / meta.checkpoint
        out["checkpoint_sha256"] = sha256_file(model_path)
        res = meta.resolution
        out["resolution"], out["backbone"] = res, meta.backbone

        saved = torch.load(model_path, map_location="cpu", weights_only=True)
        crop = saved.get("crop")
        attn_impl = saved.get("attn_impl", "eager")
        out["k2b_flags"] = {"crop": crop, "attn_impl": attn_impl}
        if crop is not None:
            from project1.core.data import NativeCropDataset

            dev_ds = NativeCropDataset(DATA_MOUNT, split_file, SUBSET, crop, mode="full")
        else:
            dev_ds = CastingDataset(DATA_MOUNT, split_file, SUBSET, res)
        ids = dev_ds.ids
        assert_dev_only(ids, REMOTE_SPLIT, source="dev dataset ids")
        if len(ids) != dev_count(REMOTE_SPLIT) or ids != sorted(ids):
            problems.append(f"{len(ids)} dev ids; split has {dev_count(REMOTE_SPLIT)}")
            return out
        out["n_dev"] = len(ids)

        attempt = next_attempt(run_id, root=RUNS_MOUNT)
        directory = output_dir(run_id, attempt, root=RUNS_MOUNT)
        extra = [directory / GROUP_MAPS_FILE, directory / GROUP_INDEX_FILE]
        if any(p.exists() for p in extra):
            problems.append(f"{directory}: group map files exist; never overwritten")
            return out
        out["attempt"] = attempt
        out["output_dir"] = directory.relative_to(RUNS_MOUNT).as_posix()
        print(f"attempt {attempt}: {out['output_dir']}")

        with track_run(
            tracking_path=RUNS_DIR,
            run_id=run_id,
            run_kind=RUN_KIND,
            config=config,
            split_path=REMOTE_SPLIT,
            seed=meta.seed,
            resolution=res,
            submodule_commit=params["submodule_commit"],
            git_commit=params["git_commit"],
            git_dirty=params["git_dirty"],
            gpu_type=GPU,
            extra_params={
                "purpose": "k2b phase B: per-group token-grid maps",
                "map_postprocessing": json.dumps(adapter.MAP_POSTPROCESSING, sort_keys=True),
                "run_tolerance": repr(RUN_TOLERANCE),
                "issue_cap_usd": params["cap_usd"],
                "crop": str(crop),
                "attn_impl": attn_impl,
            },
            extra_tags=params.get("tags") or {},
            allow_kaizen_resolution=crop is not None,
        ) as run:
            client, _ = open_store(RUNS_DIR)
            tags = client.get_run(run.mlflow_run_id).data.tags
            if int(tags["attempt"]) != attempt:
                raise RuntimeError(
                    f"MLflow attempt {tags['attempt']} differs from the Volume attempt {attempt}"
                )
            built = adapter.build_model(
                UPSTREAM_DIR, meta.backbone, WEIGHTS_DIR, device, attn_impl=attn_impl
            )
            built.model.load_state_dict(saved["model_state_dict"], strict=True)
            del saved
            if crop is not None:
                from project1.core.data import tile_origins

                native = int(dev_ds.get_arrays(0)["image"].shape[-1])
                origins = tile_origins(native, crop, TILE_STRIDE)
                result = adapter.infer_tiled_group_maps(
                    built, dev_ds, list(range(len(ids))), device, crop=crop, origins=origins
                )
                result["native"] = native
                if result["min_tiles_covering_a_pixel"] < 1:
                    raise RuntimeError("a native pixel is covered by no tile")
            else:
                result = adapter.infer_group_maps(
                    built, dev_ds, list(range(len(ids))), device, resolution=res
                )
            maps = result.pop("maps")
            group_maps = result.pop("group_maps")
            result.pop("scores")
            result.pop("seconds")
            out["inference"] = result
            if not result["outputs_all_finite"]:
                raise RuntimeError("a map holds NaN or inf")
            scores = scores_for(maps, config.aggregations)
            wall = time.monotonic() - t0
            provenance = ProvenanceBase(
                run_id=run_id,
                resolution=res,
                config_hash=info["config_hash"],
                split_hash=info["split_hash"],
            )
            metadata = InferenceMetadata(
                **provenance.model_dump(),
                attempt=attempt,
                git_commit=params["git_commit"],
                git_dirty=params["git_dirty"],
                gpu_type=GPU,
                price_usd_per_second=price_per_second(GPU),
                cuda_alloc_conf=CUDA_ALLOC_CONF,
                n_images=len(ids),
                latency_median_seconds=result["seconds_per_image"]["median"],
                peak_vram_gib=gib(result["peak_alloc_mib"]),
                wall_seconds=wall,
                gpu_hours=wall / 3600,
                cost_usd=cost_usd(wall, GPU),
            )
            write_attempt(
                directory,
                provenance=provenance,
                image_ids=ids,
                maps=maps,
                scores=scores,
                aggregations=config.aggregations,
                metadata=metadata,
                split=REMOTE_SPLIT,
            )
            np.save(directory / GROUP_MAPS_FILE, group_maps)
            (directory / GROUP_INDEX_FILE).write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "attempt": attempt,
                        "image_ids": ids,
                        "channels": result["group_channels"],
                        "shape": list(group_maps.shape),
                        "dtype": "float32",
                        "groups": {"S1": [0, 1, 2, 3], "S2": [4, 5, 6, 7]},
                        "crop": crop,
                        "attn_impl": attn_impl,
                        "tiles": result.get("tiles"),
                        "native": result.get("native"),
                        "tile_stride": TILE_STRIDE if crop is not None else None,
                        "note": "1 - cosine per fused layer group at the token grid; "
                        "combined = mean of S1 and S2 (upstream fusion)",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            runs_volume.commit()
            kw = {
                "split": REMOTE_SPLIT,
                "config_hash": info["config_hash"],
                "split_hash": info["split_hash"],
            }
            out["read_back"] = read_back(directory, **kw)
            out["comparisons"] = {}
            for earlier in range(1, attempt):
                comparison = compare_attempts(
                    read_scores(output_dir(run_id, earlier, root=RUNS_MOUNT) / SCORES_FILE, **kw),
                    read_scores(directory / SCORES_FILE, **kw),
                )
                text = comparison.text(f"attempt-{earlier}", f"attempt-{attempt}")
                print(text)
                out["comparisons"][str(earlier)] = {
                    "text": text,
                    "max_abs_diff": comparison.max_abs_diff,
                    "within": comparison.within,
                    "tolerance": comparison.tolerance,
                }
            run.log_metric("n_images", float(len(ids)))
        out["holdout_opens"] = (
            sum(1 for x in Path(DEFAULT_HOLDOUT_LOG).read_text().splitlines() if x.strip())
            if Path(DEFAULT_HOLDOUT_LOG).exists()
            else 0
        )
        if out["holdout_opens"]:
            problems.append("the holdout access log records an open")
    except Exception as exc:
        problems.append(f"{type(exc).__name__}: {str(exc)[:800]}")
        out["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        out["seconds"] = time.monotonic() - t0
        for volume in (runs_volume, mlflow_volume):
            try:
                volume.commit()
            except Exception as exc:
                problems.append(f"volume commit failed: {type(exc).__name__}: {str(exc)[:200]}")
    out["ok"] = not problems
    return out


@app.function(
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    timeout=job_timeout_s(),
    image=image,
    volumes={
        DATA_MOUNT: data_volume,
        WEIGHTS_MOUNT: weights_volume,
        RUNS_MOUNT: runs_volume,
        MLFLOW_MOUNT: mlflow_volume,
    },
)
def infer_groups(params: dict) -> dict:
    return _run(params)


@app.local_entrypoint()
def main(run_id: str, dry_run: bool = False, arm: str = "") -> None:
    from project1.core.config import config_hash, load_config
    from project1.core.split import verify_file

    pin = check_submodule(REPO_ROOT)
    if not pin.ok:
        _fail(" ".join(pin.problems))
    config = load_config(CONFIG_PATH)
    info = {"config_hash": config_hash(config), "split_hash": verify_file(SPLIT_PATH)}
    if info["config_hash"] != HASH_PATH.read_text(encoding="utf-8").strip():
        _fail("config hash differs from the frozen hash")
    earlier = launch_records(run_id)
    spent = sum(r.get("cost_usd_upper") or 0.0 for r in earlier)
    cap_usd = JOB_CAP_USD
    timeout = job_timeout_s(cap_usd)
    worst = cost_usd(timeout, GPU)
    projection, basis = projected_usd(run_id)
    if projection is None:  # k2b phase C: the phase B launch of K1 scaled by the tokens per image
        prefix = run_id.split("-", 1)[0]
        tokens = {"k2ba2m518": 9 * 37 * 37, "k2ba1m1022": 73 * 73}.get(prefix)
        if tokens:
            projection = cost_usd(792 + 45 * (tokens / (46 * 46) - 1), GPU)
            basis = f"phase B K1 launch 792 s wall + 45 s work x {tokens / 2116:.2f} tokens ratio"
    print(
        f"preflight ok: {GPU} ${price_per_second(GPU) * 3600:.3f}/h; timeout {timeout} s "
        f"(worst case ${worst:.3f}); PROJECTED COST "
        f"{'n/a' if projection is None else f'${projection:.3f}'} [H] ({basis}); "
        f"cap ${cap_usd:.2f}; spent so far ${spent:.3f} in {len(earlier)} launch(es)"
    )
    if len(earlier) >= MAX_LAUNCHES or not can_launch(spent, worst, cap_usd):
        _fail("refused: launch count or cap")
    if dry_run:
        print("dry run: nothing launched")
        return
    git_commit, git_dirty = git_state(REPO_ROOT)
    if git_commit is None or git_dirty is None:
        _fail("git cannot report the commit and the dirty flag")
    params = {
        "run_id": run_id,
        **info,
        "split_file_sha256": sha256_file(SPLIT_PATH),
        "submodule_commit": pin.recorded,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "cap_usd": cap_usd,
    }
    if arm:
        kaizen, name = arm.split(":")
        params["tags"] = {"experiment": kaizen, "arm": name, "backbone": "dinov2reg_vit_base_14"}
    launch = len(earlier) + 1
    path = RESULTS_DIR / f"{run_id}.groups-launch-{launch}.json"
    if path.exists():
        _fail(f"{path} exists")
    t0 = time.monotonic()
    remote, error = None, None
    try:
        remote = infer_groups.remote(params)
    except BaseException as exc:  # the launch still counts
        error = f"{type(exc).__name__}: {str(exc)[:300] or 'no message'}"
    wall = time.monotonic() - t0
    record = dict(remote) if remote is not None else {"ok": False, "problems": [error]}
    record.update(
        {
            "run_id": run_id,
            "launch": launch,
            "params": params,
            "gpu": GPU,
            "timeout_seconds": timeout,
            "wall_seconds": wall,
            "cost_usd_upper": cost_usd(wall, GPU),
            "gpu_hours_upper": wall / 3600,
            "projected_usd": projection,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    print(
        f"ACTUAL COST: wall {wall:.1f} s = {wall / 3600:.4f} GPU-h = "
        f"${record['cost_usd_upper']:.3f} (upper)"
    )
    if not record["ok"]:
        for problem in record["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("; ".join(record["problems"]))
    print(f"OK: attempt {record['attempt']} written to {record['output_dir']} on {RUNS_VOLUME}")
