"""Task #21: inference of one checkpoint on every dev image; maps, scores, latency and VRAM.

Run from the repo root (Windows: ``$env:PYTHONUTF8 = "1"`` once per shell)::

    uv run modal run modal_jobs/infer_dev.py --run-id <run-id> --dry-run   # local checks only
    uv run modal run modal_jobs/infer_dev.py --run-id <run-id>             # one launch, one attempt

One launch reads ``checkpoints/<run-id>/run_metadata.json`` (contracts reader; it stops when its
``config_hash`` or ``split_hash`` differ from the frozen config and ``split.json``), loads the model
at its ``checkpoint`` field (``resolution`` and ``backbone`` come from that file, never from a flag)
and runs every **dev** image of ``split.json`` once, batch 1, on ``GPU``. It writes
``outputs/<run-id>/attempt-<n>/{maps.npy, maps_index.json, scores.json, inference_metadata.json}``
on the Volume ``project1-runs`` (``n`` = ``next_attempt``; nothing is overwritten), reads every
file back with the contract readers, and logs one MLflow run (``run_kind`` ``inference``,
aggregation ``none``) whose tag ``complete`` is set after the read-back. From the second attempt on,
the job compares every image score with the previous attempt (``RUN_TOLERANCE``) and prints the
largest difference; a larger difference is reported, never re-tolerated by the job.

The holdout is never opened: ``CastingDataset`` is built with ``dev`` only, every id is checked
with ``assert_dev_only``, and the job reports the number of holdout opens recorded in the
dataset's access log (expected 0).

Budget: at most ``MAX_LAUNCHES`` launches per run-id under ``ISSUE_CAP_USD`` (failed launches
count). The timeout of a launch is ``(ISSUE_CAP_USD / MAX_LAUNCHES) / price per second``, and a
launch is refused when the upper-bound cost of the earlier launches plus that worst case passes the
cap. Each launch writes ``reports/infer_dev/results/<run-id>.launch-<k>.json`` (also on failure).

The pure parts are functions of this module, tested on a CPU by ``tests/test_inference.py``;
importing this file has no side effect.
"""

from __future__ import annotations

import json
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

# --- the parameters of the issue (its Parameters table) ---
GPU = "L4"  # owner decision 2026-11-25 (plan section 14, GPU row): every resolution timed on L4
ISSUE_CAP_USD = 1.50  # owner decision 2026-11-24 (plan section 14); ledger #55
MAX_LAUNCHES = 2  # [A] orchestrator rule 2026-11-26: attempt-1, then attempt-2 (run-to-run)
ALLOC_ENV_VAR = "PYTORCH_CUDA_ALLOC_CONF"
CUDA_ALLOC_CONF = "expandable_segments:True"  # plan section 14 (2026-11-25); #77 gate PASS
SUBSET = "dev"  # plan 7.1; the holdout is task #37's only
BATCH_SIZE = 1  # owner decision 2026-11-25
RUNS_MOUNT = "/runs"  # [A]
RUN_KIND = "inference"
SCORE_METRICS = ("latency_median_seconds", "peak_vram_gib", "n_images")

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "round0.yaml"
HASH_PATH = REPO_ROOT / "configs" / "round0.sha256"
SPLIT_PATH = REPO_ROOT / "split.json"
RESULTS_DIR = REPO_ROOT / "reports" / "infer_dev" / "results"
# [H] cost estimate inputs: the #20 load-back launch (start-up, model build, checkpoint load) and
# the L4 small-backbone seconds per image of the 392 px smoke test.
ESTIMATE_LOADBACK_DIR = REPO_ROOT / "reports" / "baseline_392" / "results"
ESTIMATE_SMOKE_DIR = REPO_ROOT / "reports" / "archive" / "smoke_392" / "results"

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


class PreflightError(RuntimeError):
    """A check before the launch (or before the first image) failed; nothing was written."""


# =================================================================================================
# pure functions (CPU tests)
# =================================================================================================


def job_timeout_s(cap_usd: float | None = None) -> int:
    """``floor(share / price_per_second(GPU))`` (no ceiling).

    ``share`` is ``ISSUE_CAP_USD / MAX_LAUNCHES``, or ``cap_usd`` when a launch is given its own,
    smaller cap (``--cap-usd``; #36 dev visualisation). A cap above the share is refused.
    """
    share = ISSUE_CAP_USD / MAX_LAUNCHES
    if cap_usd is not None:
        if not 0 < cap_usd <= share:
            raise ValueError(f"cap_usd {cap_usd} must be in (0, {share}] (the per-launch share)")
        share = cap_usd
    return timeout_for(GPU, share, ceiling_s=10**9)


def preflight(config_path: Path, hash_path: Path, split_path: Path) -> tuple[dict, object]:
    """Config hash equals the recorded frozen hash; ``split.json`` verifies. ``(info, config)``."""
    from project1.core.config import config_hash, load_config
    from project1.core.split import verify_file

    config = load_config(config_path)
    computed = config_hash(config)
    recorded = Path(hash_path).read_text(encoding="utf-8").strip()
    if computed != recorded:
        raise PreflightError(f"config hash {computed} differs from the frozen hash {recorded}")
    try:
        split_hash = verify_file(Path(split_path))
    except (OSError, ValueError) as exc:
        raise PreflightError(f"split.json does not verify: {exc}") from exc
    return {"config_hash": computed, "split_hash": split_hash}, config


def check_checkpoint(meta: object, config: object, submodule_commit: str) -> list[str]:
    """Problems with the training metadata that stop the job (empty = go on).

    The resolution must be an entry of the config's ``resolutions``; the allocator setting must
    equal ``CUDA_ALLOC_CONF``; the upstream commit must be the one the model was trained with; the
    aggregation rules must match the config's ``aggregations``. (The hashes are checked by the
    contract reader.)
    """
    from project1.pipeline.inference import InferenceError, check_rules

    problems = []
    if meta.resolution not in config.resolutions:
        problems.append(f"resolution {meta.resolution} is not in the config {config.resolutions}")
    if meta.cuda_alloc_conf != CUDA_ALLOC_CONF:
        problems.append(
            f"the checkpoint's cuda_alloc_conf {meta.cuda_alloc_conf!r} differs from "
            f"{CUDA_ALLOC_CONF!r}"
        )
    if meta.submodule_commit != submodule_commit:
        problems.append(
            f"the checkpoint was trained with Dinomaly2 {meta.submodule_commit}, the pin is "
            f"{submodule_commit}"
        )
    try:
        check_rules(config.aggregations)
    except InferenceError as exc:
        problems.append(str(exc))
    return problems


def launch_records(results_dir: Path, run_id: str) -> list[dict]:
    """The launch records of ``run_id`` (any outcome), in file-name order."""
    records = load_results(results_dir) if Path(results_dir).is_dir() else []
    return [r for r in records if r.get("run_id") == run_id]


def launch_refusal(results_dir: Path, run_id: str, cap_usd: float | None = None) -> str | None:
    """A reason not to launch for ``run_id`` (``None`` when a launch may start)."""
    earlier = launch_records(results_dir, run_id)
    if len(earlier) >= MAX_LAUNCHES:
        return (
            f"{len(earlier)} launch(es) of {run_id} exist, the issue allows {MAX_LAUNCHES}; "
            "another needs the owner's approval from the reserve, logged on #55"
        )
    spent = sum(r.get("cost_usd_upper") or 0.0 for r in earlier)
    worst = cost_usd(job_timeout_s(cap_usd), GPU)
    if not can_launch(spent, worst, ISSUE_CAP_USD):
        return f"spent ${spent:.3f} + worst case ${worst:.3f} passes the cap ${ISSUE_CAP_USD:.2f}"
    return None


def estimate_usd(basis_wall_seconds: float, n_images: int, seconds_per_image: float) -> float:
    """[H] Cost of one launch: a measured launch that loads a checkpoint, plus the images."""
    return cost_usd(basis_wall_seconds + n_images * seconds_per_image, GPU)


def mlflow_params(meta: object) -> dict[str, object]:
    """The extra MLflow params of the inference run (the Parameters table values)."""
    return {
        "backbone": meta.backbone,
        "checkpoint": meta.checkpoint,
        "subset": SUBSET,
        "batch_size": BATCH_SIZE,
        "cuda_alloc_conf": CUDA_ALLOC_CONF,
        "map_postprocessing": json.dumps(adapter.MAP_POSTPROCESSING, sort_keys=True),
        "aggregation_rules": json.dumps(adapter.AGGREGATION_RULES),
        "warmup_calls": adapter.INFER_WARMUP_CALLS,
        "run_tolerance": repr(RUN_TOLERANCE),
        "issue_cap_usd": ISSUE_CAP_USD,
    }


def record_path(results_dir: Path, run_id: str, launch: int) -> Path:
    return Path(results_dir) / f"{run_id}.launch-{launch}.json"


def write_record(path: Path, record: dict) -> Path:
    """UTF-8, LF, sorted keys; never overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; a launch record is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


# =================================================================================================
# Modal app
# =================================================================================================


def _fail(message: str) -> None:
    print(f"\nFAILED: {message}", file=sys.stderr)
    sys.exit(1)


app = modal.App("project1-infer-dev")
data_volume = modal.Volume.from_name(DATA_VOLUME)
weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME)
runs_volume = modal.Volume.from_name(RUNS_VOLUME)
mlflow_volume = modal.Volume.from_name(MLFLOW_VOLUME)

# The same first layers as modal_jobs/train_392.py, so Modal reuses its cached image.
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


def _holdout_opens(log_path: Path) -> int:
    """Number of holdout opens recorded by ``CastingDataset`` (lines of its access log)."""
    if not log_path.exists():
        return 0
    return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _infer(params: dict) -> dict:
    """Body of the job. Never raises: failures come back as ``problems``."""
    import hashlib
    import os
    import traceback

    t0 = time.monotonic()
    out: dict = {"params": params, "problems": [], "ok": False}
    problems: list[str] = out["problems"]
    run_id = params["run_id"]
    try:
        import torch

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
        out["allocator_env"] = os.environ.get(ALLOC_ENV_VAR)
        if out["allocator_env"] != CUDA_ALLOC_CONF:
            problems.append(f"{ALLOC_ENV_VAR} is {out['allocator_env']!r} in the container")
            return out

        info, config = preflight(Path(REMOTE_CONFIG), Path(REMOTE_HASH), Path(REMOTE_SPLIT))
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
        out["train_metadata"] = meta.model_dump(mode="json")
        problems += check_checkpoint(meta, config, params["submodule_commit"])
        if problems:
            return out
        model_path = Path(RUNS_MOUNT) / meta.checkpoint
        out["checkpoint_sha256"] = sha256_file(model_path)
        res = meta.resolution

        dev_ds = CastingDataset(DATA_MOUNT, split_file, SUBSET, res)
        ids = dev_ds.ids
        assert_dev_only(ids, REMOTE_SPLIT, source="dev dataset ids")
        expected_n = dev_count(REMOTE_SPLIT)
        print(f"dev ids ({len(ids)}; split.json dev count {expected_n}):")
        for image_id in ids:
            print(f"  {image_id}")
        out["dev_ids"] = ids
        out["n_dev"] = len(ids)
        if len(ids) != expected_n or ids != sorted(ids):
            problems.append(f"{len(ids)} dev ids, sorted {ids == sorted(ids)}; split {expected_n}")
            return out

        attempt = next_attempt(run_id, root=RUNS_MOUNT)
        directory = output_dir(run_id, attempt, root=RUNS_MOUNT)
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
            extra_params=mlflow_params(meta),
        ) as run:
            client, _ = open_store(RUNS_DIR)
            tags = client.get_run(run.mlflow_run_id).data.tags
            out["mlflow"] = {"mlflow_run_id": run.mlflow_run_id, "attempt_tag": tags["attempt"]}
            if int(tags["attempt"]) != attempt:
                raise RuntimeError(
                    f"MLflow attempt {tags['attempt']} differs from the Volume attempt {attempt}"
                )
            built = adapter.build_model(UPSTREAM_DIR, meta.backbone, WEIGHTS_DIR, device)
            saved = torch.load(model_path, map_location=device, weights_only=True)
            built.model.load_state_dict(saved["model_state_dict"], strict=True)
            del saved
            result = adapter.infer_images(
                built, dev_ds, list(range(len(ids))), device, resolution=res, keep_maps=True
            )
            maps = result.pop("maps")
            gpu_scores = result.pop("scores")
            result.pop("seconds")
            out["inference"] = result
            if not result["map_shapes_ok"]:
                raise RuntimeError(f"a map is not of shape {result['expected_map_shape']}")
            scores = scores_for(maps, config.aggregations)
            out["gpu_vs_file_score_max_abs_diff"] = max(
                abs(g[k] - s[k]) for g, s in zip(gpu_scores, scores, strict=True) for k in s
            )
            latency = result["seconds_per_image"]["median"]
            peak_gib = gib(result["peak_alloc_mib"])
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
                latency_median_seconds=latency,
                peak_vram_gib=peak_gib,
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
            runs_volume.commit()
            out["read_back"] = read_back(
                directory,
                split=REMOTE_SPLIT,
                config_hash=info["config_hash"],
                split_hash=info["split_hash"],
            )
            print("read-back ok: " + json.dumps(out["read_back"], sort_keys=True))
            for name, value in zip(SCORE_METRICS, (latency, peak_gib, len(ids)), strict=True):
                run.log_metric(name, float(value))
            if attempt > 1:
                previous = output_dir(run_id, attempt - 1, root=RUNS_MOUNT)
                kwargs = {
                    "split": REMOTE_SPLIT,
                    "config_hash": info["config_hash"],
                    "split_hash": info["split_hash"],
                }
                comparison = compare_attempts(
                    read_scores(previous / SCORES_FILE, **kwargs),
                    read_scores(directory / SCORES_FILE, **kwargs),
                )
                text = comparison.text(f"attempt-{attempt - 1}", f"attempt-{attempt}")
                print(text)
                out["comparison"] = {
                    "text": text,
                    "max_abs_diff": comparison.max_abs_diff,
                    "image_id": comparison.image_id,
                    "aggregation": comparison.aggregation,
                    "tolerance": comparison.tolerance,
                    "within": comparison.within,
                }
                run.log_metric("run_to_run_max_abs_diff", comparison.max_abs_diff)
                if not comparison.within:
                    problems.append(text + "; the owner sets the tolerance")
        out["holdout_opens"] = _holdout_opens(Path(DEFAULT_HOLDOUT_LOG))
        print(f"holdout opens recorded by CastingDataset: {out['holdout_opens']}")
        if out["holdout_opens"]:
            problems.append("the holdout access log records an open")
    except Exception as exc:  # report, never crash silently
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
def infer(params: dict) -> dict:
    return _infer(params)


def _estimate(n_images: int) -> float | None:
    """[H] estimate from the #20 load-back record and the 392 px L4 smoke seconds per image."""
    loadbacks = [r for r in load_results(ESTIMATE_LOADBACK_DIR) if r.get("job") == "loadback"]
    smoke = [
        r
        for r in load_results(ESTIMATE_SMOKE_DIR)
        if r.get("gpu") == GPU and r.get("backbone") == "dinov2reg_vit_small_14"
    ]
    if not loadbacks or not smoke:
        return None
    per_image = smoke[-1]["inference"]["seconds_per_image"]["median"]
    return estimate_usd(loadbacks[-1]["wall_seconds"], n_images, per_image)


@app.local_entrypoint()
def main(run_id: str, dry_run: bool = False, cap_usd: float = 0.0) -> None:
    """``--run-id`` of a training run (#20 or #23); ``--dry-run`` only runs the local checks.

    ``--cap-usd`` (> 0) gives this launch its own cap, below the per-launch share: the Modal
    timeout becomes ``floor(cap_usd / price per second)``. The model, maps and scores are the same.
    """
    from project1.core.contracts import dev_count

    pin = check_submodule(REPO_ROOT)
    if not pin.ok:
        _fail(" ".join(pin.problems))
    try:
        info, _ = preflight(CONFIG_PATH, HASH_PATH, SPLIT_PATH)
    except PreflightError as exc:
        _fail(str(exc))
    n_dev = dev_count(SPLIT_PATH)
    cap = cap_usd if cap_usd > 0 else None
    try:
        timeout = job_timeout_s(cap)
    except ValueError as exc:
        _fail(str(exc))
    estimate = _estimate(n_dev)
    earlier = launch_records(RESULTS_DIR, run_id)
    print(
        f"preflight ok: config_hash {info['config_hash']}, split_hash {info['split_hash']}; "
        f"{n_dev} dev images; {GPU}; timeout {timeout} s (worst case "
        f"${cost_usd(timeout, GPU):.3f}); [H] estimate "
        f"{'n/a' if estimate is None else f'${estimate:.3f}'} per launch; cap "
        f"${ISSUE_CAP_USD:.2f} over {MAX_LAUNCHES} launches; earlier launches {len(earlier)}"
    )
    refusal = launch_refusal(RESULTS_DIR, run_id, cap)
    if refusal:
        _fail(f"refused: {refusal}")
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
    }
    launch = len(earlier) + 1
    path = record_path(RESULTS_DIR, run_id, launch)
    print(f"launch {launch} of {run_id}")
    t0 = time.monotonic()
    remote, error = None, None
    try:
        fn = infer if cap is None else infer.with_options(timeout=timeout)
        remote = fn.remote(params)
    except BaseException as exc:  # timeout, lost connection, Ctrl-C: the launch still counts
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
            "cap_usd": cap,
            "wall_seconds": wall,
            "cost_usd_upper": cost_usd(wall, GPU),
            "gpu_hours_upper": wall / 3600,
            "estimate_usd": estimate,
        }
    )
    write_record(path, record)
    print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    print(f"wall {wall:.1f} s = {wall / 3600:.4f} GPU-h = ${record['cost_usd_upper']:.3f} (upper)")
    if not record["ok"]:
        for problem in record["problems"]:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        _fail("; ".join(record["problems"]))
    print(f"OK: attempt {record['attempt']} written to {record['output_dir']} on {RUNS_VOLUME}")
