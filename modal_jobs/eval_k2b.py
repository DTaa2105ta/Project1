"""K2b phase C: run ``project1.analysis.k2b_phase_c`` in a Modal CPU container (no GPU).

    uv run modal run modal_jobs/eval_k2b.py --arm A2m=<run-id>:<attempt> [--panels] [--tag NAME]

Why: the evaluation (paired bootstraps over 95 dev maps) needs a few GiB of RAM, and the local
machine had under 1 GiB free (2026-11-28). The container runs exactly the local code
(``k2b_phase_c.run`` and ``panels``) on the same files: the dev images and masks of the data
Volume, the inference attempts of the runs Volume. Dev ids only (``assert_dev_only`` in the
loader); no holdout file is opened (the access-log count is returned). The result JSON, the CSV
and the panel PNGs come back to the client: numbers to ``reports/k2b/``, PNGs to
``demo_out/k2b_phase_c/`` (never committed). MLflow is logged locally afterwards from the JSON
(``k2b_phase_c.log_mlflow``, light).

Cost: CPU and memory only (``CPU_CORES_EVAL`` cores, ``MEMORY_GIB_EVAL`` GiB); the timeout follows
``CAP_USD`` / price per second. Each launch writes ``reports/k2b/results/eval-<tag>.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

from project1.ops.cost import CPU_USD_PER_CORE_SECOND, MEM_USD_PER_GIB_SECOND

CPU_CORES_EVAL = 8.0
MEMORY_GIB_EVAL = 16
CAP_USD = float(os.environ.get("K2B_EVAL_CAP_USD") or 0.60)  # read at import: sets the timeout
PRICE = CPU_CORES_EVAL * CPU_USD_PER_CORE_SECOND + MEMORY_GIB_EVAL * MEM_USD_PER_GIB_SECOND
TIMEOUT_S = int(CAP_USD / PRICE)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "reports" / "k2b" / "results"
REMOTE_DIR = "/opt/project1"

app = modal.App("project1-k2b-eval")
data_volume = modal.Volume.from_name("hssiad-casting")
runs_volume = modal.Volume.from_name("project1-runs")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO_ROOT), extra_options="--no-dev")
    .add_local_python_source("project1")
    .add_local_file(REPO_ROOT / "configs" / "round0.yaml", f"{REMOTE_DIR}/round0.yaml")
    .add_local_file(REPO_ROOT / "split.json", f"{REMOTE_DIR}/split.json")
)


@app.function(
    cpu=CPU_CORES_EVAL,
    memory=MEMORY_GIB_EVAL * 1024,
    timeout=TIMEOUT_S,
    image=image,
    volumes={"/data": data_volume, "/runs": runs_volume},
)
def evaluate(arms: list[str], panels: bool, workers: int, skip_ci: bool = False) -> dict:
    import argparse
    import os
    import tempfile

    from project1.analysis import k2b_phase_c as pc
    from project1.core.config import load_config
    from project1.pipeline import score_cell as sc

    t0 = time.monotonic()
    os.chdir(tempfile.mkdtemp())  # the holdout access log would appear here
    panel_dir = Path(tempfile.mkdtemp())
    args = argparse.Namespace(
        arm=[pc.parse_arm(a) for a in arms],
        workers=workers,
        config=Path(f"{REMOTE_DIR}/round0.yaml"),
        split=Path(f"{REMOTE_DIR}/split.json"),
        data=Path("/data"),
        runs_root=Path("/runs"),
        panel_dir=panel_dir,
        skip_ci=skip_ci,
    )
    result, maps = pc.run(args)
    config = load_config(args.config)
    rows = []
    try:
        rows = pc.csv_rows(result) if not skip_ci else []
    except Exception:  # rebuilt locally from the JSON if needed
        import traceback

        result["csv_error"] = traceback.format_exc()
    png = {}
    try:
        _panels(result, maps, args, config, sc, pc, panels, png)
    except Exception:  # the numbers must come back even if a panel fails
        import traceback

        result["panel_error"] = traceback.format_exc()
    result["holdout_log_exists"] = Path("holdout_access.jsonl").exists()
    result["container_seconds"] = time.monotonic() - t0
    return {"result": json.loads(json.dumps(result, default=float)), "csv_rows": rows, "png": png}


def _panels(result, maps, args, config, sc, pc, panels, png) -> None:
    panel_dir = args.panel_dir
    if panels:
        names = [a for a in maps if a not in (pc.ROW_A0, pc.ROW_REF)]
        best = result["selection"]["kept_arm"] or max(
            names, key=lambda a: result["points"][a]["aupro_005"]
        )
        a0 = sc.load_inputs(
            pc.A0_RUN_ID,
            pc.A0_ATTEMPT,
            config.aggregations,
            config=config,
            split_path=args.split,
            data_root=args.data,
            runs_root=args.runs_root,
        )
        result["panels"] = pc.panels(
            result, maps, list(a0.image_ids), a0.labels, a0.classes, args, best
        )
        result["panel_arm"] = best
        png.update({p.name: p.read_bytes() for p in panel_dir.glob("*.png")})


@app.local_entrypoint()
def main(
    arm: str = "",
    panels: bool = False,
    workers: int = 7,
    tag: str = "phase_c",
    skip_ci: bool = False,
) -> None:
    from project1.analysis import k2b_phase_c as pc

    arms = [a for a in arm.split(",") if a]
    record_path = RESULTS_DIR / f"eval-{tag}.json"
    if record_path.exists():
        print(f"FAILED: {record_path} exists", file=sys.stderr)
        sys.exit(1)
    print(
        f"CPU {CPU_CORES_EVAL:g} cores, {MEMORY_GIB_EVAL} GiB: ${PRICE * 3600:.3f}/h; timeout "
        f"{TIMEOUT_S} s (worst case ${TIMEOUT_S * PRICE:.3f}); arms {arms}"
    )
    t0 = time.monotonic()
    out, error = None, None
    try:
        out = evaluate.remote(arms, panels, workers, skip_ci)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    wall = time.monotonic() - t0
    record = {
        "tag": tag,
        "arms": arms,
        "ok": out is not None,
        "error": error,
        "wall_seconds": wall,
        "cost_usd_upper": wall * PRICE,
        "price_usd_per_second": PRICE,
        "cpu_cores": CPU_CORES_EVAL,
        "memory_gib": MEMORY_GIB_EVAL,
        "container_seconds": None if out is None else out["result"]["container_seconds"],
        "holdout_log_exists": None if out is None else out["result"]["holdout_log_exists"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"ACTUAL COST: wall {wall:.0f} s = ${record['cost_usd_upper']:.3f} (upper)")
    if out is None:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
    if tag == "phase_c":
        json_path, csv_path, png_dir = pc.OUT_JSON, pc.OUT_CSV, Path("demo_out/k2b_phase_c")
    else:
        json_path = Path(f"demo_out/k2b_eval_{tag}.json")
        csv_path = Path(f"demo_out/k2b_eval_{tag}.csv")
        png_dir = Path(f"demo_out/k2b_eval_{tag}")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out["result"], indent=1) + "\n", encoding="utf-8")
    if out["csv_rows"]:
        pc.write_csv(csv_path, out["csv_rows"])
    if out["result"].get("panel_error"):
        print("PANEL ERROR:", out["result"]["panel_error"], file=sys.stderr)
    png_dir.mkdir(parents=True, exist_ok=True)
    for name, data in out["png"].items():
        (png_dir / name).write_bytes(data)
    print(f"wrote {json_path}, {csv_path}, {len(out['png'])} panels to {png_dir}")
