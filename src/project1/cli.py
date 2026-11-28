"""``p1``: one entry point for the project's commands (``[project.scripts]``).

Every subcommand only calls a function that already exists elsewhere; this module holds no logic
of its own. **No subcommand launches anything on Modal**: ``p1 train`` and ``p1 infer`` run the
jobs' own local checks (``--dry-run``) or print the ``modal run`` command to launch by hand.

* ``train``: ``project1.ops.experiment.job_recipe`` (the training job's own preflight).
* ``infer``: the inference job's own ``preflight``, ``job_timeout_s`` and ``launch_refusal``.
* ``evaluate``: ``project1.pipeline.score_cell.main`` (``score`` / ``report``, same arguments).
* ``compare``: ``project1.pipeline.compare.main`` (same arguments).
* ``leaderboard``: ``project1.pipeline.leaderboard.write`` (+ ``trace_lines`` with ``--trace``).
* ``demo``: ``project1.viz.demo.main`` (same arguments).
* ``dev-viz``: ``project1.viz.dev_viz.main`` (same arguments).
* ``mlflow-ui``: the documented ``uvx --from mlflow==3.18.0 mlflow ui`` command, on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path.cwd()
MLFLOW_UI_VERSION = "mlflow==3.18.0"  # plan section 14, 2026-11-25 (pinned, file store)
NO_LAUNCH = "p1 never launches a Modal job. To launch by hand (Windows: PYTHONUTF8=1):"


def _train(args: argparse.Namespace) -> int:
    from project1.ops.experiment import compare_table, job_recipe, load_experiment

    exp = load_experiment(args.exp)
    recipe = job_recipe(exp, REPO_ROOT)
    env = " ".join(f"{k}={v}" for k, v in recipe["env"].items())
    command = (
        f"{env + ' ' if env else ''}uv run modal run --detach modal_jobs/train.py --seed {exp.seed}"
    )
    if not args.dry_run:
        print(NO_LAUNCH)
        print(command)
        return 0
    print(f"experiment {args.exp} (registration: {exp.registration})")
    print(json.dumps(recipe, indent=2, sort_keys=True))
    print(f"launch command (not run): {command}")
    if args.record:
        record = json.loads(Path(args.record).read_text(encoding="utf-8"))
        table, ok = compare_table(recipe, record)
        print(f"\nrecipe vs train record {args.record}:\n{table}")
        print(f"\nall stated fields match: {ok}")
        return 0 if ok else 1
    print("dry run: nothing launched")
    return 0


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _infer(args: argparse.Namespace) -> int:
    command = f"uv run modal run modal_jobs/infer.py --run-id {args.run_id}"
    if not args.dry_run:
        print(NO_LAUNCH)
        print(command)
        return 0
    job = _load_module(REPO_ROOT / "modal_jobs" / "infer.py", "_p1_infer_job")
    info, _ = job.preflight(job.CONFIG_PATH, job.HASH_PATH, job.SPLIT_PATH)
    print(
        f"preflight ok: config_hash {info['config_hash']}, split_hash {info['split_hash']}; "
        f"{job.GPU}; timeout {job.job_timeout_s()} s; cap ${job.ISSUE_CAP_USD:.2f} over "
        f"{job.MAX_LAUNCHES} launches; earlier launches "
        f"{len(job.launch_records(job.RESULTS_DIR, args.run_id))}"
    )
    refusal = job.launch_refusal(job.RESULTS_DIR, args.run_id)
    print(f"a launch would be refused: {refusal}" if refusal else "a launch would be allowed")
    print(f"launch command (not run): {command}")
    print("dry run: nothing launched")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from project1.pipeline import score_cell

    return int(score_cell.main(args.rest) or 0)


def _compare(args: argparse.Namespace) -> int:
    from project1.pipeline import compare

    return int(compare.main(args.rest) or 0)


def _demo(args: argparse.Namespace) -> int:
    from project1.viz import demo

    return int(demo.main(args.rest) or 0)


def _dev_viz(args: argparse.Namespace) -> int:
    from project1.viz import dev_viz

    return int(dev_viz.main(args.rest) or 0)


def _leaderboard(args: argparse.Namespace) -> int:
    from project1.pipeline import leaderboard

    doc, md, js = leaderboard.write(args.out)
    print(f"wrote {md.as_posix()} and {js.as_posix()}")
    if args.trace:
        print("\n".join(leaderboard.trace_lines(doc)))
    return 0


def _mlflow_ui(args: argparse.Namespace) -> int:
    command = [
        "uvx", "--from", MLFLOW_UI_VERSION, "mlflow", "ui",
        "--backend-store-uri", str(args.store), "--host", "127.0.0.1", "--port", str(args.port),
    ]  # fmt: skip
    print("MLFLOW_ALLOW_FILE_STORE=true " + " ".join(command))
    if args.print_only:
        return 0
    env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true"}
    return subprocess.call(command, env=env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p1", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="recipe of one experiment file (never launches)")
    tr.add_argument("--exp", required=True, type=Path, help="configs/experiments/<name>.yaml")
    tr.add_argument("--dry-run", action="store_true", help="print the recipe the job would run")
    tr.add_argument("--record", type=Path, help="train record to compare with, field by field")
    tr.set_defaults(func=_train)

    inf = sub.add_parser("infer", help="local checks of the dev inference job (never launches)")
    inf.add_argument("--run-id", required=True)
    inf.add_argument("--dry-run", action="store_true")
    inf.set_defaults(func=_infer)

    for name, func, target in (
        ("evaluate", _evaluate, "python -m project1.pipeline.score_cell"),
        ("compare", _compare, "python -m project1.pipeline.compare"),
        ("demo", _demo, "python -m project1.viz.demo"),
        ("dev-viz", _dev_viz, "python -m project1.viz.dev_viz"),
    ):
        p = sub.add_parser(name, help=f"same arguments as `{target}`", add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER)
        p.set_defaults(func=func)

    lb = sub.add_parser("leaderboard", help="write reports/leaderboard.{md,json} (dev only)")
    lb.add_argument("--out", type=Path, default=Path("reports"))
    lb.add_argument("--trace", action="store_true", help="print the source of every number")
    lb.set_defaults(func=_leaderboard)

    ui = sub.add_parser("mlflow-ui", help="MLflow UI on 127.0.0.1 over a local file store")
    ui.add_argument("--store", type=Path, default=Path("mlruns/runs"))
    ui.add_argument("--port", type=int, default=5000)
    ui.add_argument("--print-only", action="store_true", help="print the command, do not run")
    ui.set_defaults(func=_mlflow_ui)
    return parser


PASSTHROUGH = {"evaluate": _evaluate, "compare": _compare, "demo": _demo, "dev-viz": _dev_viz}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in PASSTHROUGH:  # every argument goes to the module as is
        return PASSTHROUGH[argv[0]](argparse.Namespace(rest=argv[1:]))
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
