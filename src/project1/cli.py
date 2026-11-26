"""``p1``: one entry point for the project's commands (``[project.scripts]``).

Every subcommand only calls a function that already exists elsewhere; this module holds no logic
of its own. No subcommand launches anything on Modal: ``p1 train`` prints the recipe (with
``--dry-run``) or the ``modal run`` command to launch it by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path.cwd()


def _train(args: argparse.Namespace) -> int:
    from project1.ops.experiment import compare_table, job_recipe, load_experiment

    exp = load_experiment(args.exp)
    recipe = job_recipe(exp, REPO_ROOT)
    env = " ".join(f"{k}={v}" for k, v in recipe["env"].items())
    command = (
        f"{env + ' ' if env else ''}uv run modal run --detach modal_jobs/train.py --seed {exp.seed}"
    )
    if not args.dry_run:
        print("p1 never launches a Modal job. To launch this run by hand (Windows: PYTHONUTF8=1):")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p1", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="recipe of one experiment file (never launches)")
    tr.add_argument("--exp", required=True, type=Path, help="configs/experiments/<name>.yaml")
    tr.add_argument("--dry-run", action="store_true", help="print the recipe the job would run")
    tr.add_argument("--record", type=Path, help="train record to compare with, field by field")
    tr.set_defaults(func=_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
