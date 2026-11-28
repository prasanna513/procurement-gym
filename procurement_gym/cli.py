"""procurement-gym command line.

procurement-gym build --task invoice_exceptions --train 5000 --validation 200 --test 500
procurement-gym baselines --task invoice_exceptions --n 1000
procurement-gym show --task invoice_agent --seed 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from procurement_gym import baselines, dataset
from procurement_gym.rewards import TASKS


def _build(args: argparse.Namespace) -> None:
    for split in ("train", "validation", "test"):
        n = getattr(args, split)
        if n:
            path = dataset.write_split(args.task, split, n, Path(args.out))
            print(f"wrote {n:>6} rows -> {path}")


def _baselines(args: argparse.Namespace) -> None:
    base = dataset.SPLIT_SEED_BASE[args.split]
    task = "invoice_exceptions" if args.task == "invoice_agent" else args.task
    results = baselines.evaluate(task, range(base, base + args.n))
    splits = ["all", "easy", "medium", "hard"]
    print(f"{task} — mean reward over {args.n} {args.split} cases")
    print(f"{'policy':<26}" + "".join(f"{s:>9}" for s in splits))
    for name, by_split in results.items():
        print(f"{name:<26}" + "".join(f"{by_split.get(s, float('nan')):>9.3f}" for s in splits))


def _show(args: argparse.Namespace) -> None:
    print(json.dumps(dataset.row(args.task, args.seed), indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="procurement-gym")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="write train/validation/test JSONL splits")
    build.add_argument("--task", choices=TASKS, required=True)
    build.add_argument("--train", type=int, default=5000)
    build.add_argument("--validation", type=int, default=200)
    build.add_argument("--test", type=int, default=500)
    build.add_argument("--out", default="data")
    build.set_defaults(func=_build)

    base = sub.add_parser("baselines", help="score the scripted baseline policies")
    base.add_argument("--task", choices=TASKS, required=True)
    base.add_argument("--n", type=int, default=1000)
    base.add_argument("--split", choices=list(dataset.SPLIT_SEED_BASE), default="test")
    base.set_defaults(func=_baselines)

    show = sub.add_parser("show", help="print one dataset row")
    show.add_argument("--task", choices=TASKS, required=True)
    show.add_argument("--seed", type=int, default=0)
    show.set_defaults(func=_show)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
