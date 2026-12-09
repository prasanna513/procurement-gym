"""procurement-gym command line.

procurement-gym build --task invoice_exceptions --train 5000 --validation 200 --test 500
procurement-gym baselines --task invoice_exceptions --n 1000
procurement-gym show --task invoice_agent --seed 7
procurement-gym audit --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from procurement_gym import baselines, dataset
from procurement_gym.quality import audit_all, format_report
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


def _audit(args: argparse.Namespace) -> None:
    tasks = (args.task,) if args.task else TASKS
    report = audit_all(tasks, n=args.n, include_slow=not args.fast)
    if args.json:
        payload = {t: [r.as_dict() for r in res] for t, res in report.items()}
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(report))
    has_fail = any(r.status == "FAIL" for res in report.values() for r in res)
    if args.strict and has_fail:
        sys.exit(1)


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

    aud = sub.add_parser("audit", help="run the RL environment quality gate across tasks")
    aud.add_argument("--task", choices=TASKS, default=None, help="single task (default: all)")
    aud.add_argument("--n", type=int, default=30, help="cases per task for baseline/spread checks")
    aud.add_argument("--fast", action="store_true", help="skip slower rule-ablation/leakage probes")
    aud.add_argument("--json", action="store_true", help="emit machine-readable JSON scorecard")
    aud.add_argument("--strict", action="store_true", help="exit non-zero if any check fails")
    aud.set_defaults(func=_audit)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
