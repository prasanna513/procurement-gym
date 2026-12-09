"""Build train / validation / test splits as JSONL rows ready for GRPO trainers.

Row shape (every task):
    id, task, difficulty   bookkeeping
    prompt                 chat messages (single-turn tasks) or the first user turn (agent task)
    answer                 JSON string the grader scores against
    case                   agent task only: the documents the tools serve, as a JSON string

Splits come from disjoint seed ranges, so no test case can leak into training data.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from procurement_gym.tasks import duplicate_payments, early_payment, expense_audit, invoice
from procurement_gym.tasks.duplicate_payments import prompts as dup_prompts
from procurement_gym.tasks.early_payment import prompts as pay_prompts
from procurement_gym.tasks.invoice import prompts as inv_prompts

SPLIT_SEED_BASE = {
    "train": 0,
    "validation": 10_000_000,
    "test": 20_000_000,
    "sealed_holdout": 30_000_000,
}


def _public_truth(truth: dict) -> dict:
    return {k: truth[k] for k in ("decision", "exceptions", "payable_amount")}


def row(task: str, seed: int) -> dict:
    if task in ("invoice_exceptions", "invoice_agent"):
        case = invoice.generate_case(seed)
        truth = _public_truth(invoice.solve(case.documents))
        base = {"id": case.case_id, "task": task, "difficulty": case.difficulty}
        if task == "invoice_exceptions":
            return {
                **base,
                "prompt": inv_prompts.single_turn_messages(case.documents),
                "answer": json.dumps(truth),
            }
        return {
            **base,
            "prompt": inv_prompts.agent_task(case.documents),
            "answer": json.dumps(truth),
            "case": json.dumps(case.documents),
        }
    if task == "early_payment":
        run = early_payment.generate_case(seed)
        reference = {"documents": run.documents, "optimum": early_payment.solve(run.documents)}
        return {
            "id": run.case_id,
            "task": task,
            "difficulty": run.difficulty,
            "prompt": pay_prompts.single_turn_messages(run.documents),
            "answer": json.dumps(reference),
        }
    if task == "duplicate_payments":
        ledger = duplicate_payments.generate_case(seed)
        return {
            "id": ledger.case_id,
            "task": task,
            "difficulty": ledger.difficulty,
            "prompt": dup_prompts.single_turn_messages(ledger.documents),
            "answer": json.dumps(duplicate_payments.reference(ledger.documents)),
        }
    if task == "expense_audit":
        item = expense_audit.generate(seed)
        truth = expense_audit.solve(item["case"])
        return {
            "id": f"exp-{seed}",
            "task": task,
            "difficulty": item["meta"]["difficulty"],
            "prompt": [
                {"role": "system", "content": expense_audit.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Review this transaction against the spend policy.\n\n"
                    + json.dumps(item["case"], indent=1),
                },
            ],
            "answer": json.dumps(truth),
        }
    if task == "expense_statement":
        raw = expense_audit.make_statement_row(seed)
        return {
            "id": f"stmt-{seed}",
            "task": task,
            "difficulty": raw["difficulty"],
            "prompt": raw["messages"],
            "answer": json.dumps(raw["answer"]),
        }
    if task == "expense_statement_agent":
        raw = expense_audit.make_agent_row(seed)
        return {
            "id": f"stmt-agent-{seed}",
            "task": task,
            "difficulty": raw["difficulty"],
            "prompt": raw["prompt"],
            "answer": raw["answer"],
            "case": raw["statement"],
        }
    raise ValueError(f"unknown task {task!r}")


def rows(task: str, split: str, n: int) -> Iterator[dict]:
    base = SPLIT_SEED_BASE[split]
    for i in range(n):
        yield row(task, base + i)


def write_split(task: str, split: str, n: int, out_dir: Path) -> Path:
    path = Path(out_dir) / task / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows(task, split, n):
            fh.write(json.dumps(r) + "\n")
    return path
