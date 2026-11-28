from __future__ import annotations

import json

from procurement_gym import dataset
from procurement_gym.cli import main
from procurement_gym.parsing import extract_json_object
from procurement_gym.rewards import score


def test_extract_json_takes_the_last_object():
    text = 'Draft: {"decision": "HOLD"}\nFinal: {"decision": "APPROVE", "note": "a } in a string"}'
    assert extract_json_object(text) == {"decision": "APPROVE", "note": "a } in a string"}


def test_extract_json_ignores_an_unfinished_reasoning_block():
    assert extract_json_object('<think>{"decision": "APPROVE"} maybe') is None


def test_splits_do_not_overlap():
    train = {r["id"] for r in dataset.rows("invoice_exceptions", "train", 50)}
    test = {r["id"] for r in dataset.rows("invoice_exceptions", "test", 50)}
    assert not train & test


def test_every_task_row_scores_its_own_reference_as_one():
    for task in ("invoice_exceptions", "invoice_agent"):
        row = dataset.row(task, 11)
        assert score(task, row["answer"], row["answer"]) == 1.0
    row = dataset.row("early_payment", 11)
    optimum = json.loads(row["answer"])["optimum"]
    assert score("early_payment", json.dumps(optimum), row["answer"]) == 1.0


def test_agent_rows_hide_everything_but_the_invoice():
    row = dataset.row("invoice_agent", 5)
    case = json.loads(row["case"])
    assert case["invoice"]["invoice_number"] in row["prompt"]
    assert case["contract"]["contract_id"] not in row["prompt"]


def test_cli_build_writes_jsonl(tmp_path):
    main(
        [
            "build",
            "--task",
            "early_payment",
            "--train",
            "3",
            "--validation",
            "0",
            "--test",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    lines = (tmp_path / "early_payment" / "train.jsonl").read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["task"] == "early_payment"
