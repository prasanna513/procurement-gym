"""The evaluator stops cleanly when the provider runs out of credit, and --resume finishes the job.

The provider is faked; no network call is made.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from procurement_gym import dataset

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_openai_compatible.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_provider(module, answers: dict[str, str], fail_after: int | None):
    calls = {"n": 0}

    def chat(base_url, api_key, payload, retries=4):
        calls["n"] += 1
        if fail_after is not None and calls["n"] > fail_after:
            raise module.OutOfCredit("HTTP 402: out of credit")
        prompt = payload["messages"][-1]["content"]
        answer = next(a for marker, a in answers.items() if marker in prompt)
        return {
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.001},
        }

    return chat


def _run(module, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["eval", *argv])
    try:
        module.main()
    except SystemExit as exc:
        return exc.code
    return 0


def test_out_of_credit_stops_the_run_and_resume_completes_it(tmp_path, monkeypatch):
    rows = [dataset.row("invoice_exceptions", seed) for seed in range(6)]
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # Each prompt names its invoice number; answer every row with its own reference.
    answers = {
        json.loads(r["prompt"][1]["content"].split("```json\n", 1)[1].split("```", 1)[0])[
            "invoice_number"
        ]: r["answer"]
        for r in rows
    }
    out = tmp_path / "out.jsonl"
    argv = [
        "--task",
        "invoice_exceptions",
        "--data",
        str(data),
        "--model",
        "fake",
        "--limit",
        "6",
        "--workers",
        "1",
        "--out",
        str(out),
        "--api-key",
        "k",
    ]

    module = _load_script()
    monkeypatch.setattr(module, "chat", _fake_provider(module, answers, fail_after=2))
    assert _run(module, monkeypatch, argv) == module.EXIT_OUT_OF_CREDIT
    first = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(first) == 2 and all(r["reward"] == 1.0 for r in first)

    monkeypatch.setattr(module, "chat", _fake_provider(module, answers, fail_after=None))
    assert _run(module, monkeypatch, [*argv, "--resume"]) == 0
    final = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["id"] for r in final) == sorted(r["id"] for r in rows)
    assert all(r["reward"] == 1.0 for r in final)


def test_resume_retries_errored_episodes(tmp_path, monkeypatch):
    rows = [dataset.row("early_payment", seed) for seed in range(2)]
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.jsonl"
    errored = {
        "id": rows[0]["id"],
        "difficulty": rows[0]["difficulty"],
        "reward": None,
        "error": "HTTP 500",
        "usage": {},
    }
    out.write_text(json.dumps(errored) + "\n")

    module = _load_script()
    optimum = {r["id"]: json.dumps(json.loads(r["answer"])["optimum"]) for r in rows}

    def chat(base_url, api_key, payload, retries=4):
        content = payload["messages"][-1]["content"]
        rid = next(r["id"] for r in rows if r["prompt"][1]["content"] == content)
        return {"choices": [{"message": {"content": optimum[rid]}}], "usage": {}}

    monkeypatch.setattr(module, "chat", chat)
    argv = [
        "--task",
        "early_payment",
        "--data",
        str(data),
        "--model",
        "fake",
        "--limit",
        "2",
        "--workers",
        "1",
        "--out",
        str(out),
        "--api-key",
        "k",
        "--resume",
    ]
    assert _run(module, monkeypatch, argv) == 0
    final = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(final) == 2 and all(r["reward"] == 1.0 for r in final)


def test_extra_body_reaches_every_request(tmp_path, monkeypatch):
    rows = [dataset.row("duplicate_payments", seed) for seed in range(2)]
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.jsonl"
    module = _load_script()
    payloads: list[dict] = []

    def chat(base_url, api_key, payload, retries=4):
        payloads.append(payload)
        content = payload["messages"][-1]["content"]
        row = next(r for r in rows if r["prompt"][-1]["content"] == content)
        return {"choices": [{"message": {"content": row["answer"]}}], "usage": {}}

    monkeypatch.setattr(module, "chat", chat)
    argv = ["--task", "duplicate_payments", "--data", str(data), "--model", "fake"]
    argv += ["--limit", "2", "--workers", "1", "--out", str(out), "--api-key", "k"]
    argv += ["--extra-body", '{"reasoning": {"enabled": true}}']
    assert _run(module, monkeypatch, argv) == 0
    assert len(payloads) == 2
    assert all(p["reasoning"] == {"enabled": True} for p in payloads)
    final = [json.loads(line) for line in out.read_text().splitlines()]
    assert all(r["reward"] == 1.0 for r in final)


def test_extra_body_must_be_a_json_object(tmp_path, monkeypatch):
    module = _load_script()
    argv = ["--task", "duplicate_payments", "--data", "x", "--model", "fake", "--api-key", "k"]
    assert _run(module, monkeypatch, [*argv, "--extra-body", "[1]"]) == 2
    assert _run(module, monkeypatch, [*argv, "--extra-body", "not json"]) == 2
