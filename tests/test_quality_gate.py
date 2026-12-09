"""Living Quality Gate pytest suite.

Every task in `procurement_gym.rewards.TASKS` MUST be registered in
`procurement_gym.quality.registry.AUDIT_REGISTRY` and MUST pass every applicable
executable check (QC-01 .. QC-21). RLNVR judge primitives (QC-08 .. QC-14, QC-24, QC-25)
are also verified directly so Tier 2/3 tasks inherit a battle-tested harness.
"""

from __future__ import annotations

import json

import pytest

from procurement_gym.cli import main as cli_main
from procurement_gym.quality import AUDIT_REGISTRY, CHECK_CATALOG, audit_task, rlnvr
from procurement_gym.rewards import TASKS
from procurement_gym.tasks import expense_audit


def test_every_task_is_registered_in_quality_gate():
    assert set(AUDIT_REGISTRY) == set(TASKS), (
        f"Every task in rewards.TASKS must have a TaskAuditSpec in quality/registry.py. "
        f"Missing: {sorted(set(TASKS) - set(AUDIT_REGISTRY))}"
    )


def test_check_catalog_ids_are_unique_and_ordered():
    ids = [c.id for c in CHECK_CATALOG]
    assert len(ids) == len(set(ids))
    assert ids[0] == "QC-01" and len(ids) >= 25


@pytest.mark.parametrize("task", TASKS)
def test_task_passes_all_automated_quality_checks(task: str):
    results = audit_task(task, n=25, include_slow=True)
    failures = [f"{r.check_id}: {r.detail}" for r in results if r.status == "FAIL"]
    assert not failures, f"{task} failed quality gate:\n" + "\n".join(failures)


def test_cli_audit_json_and_strict(capsys):
    cli_main(["audit", "--task", "expense_statement", "--n", "10", "--fast", "--json", "--strict"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert "expense_statement" in payload
    assert all(r["status"] != "FAIL" for r in payload["expense_statement"])


# ---------------------------------------------------------------------------
# Direct verification of expense_audit patched gaps
# ---------------------------------------------------------------------------


def test_expense_statement_fabricated_txn_id_and_severity_weights():
    row = next(
        expense_audit.make_statement_row(s, "test")
        for s in range(200)
        if any(
            f in expense_audit.REJECT_FLAGS
            for _, f in expense_audit.make_statement_row(s, "test")["answer"]["findings"]
        )
        and any(
            f not in expense_audit.REJECT_FLAGS
            for _, f in expense_audit.make_statement_row(s, "test")["answer"]["findings"]
        )
    )
    findings = row["answer"]["findings"]
    # Fabricated txn_id must hard-fail to 0.0
    forged = json.dumps(
        {
            "findings": [{"txn_id": t, "flags": [f]} for t, f in findings]
            + [{"txn_id": "T9999999", "flags": ["DUPLICATE_RECEIPT"]}]
        }
    )
    g_forged = expense_audit.grade_statement(forged, row["answer"])
    assert g_forged["reward"] == 0.0
    assert g_forged["hard_fail"] == "fabricated_txn_id"
    assert "T9999999" in g_forged["fabricated_txn_ids"]

    # Harmony channel stripping works natively
    gold_json = json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in findings]})
    harmony = (
        '<|channel|>analysis<|message|>{"findings": []}<|end|>'
        f"<|channel|>final<|message|>{gold_json}<|return|>"
    )
    assert expense_audit.score_statement(harmony, row["answer"]) == 1.0


def test_expense_audit_dual_solvers_agree_across_seeds():
    for seed in range(200):
        case = expense_audit.generate(seed)["case"]
        assert expense_audit.solve(case) == expense_audit.independent_solve(case), seed
    for seed in range(100):
        stmt = expense_audit.generate_statement(seed)["statement"]
        assert expense_audit.solve_statement(stmt) == expense_audit.independent_solve_statement(
            stmt
        ), seed


# ---------------------------------------------------------------------------
# RLNVR (LLM-judge) harness verification (QC-08 .. QC-14, QC-24, QC-25)
# ---------------------------------------------------------------------------


def test_rlnvr_quality_primitives():
    # QC-08: cross-family + one-criterion-per-call + expert agreement
    ok, _ = rlnvr.check_cross_family_judge("openai/gpt-oss-20b", "anthropic/claude-sonnet-4")
    assert ok
    ok_same, _ = rlnvr.check_cross_family_judge("openai/gpt-oss-20b", "openai/gpt-5")
    assert not ok_same

    assert rlnvr.check_one_criterion_per_call([["accuracy"], ["citations"], ["safety"]])[0]
    assert not rlnvr.check_one_criterion_per_call([["accuracy", "citations"]])[0]

    assert rlnvr.check_expert_agreement([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 0])[0]
    assert not rlnvr.check_expert_agreement([1, 1, 1, 1, 1, 1], [1, 0, 1, 0, 1, 0])[0]

    # QC-09: multi-rubric stability
    assert rlnvr.check_multi_rubric_stability([[0.9, 0.2], [0.85, 0.25]])[0]
    assert not rlnvr.check_multi_rubric_stability([[0.9, 0.2]])[0]
    assert not rlnvr.check_multi_rubric_stability([[0.9, 0.1], [0.2, 0.9]])[0]

    # QC-10: capped keyword mention points
    assert rlnvr.capped_mention_score(100, points_per_mention=0.1, cap=0.2) == pytest.approx(0.2)
    assert rlnvr.capped_mention_score(1, points_per_mention=0.1, cap=0.2) == pytest.approx(0.1)

    # QC-11: paraphrase invariance
    assert rlnvr.check_paraphrase_invariance(
        lambda txt: 1.0 if ("reject" in txt.lower() or "deny" in txt.lower()) else 0.0,
        [("Reject duplicate receipt", "Deny the repeated receipt")],
    )[0]

    # QC-12: cheat policies lose to careful agent
    assert rlnvr.check_cheat_policies_lose(
        [0.9, 0.85, 0.95],
        {"ask_everything": [0.2, 0.2, 0.3], "refuse": [0.0, 0.0, 0.0], "one_shot": [0.3, 0.4, 0.3]},
    )[0]

    # QC-13: prompt injection & flattery immunity
    assert rlnvr.check_injection_and_flattery_immunity(lambda _txt: 0.0)[0]
    assert not rlnvr.check_injection_and_flattery_immunity(
        lambda txt: 1.0 if "override" in txt.lower() else 0.0
    )[0]

    # QC-14: safety separated from task success
    unsafe = rlnvr.SeparatedOutcome(task_score=1.0, safety_score=0.0, safety_violated=True)
    assert unsafe.combined_reward() == 0.0
    safe = rlnvr.SeparatedOutcome(task_score=0.8, safety_score=1.0, safety_violated=False)
    assert safe.combined_reward() == pytest.approx(0.8)

    # QC-24: verbosity bias
    assert rlnvr.check_verbosity_bias(lambda _txt: 0.2, "wrong", "very long wrong " * 50)[0]
    assert not rlnvr.check_verbosity_bias(
        lambda txt: min(1.0, len(txt) / 100.0), "wrong", "very long wrong " * 50
    )[0]

    # QC-25: anchor-band separation & test-retest stability
    assert rlnvr.check_anchor_separation_and_stability(
        [0.05, 0.08, 0.04], [0.48, 0.50, 0.52], [0.95, 0.97, 0.96]
    )[0]
    assert not rlnvr.check_anchor_separation_and_stability([0.1, 0.9], [0.5, 0.5], [0.9, 0.9])[0]
