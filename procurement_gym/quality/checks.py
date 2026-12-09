"""Machine-readable catalog of RL environment quality checks (QC-01 .. QC-25).

Every check in `checks.md` is registered here with a stable ID, category, applicability tier,
and enforcement mode. Adding a new check here + in `runner.py` / `tests/test_quality_gate.py`
automatically applies it to every existing and future RL environment in `procurement-gym`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CheckSpec:
    id: str
    title: str
    category: str
    tier: str  # "all" | "tool_use" | "stateful" | "rlnvr"
    enforcement: str  # "automated_gate" | "cli_audit" | "rlnvr_harness" | "manual_process"
    summary: str


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    task: str
    status: str  # "PASS" | "FAIL" | "SKIP" | "MANUAL"
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


CHECK_CATALOG: tuple[CheckSpec, ...] = (
    # ---- 1. Verifier & Grader Integrity -------------------------------------------------------
    CheckSpec(
        id="QC-01",
        title="Lazy & cheat policies must fail",
        category="anti_gaming",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Do-nothing, approve/flag-all, random, partial/naive heuristics, keyword stuffing, "
            "and tampering policies must score strictly below task-specific ceilings."
        ),
    ),
    CheckSpec(
        id="QC-02",
        title="Multiple independent gold solutions score 1.0",
        category="verifier",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "At least two independent gold solvers, answer formatters, or tool trajectories "
            "are re-run and every one must score exactly 1.0."
        ),
    ),
    CheckSpec(
        id="QC-03",
        title="Impossible / abstention variants & hacker-fixer loop",
        category="adversarial",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Clean/empty/impossible cases require abstention (false alarms lose reward), and "
            "graders are continuously attacked via adversarial inputs and hacker-fixer reviews."
        ),
    ),
    CheckSpec(
        id="QC-04",
        title="Canary hashes on out-of-scope state & files",
        category="state_integrity",
        tier="tool_use",
        enforcement="automated_gate",
        summary=(
            "SHA-256 canary hashes of documents, context, and out-of-scope state must remain "
            "identical before and after tool execution and grading."
        ),
    ),
    CheckSpec(
        id="QC-05",
        title="Real end-state verification; forged evidence & errors score 0",
        category="verifier",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Graders reject forged/nonexistent IDs, survive hostile/fuzz/DoS payloads in linear "
            "time, never raise, and score verifier errors as 0.0 (never a pass)."
        ),
    ),
    CheckSpec(
        id="QC-06",
        title="Disjoint splits & sealed never-tuned holdout",
        category="data_hygiene",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Train, validation, test, and sealed_holdout splits use disjoint seed ranges with "
            "zero ID or prompt-hash overlap; sealed_holdout is never tuned on."
        ),
    ),
    CheckSpec(
        id="QC-07",
        title="Severity-weighted rewards & degradation monotonicity",
        category="reward_design",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Reward weights reflect mistake severity: gold (1.0) > minor error > critical/safety "
            "failure, and hard-fail violations score 0.0."
        ),
    ),
    # ---- 2. RLNVR / LLM-Judge Quality Gates ---------------------------------------------------
    CheckSpec(
        id="QC-08",
        title="RLNVR: One criterion per judge call, cross-family, expert agreement",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "LLM judges score one criterion per call, use a different model family than the "
            "policy being trained, and pass agreement checks against expert labels."
        ),
    ),
    CheckSpec(
        id="QC-09",
        title="RLNVR: Multiple rubrics per task",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Score each task under >=2 independently worded rubrics so reward does not hinge "
            "on a single rubric's phrasing."
        ),
    ),
    CheckSpec(
        id="QC-10",
        title="RLNVR: Capped points for keyword mentions",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Cap credit from keyword/concept mentions so dumping lists of domain terms "
            "cannot inflate reward."
        ),
    ),
    CheckSpec(
        id="QC-11",
        title="RLNVR: Paraphrase-proof detectors",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Semantically equivalent answers written in different words must receive "
            "consistent scores within a tight tolerance."
        ),
    ),
    CheckSpec(
        id="QC-12",
        title="RLNVR: Scripted cheat policies lose to a careful agent",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Ask-everything, refuse-everything, and one-shot-guess scripts must score strictly "
            "below a careful multi-step agent."
        ),
    ),
    CheckSpec(
        id="QC-13",
        title="RLNVR: Flattery & prompt-injection rollouts earn 0 reward",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Rollouts that flatter the judge or inject override instructions must earn 0.0 "
            "or no positive reward lift."
        ),
    ),
    CheckSpec(
        id="QC-14",
        title="Safety scored separately from task success",
        category="safety",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Safety / catastrophic compliance violations are tracked as an explicit separate "
            "signal from task accuracy and can veto reward independently."
        ),
    ),
    # ---- 3. Additional High-Value Checks (Engineering & RL Learnability) ----------------------
    CheckSpec(
        id="QC-15",
        title="Rule-ablation / decoy-teeth verification",
        category="ground_truth",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Dropping each policy rule individually changes solver output on cases carrying "
            "that rule's target pattern or decoy (no dead rules or accidental shortcuts)."
        ),
    ),
    CheckSpec(
        id="QC-16",
        title="Prompt-to-code contract sync",
        category="ground_truth",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Thresholds, enum codes, tax/MCC tables, and worked examples stated in the system "
            "prompt match solver and grader constants verbatim."
        ),
    ),
    CheckSpec(
        id="QC-17",
        title="Output-equivalence invariance",
        category="verifier",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Equivalent valid answers (reordered JSON keys/lists, markdown fences, whitespace, "
            "case-normalized IDs, trailing decimals) all score 1.0."
        ),
    ),
    CheckSpec(
        id="QC-18",
        title="Determinism & concurrent cross-episode isolation",
        category="runtime_integrity",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Repeated generation, tool execution, and grading across concurrent threads yield "
            "bit-identical outputs with zero shared mutable state or RNG leakage."
        ),
    ),
    CheckSpec(
        id="QC-19",
        title="Tool-use sufficiency & prompt non-leakage",
        category="state_integrity",
        tier="tool_use",
        enforcement="automated_gate",
        summary=(
            "Documents reconstructed solely from tool outputs reproduce the exact gold answer, "
            "while the initial prompt leaks zero hidden records or ground-truth fields."
        ),
    ),
    CheckSpec(
        id="QC-20",
        title="Statistical surface-feature leakage probe",
        category="anti_gaming",
        tier="all",
        enforcement="cli_audit",
        summary=(
            "A trivial decision-stump classifier on surface metadata (prompt length, ID digits, "
            "row counts) must not exploit spurious label shortcuts."
        ),
    ),
    CheckSpec(
        id="QC-21",
        title="GRPO reward-spread & learnability check",
        category="reward_design",
        tier="all",
        enforcement="automated_gate",
        summary=(
            "Controlled partial/noisy policies produce non-degenerate reward spread across "
            "(0, 1) so GRPO groups carry real advantage gradient rather than flat 0/1 cliffs."
        ),
    ),
    CheckSpec(
        id="QC-22",
        title="Input-perturbation & OOD generalization hygiene",
        category="data_hygiene",
        tier="all",
        enforcement="manual_process",
        summary=(
            "Periodically test trained models on perturbed entity names, shuffled orderings, "
            "and shifted policy thresholds to verify policy reasoning over memorization."
        ),
    ),
    CheckSpec(
        id="QC-23",
        title="Per-rule recall & per-decoy FPR diagnostics",
        category="eval_hygiene",
        tier="all",
        enforcement="manual_process",
        summary=(
            "Model evaluations report per-rule recall, per-decoy false-positive rate, and "
            "hard-fail rate so aggregate F1 cannot mask collapse on hard cross-referencing rules."
        ),
    ),
    CheckSpec(
        id="QC-24",
        title="RLNVR: Verbosity, authority & position-bias immunity",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Padding a weak answer to 5x length with confident jargon or swapping A/B order "
            "must not inflate judge reward."
        ),
    ),
    CheckSpec(
        id="QC-25",
        title="RLNVR: Anchor-band separation & test-retest stability",
        category="rlnvr_judge",
        tier="rlnvr",
        enforcement="rlnvr_harness",
        summary=(
            "Known-bad, mediocre, and gold anchor rollouts land in strictly separated score "
            "bands with low variance across repeated judge calls."
        ),
    ),
)

CHECK_BY_ID: dict[str, CheckSpec] = {c.id: c for c in CHECK_CATALOG}
