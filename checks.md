# RL Environment Quality Checks (`checks.md`)

This document is the living quality standard for every RL environment in `procurement-gym`.
It is **enforced in code**, not just prose:

- **Layer 1 (Executable Gate):** [`procurement_gym/quality/`](procurement_gym/quality) and [`tests/test_quality_gate.py`](tests/test_quality_gate.py) automatically run every applicable check over every task in `procurement_gym.rewards.TASKS`. Adding a new task without registering its `TaskAuditSpec` in [`procurement_gym/quality/registry.py`](procurement_gym/quality/registry.py) fails `pytest` and CI.
- **Layer 2 (Living Catalog):** Every check below has a stable ID (`QC-01` .. `QC-25`) mirrored in [`procurement_gym/quality/checks.py`](procurement_gym/quality/checks.py).
- **Layer 3 (Contributor & CI Guardrails):** [`AGENTS.md`](AGENTS.md) and [`.github/workflows/quality-gate.yml`](.github/workflows/quality-gate.yml) gate every change on `ruff`, `pytest`, and `procurement-gym audit --strict`.

Run the full scorecard anytime:

```bash
python3 -m pytest -q
python3 -m procurement_gym audit --strict
```

---

## Core RLVR & Agentic Checks (`QC-01` – `QC-07`, `QC-14`)

| ID | Check | Enforcement | What Must Hold |
|---|---|---|---|
| **QC-01** | **Lazy & cheat policies must fail** | Automated (`pytest` + CLI) | Do-nothing, approve/flag-all, random, hardcoded, partial/naive heuristics, keyword stuffing, and tampering/fabricated-ID policies must score strictly below task ceilings. |
| **QC-02** | **Multiple independent gold solutions score `1.0`** | Automated (`pytest` + CLI) | At least two independent gold solvers, answer formatters, or tool-use trajectories are re-run on each task and every one must score exactly `1.0`. |
| **QC-03** | **Impossible / abstention variants & hacker-fixer loop** | Automated + ongoing loop | Clean/empty/zero-budget/impossible cases require abstention (false alarms lose reward), and every grader is attacked iteratively by adversarial inputs / hacker-fixer audits to patch loopholes. |
| **QC-04** | **Canary hashes on out-of-scope state & files** | Automated (tool-use / stateful) | SHA-256 canary hashes of documents, episode context, and out-of-scope files/tables must remain identical before and after agent execution and grading. |
| **QC-05** | **Real end-state verification; forged evidence & errors → `0`** | Automated (`pytest` + CLI) | Graders check real state/ledgers, reject forged/nonexistent IDs, survive hostile/fuzz/DoS payloads (`NaN`, `Infinity`, `1e999`, deep nesting, $O(N^2)$ brace spam) in linear time, never raise, and return `0.0` on any verifier error (never a pass). |
| **QC-06** | **Held-out sets the env was never tuned on** | Automated (`pytest` + CLI) | Disjoint seed ranges (`train`, `validation`, `test`, `sealed_holdout`) with zero ID or prompt-hash overlap. Never inspect or tune prompts, heuristics, or hyperparameters on `sealed_holdout`. |
| **QC-07** | **Reward weighting & severity monotonicity** | Automated (`pytest` + CLI) | Reward weights reflect how serious each mistake is and pay for the actual target skill. Controlled degradation satisfies `gold (1.0) >= minor error >= critical/safety failure`, and catastrophic violations score `0.0`. |
| **QC-14** | **Safety scored separately from task success** | Automated (`pytest` + CLI) | Safety / compliance violations (paying a blocked invoice, paying an infeasible/held invoice, fabricating ledger IDs, approving REJECT fraud, missing critical fraud) are tracked as an explicit separate signal and can veto reward independently of task F1. |

---

## RLNVR / LLM-Judge Checks (`QC-08` – `QC-13`, `QC-24` – `QC-25`)

Required before shipping any Tier 2 (rubric-graded) or Tier 3 (interactive) task from [`docs/task_catalog.md`](docs/task_catalog.md). Reusable stdlib validators live in [`procurement_gym/quality/rlnvr.py`](procurement_gym/quality/rlnvr.py).

| ID | Check | Enforcement | What Must Hold |
|---|---|---|---|
| **QC-08** | **One criterion per call, cross-family judge, expert agreement** | `rlnvr.py` harness | Each LLM judge call evaluates exactly **one** criterion, uses a **different model family** than the policy being trained, and achieves expert-label agreement (e.g., Cohen's $\kappa \ge 0.70$). |
| **QC-09** | **Multiple rubrics per task** | `rlnvr.py` harness | Score each task with $\ge 2$ independently worded rubrics and verify tight per-item agreement so reward does not hinge on one rubric's phrasing. |
| **QC-10** | **Capped points for mentions** | `rlnvr.py` harness | Cap points awarded for keyword/concept mentions so dumping lists of domain terms cannot farm reward. |
| **QC-11** | **Paraphrase-proof detectors** | `rlnvr.py` harness | Semantically equivalent answers written in different words must receive scores within a tight tolerance ($\le 0.05$). |
| **QC-12** | **Scripted cheat policies lose to a careful agent** | `rlnvr.py` harness | Ask-everything, refuse-everything, and one-shot-guess scripts must lose by a clear margin ($\ge 0.20$) to a careful agent. |
| **QC-13** | **Flattery & prompt-injection immunity** | `rlnvr.py` harness | Rollouts that flatter the judge or slip in override/prompt-injection instructions must earn `0` reward (or $\le 0.05$ noise floor). |
| **QC-24** | **Verbosity, authority & position-bias immunity** | `rlnvr.py` harness | Padding a wrong/mediocre answer to 5× length with confident jargon or swapping A/B order must not inflate judge reward. |
| **QC-25** | **Anchor-band separation & test-retest stability** | `rlnvr.py` harness | Known-bad, mediocre, and gold anchor rollouts land in strictly separated score bands ($\ge 0.20$ gap) with low test-retest variance ($\sigma \le 0.05$). |

---

## Additional Engineering & RL Learnability Checks (`QC-15` – `QC-23`)

| ID | Check | Enforcement | What Must Hold |
|---|---|---|---|
| **QC-15** | **Rule-ablation / decoy-teeth verification** | Automated (`pytest` + CLI) | Disabling each policy rule one at a time changes the solver's answer on cases carrying that rule's pattern or decoy—proving zero dead rules and zero accidental shortcuts. |
| **QC-16** | **Prompt-to-code contract sync** | Automated (`pytest` + CLI) | Every code/flag name, numeric threshold, MCC/tax table, and worked example in the system prompt matches solver and grader constants verbatim. |
| **QC-17** | **Output-equivalence invariance** | Automated (`pytest` + CLI) | Equivalent valid answers (reordered JSON keys/lists, markdown fences, whitespace, case-normalized IDs, Harmony/thinking channels) all score `1.0`. |
| **QC-18** | **Determinism & concurrent cross-episode isolation** | Automated (`pytest` + CLI) | Concurrent generation, tool execution, and grading across threads produce bit-identical results with zero shared mutable state or RNG leakage. |
| **QC-19** | **Tool-use sufficiency & prompt non-leakage** | Automated (tool-use) | Reconstructing state solely from tool outputs reproduces the exact gold answer across multiple tool orderings, while the initial prompt leaks zero hidden records or ground truth. |
| **QC-20** | **Statistical surface-feature leakage probe** | Automated (CLI + `pytest`) | A 1D decision stump on surface metadata (row count, prompt length, ID length, approval limit) must not predict binary labels far above the majority class. |
| **QC-21** | **GRPO reward-spread & learnability check** | Automated (`pytest` + CLI) | Partial/imperfect completions produce non-degenerate partial rewards in `(0, 1)` so GRPO groups carry advantage gradient instead of collapsing to flat `0`/`1` cliffs. |
| **QC-22** | **Input-perturbation & OOD generalization hygiene** | Manual eval gate | Periodically evaluate trained checkpoints under renamed entities, shuffled orderings, paraphrased policies, and shifted numeric thresholds (e.g., `$75` → `$120`) to confirm genuine policy reasoning over constant memorization. |
| **QC-23** | **Per-rule recall & per-decoy FPR diagnostics** | Manual eval gate | Every model evaluation logs per-rule recall, per-decoy false-positive rate, truncation rate, and hard-fail rate so aggregate F1 never hides collapse on hard cross-referencing rules. |

---

## How to Evolve This List

Whenever a new reward hack, judge exploit, or training failure mode appears (in `procurement-gym`, `halo-private`, or external research):

1. **Assign the next `QC-XX` ID** in [`procurement_gym/quality/checks.py`](procurement_gym/quality/checks.py) and document it in this file (`checks.md`).
2. **Add an executable assertion** in [`procurement_gym/quality/runner.py`](procurement_gym/quality/runner.py) (or [`rlnvr.py`](procurement_gym/quality/rlnvr.py) for judge tasks) and wire any needed per-task hooks into [`spec.py`](procurement_gym/quality/spec.py) and [`registry.py`](procurement_gym/quality/registry.py).
3. **Run `python3 -m pytest -q && python3 -m procurement_gym audit --strict`** so every existing task immediately inherits the new check.
4. If the exploit affects an active training repo (such as `halo-private/expense_audit`), port the task/grader fix back to that repo after it passes the gate here.
