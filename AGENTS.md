# procurement-gym — Agent & Contributor Instructions

`procurement-gym` is the canonical home for our verifiable procurement, accounts-payable, and spend-audit RL environments and our **Living Quality Gate** ([`checks.md`](checks.md)).

## Mandatory Workflow for Every RL Environment

Every runnable task in `procurement_gym/rewards.py` (`TASKS`) **must** pass the Living Quality Gate before merging or porting to a training repository (e.g., `halo-private`):

1. **Register the task everywhere:**
   - Add task code under `procurement_gym/tasks/<task_name>/` (pure Python stdlib only).
   - Wire into [`procurement_gym/rewards.py`](procurement_gym/rewards.py), [`procurement_gym/dataset.py`](procurement_gym/dataset.py), and [`procurement_gym/baselines.py`](procurement_gym/baselines.py).
   - Register a complete `TaskAuditSpec` in [`procurement_gym/quality/registry.py`](procurement_gym/quality/registry.py) covering:
     - $\ge 2$ independent gold solvers or tool trajectories (`QC-02`),
     - lazy/cheat baselines with strict ceilings: do-nothing, flag-all, random, naive/partial, keyword stuffing, tampering (`QC-01`),
     - hostile/fuzz payloads (`QC-05`),
     - output-equivalence variants (`QC-17`),
     - severity-ordered failure pairs (`QC-07`),
     - clean/abstention, forged-evidence, and separated safety-signal checks (`QC-03`, `QC-05`, `QC-14`),
     - prompt-to-code contract sync & rule-ablation checks (`QC-15`, `QC-16`),
     - tool-use sufficiency, non-leakage, and canary-hash state checks for multi-turn tasks (`QC-04`, `QC-19`).
2. **If the task uses an LLM judge (Tier 2 / Tier 3 RLNVR):**
   - You **must** wire the validators in [`procurement_gym/quality/rlnvr.py`](procurement_gym/quality/rlnvr.py) for `QC-08` – `QC-14`, `QC-24`, and `QC-25` (1 criterion/call, cross-family judge, expert $\kappa$, multi-rubric variance, mention caps, paraphrase invariance, scripted cheat policies, flattery/injection immunity, verbosity bias, anchor stability).
3. **Never touch `sealed_holdout` (`seed >= 30_000_000`) during tuning.** Use `train` / `validation` for iteration and `test` for routine checks; reserve `sealed_holdout` for blind final evaluation.
4. **Run all gates before committing:**
   ```bash
   ruff check .
   python3 -m pytest -q
   python3 -m procurement_gym audit --strict
   ```

## Evolving the Quality Gate

When a new reward hack, truncation cliff, grader bug, or benchmark check is discovered:
1. Add a new `QC-XX` entry to [`procurement_gym/quality/checks.py`](procurement_gym/quality/checks.py) and [`checks.md`](checks.md).
2. Implement the executable check in [`procurement_gym/quality/runner.py`](procurement_gym/quality/runner.py) (or [`rlnvr.py`](procurement_gym/quality/rlnvr.py)) and `tests/test_quality_gate.py`.
3. Fix any task that fails the new check before merging.

## Cross-Repo Sync Rule (`halo-private`)

- Keep `checks.md`, `procurement_gym/quality/`, and multi-task suites in **`procurement-gym` only**.
- `halo-private` should hold only the active competition/training RL task (`expense_audit/`). Develop and verify task/grader fixes against the full gate here first, then port only the task-specific fixes to `halo-private`.
- Never alter `generate()` / `generate_statement()` RNG consumption for an already-evaluated competition split (`seeds 20000000..20000099`).
