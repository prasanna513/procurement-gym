# Duplicate Payments Task — RL Improvements & Baseline Evaluation Plan

This note documents concrete improvements to make `procurement_gym/tasks/duplicate_payments` stronger and more sample-efficient for RL post-training (Online/Offline/Environmental GRPO), grounded in our pilot results (`results/pilot_dup/`) and current grader/generator implementation.

---

## 1. Diagnosis from Pilot Runs (`results/pilot_dup/`)

Running 5 pilot cases (1 easy, 1 medium, 3 hard) surfaced two clear behaviors:

| Model | Mean Reward | Easy | Medium | Hard | Parse Rate | Completion Tokens (5 cases) |
|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` | `0.200` | `1.000` | `0.000` | `0.000` | `1 / 5` | **66,271** (~16k/case on med/hard) |
| `google/gemma-4-26b-a4b-it` | `0.561` | `1.000` | `0.485` | `0.439` | `5 / 5` | **4,957** (~1k/case) |

Key takeaways:
1. **Single-turn token explosion on reasoning models:** `gpt-oss-20b` burned ~16k completion tokens per medium/hard ledger trying to scan 80–120 raw JSON rows by eye and got cut off before emitting any JSON (`parsed: False, reward: 0.0` on 4/5 cases). In GRPO, if all $K$ rollouts in a group truncate to `0.0`, `drop_degenerate_groups: true` discards the entire group and wastes GPU compute.
2. **Good RL headroom on non-truncating models, but noisy/sparse partial credit:** `gemma-4-26b-a4b-it` parsed 5/5 and nailed `easy` (`1.0`), but on `medium`/`hard` it:
   * missed 40–60% of duplicates (`recall` `0.385–0.602`),
   * triggered heavy decoy false positives on one hard ledger (`precision: 0.051`), and
   * received **`0.0` on `total_recoverable`** on every imperfect case.

---

## 2. Concrete Improvements for RL Training

### A. Solve the Single-Turn Token Explosion
* **Option 1 — Add a Multi-Turn Tool-Use Variant (recommended for Async Environmental GRPO):**
  * Mirror `invoice_agent`'s design (`procurement_gym/tasks/invoice/tools.py`) by exposing ledger query tools—e.g., `list_vendors()`, `find_vendors_by_tax_id()`, `search_payments(vendor_id, amount, date_range, doc_type)`, `get_credit_notes()` (or a deterministic filter/Python scratchpad tool).
  * Instead of burning 10k+ tokens scanning 120 raw JSON rows in CoT, RL teaches the model a systematic audit workflow (group by supplier/tax_id → check matching amounts → check key normalization/transposition/OCR → subtract credit notes).
* **Option 2 — Curriculum + Thinking Cap (if keeping Single-Turn for Online/Offline GRPO):**
  * Start RL on a curriculum weighted toward **20–50 row ledgers** (`easy` + `medium`) before mixing in 80–120 row `hard` ledgers.
  * Enforce `rollout_max_thinking_tokens` (on vLLM) or a tighter `max_completion_length` so reasoning models learn to emit the JSON answer before hitting the token ceiling.

### B. Smooth Out Hard Reward Cliffs in `grader.py`
1. **Replace the all-or-nothing `fabricated_payment` cliff for RL training:**
   * Currently (`grader.py:89-100`), a **single typo** in one `payment_id` or `duplicate_of` (e.g., `PAY-513025` instead of `PAY-513024`) zeroes out the **entire episode reward** (`reward = 0.0`), even if the model correctly caught 3 other duplicates.
   * For RL training (e.g., via a `strict: bool = True` flag on `grade()`), keep strict zeroing for final evaluation, or apply a steep per-fabrication penalty during RL (e.g., `max(0.0, reward - 0.30 * num_fabricated)`) while still excluding fabricated IDs from precision/recall hits. That preserves GRPO gradient signal while strongly penalizing hallucinations.
2. **Split `total_recoverable` (`0.10`) into Self-Consistency + True Total:**
   * Currently (`grader.py:135-140`), `recoverable_ok` requires matching *both* the true total and the sum of the model's own flagged payments, so missing a single small duplicate zeroes out the entire 10% term even when the model added its own flags correctly.
   * Split into:
     * `0.05` — **self-consistency**: `reported` matches the sum of the model's own flagged `payment_id`s within `$0.01`, and
     * `0.05` — **ground-truth accuracy**: `reported` matches `reference["total_recoverable"]` within `$0.01`.

### C. Add Clean (0-Duplicate) Ledgers to `generator.py`
* Currently (`generator.py:63-120`), every generated case has at least 1 duplicate:
  * `easy`: 1–2 duplicates
  * `medium`: 1–3 duplicates
  * `hard`: 2–4 duplicates
* **Risk:** Without clean ledgers, RL can learn a prior that *"every ledger contains at least one duplicate"* and over-flag decoys.
* **Fix:** Add **10–15% clean (0-duplicate, decoy-only) ledgers** across all difficulties. `grader.py` already handles `not expected` cleanly (flagging nothing scores `1.0`, flagging anything scores `0.0`).

### D. Track Per-Rule & Per-Decoy Diagnostics
* Expose per-`duplicate_kind` recall (`EXACT_REPEAT`, `REFORMATTED_NUMBER`, `TRANSPOSED_NUMBER`, `OCR_MISREAD`, `SECOND_VENDOR_RECORD`) and per-`decoy_kind` false-positive rate (`RECURRING_FEE`, `INSTALMENTS`, `CREDIT_AND_REBILL`, `SEQUENTIAL_TRANSPOSITION`, `SAME_NUMBER_OTHER_SUPPLIER`, `SIMILAR_NAME_OTHER_SUPPLIER`) in evaluation logs and `rollout_metrics`.
* This lets us weight training data toward the exact failure modes where the base model is weak (and gives crisp before/after diagnostic tables for the Halo Competition writeup).

---

## 3. Baseline Measurement Plan (Using OpenRouter Credits)

Before spending GPU compute on Modal/HF Jobs, use `scripts/eval_openai_compatible.py` with OpenRouter to establish clean held-out baselines:

1. **Dataset:** Evaluate on a fixed held-out test split (e.g., 60–100 cases stratified across `easy`, `medium`, `hard`, plus clean ledgers once added) with **zero seed overlap** against the training split.
2. **Candidate base models:** Run the target open-weight model(s) we plan to post-train with Halo (e.g., `qwen/qwen3-4b`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`) plus a frontier reference if helpful.
3. **Metrics to record per model:**
   * Mean reward (overall + by difficulty)
   * Parse rate & fabrication rate
   * Weighted precision, weighted recall, weighted F1, link accuracy, `total_recoverable` accuracy
   * Mean / p95 completion tokens (to size `max_completion_length` and decide whether tools or thinking caps are needed)
   * Recall by `duplicate_kind` and false-positive rate by `decoy_kind`
4. **Offline GRPO bootstrap (optional):** The same OpenRouter script can also sample $K = 4\text{–}8$ completions per training prompt at `temperature = 0.8–1.0` and grade them deterministically to build an initial **Offline GRPO** dataset (`prompt`, `completions`, `rewards`) ready for Halo on Modal.
