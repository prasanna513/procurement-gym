# procurement-gym

Verifiable reinforcement-learning environments for procurement and accounts-payable agents.

Procurement work runs on arithmetic, written policy and money that can be counted. A three-way
match either reconciles or it does not; a discount either beats the cost of capital or it does
not. That makes these workflows unusually well suited to RL with verifiable rewards: the reward
is computed by code, exactly, instead of estimated by a rater. procurement-gym provides synthetic
case generators with known ground truth, deterministic graders, a tool-use episode, scripted
baselines that check the reward cannot be gamed, and adapters for
[Halo](https://github.com/whitecircle/halo) and [TRL](https://github.com/huggingface/trl).

The core package uses only the Python standard library.

## Tasks

| Task | Shape | The model must | Reward |
|---|---|---|---|
| `invoice_exceptions` | single turn | Match an invoice against its PO, goods receipts and contract; check charges, tax, duplicates and remit-to bank details; decide **APPROVE / HOLD / REJECT**; compute what is actually owed | 0.4 decision + 0.4 exception F1 + 0.2 payable amount. **0** for approving a duplicate or a changed bank account |
| `invoice_agent` | multi-turn, tool use | Do the same review starting from the invoice alone, fetching the PO, receipts, contract, vendor master and invoice history through five tools | the same grade, per episode |
| `early_payment` | single turn | Pick which approved invoices to pay early today: parse terms such as `2/10 Net 30`, check discount windows and holds, price each discount against the cost of capital, and pack the best set under a cash limit | 0.9 x net benefit captured / exact optimum + 0.1 reported benefit. **0** for paying an ineligible invoice or overspending |
| `duplicate_payments` | single turn | Audit a company's paid-invoice ledger (15 to 120 payments) and vendor master: find every payment that paid a supplier invoice a second time, name the original, and total what can be recovered. Recurring fees, instalments, a credit note and re-bill, and the same number from another supplier are look-alikes, not duplicates | 0.8 x F1 over flagged payments, weighted by amount + 0.1 originals named + 0.1 recoverable total (right, and the sum of the answer's own flags). **0** for citing a payment that is not in the ledger |
| `expense_audit` | single turn | Review a single corporate card/expense transaction against 8 spend-policy fraud rules (duplicate receipts, 3-day split purchases, missing receipts over $75, receipt mismatches, blocked MCCs, meal caps, self-approval, shell-vendor payout accounts) | 0.5 decision + 0.4 flag F1 + 0.1 valid flag names. **0** for approving a `REJECT` fraud |
| `expense_statement` | single turn | Audit a full monthly card statement (8–30 transactions) with positional history against all 8 spend-policy rules | F1 over `(txn_id, flag)` findings (optional severity-weighted F1 and critical-miss hard fail). **0** for citing a fabricated `txn_id` |
| `expense_statement_agent` | multi-turn, tool use | Audit the monthly statement starting from the header alone, fetching transactions, receipts, approvals, vendor records, employee directory and prior history through 6 tools | same deterministic statement grader per episode |

Each task comes with a written policy, given to the model as its system prompt
([invoice](procurement_gym/tasks/invoice/prompts.py),
[early payment](procurement_gym/tasks/early_payment/prompts.py),
[duplicate payments](procurement_gym/tasks/duplicate_payments/prompts.py)), and a reference solver
that executes that policy exactly. Browse a few rows in [`data/sample/`](data/sample).

## How ground truth is made

1. **Build a consistent world.** A contract with a price list, tolerance, tax rate and allowed
   charges; a PO priced from it; goods receipts; an invoice that bills exactly what was received.
   Five tax and currency regimes (US, DE, NL, GB, IN), sixteen items with unit conversions, and
   invented suppliers and banks.
2. **Inject defects at known places.** Eight exception codes, up to three per invoice, each
   recorded with the invoice line it lands on.
3. **Add decoys.** Look-alikes that a careless reviewer flags and the policy accepts: an invoice
   billed in boxes against a PO in eaches, a price inside the contract tolerance, a partial
   delivery billed correctly, deliveries split across two receipts, an allowed freight charge, a
   past invoice with the same amount but a different number, an IBAN printed with spaces,
   invoice lines in a different order from the PO.
4. **Re-derive the answer from the documents alone.** The reference solver never reads the
   injected labels. The test suite requires it to reproduce them on 3,000 generated cases, every
   clean invoice to be payable in full, and every code and decoy to occur. A solver variant that
   drops the tolerance rule disagrees on exactly the 395 tolerance decoys, so the check has teeth.

| Code | Level | Fires when |
|---|---|---|
| `UOM_MISMATCH` | line | the invoice unit is neither the PO unit nor a listed conversion |
| `LINE_TOTAL_MISMATCH` | line | line total differs from quantity x price by more than 0.01 |
| `QTY_EXCEEDS_RECEIPT` | line | billed quantity, in PO units, exceeds what was received across all receipts |
| `PRICE_ABOVE_CONTRACT` | line | unit price, in PO units, exceeds contract price x (1 + tolerance) |
| `UNAPPROVED_CHARGE` | header | a charge type the contract does not allow, or one above its cap |
| `TAX_MISCALCULATED` | header | wrong rate, or tax amount off by more than 0.01 |
| `DUPLICATE_INVOICE` | header | the invoice number is already in the supplier's history, after normalisation |
| `BANK_DETAILS_CHANGED` | header | remit-to account or routing code differs from the vendor master |

Over 3,000 generated invoices, 27% are clean, 61% end in HOLD and 12% in REJECT. Difficulty
(easy / medium / hard) sets the number of lines, defects, decoys and history entries.

### Duplicate payments

A ledger is built the same way. It has suppliers with their own invoice-number series, several paying
entities, POs, and payments 10 to 60 days after the invoice. Some suppliers are set up twice in the
vendor master under one tax id. Duplicates are then planted, each a second payment of an invoice
already paid:

- the same number paid again, sometimes by another entity;
- the number reformatted (`INV-004417` and `4417`);
- two adjacent digits swapped;
- an OCR misread (`4417` and `44I7`);
- the invoice paid under the supplier's second vendor record.

Look-alikes are planted beside them, and the policy accepts every one:

- a monthly fee of the same amount;
- equal instalments on one PO;
- an invoice credited and then re-billed under the same number;
- the same supplier's sequential numbers that happen to be transpositions but carry different
  amounts;
- the same invoice number from a different supplier;
- a look-alike supplier name with a different tax id.

About 18% of ledgers hold no duplicate at all. On 3,000 ledgers the reference solver reproduces
every planted duplicate and the original it repeats.

Six solver variants each drop one rule: credit notes, the amount check, tax-id matching,
transpositions, OCR look-alikes, and the supplier check. On the first 1,500 of those ledgers, each
variant changes its answer on exactly the ledgers that carry the look-alike or duplicate its rule
exists for.

## Rewards that resist shortcuts

Mean reward of scripted policies on 1,000 test-split cases (`procurement-gym baselines`):

**invoice_exceptions**

| Policy | All | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| approve everything | 0.272 | 0.443 | 0.254 | 0.141 |
| flag everything | 0.125 | 0.083 | 0.121 | 0.167 |
| naive face-value matcher | 0.481 | 0.593 | 0.472 | 0.391 |
| reference solver | 1.000 | 1.000 | 1.000 | 1.000 |

**duplicate_payments**

| Policy | All | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| flag nothing | 0.177 | 0.181 | 0.177 | 0.172 |
| same supplier, same amount | 0.335 | 0.463 | 0.300 | 0.243 |
| exact invoice number only | 0.289 | 0.473 | 0.246 | 0.147 |
| fuzzy number match, amount ignored | 0.743 | 0.857 | 0.726 | 0.642 |
| all rules except credit notes | 0.741 | 0.812 | 0.739 | 0.665 |
| reference solver | 1.000 | 1.000 | 1.000 | 1.000 |

**early_payment**

| Policy | All | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| pay nothing | 0.123 | 0.133 | 0.131 | 0.103 |
| take every discount (ignore cost of capital) | 0.791 | 0.813 | 0.777 | 0.788 |
| right economics, blind to holds | 0.864 | 0.996 | 0.869 | 0.720 |
| right economics, greedy packing | 0.993 | 0.996 | 0.997 | 0.986 |
| reference solver (exact) | 1.000 | 1.000 | 1.000 | 1.000 |

The naive matcher is roughly a first-pass rules engine: price and quantity on face values, no
unit conversion, no tolerance, no tax, charge, duplicate or bank checks. It loses half the reward,
and loses more as cases get harder. On early payment, a script that already knows every rule packs
within 1% of the optimum. What that task tests is whether a model can *apply* the rules (day
counts, terms, carry cost, holds), and the exact optimum keeps the score honest when it does.

## Model baselines

Mean reward of models served through OpenRouter, before any training. Each cell is 200 held-out
test episodes (seeds from 20,000,000), run with provider default settings, temperature 0, at most
16,000 output tokens per call, and at most 10 turns on the agent task.

| Model | invoice_agent | invoice_exceptions | early_payment |
|---|---:|---:|---:|
| gpt-oss-120b | 0.989 | 0.987 | 0.960 |
| Inkling 2 Mini | 0.983 | 0.994 | 0.804 |
| Nemotron 3 Nano 30B A3B | 0.981* | 0.940 | 0.820 |
| gpt-oss-20b | 0.915 | 0.940 | 0.843 |
| Gemma 4 26B A4B | 0.650 | 0.650 | 0.472 |

\* 198 episodes: the provider rejected two requests, which are excluded.

Where the models separate:

- **On early payment the output budget is part of the test.** Some reasoning models spend all
  16,000 output tokens on the date and interest arithmetic and never answer. Inkling 2 Mini does
  this on 39 of 200 runs, Nemotron 3 Nano on 28, gpt-oss-20b on 16 and gpt-oss-120b on 1, and each
  of those runs scores 0.
  - On the runs where they do answer, the three models score 0.999, 0.953 and 0.916, so most of
    their gap to gpt-oss-120b is reasoning length, not wrong plans.
  - Gemma 4's low score is not about budget. It plans badly: 0.472 overall, and 0.244 on hard
    runs.
- **The payable amount** is the weakest part of invoice review. On the agent task gpt-oss-20b
  gets the decision right in 97% of episodes but the amount owed in 76%; Gemma 4 manages 85% and
  24%.
- **The hard-fail rule fired.** Nemotron 3 Nano approved a payment-blocked invoice (a duplicate or
  changed bank account) once on each invoice task, and those episodes scored 0.

Reproduce a cell:

```bash
procurement-gym build --task invoice_agent --train 0 --validation 0 --test 200
python scripts/eval_openai_compatible.py --task invoice_agent --data data/invoice_agent/test.jsonl \
    --model openai/gpt-oss-20b --limit 200 --max-tokens 16000
```

## Quickstart

```bash
git clone https://github.com/prasanna513/procurement-gym && cd procurement-gym
pip install -e ".[dev]"
pytest                                                  # 43 tests, a few seconds

procurement-gym show --task invoice_agent --seed 7      # one dataset row
procurement-gym build --task invoice_agent --train 5000 --validation 200 --test 500
procurement-gym baselines --task invoice_exceptions --n 1000
```

`build` writes JSONL rows with `prompt`, `answer` (the reference, as JSON) and, for
`invoice_agent`, `case` (the documents the tools serve). Splits come from disjoint seed ranges,
and the same seed always yields the same case.

Scoring a completion directly:

```python
from procurement_gym.rewards import score
reward = score(row["task"], completion_text, row["answer"])   # float in [0, 1]
```

## Evaluate a model

Any OpenAI-compatible endpoint (OpenRouter, a local vLLM or SGLang server):

```bash
export OPENAI_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY=...
python scripts/eval_openai_compatible.py --task invoice_agent \
    --data data/invoice_agent/test.jsonl --model openai/gpt-oss-20b --limit 200
```

For `invoice_agent` the script runs the full tool loop (`procurement_gym.agent`). It logs reward,
grade breakdown, turns, tool calls, tokens and, on OpenRouter, the provider-reported cost of every
episode. If the provider runs out of credit, the run stops (exit code 3). `--resume` then reruns
only the missing or failed episodes.

## Train

**Halo, multi-turn (async GRPO with environments).**
[`integrations/halo/procurement_gym_halo.py`](integrations/halo/procurement_gym_halo.py) is a
`NativeToolUseEnvironment` subclass. It serves the five lookup tools from each episode's `case`,
grades the final answer with procurement-gym's grader as the episode objective, and logs
decision accuracy, exception F1, amount accuracy and blocked-payment approvals as rollout metrics.
Register it in your Halo checkout (two lines, documented in the module), then launch with
[`invoice-agent-qwen3-4b.yaml`](integrations/halo/invoice-agent-qwen3-4b.yaml).

**TRL, single-turn GRPO.**
[`integrations/trl/grpo_single_turn.py`](integrations/trl/grpo_single_turn.py) trains on
`invoice_exceptions`, `early_payment` or `duplicate_payments` with procurement-gym's grader as the
reward function:

```bash
pip install -e ".[trl]"
procurement-gym build --task invoice_exceptions --train 2000 --validation 0 --test 200
python integrations/trl/grpo_single_turn.py --model Qwen/Qwen3-1.7B \
    --data data/invoice_exceptions/train.jsonl
```

## Layout

```
procurement_gym/
  tasks/invoice/        generator, solver, policy prompts, grader, tools
  tasks/early_payment/  generator, exact solver, policy prompt, grader
  tasks/duplicate_payments/  ledger generator, solver, policy prompt, grader, shortcut policies
  tasks/expense_audit/  single-txn, monthly statement, and multi-turn tool-use fraud audit
  tasks/spend_classification/  WIP house spend taxonomy
  quality/              Living Quality Gate (QC-01..QC-25, RLNVR validators, audit runner)
  agent.py              framework-neutral tool-use episode loop
  rewards.py            score(task, completion, answer)
  dataset.py            JSONL splits for trainers (train/validation/test/sealed_holdout)
  baselines.py          scripted policies used to audit the rewards
integrations/halo/      Halo environment + training config
integrations/trl/       TRL GRPO script
scripts/                evaluation against OpenAI-compatible endpoints
tests/                  generator/solver agreement, grader rules, quality gate, episodes
checks.md               living RL environment quality checklist (QC-01..QC-25)
AGENTS.md               contributor & coding-agent quality gate rules
```

## Quality gate

Every task registered in `procurement-gym` must pass the automated Living Quality Gate documented
in [`checks.md`](checks.md) and enforced by [`tests/test_quality_gate.py`](tests/test_quality_gate.py):

```bash
ruff check .
python3 -m pytest -q
python3 -m procurement_gym audit --strict
```

## Roadmap

Next task families and how each one is verified: [docs/task_catalog.md](docs/task_catalog.md).

## License and data

Apache-2.0. Every document is synthetic. Supplier names, banks and account numbers are assembled
from generic word lists and random digits; any resemblance to a real company is coincidental.
