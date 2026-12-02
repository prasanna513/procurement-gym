# Task catalogue

Procurement workflows ordered by how cheaply and exactly their reward can be checked. Tier 1 is
graded by code alone; tier 2 pairs code with a rubric judge; tier 3 is scored on economic outcomes
of a multi-turn interaction.

## Tier 1: deterministic verifiers

| Task | Status | Ground truth | Reward |
|---|---|---|---|
| Invoice exception triage (three-way match) | **available** (`invoice_exceptions`, `invoice_agent`) | injected defects, re-derived by the reference solver | decision + exception F1 + payable amount; 0 for paying a blocked invoice |
| Early-payment discount capture | **available** (`early_payment`) | exact optimum over eligible invoices | net benefit captured / optimum; 0 for an infeasible plan |
| Duplicate-payment recovery | **available** (`duplicate_payments`) | duplicates planted in a paid-invoice ledger (repeats, reformatted numbers, transposed digits, OCR misreads, the same invoice under a second vendor record) beside look-alikes the policy accepts (recurring fees, instalments, credit and re-bill, sequential transpositions, the same number from another supplier) | F1 over flagged payments, weighted by amount, + originals named + recoverable total; 0 for citing a payment not in the ledger |
| RFQ bid normalisation and total cost of ownership | planned | bids in mixed currencies, units and Incoterms with freight, duty, lead-time and payment-term effects; TCO computed exactly | award correct + TCO within tolerance per bid |
| Approval routing and split-PO detection | planned | a delegation-of-authority matrix; requisitions split below a threshold on purpose | required approver chain exact match; split groups F1 |
| Rebate and volume-tier settlement | planned | tiered contract terms and a period of spend | rebate owed within 0.01 |
| Spend classification | planned | catalogue lines generated from a known taxonomy node, with noisy descriptions | exact node, partial credit for the right parent |
| Vendor master validation | planned | tax-id formats, a synthetic sanctions list, bank-change requests with and without callbacks | checks F1; 0 for activating a vendor that should be blocked |

## Tier 2: playbook rubrics

| Task | Status | Ground truth | Reward |
|---|---|---|---|
| Contract redlining against a playbook | planned | clean contracts with playbook violations injected clause by clause | flagged clauses F1 (code) + fallback-language match (judge) |
| Supplier risk questionnaire review | planned | questionnaires with injected gaps and contradictions | findings F1 + severity agreement |

## Tier 3: interactive outcomes

| Task | Status | Ground truth | Reward |
|---|---|---|---|
| Price and terms negotiation | planned | a simulated supplier with a hidden cost floor, capacity and persona | savings vs. the floor; penalty for walking away from a viable deal; 0 for breaking a hard constraint |
| AP exception resolution with the supplier | planned | the `invoice_agent` case plus a simulated supplier who can issue a credit note or a corrected invoice | final amount paid vs. amount owed, turns used |
| Volume allocation under disruption | planned | supplier capacities, lead times and a disruption event | cost and service level vs. the LP optimum |
