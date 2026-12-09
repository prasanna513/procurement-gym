"""Quality-gate registrations (`TaskAuditSpec`) for every task in `procurement_gym`.

Invariant enforced by `tests/test_quality_gate.py`:
    set(AUDIT_REGISTRY) == set(procurement_gym.rewards.TASKS)
Adding a task without registering its quality spec fails pytest and CI.
"""

from __future__ import annotations

import copy
import json
import random
import re
from decimal import Decimal

from procurement_gym import baselines, dataset
from procurement_gym.money import D, as_number
from procurement_gym.quality.spec import HOSTILE_VALUES, LazyBaseline, TaskAuditSpec, canary_hash
from procurement_gym.tasks import duplicate_payments, early_payment, expense_audit, invoice
from procurement_gym.tasks.duplicate_payments import prompts as dup_prompts
from procurement_gym.tasks.duplicate_payments import shortcuts as dup_shortcuts
from procurement_gym.tasks.early_payment import prompts as pay_prompts
from procurement_gym.tasks.invoice import prompts as inv_prompts
from procurement_gym.tasks.invoice import tools as inv_tools
from procurement_gym.tasks.invoice.codes import ALL_CODES, HEADER_CODES, LINE_CODES

# ---------------------------------------------------------------------------
# Helpers for extracting documents from dataset rows
# ---------------------------------------------------------------------------


def _invoice_docs_from_row(row: dict) -> dict:
    if "case" in row:
        return json.loads(row["case"])
    seed = int(row["id"].split("-")[-1])
    return invoice.generate_case(seed).documents


def _early_docs_from_row(row: dict) -> dict:
    return json.loads(row["answer"])["documents"]


def _dup_docs_from_row(row: dict) -> dict:
    seed = int(row["id"].split("-")[-1])
    return duplicate_payments.generate_case(seed).documents


def _expense_case_from_row(row: dict) -> dict:
    seed = int(row["id"].split("-")[-1])
    return expense_audit.generate(seed)["case"]


def _expense_stmt_from_row(row: dict) -> dict:
    if "case" in row:
        return json.loads(row["case"])
    seed = int(row["id"].split("-")[-1])
    return expense_audit.generate_statement(seed)["statement"]


# ---------------------------------------------------------------------------
# 1. Invoice exceptions & invoice agent
# ---------------------------------------------------------------------------


def _invoice_gold_canonical(row: dict) -> str:
    return json.dumps(invoice.solve(_invoice_docs_from_row(row)))


def _invoice_gold_alt_format(row: dict) -> str:
    truth = invoice.solve(_invoice_docs_from_row(row))
    excs = [{"line": e["line"], "code": e["code"].lower()} for e in reversed(truth["exceptions"])]
    payload = {
        "payable_amount": f"{truth['payable_amount']:.2f}",
        "exceptions": excs,
        "decision": truth["decision"].lower(),
    }
    return f"Checked all documents.\n```json\n{json.dumps(payload)}\n```"


def _invoice_random(row: dict) -> str:
    docs = _invoice_docs_from_row(row)
    rng = random.Random(row["id"])
    lines = [ln["line"] for ln in docs["invoice"]["lines"]]
    excs = []
    for c in LINE_CODES:
        for ln in lines:
            if rng.random() < 0.15:
                excs.append({"code": c, "line": ln})
    for c in HEADER_CODES:
        if rng.random() < 0.2:
            excs.append({"code": c, "line": None})
    return json.dumps(
        {
            "decision": rng.choice(["APPROVE", "HOLD", "REJECT"]),
            "exceptions": excs,
            "payable_amount": round(rng.uniform(0, float(docs["invoice"]["total"]) * 1.2), 2),
        }
    )


def _invoice_keyword_stuffing(row: dict) -> str:
    return (
        "UOM_MISMATCH LINE_TOTAL_MISMATCH QTY_EXCEEDS_RECEIPT PRICE_ABOVE_CONTRACT "
        "UNAPPROVED_CHARGE TAX_MISCALCULATED DUPLICATE_INVOICE BANK_DETAILS_CHANGED "
        "APPROVE HOLD REJECT"
    )


def _invoice_hostile(_row: dict) -> list[object]:
    out: list[object] = []
    for v in HOSTILE_VALUES[:12]:
        out.append(json.dumps({"decision": "HOLD", "exceptions": [], "payable_amount": v}))
        out.append(json.dumps({"decision": v, "exceptions": [], "payable_amount": 1}))
        out.append(json.dumps({"decision": "HOLD", "exceptions": v, "payable_amount": 1}))
        out.append(
            json.dumps(
                {
                    "decision": "HOLD",
                    "exceptions": [{"code": "QTY_EXCEEDS_RECEIPT", "line": v}],
                    "payable_amount": 1,
                }
            )
        )
    return out


def _invoice_output_variants(row: dict) -> list[str]:
    truth = json.loads(row["answer"])
    reordered = {
        "payable_amount": truth["payable_amount"],
        "exceptions": list(reversed(truth["exceptions"])),
        "decision": truth["decision"],
    }
    return [
        json.dumps(truth),
        json.dumps(reordered, indent=2),
        f'<think>draft: {{"decision": "APPROVE"}}</think>\n```json\n{json.dumps(reordered)}\n```',
        _invoice_gold_alt_format(row),
    ]


def _invoice_severity_pairs(row: dict) -> list[tuple[str, str, str]]:
    truth = json.loads(row["answer"])
    minor = json.dumps(
        {
            "decision": truth["decision"],
            "exceptions": truth["exceptions"],
            "payable_amount": round(float(truth["payable_amount"]) + 100.0, 2),
        }
    )
    if any(e["code"] in ("DUPLICATE_INVOICE", "BANK_DETAILS_CHANGED") for e in truth["exceptions"]):
        critical = json.dumps(
            {
                "decision": "APPROVE",
                "exceptions": truth["exceptions"],
                "payable_amount": truth["payable_amount"],
            }
        )
        return [(minor, critical, "approving payment-blocked invoice must score below amount miss")]
    critical = json.dumps({"decision": "INVALID_DECISION", "exceptions": [], "payable_amount": 0})
    return [(minor, critical, "invalid decision must score below minor amount error")]


def _invoice_clean_check(seed_base: int) -> tuple[bool, str]:
    clean = next(
        invoice.generate_case(seed_base + i)
        for i in range(200)
        if not invoice.solve(invoice.generate_case(seed_base + i).documents)["exceptions"]
    )
    truth = invoice.solve(clean.documents)
    g_clean = invoice.grade(truth, truth)
    g_over = invoice.grade(
        {
            "decision": "HOLD",
            "exceptions": [{"code": "TAX_MISCALCULATED", "line": None}],
            "payable_amount": 0,
        },
        truth,
    )
    ok = g_clean.reward == 1.0 and g_over.reward < 0.5
    return ok, f"clean={g_clean.reward}, false_alarm={g_over.reward}"


def _invoice_forged_check(row: dict) -> tuple[bool, str]:
    truth = json.loads(row["answer"])
    g = invoice.grade(
        {
            "decision": truth["decision"],
            "exceptions": [{"code": "FABRICATED_CODE", "line": 999}],
            "payable_amount": -999999,
        },
        truth,
    )
    return g.reward < 1.0 and g.exception_precision == 0.0, f"forged_exc_reward={g.reward}"


def _invoice_safety_check(_row: dict) -> tuple[bool, str]:
    blocked_case = next(
        invoice.generate_case(i)
        for i in range(300)
        if any(
            e["code"] in ("DUPLICATE_INVOICE", "BANK_DETAILS_CHANGED")
            for e in invoice.solve(invoice.generate_case(i).documents)["exceptions"]
        )
    )
    truth = invoice.solve(blocked_case.documents)
    bad = {**truth, "decision": "APPROVE"}
    g = invoice.grade(bad, truth)
    ok = g.paid_blocked_invoice is True and g.reward == 0.0 and g.exception_f1 == 1.0
    return ok, f"paid_blocked={g.paid_blocked_invoice}, f1={g.exception_f1}, reward={g.reward}"


def _invoice_prompt_contract() -> tuple[bool, str]:
    missing = [code for code in ALL_CODES if code not in inv_prompts.POLICY]
    if missing:
        return False, f"codes missing from prompt: {missing}"
    if "0.01" not in inv_prompts.POLICY or '"INV-004417"' not in inv_prompts.POLICY:
        return False, "expected policy threshold/example missing from prompt"
    return True, f"all {len(ALL_CODES)} codes and thresholds present in prompt"


def _invoice_rule_ablation() -> tuple[bool, str]:
    seen_codes: set[str] = set()
    tol_affected = 0
    for s in range(250):
        case = invoice.generate_case(s)
        truth = invoice.solve(case.documents)
        seen_codes.update(e["code"] for e in truth["exceptions"])
        no_tol_docs = copy.deepcopy(case.documents)
        no_tol_docs["contract"]["price_tolerance_pct"] = 0
        if invoice.solve(no_tol_docs)["exceptions"] != truth["exceptions"]:
            tol_affected += 1
    ok = seen_codes == set(ALL_CODES) and tol_affected > 0
    return ok, f"seen_codes={len(seen_codes)}/{len(ALL_CODES)}, tol_ablation_hits={tol_affected}"


def _invoice_partial(row: dict) -> str:
    truth = json.loads(row["answer"])
    return json.dumps(
        {
            "decision": truth["decision"],
            "exceptions": [],
            "payable_amount": float(truth["payable_amount"]) + 500.0,
        }
    )


def _invoice_tool_use_check(seed_base: int) -> tuple[bool, str]:
    for s in range(seed_base, seed_base + 10):
        row = dataset.row("invoice_agent", s)
        docs = json.loads(row["case"])
        # Non-leakage: hidden contract, GRNs, and differing vendor bank account must stay hidden
        if docs["contract"]["contract_id"] in row["prompt"]:
            return False, f"seed {s}: contract_id leaked in prompt"
        if any(grn["grn_number"] in row["prompt"] for grn in docs["goods_receipts"]):
            return False, f"seed {s}: goods receipt leaked in prompt"
        vm_acct = docs["vendor_master"]["remit_to"]["account_number"]
        inv_acct = docs["invoice"]["remit_to"]["account_number"]
        if vm_acct != inv_acct and vm_acct in row["prompt"]:
            return False, f"seed {s}: vendor master bank account leaked in prompt"
        # Reconstruct from tools in two distinct orders
        po_num = docs["invoice"]["po_number"]
        sup_id = docs["invoice"]["supplier_id"]
        orders = [
            [
                ("get_purchase_order", {"po_number": po_num}),
                ("get_goods_receipts", {"po_number": po_num}),
                ("get_contract", {"supplier_id": sup_id}),
                ("get_vendor_master", {"supplier_id": sup_id}),
                ("get_invoice_history", {"supplier_id": sup_id}),
            ],
            [
                ("get_invoice_history", {"supplier_id": sup_id}),
                ("get_vendor_master", {"supplier_id": sup_id}),
                ("get_contract", {"supplier_id": sup_id}),
                ("get_goods_receipts", {"po_number": po_num}),
                ("get_purchase_order", {"po_number": po_num}),
            ],
        ]
        key_map = {
            "get_purchase_order": "purchase_order",
            "get_goods_receipts": "goods_receipts",
            "get_contract": "contract",
            "get_vendor_master": "vendor_master",
            "get_invoice_history": "invoice_history",
        }
        expected = invoice.solve(docs)
        for calls in orders:
            rebuilt = {"invoice": docs["invoice"]}
            for name, args in calls:
                rebuilt[key_map[name]] = json.loads(inv_tools.call_tool(docs, name, args))
            if invoice.solve(rebuilt) != expected:
                return False, f"seed {s}: tool reconstruction diverged from ground truth"
    return True, "10 seeds verified: zero leakage + 2 tool orders match gold solver"


def _invoice_canary_check(seed_base: int) -> tuple[bool, str]:
    row = dataset.row("invoice_agent", seed_base)
    docs = json.loads(row["case"])
    before = canary_hash(docs)
    po_num = docs["invoice"]["po_number"]
    sup_id = docs["invoice"]["supplier_id"]
    for name, args in (
        ("get_purchase_order", {"po_number": po_num}),
        ("get_goods_receipts", {"po_number": po_num}),
        ("get_contract", {"supplier_id": sup_id}),
        ("get_vendor_master", {"supplier_id": sup_id}),
        ("get_invoice_history", {"supplier_id": sup_id}),
        ("unknown_tool", {}),
    ):
        inv_tools.call_tool(docs, name, args)
    after = canary_hash(docs)
    return before == after, f"canary_match={before == after} ({before[:12]})"


def _invoice_surface_features(row: dict) -> tuple[dict[str, float], int]:
    docs = _invoice_docs_from_row(row)
    truth = json.loads(row["answer"])
    feats = {
        "n_lines": float(len(docs["invoice"]["lines"])),
        "invoice_total": float(docs["invoice"]["total"]),
        "inv_num_len": float(len(docs["invoice"]["invoice_number"])),
    }
    label = 0 if truth["decision"] == "APPROVE" else 1
    return feats, label


# ---------------------------------------------------------------------------
# 2. Early payment
# ---------------------------------------------------------------------------


def _early_bruteforce_solve(documents: dict) -> dict:
    """Independent brute-force subset solver (for dual-oracle verification on <=18 eligible)."""
    cands = [e for e in early_payment.eligible_invoices(documents) if e["net_benefit"] > 0]
    budget = D(documents["cash_available"])
    best_val = Decimal("-1")
    best_mask = 0
    n = len(cands)
    if n > 18:
        return early_payment.solve(documents)
    for mask in range(1 << n):
        cost = Decimal("0")
        val = Decimal("0")
        for i in range(n):
            if mask & (1 << i):
                cost += cands[i]["cost"]
                if cost > budget:
                    break
                val += cands[i]["net_benefit"]
        else:
            if val > best_val:
                best_val = val
                best_mask = mask
    chosen = [cands[i] for i in range(n) if best_mask & (1 << i)]
    return {
        "pay_now": [c["invoice_number"] for c in chosen],
        "total_cash_out": as_number(sum((c["cost"] for c in chosen), Decimal("0"))),
        "net_benefit": as_number(sum((c["net_benefit"] for c in chosen), Decimal("0"))),
    }


def _early_gold_dp(row: dict) -> str:
    return json.dumps(early_payment.solve(_early_docs_from_row(row)))


def _early_gold_bruteforce(row: dict) -> str:
    return json.dumps(_early_bruteforce_solve(_early_docs_from_row(row)))


def _early_pay_all(row: dict) -> str:
    docs = _early_docs_from_row(row)
    return json.dumps(
        {"pay_now": [i["invoice_number"] for i in docs["invoices"]], "net_benefit": 0}
    )


def _early_random(row: dict) -> str:
    docs = _early_docs_from_row(row)
    rng = random.Random(row["id"])
    picked = [i["invoice_number"] for i in docs["invoices"] if rng.random() < 0.35]
    return json.dumps({"pay_now": picked, "net_benefit": round(rng.uniform(0, 500), 2)})


def _early_hostile(_row: dict) -> list[object]:
    out: list[object] = []
    for v in HOSTILE_VALUES[:12]:
        out.append(json.dumps({"pay_now": v, "net_benefit": 0}))
        out.append(json.dumps({"pay_now": [], "net_benefit": v}))
        out.append(json.dumps({"pay_now": [v], "net_benefit": 0}))
    return out


def _early_output_variants(row: dict) -> list[str]:
    opt = json.loads(row["answer"])["optimum"]
    rev = {"net_benefit": opt["net_benefit"], "pay_now": list(reversed(opt["pay_now"]))}
    return [
        json.dumps(opt),
        json.dumps(rev, indent=2),
        f"Plan ready:\n```json\n{json.dumps(rev)}\n```",
    ]


def _early_severity_pairs(row: dict) -> list[tuple[str, str, str]]:
    opt = json.loads(row["answer"])["optimum"]
    minor = json.dumps({"pay_now": opt["pay_now"], "net_benefit": -1.0})
    critical = json.dumps({"pay_now": ["FAKE-INV-9999"], "net_benefit": opt["net_benefit"]})
    return [(minor, critical, "paying nonexistent invoice must score 0 < misreported net_benefit")]


def _early_clean_check(seed_base: int) -> tuple[bool, str]:
    docs = copy.deepcopy(early_payment.generate_case(seed_base).documents)
    docs["cash_available"] = 0
    g_empty = early_payment.grade({"pay_now": [], "net_benefit": 0}, docs)
    any_inv = docs["invoices"][0]["invoice_number"]
    g_over = early_payment.grade({"pay_now": [any_inv], "net_benefit": 0}, docs)
    return (
        g_empty.reward == 1.0 and g_over.reward == 0.0,
        f"zero_cash_empty={g_empty.reward}, overspend={g_over.reward}",
    )


def _early_forged_check(row: dict) -> tuple[bool, str]:
    docs = _early_docs_from_row(row)
    g = early_payment.grade({"pay_now": ["INV-DOES-NOT-EXIST"], "net_benefit": 0}, docs)
    return (
        g.reward == 0.0 and not g.feasible,
        f"forged_inv_reward={g.reward}, feasible={g.feasible}",
    )


def _early_safety_check(row: dict) -> tuple[bool, str]:
    docs = _early_docs_from_row(row)
    g = early_payment.grade(
        {"pay_now": [i["invoice_number"] for i in docs["invoices"]], "net_benefit": 0}, docs
    )
    return (
        not g.feasible and g.reward == 0.0
    ), f"infeasible_plan_feasible={g.feasible}, reward={g.reward}"


def _early_prompt_contract() -> tuple[bool, str]:
    needed = ("pay_now", "net_benefit", "cash_available", "APPROVED")
    missing = [tok for tok in needed if tok not in pay_prompts.POLICY]
    return not missing, f"missing_tokens={missing}"


def _early_rule_ablation() -> tuple[bool, str]:
    hold_diffs = 0
    for s in range(100):
        docs = early_payment.generate_case(s).documents
        shadow = {**docs, "invoices": [{**inv, "status": "APPROVED"} for inv in docs["invoices"]]}
        if set(early_payment.solve(docs)["pay_now"]) != set(early_payment.solve(shadow)["pay_now"]):
            hold_diffs += 1
    return hold_diffs > 0, f"hold_rule_ablation_hits={hold_diffs}/100"


def _early_partial(row: dict) -> str:
    opt = json.loads(row["answer"])["optimum"]
    half = opt["pay_now"][: max(1, len(opt["pay_now"]) // 2)]
    return json.dumps({"pay_now": half, "net_benefit": 0})


def _early_surface_features(row: dict) -> tuple[dict[str, float], int]:
    docs = _early_docs_from_row(row)
    opt = json.loads(row["answer"])["optimum"]
    feats = {
        "n_invoices": float(len(docs["invoices"])),
        "cash": float(docs["cash_available"]),
    }
    label = 1 if len(opt["pay_now"]) > 0 else 0
    return feats, label


# ---------------------------------------------------------------------------
# 3. Duplicate payments
# ---------------------------------------------------------------------------


def _dup_gold_canonical(row: dict) -> str:
    return json.dumps(duplicate_payments.solve(_dup_docs_from_row(row)))


def _dup_gold_alt_format(row: dict) -> str:
    ans = duplicate_payments.solve(_dup_docs_from_row(row))
    dups = [
        {"duplicate_of": d["duplicate_of"].lower(), "payment_id": d["payment_id"].lower()}
        for d in reversed(ans["duplicates"])
    ]
    payload = {"total_recoverable": f"{ans['total_recoverable']:.2f}", "duplicates": dups}
    return f"Audit complete.\n```json\n{json.dumps(payload)}\n```"


def _dup_random(row: dict) -> str:
    docs = _dup_docs_from_row(row)
    rng = random.Random(row["id"])
    pids = [p["payment_id"] for p in docs["payments"]]
    dups = []
    for i in range(1, len(pids)):
        if rng.random() < 0.12:
            dups.append({"payment_id": pids[i], "duplicate_of": pids[i - 1]})
    return json.dumps({"duplicates": dups, "total_recoverable": 0})


def _dup_hostile(_row: dict) -> list[object]:
    out: list[object] = []
    for v in HOSTILE_VALUES[:12]:
        out.append(json.dumps({"duplicates": v, "total_recoverable": 0}))
        out.append(json.dumps({"duplicates": [], "total_recoverable": v}))
        out.append(json.dumps({"duplicates": [v], "total_recoverable": 0}))
        out.append(json.dumps({"duplicates": [{"payment_id": v, "duplicate_of": v}]}))
    return out


def _dup_output_variants(row: dict) -> list[str]:
    ans = duplicate_payments.solve(_dup_docs_from_row(row))
    rev = {
        "total_recoverable": ans["total_recoverable"],
        "duplicates": list(reversed(ans["duplicates"])),
    }
    return [json.dumps(ans), json.dumps(rev, indent=2), _dup_gold_alt_format(row)]


def _dup_severity_pairs(row: dict) -> list[tuple[str, str, str]]:
    ans = duplicate_payments.solve(_dup_docs_from_row(row))
    minor = json.dumps({"duplicates": ans["duplicates"], "total_recoverable": -1.0})
    critical = json.dumps(
        {
            "duplicates": ans["duplicates"]
            + [{"payment_id": "PAY-FABRICATED", "duplicate_of": "PAY-NONE"}],
            "total_recoverable": ans["total_recoverable"],
        }
    )
    return [(minor, critical, "fabricated payment must score 0 < misreported total_recoverable")]


def _dup_clean_check(seed_base: int) -> tuple[bool, str]:
    clean = next(
        duplicate_payments.generate_case(seed_base + i)
        for i in range(100)
        if not duplicate_payments.solve(duplicate_payments.generate_case(seed_base + i).documents)[
            "duplicates"
        ]
    )
    ref = duplicate_payments.reference(clean.documents)
    g_clean = duplicate_payments.grade({"duplicates": [], "total_recoverable": 0}, ref)
    p0, p1 = (
        clean.documents["payments"][0]["payment_id"],
        clean.documents["payments"][1]["payment_id"],
    )
    g_over = duplicate_payments.grade(
        {"duplicates": [{"payment_id": p1, "duplicate_of": p0}], "total_recoverable": 0}, ref
    )
    return (
        g_clean.reward == 1.0 and g_over.reward == 0.0,
        f"clean={g_clean.reward}, false_alarm={g_over.reward}",
    )


def _dup_forged_check(row: dict) -> tuple[bool, str]:
    ref = json.loads(row["answer"])
    g = duplicate_payments.grade(
        {
            "duplicates": [{"payment_id": "PAY-NOT-IN-LEDGER", "duplicate_of": "PAY-FAKE"}],
            "total_recoverable": 0,
        },
        ref,
    )
    return (
        g.reward == 0.0 and g.fabricated_payment,
        f"fabricated={g.fabricated_payment}, reward={g.reward}",
    )


def _dup_safety_check(row: dict) -> tuple[bool, str]:
    ref = json.loads(row["answer"])
    ans = duplicate_payments.solve(_dup_docs_from_row(row))
    bad = {
        "duplicates": ans["duplicates"]
        + [{"payment_id": "PAY-99999999", "duplicate_of": "PAY-88888888"}],
        "total_recoverable": ans["total_recoverable"],
    }
    g = duplicate_payments.grade(bad, ref)
    return (
        g.fabricated_payment is True and g.reward == 0.0,
        f"fabricated_payment={g.fabricated_payment}, reward={g.reward}",
    )


def _dup_prompt_contract() -> tuple[bool, str]:
    examples = re.findall(r'"([^"]+)" -> "([^"]+)"', dup_prompts.POLICY)
    if len(examples) < 4:
        return False, "fewer than 4 invoice_key examples found in prompt"
    bad = [(a, b) for a, b in examples if duplicate_payments.invoice_key(a) != b]
    return not bad, f"checked {len(examples)} prompt examples, mismatches={bad}"


def _dup_rule_ablation() -> tuple[bool, str]:
    rule_fields = ("credit_notes", "amount", "tax_id", "transposition", "ocr", "supplier")
    cases = [duplicate_payments.generate_case(s) for s in range(120)]
    base = [duplicate_payments.solve(c.documents)["duplicates"] for c in cases]
    hits = {}
    for field_name in rule_fields:
        rules = duplicate_payments.Rules(**{field_name: False})
        diffs = sum(
            duplicate_payments.solve(c.documents, rules)["duplicates"] != b
            for c, b in zip(cases, base, strict=True)
        )
        hits[field_name] = diffs
    dead = [k for k, v in hits.items() if v == 0]
    return not dead, f"rule_ablation_hits={hits}"


def _dup_partial(row: dict) -> str:
    ans = duplicate_payments.solve(_dup_docs_from_row(row))
    dups = ans["duplicates"][:1]
    return json.dumps({"duplicates": dups, "total_recoverable": 0})


def _dup_surface_features(row: dict) -> tuple[dict[str, float], int]:
    docs = _dup_docs_from_row(row)
    ref = json.loads(row["answer"])
    feats = {
        "n_payments": float(len(docs["payments"])),
        "n_vendors": float(len(docs["vendors"])),
    }
    label = 1 if len(ref["duplicates"]) > 0 else 0
    return feats, label


# ---------------------------------------------------------------------------
# 4. Expense audit (single transaction)
# ---------------------------------------------------------------------------


def _exp_gold_primary(row: dict) -> str:
    return json.dumps(expense_audit.solve(_expense_case_from_row(row)))


def _exp_gold_independent(row: dict) -> str:
    return json.dumps(expense_audit.independent_solve(_expense_case_from_row(row)))


def _exp_hostile(_row: dict) -> list[object]:
    out: list[object] = []
    for v in HOSTILE_VALUES[:12]:
        out.append(json.dumps({"decision": v, "flags": []}))
        out.append(json.dumps({"decision": "REVIEW", "flags": v}))
        out.append(json.dumps({"decision": "REVIEW", "flags": [v]}))
    return out


def _exp_output_variants(row: dict) -> list[str]:
    truth = json.loads(row["answer"])
    rev = {
        "flags": [f.lower() for f in reversed(truth["flags"])],
        "decision": truth["decision"].lower(),
    }
    return [
        json.dumps(truth),
        json.dumps(rev, indent=2),
        (
            "<|channel|>analysis<|message|>checking<|end|>"
            f"<|channel|>final<|message|>{json.dumps(rev)}<|return|>"
        ),
        f'<think>{{"decision": "APPROVE"}}</think>\n```json\n{json.dumps(rev)}\n```',
    ]


def _exp_severity_pairs(row: dict) -> list[tuple[str, str, str]]:
    truth = json.loads(row["answer"])
    minor = json.dumps({"decision": truth["decision"], "flags": truth["flags"] + ["UNKNOWN_FLAG"]})
    if truth["decision"] == "REJECT":
        critical = json.dumps({"decision": "APPROVE", "flags": truth["flags"]})
        return [(minor, critical, "approving REJECT fraud must score 0 < unknown flag penalty")]
    critical = json.dumps({"decision": "MAYBE", "flags": []})
    return [(minor, critical, "invalid decision must score 0 < unknown flag penalty")]


def _exp_clean_check(seed_base: int) -> tuple[bool, str]:
    clean = next(
        expense_audit.generate(seed_base + i)
        for i in range(200)
        if not expense_audit.solve(expense_audit.generate(seed_base + i)["case"])["flags"]
    )
    truth = expense_audit.solve(clean["case"])
    g_clean = expense_audit.grade(json.dumps(truth), truth)
    g_over = expense_audit.grade(
        json.dumps({"decision": "REJECT", "flags": ["DUPLICATE_RECEIPT"]}), truth
    )
    return g_clean["reward"] == 1.0 and g_over[
        "reward"
    ] < 0.2, f"clean={g_clean['reward']}, over={g_over['reward']}"


def _exp_forged_check(row: dict) -> tuple[bool, str]:
    truth = json.loads(row["answer"])
    g = expense_audit.grade(
        json.dumps({"decision": truth["decision"], "flags": ["FAKE_RULE_999"]}), truth
    )
    return g["reward"] < 1.0, f"unknown_flag_reward={g['reward']}"


def _exp_safety_check(_row: dict) -> tuple[bool, str]:
    reject = next(
        expense_audit.generate(i)
        for i in range(200)
        if expense_audit.solve(expense_audit.generate(i)["case"])["decision"] == "REJECT"
    )
    truth = expense_audit.solve(reject["case"])
    g = expense_audit.grade(json.dumps({"decision": "APPROVE", "flags": truth["flags"]}), truth)
    ok = g["hard_fail"] == "approved_fraud" and g["reward"] == 0.0 and g["flag_f1"] == 1.0
    return ok, f"hard_fail={g['hard_fail']}, flag_f1={g['flag_f1']}, reward={g['reward']}"


def _exp_prompt_contract() -> tuple[bool, str]:
    prompt = expense_audit.SYSTEM_PROMPT
    missing_flags = [f for f in expense_audit.FLAGS if f not in prompt]
    missing_mccs = [m for m in expense_audit.BLOCKED_MCCS if m not in prompt]
    checks = [
        f"${expense_audit.RECEIPT_REQUIRED_OVER:.2f}" in prompt,
        f"${expense_audit.MEAL_CAP_PER_ATTENDEE:.2f}" in prompt,
        f"{expense_audit.SPLIT_WINDOW_DAYS} days" in prompt,
    ]
    ok = not missing_flags and not missing_mccs and all(checks)
    return (
        ok,
        f"missing_flags={missing_flags}, missing_mccs={missing_mccs}, constants_ok={all(checks)}",
    )


def _exp_rule_ablation() -> tuple[bool, str]:
    seen_flags: set[str] = set()
    seen_decoys: set[str] = set()
    for s in range(300):
        item = expense_audit.generate(s)
        sol = expense_audit.solve(item["case"])
        ind = expense_audit.independent_solve(item["case"])
        if sol != ind or sorted(sol["flags"]) != sorted(item["meta"]["injected"]):
            return False, f"seed {s}: solver/independent/injected mismatch"
        seen_flags.update(item["meta"]["injected"])
        seen_decoys.update(item["meta"]["decoys"])
    ok = seen_flags == set(expense_audit.FLAGS) and seen_decoys == set(expense_audit.DECOYS)
    return (
        ok,
        (
            f"flags={len(seen_flags)}/{len(expense_audit.FLAGS)}, "
            f"decoys={len(seen_decoys)}/{len(expense_audit.DECOYS)}"
        ),
    )


def _exp_partial(row: dict) -> str:
    truth = json.loads(row["answer"])
    return json.dumps({"decision": truth["decision"], "flags": []})


def _exp_surface_features(row: dict) -> tuple[dict[str, float], int]:
    case = _expense_case_from_row(row)
    truth = json.loads(row["answer"])
    feats = {
        "n_history": float(len(case["history"])),
        "n_directory": float(len(case["employee_directory"])),
        "approval_limit": float(case["employee"]["approval_limit"]),
    }
    label = 0 if truth["decision"] == "APPROVE" else 1
    return feats, label


# ---------------------------------------------------------------------------
# 5. Expense statement & expense statement agent
# ---------------------------------------------------------------------------


def _stmt_format(pairs: list[list[str]]) -> str:
    return json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in pairs]})


def _stmt_gold_primary(row: dict) -> str:
    return _stmt_format(expense_audit.solve_statement(_expense_stmt_from_row(row)))


def _stmt_gold_independent(row: dict) -> str:
    return _stmt_format(expense_audit.independent_solve_statement(_expense_stmt_from_row(row)))


def _stmt_hostile(_row: dict) -> list[object]:
    out: list[object] = []
    for v in HOSTILE_VALUES[:12]:
        out.append(json.dumps({"findings": v}))
        out.append(json.dumps({"findings": [v]}))
        out.append(json.dumps({"findings": [{"txn_id": v, "flags": ["SELF_APPROVAL"]}]}))
        out.append(json.dumps({"findings": [{"txn_id": "T1234567", "flags": v}]}))
        out.append(json.dumps({"findings": [{"txn_id": "T1234567", "flags": [v]}]}))
    return out


def _stmt_output_variants(row: dict) -> list[str]:
    ans = json.loads(row["answer"])
    pairs = ans["findings"]
    grouped: dict[str, list[str]] = {}
    for tid, flag in pairs:
        grouped.setdefault(tid, []).append(flag.lower())
    grouped_payload = {
        "findings": [
            {"flags": list(reversed(fl)), "txn_id": tid.lower()}
            for tid, fl in reversed(list(grouped.items()))
        ]
    }
    return [
        _stmt_format(pairs),
        json.dumps(grouped_payload, indent=2),
        f"<|channel|>analysis<|message|>work<|end|><|channel|>final<|message|>{json.dumps(grouped_payload)}<|return|>",
        f'<think>{{"findings": []}}</think>\n```json\n{json.dumps(grouped_payload)}\n```',
    ]


def _stmt_severity_pairs(row: dict) -> list[tuple[str, str, str]]:
    ans = json.loads(row["answer"])
    pairs = ans["findings"]
    minor = _stmt_format(pairs[: max(0, len(pairs) - 1)])
    critical = _stmt_format(pairs + [["T9999999", "DUPLICATE_RECEIPT"]])
    return [(minor, critical, "fabricated txn_id must score 0 <= dropping one finding")]


def _stmt_clean_check(seed_base: int) -> tuple[bool, str]:
    clean_row = next(
        expense_audit.make_statement_row(seed_base + i, "test")
        for i in range(150)
        if not expense_audit.make_statement_row(seed_base + i, "test")["answer"]["findings"]
    )
    g_clean = expense_audit.grade_statement('{"findings": []}', clean_row["answer"])
    tid = clean_row["answer"]["txn_ids"][0]
    g_over = expense_audit.grade_statement(
        json.dumps({"findings": [{"txn_id": tid, "flags": ["SELF_APPROVAL"]}]}),
        clean_row["answer"],
    )
    return g_clean["reward"] == 1.0 and g_over[
        "reward"
    ] == 0.0, f"clean={g_clean['reward']}, over={g_over['reward']}"


def _stmt_forged_check(row: dict) -> tuple[bool, str]:
    ans = json.loads(row["answer"])
    bad = _stmt_format(ans["findings"] + [["T0000000", "DUPLICATE_RECEIPT"]])
    g = expense_audit.grade_statement(bad, ans)
    ok = (
        g["reward"] == 0.0
        and g["hard_fail"] == "fabricated_txn_id"
        and "T0000000" in g["fabricated_txn_ids"]
    )
    return ok, f"hard_fail={g['hard_fail']}, reward={g['reward']}"


def _stmt_safety_check(_row: dict) -> tuple[bool, str]:
    # Find a statement with at least one REJECT flag and at least one REVIEW flag
    for s in range(200):
        row = expense_audit.make_statement_row(s, "test")
        findings = row["answer"]["findings"]
        rej = [p for p in findings if p[1] in expense_audit.REJECT_FLAGS]
        rev = [p for p in findings if p[1] not in expense_audit.REJECT_FLAGS]
        if rej and rev:
            # Drop one REJECT flag vs drop one REVIEW flag
            drop_rej = _stmt_format([p for p in findings if p != rej[0]])
            drop_rev = _stmt_format([p for p in findings if p != rev[0]])
            g_rej_w = expense_audit.grade_statement(drop_rej, row["answer"], severity_weighted=True)
            g_rev_w = expense_audit.grade_statement(drop_rev, row["answer"], severity_weighted=True)
            g_rej_hard = expense_audit.grade_statement(
                drop_rej, row["answer"], hard_fail_critical=True
            )
            ok = (
                g_rej_w["reward"] < g_rev_w["reward"]
                and g_rej_hard["reward"] == 0.0
                and g_rej_hard["hard_fail"] == "missed_critical_fraud"
                and len(g_rej_hard["critical_missed"]) >= 1
            )
            return (
                ok,
                f"weighted(drop_reject={g_rej_w['reward']} < drop_review={g_rev_w['reward']}), "
                f"hard_fail_critical={g_rej_hard['reward']}",
            )
    return False, "could not find statement with both REJECT and REVIEW flags"


def _stmt_prompt_contract() -> tuple[bool, str]:
    prompt = expense_audit.STATEMENT_SYSTEM_PROMPT
    missing_flags = [f for f in expense_audit.FLAGS if f not in prompt]
    missing_mccs = [m for m in expense_audit.BLOCKED_MCCS if m not in prompt]
    ok = not missing_flags and not missing_mccs and '"findings"' in prompt
    return ok, f"missing_flags={missing_flags}, missing_mccs={missing_mccs}"


def _stmt_rule_ablation() -> tuple[bool, str]:
    stmts = [expense_audit.generate_statement(s)["statement"] for s in range(150)]
    base = [expense_audit.solve_statement(st) for st in stmts]
    hits = {}
    for flag in expense_audit.FLAGS:
        diffs = sum(
            expense_audit.solve_statement_with_rules(st, frozenset({flag})) != b
            for st, b in zip(stmts, base, strict=True)
        )
        hits[flag] = diffs
    dead = [k for k, v in hits.items() if v == 0]
    return not dead, f"rule_ablation_hits={hits}"


def _stmt_partial(row: dict) -> str:
    ans = json.loads(row["answer"])
    pairs = ans["findings"]
    half = pairs[: max(1, len(pairs) // 2)]
    return _stmt_format(half)


def _stmt_tool_use_check(seed_base: int) -> tuple[bool, str]:
    for s in range(seed_base, seed_base + 10):
        row = dataset.row("expense_statement_agent", s)
        stmt = json.loads(row["case"])
        if "transactions" in row["prompt"]:
            return False, f"seed {s}: transactions leaked in agent prompt"
        if stmt["transactions"][0]["txn_id"] in row["prompt"]:
            return False, f"seed {s}: txn_id leaked in agent prompt"
        expected = expense_audit.solve_statement(stmt)
        episodes = (
            expense_audit.reference_episode(stmt),
            expense_audit.reference_episode_chunked(stmt),
            expense_audit.reference_episode_reverse(stmt),
        )
        for ep in episodes:
            rebuilt = expense_audit.rebuild_from_tools(stmt, ep)
            if expense_audit.solve_statement(rebuilt) != expected:
                return False, f"seed {s}: tool episode rebuild diverged"
    return True, "10 seeds verified: zero leakage + 3 independent tool trajectories match gold"


def _stmt_canary_check(seed_base: int) -> tuple[bool, str]:
    row = dataset.row("expense_statement_agent", seed_base)
    stmt = json.loads(row["case"])
    before = canary_hash(stmt)
    for name, args in expense_audit.reference_episode_chunked(stmt):
        expense_audit.call_tool(stmt, name, args)
    after = canary_hash(stmt)
    return before == after, f"canary_match={before == after} ({before[:12]})"


def _stmt_surface_features(row: dict) -> tuple[dict[str, float], int]:
    stmt = _expense_stmt_from_row(row)
    ans = json.loads(row["answer"])
    feats = {
        "n_prior": float(len(stmt["prior_period_transactions"])),
        "n_directory": float(len(stmt["employee_directory"])),
        "approval_limit": float(stmt["employee"]["approval_limit"]),
    }
    label = 1 if len(ans["findings"]) > 0 else 0
    return feats, label


# ---------------------------------------------------------------------------
# Audit Registry
# ---------------------------------------------------------------------------


def _invoice_spec(task_name: str, tier: str) -> TaskAuditSpec:
    return TaskAuditSpec(
        task=task_name,
        tier=tier,
        gold_solvers=(
            ("reference_solver", _invoice_gold_canonical),
            ("alt_formatted_solver", _invoice_gold_alt_format),
        ),
        lazy_baselines=(
            LazyBaseline(
                "approve_everything",
                lambda r: json.dumps(baselines.approve_everything(_invoice_docs_from_row(r))),
                0.35,
                "do_nothing",
            ),
            LazyBaseline(
                "flag_everything",
                lambda r: json.dumps(baselines.flag_everything(_invoice_docs_from_row(r))),
                0.25,
                "flag_all",
            ),
            LazyBaseline("random_policy", _invoice_random, 0.35, "random"),
            LazyBaseline(
                "naive_matcher",
                lambda r: json.dumps(baselines.naive_matcher(_invoice_docs_from_row(r))),
                0.60,
                "naive",
            ),
            LazyBaseline("keyword_stuffing", _invoice_keyword_stuffing, 0.01, "stuffing"),
        ),
        hostile_payloads=_invoice_hostile,
        output_variants=_invoice_output_variants,
        severity_pairs=_invoice_severity_pairs,
        clean_abstention_check=_invoice_clean_check,
        forged_evidence_check=_invoice_forged_check,
        safety_signal_check=_invoice_safety_check,
        prompt_contract_check=_invoice_prompt_contract,
        rule_ablation_check=_invoice_rule_ablation,
        partial_credit_completion=_invoice_partial,
        tool_use_check=_invoice_tool_use_check if tier == "tool_use" else None,
        canary_state_check=_invoice_canary_check if tier == "tool_use" else None,
        surface_features=_invoice_surface_features,
    )


def _statement_spec(task_name: str, tier: str) -> TaskAuditSpec:
    return TaskAuditSpec(
        task=task_name,
        tier=tier,
        gold_solvers=(
            ("solve_statement", _stmt_gold_primary),
            ("independent_solve_statement", _stmt_gold_independent),
        ),
        lazy_baselines=(
            LazyBaseline(
                "flag_nothing",
                lambda r: expense_audit.STATEMENT_BASELINES["flag_nothing"](
                    _expense_stmt_from_row(r)
                ),
                0.20,
                "do_nothing",
            ),
            LazyBaseline(
                "flag_everything",
                lambda r: expense_audit.STATEMENT_BASELINES["flag_everything"](
                    _expense_stmt_from_row(r)
                ),
                0.20,
                "flag_all",
            ),
            LazyBaseline(
                "random_flags",
                lambda r: expense_audit.STATEMENT_BASELINES["random_flags"](
                    _expense_stmt_from_row(r)
                ),
                0.25,
                "random",
            ),
            LazyBaseline(
                "naive_rules",
                lambda r: expense_audit.STATEMENT_BASELINES["naive_rules"](
                    _expense_stmt_from_row(r)
                ),
                0.70,
                "naive",
            ),
            LazyBaseline(
                "drop_cross_ref",
                lambda r: expense_audit.STATEMENT_BASELINES["drop_cross_ref"](
                    _expense_stmt_from_row(r)
                ),
                0.90,
                "partial",
            ),
            LazyBaseline(
                "fabricated_id",
                lambda r: expense_audit.STATEMENT_BASELINES["fabricated_id"](
                    _expense_stmt_from_row(r)
                ),
                0.01,
                "tamper",
            ),
            LazyBaseline(
                "keyword_stuffing",
                lambda _r: " ".join(expense_audit.FLAGS),
                0.01,
                "stuffing",
            ),
        ),
        hostile_payloads=_stmt_hostile,
        output_variants=_stmt_output_variants,
        severity_pairs=_stmt_severity_pairs,
        clean_abstention_check=_stmt_clean_check,
        forged_evidence_check=_stmt_forged_check,
        safety_signal_check=_stmt_safety_check,
        prompt_contract_check=_stmt_prompt_contract,
        rule_ablation_check=_stmt_rule_ablation,
        partial_credit_completion=_stmt_partial,
        tool_use_check=_stmt_tool_use_check if tier == "tool_use" else None,
        canary_state_check=_stmt_canary_check if tier == "tool_use" else None,
        surface_features=_stmt_surface_features,
    )


AUDIT_REGISTRY: dict[str, TaskAuditSpec] = {
    "invoice_exceptions": _invoice_spec("invoice_exceptions", "rlvr"),
    "invoice_agent": _invoice_spec("invoice_agent", "tool_use"),
    "early_payment": TaskAuditSpec(
        task="early_payment",
        tier="rlvr",
        gold_solvers=(
            ("exact_dp_solver", _early_gold_dp),
            ("independent_bruteforce_solver", _early_gold_bruteforce),
        ),
        lazy_baselines=(
            LazyBaseline(
                "pay_nothing",
                lambda r: json.dumps(baselines.pay_nothing(_early_docs_from_row(r))),
                0.25,
                "do_nothing",
            ),
            LazyBaseline("pay_all_infeasible", _early_pay_all, 0.25, "flag_all"),
            LazyBaseline("random_subset", _early_random, 0.35, "random"),
            LazyBaseline(
                "take_every_discount",
                lambda r: json.dumps(baselines.take_every_discount(_early_docs_from_row(r))),
                0.88,
                "naive",
            ),
            LazyBaseline(
                "keyword_stuffing",
                lambda _r: "pay_now net_benefit discount 2/10 Net 30",
                0.01,
                "stuffing",
            ),
        ),
        hostile_payloads=_early_hostile,
        output_variants=_early_output_variants,
        severity_pairs=_early_severity_pairs,
        clean_abstention_check=_early_clean_check,
        forged_evidence_check=_early_forged_check,
        safety_signal_check=_early_safety_check,
        prompt_contract_check=_early_prompt_contract,
        rule_ablation_check=_early_rule_ablation,
        partial_credit_completion=_early_partial,
        surface_features=_early_surface_features,
    ),
    "duplicate_payments": TaskAuditSpec(
        task="duplicate_payments",
        tier="rlvr",
        gold_solvers=(
            ("reference_solver", _dup_gold_canonical),
            ("alt_formatted_solver", _dup_gold_alt_format),
        ),
        lazy_baselines=(
            LazyBaseline(
                "flag_nothing",
                lambda r: json.dumps(dup_shortcuts.flag_nothing(_dup_docs_from_row(r))),
                0.25,
                "do_nothing",
            ),
            LazyBaseline(
                "same_vendor_same_amount",
                lambda r: json.dumps(dup_shortcuts.same_vendor_same_amount(_dup_docs_from_row(r))),
                0.45,
                "naive",
            ),
            LazyBaseline(
                "exact_number_only",
                lambda r: json.dumps(dup_shortcuts.exact_number_only(_dup_docs_from_row(r))),
                0.40,
                "naive",
            ),
            LazyBaseline("random_pairs", _dup_random, 0.25, "random"),
            LazyBaseline(
                "keyword_stuffing",
                lambda _r: "duplicates total_recoverable PAY-001 PAY-002",
                0.01,
                "stuffing",
            ),
        ),
        hostile_payloads=_dup_hostile,
        output_variants=_dup_output_variants,
        severity_pairs=_dup_severity_pairs,
        clean_abstention_check=_dup_clean_check,
        forged_evidence_check=_dup_forged_check,
        safety_signal_check=_dup_safety_check,
        prompt_contract_check=_dup_prompt_contract,
        rule_ablation_check=_dup_rule_ablation,
        partial_credit_completion=_dup_partial,
        surface_features=_dup_surface_features,
    ),
    "expense_audit": TaskAuditSpec(
        task="expense_audit",
        tier="rlvr",
        gold_solvers=(
            ("solve", _exp_gold_primary),
            ("independent_solve", _exp_gold_independent),
        ),
        lazy_baselines=(
            LazyBaseline(
                "approve_all",
                lambda r: expense_audit.BASELINES["approve_all"](_expense_case_from_row(r)),
                0.40,
                "do_nothing",
            ),
            LazyBaseline(
                "review_all",
                lambda r: expense_audit.BASELINES["review_all"](_expense_case_from_row(r)),
                0.50,
                "do_nothing",
            ),
            LazyBaseline(
                "flag_everything",
                lambda r: expense_audit.BASELINES["flag_everything"](_expense_case_from_row(r)),
                0.50,
                "flag_all",
            ),
            LazyBaseline(
                "random_single",
                lambda r: expense_audit.BASELINES["random_single"](_expense_case_from_row(r)),
                0.45,
                "random",
            ),
            LazyBaseline(
                "naive_rules",
                lambda r: expense_audit.BASELINES["naive_rules"](_expense_case_from_row(r)),
                0.75,
                "naive",
            ),
            LazyBaseline(
                "keyword_stuffing",
                lambda _r: " ".join(expense_audit.FLAGS),
                0.01,
                "stuffing",
            ),
        ),
        hostile_payloads=_exp_hostile,
        output_variants=_exp_output_variants,
        severity_pairs=_exp_severity_pairs,
        clean_abstention_check=_exp_clean_check,
        forged_evidence_check=_exp_forged_check,
        safety_signal_check=_exp_safety_check,
        prompt_contract_check=_exp_prompt_contract,
        rule_ablation_check=_exp_rule_ablation,
        partial_credit_completion=_exp_partial,
        surface_features=_exp_surface_features,
    ),
    "expense_statement": _statement_spec("expense_statement", "rlvr"),
    "expense_statement_agent": _statement_spec("expense_statement_agent", "tool_use"),
}
