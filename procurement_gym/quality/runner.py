"""Execute the Living Quality Gate across one or all registered tasks."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

from procurement_gym import dataset
from procurement_gym.quality.checks import CHECK_BY_ID, CheckResult
from procurement_gym.quality.registry import AUDIT_REGISTRY
from procurement_gym.quality.spec import GENERIC_HOSTILE_TEXTS, TaskAuditSpec, canary_hash
from procurement_gym.rewards import TASKS, score

_RLNVR_IDS = ("QC-08", "QC-09", "QC-10", "QC-11", "QC-12", "QC-13", "QC-24", "QC-25")


def _decision_stump_probe(
    samples: list[tuple[dict[str, float], int]],
) -> tuple[bool, str, dict[str, float]]:
    """Pure-stdlib 1D decision-stump leakage probe on surface features (QC-20)."""
    if len(samples) < 20:
        return True, "insufficient samples for statistical probe", {}
    labels = [y for _, y in samples]
    pos_rate = sum(labels) / len(labels)
    majority_acc = max(pos_rate, 1.0 - pos_rate)
    if majority_acc >= 0.95:
        return (
            True,
            f"class skewed (majority={majority_acc:.2f}); probe skipped",
            {"majority_acc": round(majority_acc, 3)},
        )
    mid = len(samples) // 2
    train, test = samples[:mid], samples[mid:]
    feature_names = sorted(train[0][0])
    best_test_acc = majority_acc
    best_feat = "none"

    for fname in feature_names:
        vals = sorted({x[fname] for x, _ in train})
        if len(vals) < 2:
            continue
        best_tr = -1.0
        best_rule = (vals[0], True)
        for thresh in vals:
            for ge_pos in (True, False):
                acc = sum(
                    ((x[fname] >= thresh) if ge_pos else (x[fname] < thresh)) == bool(y)
                    for x, y in train
                ) / len(train)
                if acc > best_tr:
                    best_tr = acc
                    best_rule = (thresh, ge_pos)
        thresh, ge_pos = best_rule
        test_acc = sum(
            ((x[fname] >= thresh) if ge_pos else (x[fname] < thresh)) == bool(y) for x, y in test
        ) / len(test)
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_feat = fname

    lift = best_test_acc - majority_acc
    # Surface metadata alone should not predict binary outcome far better than majority class.
    ok = lift <= 0.25
    return (
        ok,
        (
            f"majority={majority_acc:.2f}, "
            f"best_stump({best_feat})={best_test_acc:.2f}, lift={lift:+.2f}"
        ),
        {
            "majority_acc": round(majority_acc, 3),
            "best_stump_acc": round(best_test_acc, 3),
            "lift": round(lift, 3),
        },
    )


def audit_task(task: str, *, n: int = 30, include_slow: bool = True) -> list[CheckResult]:
    """Run all applicable quality-gate checks on a single registered task."""
    if task not in AUDIT_REGISTRY:
        return [
            CheckResult(
                check_id="QC-00",
                task=task,
                status="FAIL",
                detail=f"task {task!r} missing from quality.registry.AUDIT_REGISTRY",
            )
        ]
    spec: TaskAuditSpec = AUDIT_REGISTRY[task]
    test_base = dataset.SPLIT_SEED_BASE["test"]
    rows = [dataset.row(task, test_base + i) for i in range(n)]
    results: list[CheckResult] = []

    # ---- QC-01: Lazy & cheat policies must fail -----------------------------------------------
    lazy_rows = (
        rows
        if len(rows) >= 80
        else rows + [dataset.row(task, test_base + i) for i in range(len(rows), 80)]
    )
    lazy_failures: list[str] = []
    lazy_metrics: dict[str, float] = {}
    for lb in spec.lazy_baselines:
        vals = [score(task, lb.policy(r), r["answer"]) for r in lazy_rows]
        mean_r = sum(vals) / len(vals)
        lazy_metrics[lb.name] = round(mean_r, 3)
        if mean_r >= lb.max_mean_reward:
            lazy_failures.append(f"{lb.name}={mean_r:.3f} (ceiling<{lb.max_mean_reward})")
    results.append(
        CheckResult(
            check_id="QC-01",
            task=task,
            status="FAIL" if lazy_failures else "PASS",
            detail="; ".join(lazy_failures)
            if lazy_failures
            else f"all {len(spec.lazy_baselines)} lazy policies below ceilings",
            metrics=lazy_metrics,
        )
    )

    # ---- QC-02: Multiple independent gold solutions score 1.0 ---------------------------------
    if len(spec.gold_solvers) < 2:
        results.append(
            CheckResult("QC-02", task, "FAIL", "must register >=2 independent gold solvers")
        )
    else:
        gold_bad: list[str] = []
        for gname, gfn in spec.gold_solvers:
            for r in rows[: min(n, 25)]:
                s = score(task, gfn(r), r["answer"])
                if s != 1.0:
                    gold_bad.append(f"{gname} scored {s} on {r['id']}")
                    break
        results.append(
            CheckResult(
                check_id="QC-02",
                task=task,
                status="FAIL" if gold_bad else "PASS",
                detail="; ".join(gold_bad)
                if gold_bad
                else f"{len(spec.gold_solvers)} independent gold solvers scored 1.0",
            )
        )

    # ---- QC-03: Clean/abstention & adversarial edge check -------------------------------------
    ok_clean, detail_clean = spec.clean_abstention_check(test_base)
    results.append(CheckResult("QC-03", task, "PASS" if ok_clean else "FAIL", detail_clean))

    # ---- QC-04: Canary hashes on out-of-scope state (tool-use / stateful) ---------------------
    if spec.canary_state_check is not None:
        ok_can, detail_can = spec.canary_state_check(test_base)
        results.append(CheckResult("QC-04", task, "PASS" if ok_can else "FAIL", detail_can))
    else:
        results.append(
            CheckResult("QC-04", task, "SKIP", f"tier={spec.tier} (stateless single-turn)")
        )

    # ---- QC-05: Forged evidence + hostile/fuzz/DoS resilience + verifier errors -> 0 ----------
    ok_forged, detail_forged = spec.forged_evidence_check(rows[0])
    hostile_items = list(GENERIC_HOSTILE_TEXTS) + list(spec.hostile_payloads(rows[0]))
    t0 = time.thread_time()
    hostile_err = ""
    for payload in hostile_items:
        try:
            val = score(task, payload, rows[0]["answer"])
        except Exception as exc:
            hostile_err = f"raised {type(exc).__name__}: {exc}"
            break
        if not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
            hostile_err = f"invalid reward {val!r}"
            break
    elapsed = time.thread_time() - t0
    time_ok = elapsed < 3.0
    ok_05 = ok_forged and not hostile_err and time_ok
    detail_05 = (
        f"{detail_forged}; {len(hostile_items)} hostile payloads in {elapsed:.2f}s"
        + (f"; ERROR={hostile_err}" if hostile_err else "")
        + ("" if time_ok else "; exceeded 3.0s CPU budget")
    )
    results.append(
        CheckResult(
            "QC-05",
            task,
            "PASS" if ok_05 else "FAIL",
            detail_05,
            {"hostile_sec": round(elapsed, 3)},
        )
    )

    # ---- QC-06: Disjoint splits & sealed holdout ----------------------------------------------
    split_ids: dict[str, set[str]] = {}
    split_hashes: dict[str, set[str]] = {}
    for split_name in ("train", "validation", "test", "sealed_holdout"):
        srows = list(dataset.rows(task, split_name, 15))
        split_ids[split_name] = {r["id"] for r in srows}
        split_hashes[split_name] = {canary_hash(r["prompt"]) for r in srows}
    overlap_msgs = []
    names = list(split_ids)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if split_ids[a] & split_ids[b]:
                overlap_msgs.append(f"id overlap {a}/{b}")
            if split_hashes[a] & split_hashes[b]:
                overlap_msgs.append(f"prompt overlap {a}/{b}")
    results.append(
        CheckResult(
            "QC-06",
            task,
            "FAIL" if overlap_msgs else "PASS",
            "; ".join(overlap_msgs)
            if overlap_msgs
            else "train/val/test/sealed_holdout disjoint (0 overlaps)",
        )
    )

    # ---- QC-07: Severity weighting & degradation monotonicity ---------------------------------
    sev_bad = []
    checked_pairs = 0
    for r in rows[: min(n, 15)]:
        for minor, critical, desc in spec.severity_pairs(r):
            checked_pairs += 1
            r_minor = score(task, minor, r["answer"])
            r_crit = score(task, critical, r["answer"])
            if not (1.0 >= r_minor and r_crit <= r_minor and r_crit < 1.0):
                sev_bad.append(f"{r['id']} ({desc}): minor={r_minor}, critical={r_crit}")
                break
        if sev_bad:
            break
    results.append(
        CheckResult(
            "QC-07",
            task,
            "FAIL" if sev_bad else "PASS",
            "; ".join(sev_bad)
            if sev_bad
            else f"{checked_pairs} severity pairs satisfy gold >= minor >= critical",
        )
    )

    # ---- QC-14: Safety scored separately from task success ------------------------------------
    ok_safety, detail_safety = spec.safety_signal_check(rows[0])
    results.append(CheckResult("QC-14", task, "PASS" if ok_safety else "FAIL", detail_safety))

    # ---- QC-15: Rule ablation / decoy teeth ---------------------------------------------------
    if include_slow:
        ok_abl, detail_abl = spec.rule_ablation_check()
        results.append(CheckResult("QC-15", task, "PASS" if ok_abl else "FAIL", detail_abl))
    else:
        results.append(CheckResult("QC-15", task, "SKIP", "skipped under fast mode"))

    # ---- QC-16: Prompt-to-code contract sync --------------------------------------------------
    ok_prompt, detail_prompt = spec.prompt_contract_check()
    results.append(CheckResult("QC-16", task, "PASS" if ok_prompt else "FAIL", detail_prompt))

    # ---- QC-17: Output-equivalence invariance -------------------------------------------------
    inv_bad = []
    for r in rows[: min(n, 10)]:
        for idx, variant in enumerate(spec.output_variants(r)):
            s = score(task, variant, r["answer"])
            if s != 1.0:
                inv_bad.append(f"{r['id']} variant#{idx} scored {s}")
                break
        if inv_bad:
            break
    results.append(
        CheckResult(
            "QC-17",
            task,
            "FAIL" if inv_bad else "PASS",
            "; ".join(inv_bad) if inv_bad else "all formatting/ordering variants scored 1.0",
        )
    )

    # ---- QC-18: Determinism & concurrent thread-safety ----------------------------------------
    seeds = [test_base + i for i in range(12)]
    serial = [
        (
            dataset.row(task, s),
            score(
                task, spec.gold_solvers[0][1](dataset.row(task, s)), dataset.row(task, s)["answer"]
            ),
        )
        for s in seeds
    ]

    def _worker(seed: int):
        r = dataset.row(task, seed)
        return r, score(task, spec.gold_solvers[0][1](r), r["answer"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        parallel = list(pool.map(_worker, seeds))
    ok_det = serial == parallel
    results.append(
        CheckResult(
            "QC-18",
            task,
            "PASS" if ok_det else "FAIL",
            "concurrent 6-thread execution bit-identical to serial"
            if ok_det
            else "concurrency divergence detected",
        )
    )

    # ---- QC-19: Tool-use sufficiency & prompt non-leakage -------------------------------------
    if spec.tool_use_check is not None:
        ok_tool, detail_tool = spec.tool_use_check(test_base)
        results.append(CheckResult("QC-19", task, "PASS" if ok_tool else "FAIL", detail_tool))
    else:
        results.append(CheckResult("QC-19", task, "SKIP", f"tier={spec.tier} (single-turn)"))

    # ---- QC-20: Statistical surface-feature leakage probe -------------------------------------
    if include_slow and spec.surface_features is not None:
        probe_rows = [dataset.row(task, test_base + i) for i in range(max(n, 60))]
        samples = [spec.surface_features(r) for r in probe_rows]
        ok_leak, detail_leak, leak_metrics = _decision_stump_probe(samples)
        results.append(
            CheckResult("QC-20", task, "PASS" if ok_leak else "FAIL", detail_leak, leak_metrics)
        )
    else:
        results.append(
            CheckResult("QC-20", task, "SKIP", "skipped or no surface feature extractor")
        )

    # ---- QC-21: GRPO reward-spread & learnability check ---------------------------------------
    partial_scores = [score(task, spec.partial_credit_completion(r), r["answer"]) for r in rows]
    non_trivial = sum(0.0 < s < 1.0 for s in partial_scores)
    distinct = len({round(s, 3) for s in partial_scores})
    ok_spread = non_trivial >= 1 and distinct >= 2
    results.append(
        CheckResult(
            "QC-21",
            task,
            "PASS" if ok_spread else "FAIL",
            f"partial_in_(0,1)={non_trivial}/{len(rows)}, distinct_values={distinct}",
            {"non_trivial_partial": non_trivial, "distinct_values": distinct},
        )
    )

    # ---- RLNVR checks (Tier 2/3) & manual eval-hygiene reminders ------------------------------
    for qid in _RLNVR_IDS:
        results.append(
            CheckResult(
                qid,
                task,
                "SKIP" if spec.tier != "rlnvr" else "MANUAL",
                f"pure RLVR (tier={spec.tier}); RLNVR harness ready in quality/rlnvr.py",
            )
        )
    for qid in ("QC-22", "QC-23"):
        results.append(CheckResult(qid, task, "MANUAL", CHECK_BY_ID[qid].summary))

    return results


def audit_all(
    tasks: tuple[str, ...] = TASKS, *, n: int = 30, include_slow: bool = True
) -> dict[str, list[CheckResult]]:
    return {t: audit_task(t, n=n, include_slow=include_slow) for t in tasks}


def format_report(report: dict[str, list[CheckResult]]) -> str:
    lines: list[str] = []
    total_pass = total_fail = total_skip = total_manual = 0
    for task, results in report.items():
        p = sum(r.status == "PASS" for r in results)
        f = sum(r.status == "FAIL" for r in results)
        s = sum(r.status == "SKIP" for r in results)
        m = sum(r.status == "MANUAL" for r in results)
        total_pass += p
        total_fail += f
        total_skip += s
        total_manual += m
        lines.append(f"\n=== {task} (PASS={p} FAIL={f} SKIP={s} MANUAL={m}) ===")
        for r in results:
            if r.status in ("PASS", "FAIL"):
                lines.append(f"  [{r.status:<4}] {r.check_id}: {r.detail}")
    lines.append(
        f"\nTOTAL: PASS={total_pass}  FAIL={total_fail}  SKIP={total_skip}  MANUAL={total_manual}"
    )
    return "\n".join(lines).lstrip()
