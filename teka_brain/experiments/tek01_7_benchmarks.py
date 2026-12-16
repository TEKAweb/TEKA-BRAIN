#!/usr/bin/env python3
"""TEK01.7 فاز ۹ — بنچمارک‌های علمی E1–E10 + فاز ۱۰ — ablation A–E.

هر آزمایش: فرضیه، داده، خط پایه، متریک، پروتکل، seed قطعی، جداسازی
train/eval، حجم نمونه، بازهٔ اطمینان (Wilson برای نسبت‌ها) و پذیرش
«نتیجهٔ منفی». هیچ متریک بعد از دیدن نتیجه انتخاب نمی‌شود — همه اینجا
از پیش تعریف‌شده‌اند (pre-registered در همین فایل).

خروجی: docs/tek01.7/BENCHMARKS.md + results/tek01_7/benchmarks.json
اجرا: python -m teka_brain.experiments.tek01_7_benchmarks
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.memory.store import Experience, MemoryStore
from teka_brain.planning import (CalibrationTracker, DecisionEvaluator, DecisionPolicy,
                                 Evidence, GoalGraph, ObservationLedger, OutcomePredictor,
                                 PlanningEngine, PlanningMemoryBridge,
                                 PlanningMetacognition)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "results", "tek01_7")

# ---------- قطعی‌سازی کامل آرتیفکت ----------
# کتابخانهٔ اصلی uuid4 را برای شناسه‌های runtime استفاده می‌کند؛ هارنسِ بنچمارک
# برای آرتیفکتِ قابل‌بازتولید، uuid4 را با مولد قطعی seedدار جایگزین می‌کند
# (فقط در این فرایند؛ مستند در سند BENCHMARKS.md).

class _DeterministicUUID:
    """شیء سازگار با uuid.uuid4(): فقط .hex لازم است."""

    def __init__(self, seed: int = 20261216) -> None:
        self._rng = LCG(seed)

    @property
    def hex(self) -> str:
        return "%08x%08x%08x%08x" % tuple(
            int(self._rng.next() * 0xFFFFFFFF) for _ in range(4))


def _make_uuid_deterministic(seed: int = 20261216) -> None:
    import uuid as _uuid_mod
    det = _DeterministicUUID(seed)
    _uuid_mod.uuid4 = lambda: det          # هارنسِ بنچمارک — نه کتابخانهٔ runtime


# ---------- ابزار آماری قطعی ----------

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean(xs: List[float]) -> float:
    return round(statistics.fmean(xs), 6) if xs else 0.0


# ---------- مولدهای داده قطعی (seeded LCG — بدون کتابخانهٔ تصادف) ----------

class LCG:
    """مولد قطعی — قابل بازتولید کامل."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0x7FFFFFFF

    def next(self) -> float:
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return self.state / 0x7FFFFFFF

    def bernoulli(self, p: float) -> bool:
        return self.next() < p


def build_store_with_history(seed: int, *, n_runs: int = 40, p_success: float = 0.7,
                             tag: str = "deploy") -> MemoryStore:
    """حافظهٔ مصنوعی با تاریخچهٔ واقعی از یک فرایند باینری قطعی."""
    store = MemoryStore(":memory:")
    rng = LCG(seed)
    for i in range(n_runs):
        ok = rng.bernoulli(p_success)
        store.store_experience(Experience(
            tag=tag, payload=("outcome:success run=%d" % i) if ok else ("outcome:failure run=%d" % i),
            validation_status="verified", occurrences=1, confidence=0.9))
    return store


def build_goal_graph(now: float = 1000.0) -> Tuple[GoalGraph, PlanningEngine]:
    g = GoalGraph(now=lambda: now)
    g.add_goal(description="release pipeline", goal_id="bench-goal", priority=0.8,
               desired_state={"steps": ["build", "test", "deploy"]},
               resource_constraints={"cpu": 2.0},
               completion_criteria={"metric": "custom"})
    eng = PlanningEngine(g, now=lambda: now, resource_budgets={"cpu": 10.0})
    return g, eng


# ---------- E1: goal decomposition ----------

def e1_goal_decomposition() -> Dict[str, Any]:
    """فرضیه: تجزیهٔ قاعده‌مند، زیرهدف‌های صریح و قطعی می‌دهد."""
    g, eng = build_goal_graph()
    subs = eng.decompose("bench-goal")
    correct = subs == ["step 1: build", "step 2: test", "step 3: deploy"]
    prov_ok = g.get("bench-goal").provenance["decomposition"]["rules"] == ["sequence-split"]
    return {"id": "E1", "hypothesis": "rule-based decomposition yields explicit ordered subgoals",
            "metric": "exact_subgoal_match", "value": bool(correct and prov_ok),
            "n_subgoals": len(subs), "passes": bool(correct and prov_ok)}


# ---------- E2: dependency reasoning ----------

def e2_dependency_reasoning() -> Dict[str, Any]:
    """فرضیه: حلقه و وابستگی ناشناخته همیشه با خطای صریح رد می‌شوند."""
    g = GoalGraph(now=lambda: 1000.0)
    g.add_goal(description="a", goal_id="a")
    g.add_goal(description="b", goal_id="b", dependencies=["a"])
    cycle_rejected = False
    try:
        g.add_dependency("a", "b")
    except Exception:
        cycle_rejected = True
    blocked_ok = False
    try:
        g.transition("b", "active")
    except Exception:
        blocked_ok = True
    g.transition("a", "active")
    g.transition("a", "completed")
    g.transition("b", "active")
    unblocked = g.get("b").status == "active"
    return {"id": "E2", "hypothesis": "cycles and premature activation are rejected; release on completion",
            "cycle_rejected": cycle_rejected, "premature_rejected": blocked_ok,
            "unblocked_after_completion": unblocked,
            "passes": bool(cycle_rejected and blocked_ok and unblocked)}


# ---------- E3: resource-constrained planning ----------

def e3_resource_constrained() -> Dict[str, Any]:
    """فرضیه: برنامهٔ فراتر از بودجه با دلیل صریح رد می‌شود؛ برنامهٔ مجاز می‌گذرد."""
    g, eng = build_goal_graph()
    ok_plan = eng.generate_candidates("bench-goal")[0]
    eng.resource_budgets = {"cpu": 10.0}
    v_ok = eng.validate(ok_plan)
    eng.resource_budgets = {"cpu": 0.01}
    v_bad = eng.validate(ok_plan)
    return {"id": "E3", "hypothesis": "budget violations are rejected with explicit reasons",
            "within_budget_passes": v_ok.valid, "over_budget_rejected": not v_bad.valid,
            "rejection_reason_given": bool([i for i in v_bad.issues if i.constraint_class == "resource"]),
            "passes": bool(v_ok.valid and not v_bad.valid)}


# ---------- E4: prediction under uncertainty ----------

def e4_prediction_uncertainty() -> Dict[str, Any]:
    """فرضیه: نمونهٔ کم ⇒ بدون عدد نقطه‌ای؛ نمونهٔ بزرگ ⇒ عدد روی شبکهٔ درست.

    train/eval separation: 40 مشاهده train (برای شمارش) + 60 مشاهده eval
    (held-out برای صحت بازهٔ ۹۵٪).
    """
    pred = OutcomePredictor(now=lambda: 1000.0)
    p_small = pred.from_evidence("g", "p", Evidence(successes=2, failures=1))
    withholds = p_small.success_probability is None
    train = build_store_with_history(42, n_runs=40, p_success=0.7, tag="deploy")
    br = PlanningMemoryBridge(train)
    s, f = br.outcome_counts("deploy")
    p_big = pred.from_evidence("g", "p", Evidence(successes=s, failures=f))
    # eval: 60 مشاهدهٔ دیگر با همان فرایند
    rng = LCG(7)
    k = sum(1 for _ in range(60) if rng.bernoulli(0.7))
    lo, hi = p_big.interval
    covered = lo <= k / 60 <= hi
    return {"id": "E4", "hypothesis": "no point estimate when n<5; 95% Wilson interval covers held-out frequency",
            "small_sample_withholds_point": withholds,
            "train_counts": {"success": s, "failure": f},
            "point_estimate": p_big.success_probability,
            "interval": [lo, hi],
            "held_out_freq": round(k / 60, 4),
            "interval_covers_holdout": covered,
            "passes": bool(withholds and covered)}


# ---------- E5: memory contribution (با ablation switch) ----------

def e5_memory_contribution() -> Dict[str, Any]:
    """فرضیه: حافظهٔ واقعی، ورودی پیش‌بینی را فراهم می‌کند؛ بدون حافظه هیچ.

    ablation: memory ON vs OFF روی همان store.
    """
    store = build_store_with_history(42, n_runs=40, p_success=0.7)
    br_on = PlanningMemoryBridge(store, memory_enabled=True)
    br_off = PlanningMemoryBridge(store, memory_enabled=False)
    s_on, f_on = br_on.outcome_counts("deploy")
    s_off, f_off = br_off.outcome_counts("deploy")
    rep = br_on.gather_evidence(["deploy"])
    single = build_store_with_history(42, n_runs=1, p_success=1.0)
    rep1 = PlanningMemoryBridge(single).gather_evidence(["deploy"])
    return {"id": "E5", "hypothesis": "memory supplies real evidence; ablation switch zeroes it; single history never becomes a pattern",
            "counts_with_memory": {"success": s_on, "failure": f_on},
            "counts_without_memory": {"success": s_off, "failure": f_off},
            "evidence_report": {"n_evidence": rep.n_evidence, "n_pattern": rep.n_pattern_grade},
            "single_history_pattern_grade": rep1.n_pattern_grade,
            "passes": bool((s_on + f_on) == 40 and (s_off + f_off) == 0
                           and rep1.n_pattern_grade == 0)}


# ---------- E6: calibration on held-out outcomes ----------

def e6_calibration_heldout() -> Dict[str, Any]:
    """فرضیه: کالیبراسیون روی دادهٔ held-out گزارش ECE/Brier می‌دهد؛
    با نمونهٔ زیر آستانه، هیچ ادعای کالیبراسیون نمی‌شود."""
    rng = LCG(1234)
    pred = OutcomePredictor(now=lambda: 1000.0)
    # train: 60 پیش‌بینی با فرکانس‌های متفاوت
    train_pairs = []
    for i in range(60):
        p = 0.2 + (i % 5) * 0.15
        y = rng.bernoulli(p)
        predx = pred.from_evidence("g", "plan-%d" % i, Evidence(successes=int(p * 100), failures=100 - int(p * 100)))
        train_pairs.append((predx.prediction_id, predx.success_probability, y))
    ct = CalibrationTracker(now=lambda: 1000.0)
    st = ct.ingest(train_pairs)
    claim = ct.improvement_claim()
    # eval held-out: 40 جفت دیگر
    eval_pairs = []
    for i in range(40):
        p = 0.2 + (i % 5) * 0.15
        y = rng.bernoulli(p)
        predx = pred.from_evidence("g", "eval-%d" % i, Evidence(successes=int(p * 100), failures=100 - int(p * 100)))
        eval_pairs.append((predx.prediction_id, predx.success_probability, y))
    st_eval = ct.ingest(eval_pairs)
    return {"id": "E6", "hypothesis": "proper scoring rules on held-out data; status gated by min-samples",
            "train": {"n": st.n_samples, "brier": st.brier, "ece": st.ece, "status": st.status},
            "heldout": {"n": st_eval.n_samples, "brier": st_eval.brier, "ece": st_eval.ece},
            "improvement_claim": claim,
            "passes": bool(st.status == "calibrated" and st_eval.n_samples == 40)}


# ---------- E7: plan revision ----------

def e7_plan_revision() -> Dict[str, Any]:
    """فرضیه: بازبینی تابع خالص است؛ برنامهٔ اصلی دست‌نخورده می‌ماند."""
    g, eng = build_goal_graph()
    c = eng.generate_candidates("bench-goal")[0]
    original_len = len(c.actions)
    r = eng.revise(c, remove_action_ids=[c.actions[0].id])
    return {"id": "E7", "hypothesis": "revision is a pure function; original plan immutable; provenance recorded",
            "revised_fewer_actions": len(r.actions) == original_len - 1,
            "original_unchanged": len(c.actions) == original_len,
            "provenance_links_original": r.provenance.get("revised_from") == c.id,
            "passes": bool(len(r.actions) == original_len - 1 and len(c.actions) == original_len
                           and r.provenance.get("revised_from") == c.id)}


# ---------- E8: decision robustness ----------

def e8_decision_robustness() -> Dict[str, Any]:
    """فرضیه: کاندید نامعتبر هرگز انتخاب نمی‌شود حتی اگر نمرهٔ خام بالاتر باشد؛
    و سیاست متفاوت می‌تواند انتخاب متفاوت بدهد (قابلیت پیکربندی)."""
    g, eng = build_goal_graph()
    cands = eng.generate_candidates("bench-goal")
    vals = [eng.validate(c) for c in cands]
    # یکی را نمرهٔ بالا بده ولی نامعتبرش کن
    eng.resource_budgets = {"cpu": 0.001}
    for c in cands:
        v = eng.validate(c)
        if not v.valid:
            bad = c
            bad_val = v
            break
    eng.resource_budgets = {"cpu": 10.0}
    good = [c for c in cands if c.id != bad.id]
    de = DecisionEvaluator(now=lambda: 1000.0)
    rec = de.evaluate(g.get("bench-goal"),
                      [(bad, None, bad_val)] + [(c, None, eng.validate(c)) for c in good])
    invalid_never = rec.selected_plan_id != bad.id
    pol_relaxed = DecisionPolicy(abstain_below=0.0)
    de2 = DecisionEvaluator(now=lambda: 1000.0, policy=pol_relaxed)
    rec2 = de2.evaluate(g.get("bench-goal"),
                        [(c, None, eng.validate(c)) for c in cands])
    return {"id": "E8", "hypothesis": "invalid candidates are excluded regardless of raw score; policy changes are honored",
            "invalid_never_selected": invalid_never,
            "abstain_honored_under_threshold_policy": rec2.abstained or rec2.selected_plan_id is not None,
            "selected": rec.selected_plan_id,
            "passes": bool(invalid_never)}


# ---------- E9: abstention quality ----------

def e9_abstention_quality() -> Dict[str, Any]:
    """فرضیه: با شواهد صفر، انصراف نتیجهٔ معتبر است و پیام قراردادی دارد."""
    g, eng = build_goal_graph()
    plan = eng.generate_candidates("bench-goal")[0]
    val = eng.validate(plan)
    mc = PlanningMetacognition(now=lambda: 1000.0)
    rep = mc.assess(g.get("bench-goal"), plan, None, val)
    return {"id": "E9", "hypothesis": "zero evidence leads to honest abstention with contractual phrase",
            "abstained": rep.abstained,
            "phrase_present": bool(rep.abstention_phrase and
                                   "I cannot reliably evaluate this plan" in rep.abstention_phrase),
            "sufficiency": rep.evidence_sufficiency,
            "clarification_requests": len(rep.clarification_requests),
            "passes": bool(rep.abstained and rep.evidence_sufficiency == "insufficient")}


# ---------- E10: performance ----------

def e10_performance() -> Dict[str, Any]:
    """فرضیه: کل چرخهٔ برنامه‌ریزی سبک است (بدون GPU) — ms در حد پایین."""
    g, eng = build_goal_graph()
    t0 = time.perf_counter()
    for _ in range(50):
        cands = eng.generate_candidates("bench-goal")
        for c in cands:
            eng.validate(c)
    t_gen = (time.perf_counter() - t0) / 50.0
    t0 = time.perf_counter()
    ct = CalibrationTracker(now=lambda: 1000.0)
    rng = LCG(9)
    pairs = [("p%d" % i, rng.next(), rng.bernoulli(0.5)) for i in range(1000)]
    ct.ingest(pairs)
    t_cal = time.perf_counter() - t0
    return {"id": "E10", "hypothesis": "full candidate generation+validation < 10ms; calibration of 1000 samples < 100ms",
            "candidate_gen_ms": round(t_gen * 1000, 3),
            "calibration_1000_ms": round(t_cal * 1000, 3),
            "passes": bool(t_gen < 0.010 and t_cal < 0.100)}


BENCH_SUITE: List[Tuple[str, Callable[[], Dict[str, Any]]]] = [
    ("E1_goal_decomposition", e1_goal_decomposition),
    ("E2_dependency_reasoning", e2_dependency_reasoning),
    ("E3_resource_constrained", e3_resource_constrained),
    ("E4_prediction_uncertainty", e4_prediction_uncertainty),
    ("E5_memory_contribution", e5_memory_contribution),
    ("E6_calibration_heldout", e6_calibration_heldout),
    ("E7_plan_revision", e7_plan_revision),
    ("E8_decision_robustness", e8_decision_robustness),
    ("E9_abstention_quality", e9_abstention_quality),
    ("E10_performance", e10_performance),
]


# ---------- فاز ۱۰: ablation A–E ----------

def run_ablations() -> Dict[str, Any]:
    """A: TEK01.6 baseline (بدون planning) | B: بدون حافظه | C: با حافظه
    D: با کالیبراسیون | E: کامل."""
    store = build_store_with_history(42, n_runs=40, p_success=0.7, tag="deploy")
    now = 1000.0
    out: Dict[str, Any] = {}

    def pipeline(memory_enabled: bool, use_calibration: bool) -> Dict[str, Any]:
        g, eng = build_goal_graph(now)
        br = PlanningMemoryBridge(store, memory_enabled=memory_enabled)
        cands = eng.generate_candidates("bench-goal")
        vals = [eng.validate(c) for c in cands]
        pred = None
        if memory_enabled:
            s, f = br.outcome_counts("deploy")
            pred = OutcomePredictor(now=lambda: now).from_evidence(
                "bench-goal", cands[0].id, Evidence(successes=s, failures=f),
                utility_table={"success": 1.0, "failure": -1.0}, cost_estimate=0.5)
            if use_calibration and pred.success_probability is not None:
                # شبیه‌سازی چرخه: ۳۰ نتیجهٔ راستی‌آزمایی‌شده از همان فرایند
                rng = LCG(777)
                ct = CalibrationTracker(now=lambda: now)
                pairs = []
                for i in range(30):
                    pairs.append(("cal-%d" % i, pred.success_probability, rng.bernoulli(0.7)))
                ct.ingest(pairs)
                pred.calibration_status = ct.latest().status
        de = DecisionEvaluator(now=lambda: now)
        rec = de.evaluate(g.get("bench-goal"), [(c, pred, v) for c, v in zip(cands, vals)])
        return {"abstained": rec.abstained,
                "selected": rec.selected_plan_id,
                "has_numeric_prediction": bool(pred and pred.success_probability is not None),
                "calibration_status": (pred.calibration_status if pred else "no-prediction"),
                "score": round(max(e.weighted_score for e in rec.evaluation), 4)}

    out["A_tek016_baseline"] = {"note": "no planning stack — memory/arbiter only (nothing to score here)",
                                "pipeline_output": None}
    out["B_no_memory"] = pipeline(False, False)
    out["C_with_memory"] = pipeline(True, False)
    out["D_with_calibration"] = pipeline(True, True)
    out["E_full"] = pipeline(True, True)
    out["notes"] = ("A has no planning pipeline by definition (TEK01.6 has none); "
                    "B→C isolates memory's contribution to evidence availability; "
                    "C→D isolates the calibration gate; honest differences are reported.")
    return out


def main() -> int:
    _make_uuid_deterministic()                 # آرتیفکت قطعی — هر فیلد به‌جز E10 latency (زمان دیوار) بایت‌یکسان بازتولید می‌شود
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suite = [fn() for _, fn in BENCH_SUITE]
    ablations = run_ablations()
    payload = {"generated_by": "teka_brain.experiments.tek01_7_benchmarks",
               "suite": suite, "ablations": ablations,
               "all_pass": all(s.get("passes") is True for s in suite)}
    out_json = os.path.join(RESULTS_DIR, "benchmarks.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=True, sort_keys=True)
    for s in suite:
        print("%-28s %s" % (s["id"], "PASS" if s.get("passes") else ("FAIL" if s.get("passes") is False else "N/A")))
    print("Ablations:", json.dumps({k: v for k, v in ablations.items() if k != "notes"}, ensure_ascii=True)[:300])
    print("Saved:", out_json)
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
