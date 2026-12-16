"""تست‌های TEK01.7 فاز ۴ — Planning & Decision Quality.

پوشش الزامی (قرارداد فاز ۱۱):
اعتبارسنجی هدف، وابستگی/حلقه، تجزیه، تولید کاندید، اعتبارسنجی برنامه،
محدودیت‌ها، پیش‌بینی، امتیازدهی تصمیم، توضیح، ادغام حافظه، چرخهٔ عمر،
کالیبراسیون، انصراف، بازبینی، سریال‌سازی، ماندگاری، خطا، سازگاری باقب.
همه قطعی (deterministic) — بدون seed تصادفی.
"""

from __future__ import annotations

import json
import tempfile
import unittest

from teka_brain.memory.store import Experience, MemoryStore
from teka_brain.planning import (
    ABSTENTION_PHRASE, CalibrationTracker, DecisionEvaluator, DecisionPolicy,
    DependencyCycleError, Evidence, GoalGraph, InvalidTransitionError, ObservationLedger,
    ObservationError, OutcomePredictor, PlanValidationError, PlanningEngine,
    PlanningMemoryBridge, PlanningMetacognition, brier_score,
    deterministic_observation_id, expected_calibration_error, log_loss,
    reliability_bins)


def _t(x: float) -> float:
    """زمان قطعی."""
    return x


class TestGoalRepresentation(unittest.TestCase):
    """فاز ۲: نمایندهٔ هدف."""

    def setUp(self):
        self.g = GoalGraph(now=lambda: 1000.0)

    def test_create_defaults_and_status(self):
        a = self.g.add_goal(description="write report", priority=0.7, goal_id="g1")
        self.assertEqual(a.status, "proposed")
        self.assertEqual(a.priority, 0.7)
        self.assertEqual(a.id, "g1")

    def test_invalid_priority_rejected(self):
        with self.assertRaises(ValueError):
            self.g.add_goal(description="x", priority=1.5)

    def test_invalid_resource_rejected(self):
        with self.assertRaises(ValueError):
            self.g.add_goal(description="x", resource_constraints={"cpu": -1})

    def test_state_machine_allowed_transitions(self):
        a = self.g.add_goal(description="x", goal_id="g1")
        self.g.transition("g1", "active", reason="start")
        self.g.transition("g1", "blocked", reason="wait")
        self.g.transition("g1", "active", reason="unblock")
        self.g.transition("g1", "completed", reason="done")
        self.assertEqual(self.g.get("g1").status, "completed")

    def test_state_machine_rejects_completed_to_active(self):
        a = self.g.add_goal(description="x", goal_id="g1")
        self.g.transition("g1", "active")
        self.g.transition("g1", "completed")
        with self.assertRaises(InvalidTransitionError):
            self.g.transition("g1", "active")

    def test_activation_blocked_until_dependencies_completed(self):
        self.g.add_goal(description="dep", goal_id="d")
        self.g.add_goal(description="main", goal_id="m", dependencies=["d"])
        with self.assertRaises(InvalidTransitionError):
            self.g.transition("m", "active")
        self.g.transition("d", "active")
        self.g.transition("d", "completed")
        self.g.transition("m", "active")
        self.assertEqual(self.g.get("m").status, "active")

    def test_dependency_cycle_rejected_direct(self):
        self.g.add_goal(description="a", goal_id="a")
        self.g.add_goal(description="b", goal_id="b", dependencies=["a"])
        with self.assertRaises(DependencyCycleError):
            self.g.add_dependency("a", "b")

    def test_self_dependency_rejected(self):
        self.g.add_goal(description="a", goal_id="a")
        with self.assertRaises(DependencyCycleError):
            self.g.add_dependency("a", "a")

    def test_depth_limit_enforced(self):
        g = GoalGraph(now=lambda: 1000.0, max_depth=1)
        g.add_goal(description="l0", goal_id="l0")
        g.add_goal(description="l1", goal_id="l1", dependencies=["l0"])
        g.add_goal(description="l2", goal_id="l2", dependencies=["l1"])
        with self.assertRaises(Exception):
            g.depth_of("l2")

    def test_unknown_dependency_rejected(self):
        with self.assertRaises(Exception):
            self.g.add_goal(description="x", dependencies=["nope"])

    def test_ambiguity_must_be_explicit(self):
        with self.assertRaises(ValueError):
            self.g.add_goal(description="x", explicitly_ambiguous=True)
        a = self.g.add_goal(description="x", explicitly_ambiguous=True,
                            ambiguity_notes=["scope unclear"])
        self.assertTrue(a.explicitly_ambiguous)

    def test_canonical_serialization_stable(self):
        a = self.g.add_goal(description="x", goal_id="g1", priority=0.5,
                            resource_constraints={"b": 2, "a": 1},
                            dependencies=[], preconditions=["p2", "p1"])
        s1 = a.canonical_json()
        s2 = a.canonical_json()
        self.assertEqual(s1, s2)
        d = json.loads(s1)
        self.assertEqual(d["preconditions"], ["p1", "p2"])          # مرتب
        self.assertEqual(list(d["resource_constraints"].keys()), ["a", "b"])


class TestPlanningEngine(unittest.TestCase):
    """فاز ۳: موتور برنامه‌ریزی."""

    def setUp(self):
        self.g = GoalGraph(now=lambda: 1000.0)
        self.g.add_goal(description="deliver", goal_id="g1", priority=0.8,
                        desired_state={"steps": ["draft", "review", "publish"]},
                        resource_constraints={"cpu": 4.0},
                        completion_criteria={"metric": "custom"})
        self.eng = PlanningEngine(self.g, now=lambda: 1000.0,
                                  resource_budgets={"cpu": 10.0})

    def test_decomposition_explicit_rule_and_provenance(self):
        subs = self.eng.decompose("g1")
        self.assertEqual(len(subs), 3)
        prov = self.g.get("g1").provenance["decomposition"]
        self.assertEqual(prov["rules"], ["sequence-split"])
        self.assertIn("rule_version", prov)

    def test_multiple_candidates_with_metadata(self):
        cands = self.eng.generate_candidates("g1")
        self.assertGreaterEqual(len(cands), 2)
        for c in cands:
            self.assertTrue(c.actions)
            self.assertIn("success_probability", c.expected_outcome)
            self.assertIsNone(c.expected_outcome["success_probability"])  # بدون شواهد، بدون عدد
            self.assertIn("uncertainty_metadata", c.to_dict())

    def test_validation_passes_on_budgeted_plan(self):
        c = self.eng.generate_candidates("g1")[0]
        v = self.eng.validate(c)
        self.assertTrue(v.valid, v.to_dict())

    def test_resource_constraint_rejected_with_explicit_reason(self):
        self.eng.resource_budgets = {"cpu": 0.5}
        c = self.eng.generate_candidates("g1")[0]
        v = self.eng.validate(c)
        self.assertFalse(v.valid)
        res = [i for i in v.issues if i.constraint_class == "resource"]
        self.assertTrue(res)
        self.assertIn("بودجه", res[0].reason)

    def test_deadline_violation_rejected(self):
        # مهلت بزرگ در تولید ⇒ makespan ≈ 2.0؛ سپس مهلت سخت‌گیرانه‌تر ⇒ رد صریح
        self.g.get("g1").deadline = 1002.0
        c = self.eng.generate_candidates("g1")[0]
        self.g.get("g1").deadline = 1001.0
        v = self.eng.validate(c)
        temporal = [i for i in v.issues if i.constraint_class == "temporal"]
        self.assertTrue(temporal)
        self.assertIn("مهلت", temporal[0].reason)

    def test_external_effect_requires_authorization(self):
        eng = PlanningEngine(self.g, now=lambda: 1000.0,
                             resource_budgets={"cpu": 10.0},
                             allow_external_effects=False)
        cands = eng.generate_candidates("g1", knowledge_base={"external_effect": True})
        v = eng.validate(cands[0])
        safety = [i for i in v.issues if i.constraint_class == "safety"]
        self.assertTrue(safety)

    def test_revise_produces_new_candidate_original_untouched(self):
        c = self.eng.generate_candidates("g1")[0]
        r = self.eng.revise(c, remove_action_ids=[c.actions[0].id])
        self.assertEqual(len(r.actions), len(c.actions) - 1)
        self.assertEqual(len(c.actions), 3)                     # نسخهٔ اصلی دست‌نخورده
        self.assertIn("revised_from", r.provenance)

    def test_no_execution_path_in_module(self):
        """قرارداد: هیچ تابع اجرا در موتور نیست."""
        public = [m for m in dir(self.eng) if not m.startswith("_")]
        self.assertNotIn("execute", public)
        self.assertNotIn("run", public)
        self.assertNotIn("commit", public)


class TestPredictionAntiFabrication(unittest.TestCase):
    """فاز ۴: پیش‌بینی بدون ساختگی‌سازی."""

    def setUp(self):
        self.p = OutcomePredictor(now=lambda: 1000.0)

    def test_no_evidence_no_number(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=0, failures=0))
        self.assertIsNone(pred.success_probability)
        self.assertEqual(pred.calibration_status, "uncalibrated")
        self.assertEqual(pred.evidence_quality, "none")
        self.assertIn("abstention", OutcomePredictor.interpret(pred))

    def test_small_sample_withholds_point_estimate(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=2, failures=2))
        self.assertIsNone(pred.success_probability)
        self.assertIsNotNone(pred.interval)
        self.assertEqual(pred.evidence_quality, "sparse")

    def test_coarse_granularity_on_moderate_samples(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=6, failures=4))
        self.assertEqual(pred.success_probability, 0.6)          # شبکهٔ ۰٫۱
        self.assertIsNotNone(pred.granularity_note)
        self.assertIn("fabricated", pred.granularity_note)

    def test_large_sample_fine_precision(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=50, failures=50))
        self.assertEqual(pred.success_probability, 0.5)
        self.assertIsNone(pred.granularity_note)

    def test_quantities_stay_separate(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=80, failures=20),
                                    utility_table={"success": 1.0, "failure": -1.0},
                                    cost_estimate=2.0)
        d = pred.to_dict()
        self.assertIn("expected_utility", d)
        self.assertIn("expected_cost", d)
        self.assertIn("risk", d)
        self.assertIn("epistemic_uncertainty", d)
        self.assertIn("aleatory_uncertainty", d)
        self.assertIn("evidence_quality", d)
        self.assertIsNotNone(pred.expected_utility)
        self.assertEqual(pred.risk["type"], "cost_of_failure")

    def test_uncalibrated_interpretation_warns(self):
        pred = self.p.from_evidence("g", "p", Evidence(successes=50, failures=50))
        self.assertIn("NOT a probability", OutcomePredictor.interpret(pred))

    def test_documented_prior_required(self):
        pred = self.p.from_documented_prior("g", "p", prior_name="vendor-docs",
                                            prior_success_rate=0.7, prior_sample_size=200,
                                            source_ref="docs/vendor.md#benchmarks")
        self.assertEqual(pred.method, "documented_prior:vendor-docs")
        self.assertIn("vendor-docs", json.dumps(pred.provenance_note))
        with self.assertRaises(Exception):
            self.p.from_documented_prior("g", "p", prior_name="x",
                                         prior_success_rate=1.7, prior_sample_size=10,
                                         source_ref="s")

    def test_wilson_interval_narrows_with_n(self):
        p1 = self.p.from_evidence("g", "p", Evidence(successes=5, failures=5)).interval
        p2 = self.p.from_evidence("g", "p", Evidence(successes=50, failures=50)).interval
        self.assertLess(p2[1] - p2[0], p1[1] - p1[0])


class TestDecisionQuality(unittest.TestCase):
    """فاز ۵: ارزیابی و توضیح تصمیم."""

    def _setup(self):
        g = GoalGraph(now=lambda: 1000.0)
        g.add_goal(description="deliver", goal_id="g1",
                   desired_state={"steps": ["a", "b"]},
                   resource_constraints={"cpu": 1.0})
        eng = PlanningEngine(g, now=lambda: 1000.0, resource_budgets={"cpu": 10.0})
        return g, eng

    def test_selection_and_required_phrase(self):
        g, eng = self._setup()
        goal = g.get("g1")
        cands = eng.generate_candidates("g1")
        vals = [eng.validate(c) for c in cands]
        de = DecisionEvaluator(now=lambda: 1000.0)
        rec = de.evaluate(goal, [(c, None, v) for c, v in zip(cands, vals)])
        self.assertFalse(rec.abstained)
        self.assertTrue(rec.requires_external_invocation)
        self.assertEqual(rec.explanation.selection_phrase,
                         "Best candidate under the current policy and available evidence")

    def test_explanation_has_eight_parts(self):
        g, eng = self._setup()
        goal = g.get("g1")
        cands = eng.generate_candidates("g1")
        vals = [eng.validate(c) for c in cands]
        de = DecisionEvaluator(now=lambda: 1000.0)
        rec = de.evaluate(goal, [(c, None, v) for c, v in zip(cands, vals)])
        x = rec.explanation.to_dict()
        for key in ("selected", "alternatives", "evidence_per_candidate", "criteria_used",
                    "rejection_reasons", "uncertainties", "missing_information", "policy_version"):
            self.assertIn(key, x)

    def test_invalid_candidates_excluded_with_reasons(self):
        g, eng = self._setup()
        goal = g.get("g1")
        cands = eng.generate_candidates("g1")
        eng.resource_budgets = {"cpu": 0.01}
        vals = [eng.validate(c) for c in cands]              # همه رد می‌شوند
        de = DecisionEvaluator(now=lambda: 1000.0)
        rec = de.evaluate(goal, [(c, None, v) for c, v in zip(cands, vals)])
        self.assertTrue(rec.abstained)
        self.assertIn("rejected", rec.abstention_reason)

    def test_policy_configurable_and_normalised(self):
        pol = DecisionPolicy(goal_relevance=1.0, utility=1.0, cost=0.0, resource=0.0,
                             risk=1.0, uncertainty=0.0, constraint_compliance=0.0,
                             evidence_reliability=0.0, reversibility=0.0)
        w = pol.weights()
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        self.assertAlmostEqual(w["goal_relevance"], 1 / 3, places=6)

    def test_abstain_threshold_is_valid_outcome(self):
        g, eng = self._setup()
        goal = g.get("g1")
        cands = eng.generate_candidates("g1")
        vals = [eng.validate(c) for c in cands]
        de = DecisionEvaluator(now=lambda: 1000.0,
                               policy=DecisionPolicy(abstain_below=0.99))
        rec = de.evaluate(goal, [(c, None, v) for c, v in zip(cands, vals)])
        self.assertTrue(rec.abstained)
        self.assertFalse(rec.requires_external_invocation)
        self.assertEqual(rec.explanation.selected, None)

    def test_decision_record_serializable(self):
        g, eng = self._setup()
        goal = g.get("g1")
        cands = eng.generate_candidates("g1")
        vals = [eng.validate(c) for c in cands]
        de = DecisionEvaluator(now=lambda: 1000.0)
        rec = de.evaluate(goal, [(c, None, v) for c, v in zip(cands, vals)])
        blob = json.dumps(rec.to_dict(), sort_keys=True, ensure_ascii=True)
        self.assertIn("policy_version", blob)


class TestObservationLifecycle(unittest.TestCase):
    """فاز ۷ (G): مشاهده."""

    def test_duplicate_protection(self):
        led = ObservationLedger(now=lambda: 1000.0)
        o1 = led.record("p1", "g1", "success", step_id="s1", verified=True)
        oid = deterministic_observation_id("p1", "g1", "success", "s1")
        self.assertEqual(o1.observation_id, oid)
        with self.assertRaises(ObservationError):
            led.record("p1", "g1", "success", step_id="s1", verified=True)
        self.assertEqual(len(led.verified_binary_outcomes()), 1)

    def test_delayed_and_missing_explicit(self):
        led = ObservationLedger(now=lambda: 1000.0)
        led.register_pending("p1", "g1", step_id="s1")
        led.mark_missing("p1", "g1", step_id="s2", reason="no report")
        verdicts = {o.verdict for o in led.for_plan("p1")}
        self.assertIn("delayed", verdicts)
        self.assertIn("missing", verdicts)
        self.assertEqual(len(led.verified_binary_outcomes()), 0)   # وارد کالیبراسیون نمی‌شوند

    def test_invalid_verdict_rejected(self):
        led = ObservationLedger(now=lambda: 1000.0)
        with self.assertRaises(ObservationError):
            led.record("p1", "g1", "probably-fine")


class TestCalibration(unittest.TestCase):
    """فاز ۷ (H): کالیبراسیون."""

    def test_brier_logloss_ece_formulas(self):
        pairs = [(0.8, True), (0.2, False), (0.6, True), (0.4, False)]
        b = brier_score(pairs)
        self.assertAlmostEqual(b, 0.10, places=5)   # mean((0.2)^2,(0.2)^2,(0.4)^2,(0.4)^2)
        ll = log_loss(pairs)
        self.assertGreater(ll, 0)
        bins = reliability_bins(pairs)
        self.assertEqual(len(bins), 10)
        self.assertEqual(bins[0]["lower"], 0.0)
        ece = expected_calibration_error(pairs)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_uncalibrated_below_min_samples(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        st = ct.ingest([("p%d" % i, 0.7, i % 2 == 0) for i in range(10)])
        self.assertEqual(st.status, "uncalibrated")

    def test_calibrated_at_min_samples_and_versioned_history(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        st1 = ct.ingest([("a%d" % i, 0.5, i % 2 == 0) for i in range(30)])
        self.assertEqual(st1.status, "calibrated")
        st2 = ct.ingest([("b%d" % i, 0.9, i % 3 != 0) for i in range(30)])
        self.assertEqual(st2.previous_version_id, st1.version_id)
        self.assertEqual(len(ct.history()), 2)

    def test_no_improvement_claim_on_small_samples(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        ct.ingest([("a%d" % i, 0.5, i % 2 == 0) for i in range(5)])
        ct.ingest([("b%d" % i, 0.4, i % 2 == 0) for i in range(5)])
        self.assertIn("No improvement claim", ct.improvement_claim())

    def test_duplicate_prediction_ids_not_double_counted(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        st = ct.ingest([("same", 0.5, True)] * 40)
        self.assertEqual(st.n_samples, 1)

    def test_non_numeric_or_unobserved_skipped(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        st = ct.ingest([("a", None, True), ("b", 0.5, None), ("c", 0.5, True)])
        self.assertEqual(st.n_samples, 1)

    def test_honest_improvement_claim_direction(self):
        ct = CalibrationTracker(now=lambda: 1000.0)
        ct.ingest([("a%d" % i, 0.9, i % 2 == 0) for i in range(40)])   # بد
        ct.ingest([("b%d" % i, 0.5, i % 2 == 0) for i in range(40)])   # بهتر
        claim = ct.improvement_claim()
        self.assertTrue(claim.startswith("Brier improved"))


class TestMemoryIntegration(unittest.TestCase):
    """فاز ۶: پل حافظه + سازگاری TEK01.6."""

    def setUp(self):
        self.store = MemoryStore(":memory:")

    def test_bridge_reads_only_public_api(self):
        br = PlanningMemoryBridge(self.store, memory_enabled=False)
        rep = br.gather_evidence(["x"])
        self.assertFalse(rep.memory_enabled)
        self.assertEqual(rep.n_evidence, 0)

    def test_single_history_never_becomes_pattern(self):
        self.store.store_experience(Experience(tag="ops", payload="outcome:success s=1",
                                               validation_status="verified", occurrences=1))
        br = PlanningMemoryBridge(self.store)
        rep = br.gather_evidence(["ops"])
        self.assertEqual(rep.n_evidence, 1)
        self.assertEqual(rep.n_pattern_grade, 0)

    def test_repeated_verified_observations_become_causal_candidates(self):
        for i in range(4):
            self.store.store_experience(Experience(tag="ops", payload="outcome:success run=%d" % i,
                                                   validation_status="verified", occurrences=4))
        br = PlanningMemoryBridge(self.store)
        rep = br.gather_evidence(["ops"])
        self.assertGreaterEqual(rep.n_pattern_grade, 1)

    def test_outcome_counts_for_prediction_input(self):
        for i in range(7):
            self.store.store_experience(Experience(tag="t", payload="outcome:success run=%d" % i,
                                                   validation_status="verified"))
        for i in range(3):
            self.store.store_experience(Experience(tag="t", payload="outcome:failure run=%d" % i,
                                                   validation_status="verified"))
        br = PlanningMemoryBridge(self.store)
        s, f = br.outcome_counts("t")
        self.assertEqual((s, f), (7, 3))
        s2, f2 = PlanningMemoryBridge(self.store, memory_enabled=False).outcome_counts("t")
        self.assertEqual((s2, f2), (0, 0))

    def test_planning_events_recorded_via_public_api(self):
        br = PlanningMemoryBridge(self.store)
        br.record_planning_event("planning", "decision", {"goal": "g1"})
        evs = self.store.get_events(channel="planning")
        self.assertTrue(evs)


class TestMetacognition(unittest.TestCase):
    """فاز ۸: کفایت و انصراف."""

    def _plan(self, eng, gid):
        return eng.generate_candidates(gid)[0]

    def test_abstention_on_zero_evidence(self):
        g = GoalGraph(now=lambda: 1000.0)
        g.add_goal(description="x", goal_id="g1", desired_state={"steps": ["a"]})
        eng = PlanningEngine(g, now=lambda: 1000.0, resource_budgets={"cpu": 10})
        plan = self._plan(eng, "g1")
        val = eng.validate(plan)
        mc = PlanningMetacognition(now=lambda: 1000.0)
        rep = mc.assess(g.get("g1"), plan, None, val)
        self.assertTrue(rep.abstained)
        self.assertEqual(rep.abstention_phrase, ABSTENTION_PHRASE)
        self.assertIn("I cannot reliably evaluate this plan", rep.abstention_phrase)

    def test_sufficiency_levels_documented(self):
        self.assertEqual(
            [__import__("teka_brain.planning.metacog", fromlist=["x"]).sufficiency_from_sample_size(n)
             for n in (0, 3, 10, 50, 200)],
            ["insufficient", "insufficient", "marginal", "adequate", "strong"])

    def test_clarification_requests_structured(self):
        g = GoalGraph(now=lambda: 1000.0)
        g.add_goal(description="x", goal_id="g1", desired_state={"steps": ["a"]})   # بدون مهلت
        eng = PlanningEngine(g, now=lambda: 1000.0, resource_budgets={"cpu": 10})
        plan = self._plan(eng, "g1")
        val = eng.validate(plan)
        mc = PlanningMetacognition(now=lambda: 1000.0)
        rep = mc.assess(g.get("g1"), plan, None, val)
        self.assertTrue(rep.clarification_requests)
        self.assertTrue(all(hasattr(r, "field") and hasattr(r, "why")
                            for r in rep.clarification_requests))

    def test_infeasible_plan_abstains(self):
        g = GoalGraph(now=lambda: 1000.0)
        g.add_goal(description="x", goal_id="g1", desired_state={"steps": ["a"]},
                   resource_constraints={"cpu": 10.0})
        eng = PlanningEngine(g, now=lambda: 1000.0, resource_budgets={"cpu": 0.1})
        plan = self._plan(eng, "g1")
        val = eng.validate(plan)
        mc = PlanningMetacognition(now=lambda: 1000.0)
        rep = mc.assess(g.get("g1"), plan, None, val)
        self.assertEqual(rep.feasibility, "infeasible")
        self.assertTrue(rep.abstained)


class TestEndToEndPersistenceAndCompat(unittest.TestCase):
    """چرخهٔ کامل + ماندگاری JSON + سازگاری باقب."""

    def test_full_lifecycle_prediction_to_calibration(self):
        g = GoalGraph(now=lambda: 1000.0)
        g.add_goal(description="ops task", goal_id="g1",
                   desired_state={"steps": ["prepare", "run"]},
                   resource_constraints={"cpu": 1.0})
        eng = PlanningEngine(g, now=lambda: 1000.0, resource_budgets={"cpu": 10})
        cands = eng.generate_candidates("g1")
        vals = [eng.validate(c) for c in cands]
        pred = OutcomePredictor(now=lambda: 1000.0).from_evidence(
            "g1", cands[0].id, Evidence(successes=17, failures=3),
            utility_table={"success": 1.0, "failure": -0.5}, cost_estimate=0.5)
        de = DecisionEvaluator(now=lambda: 1000.0)
        rec = de.evaluate(g.get("g1"), [(c, pred if c.id == cands[0].id else None, v)
                                        for c, v in zip(cands, vals)])
        self.assertFalse(rec.abstained)
        led = ObservationLedger(now=lambda: 2000.0)
        led.record(cands[0].id, "g1", "success", step_id=cands[0].actions[0].id, verified=True)
        ct = CalibrationTracker(now=lambda: 3000.0)
        st = ct.ingest([(pred.prediction_id, pred.success_probability, True)])
        self.assertEqual(st.n_samples, 1)
        self.assertEqual(st.status, "uncalibrated")

    def test_json_persistence_roundtrip(self):
        g = GoalGraph(now=lambda: 1000.0)
        a = g.add_goal(description="a", goal_id="a", priority=0.5)
        blob = json.dumps(g.snapshot(), sort_keys=True, ensure_ascii=True)
        d = json.loads(blob)
        self.assertEqual(d["goals"][0]["id"], "a")
        # persisted deterministically
        blob2 = json.dumps(g.snapshot(), sort_keys=True, ensure_ascii=True)
        self.assertEqual(blob, blob2)

    def test_backward_compat_memory_and_arbitration_untouched(self):
        """TEK01.6 APIها باید دست‌نخورده کار کنند (بدون رگرسیون)."""
        store = MemoryStore(":memory:")
        xid, _ = store.store_experience(Experience(tag="compat", payload="payload-text"))
        self.assertIsNotNone(store.get_experience(xid))
        self.assertEqual(store.get_experience(xid).tag, "compat")
        from teka_brain.core.arbitration import ArbitrationEngine
        eng = ArbitrationEngine()
        self.assertIsNotNone(eng)

    def test_legacy_goal_manager_still_works(self):
        """GoalManager قدیمی باید همچنان کار کند (توافق سازگاری)."""
        from teka_brain.core.goals import GoalManager
        store = MemoryStore(":memory:")
        gm = GoalManager(store)
        gid = gm.create("legacy goal", priority=0.5)
        self.assertTrue(gid)
        gm.update_progress(gid, 1.0)
        self.assertEqual(store.get_goals(status="active")[0]["progress"], 1.0)


if __name__ == "__main__":
    unittest.main()
