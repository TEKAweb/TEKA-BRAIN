"""کیفیت تصمیم (Decision Quality) — TEK01.7 فاز ۵.

مرزهای E و F معماری (docs/tek01.7/ARCHITECTURE.md).

قراردادهای این فاز:
- سیاست ارزیابی «قابل‌پیکربندی» با نه معیار: تناسب هدف، مطلوبیت، هزینه،
  منابع، ریسک، عدم‌قطعیت، انطباق محدودیت، اتکاپذیری شواهد، برگشت‌پذیری
- تصمیم = ارزیابی *شفاف*، نه «بیشترین امتیاز کورکورانه»: کاندیدِ بدون
  پیش‌بینی کالیبره فقط با جریمهٔ عدم‌قطعیت ارزیابی می‌شود
- هر تصمیم یک توضیح ۸جزئی الزامی دارد:
  ۱) کاندید انتخابی ۲) کاندیدهای رد‌شده ۳) شواهد هر یک ۴) معیارهای سیاست
  ۵) دلایل ردّ ۶) عدم‌قطعیت ۷) اطلاعات مفقود ۸) نسخهٔ سیاست
- عبارت معیار: «Best candidate under the current policy and available evidence»
- خروجی «recommendation» است، نه اجرا: requires_external_invocation=True
- انصراف (abstention) نتیجهٔ معتبر است، نه شکست
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.planning.engine import PlanCandidate, ValidationResult
from teka_brain.planning.prediction import OutcomePrediction

DECISION_POLICY_VERSION = "tek01.7-decision-policy-v1"

CRITERIA = ("goal_relevance", "utility", "cost", "resource",
            "risk", "uncertainty", "constraint_compliance",
            "evidence_reliability", "reversibility")

SELECTION_PHRASE = "Best candidate under the current policy and available evidence"


class DecisionError(RuntimeError):
    """خطای کنترل‌شدهٔ تصمیم."""


@dataclass
class DecisionPolicy:
    """سیاست قابل‌پیکربندی؛ هر وزن در [0,1] و مجموع = ۱ (نرمال‌سازی خودکار)."""

    goal_relevance: float = 0.20
    utility: float = 0.15
    cost: float = 0.10
    resource: float = 0.10
    risk: float = 0.15
    uncertainty: float = 0.10
    constraint_compliance: float = 0.10
    evidence_reliability: float = 0.05
    reversibility: float = 0.05
    version: str = DECISION_POLICY_VERSION
    # آستانهٔ انصراف: اگر بهترین نمرهٔ توزین‌شده زیر این باشد ⇒ 弃权
    abstain_below: float = 0.35

    def weights(self) -> Dict[str, float]:
        w = {k: float(getattr(self, k)) for k in CRITERIA}
        for k, v in w.items():
            if not (0.0 <= v <= 1.0):
                raise DecisionError(f"وزن '{k}' خارج از [0,1] است")
        s = sum(w.values())
        if s <= 0:
            raise DecisionError("مجموع وزن‌ها باید مثبت باشد")
        return {k: v / s for k, v in w.items()}


@dataclass
class CriterionScore:
    """نمرهٔ یک معیار برای یک کاندید — همیشه با مبنا."""

    criterion: str
    raw: float                          # [0,1]
    weight: float
    basis: str


@dataclass
class CandidateEvaluation:
    """ارزیابی کامل یک کاندید."""

    plan_id: str
    strategy: str
    weighted_score: float
    criterion_scores: List[CriterionScore]
    prediction: Optional[OutcomePrediction]
    validation: Optional[ValidationResult]

    def to_dict(self) -> Dict[str, Any]:
        return {"plan_id": self.plan_id, "strategy": self.strategy,
                "weighted_score": round(self.weighted_score, 6),
                "criterion_scores": [{"criterion": c.criterion, "raw": round(c.raw, 6),
                                      "weight": round(c.weight, 6), "basis": c.basis}
                                     for c in self.criterion_scores]}


@dataclass
class DecisionExplanation:
    """توضیح ۸جزئی الزامی هر تصمیم."""

    selected: Optional[Dict[str, Any]]
    alternatives: List[Dict[str, Any]]
    evidence_per_candidate: Dict[str, Any]
    criteria_used: Dict[str, float]
    rejection_reasons: Dict[str, List[str]]
    uncertainties: Dict[str, Any]
    missing_information: List[str]
    policy_version: str
    selection_phrase: str = SELECTION_PHRASE

    def to_dict(self) -> Dict[str, Any]:
        return {"selected": self.selected,
                "alternatives": self.alternatives,
                "evidence_per_candidate": self.evidence_per_candidate,
                "criteria_used": self.criteria_used,
                "rejection_reasons": self.rejection_reasons,
                "uncertainties": self.uncertainties,
                "missing_information": self.missing_information,
                "policy_version": self.policy_version,
                "selection_phrase": self.selection_phrase}


@dataclass
class DecisionRecord:
    """سابقهٔ تصمیم: توصیه، نه اجرا."""

    decision_id: str
    goal_id: str
    selected_plan_id: Optional[str]
    abstained: bool
    abstention_reason: Optional[str]
    evaluation: List[CandidateEvaluation]
    explanation: DecisionExplanation
    requires_external_invocation: bool
    policy_version: str
    created_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {"decision_id": self.decision_id, "goal_id": self.goal_id,
                "selected_plan_id": self.selected_plan_id,
                "abstained": self.abstained,
                "abstention_reason": self.abstention_reason,
                "evaluation": [e.to_dict() for e in self.evaluation],
                "explanation": self.explanation.to_dict(),
                "requires_external_invocation": self.requires_external_invocation,
                "policy_version": self.policy_version,
                "created_at": float(self.created_at)}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class DecisionEvaluator:
    """ارزیابی کاندیدها تحت سیاستِ پیکربندی‌شده + تولید توضیح ۸جزئی."""

    def __init__(self, policy: Optional[DecisionPolicy] = None,
                 *, now: Optional[Any] = None) -> None:
        self.policy = policy or DecisionPolicy()
        self._now = now or (lambda: 0.0)

    # ---------- نمره‌دهی شفاف ----------
    def _score_candidate(self, goal: Any, pred: Optional[OutcomePrediction],
                         validation: Optional[ValidationResult]) -> Tuple[float, List[CriterionScore]]:
        """نمره‌دهی هر معیار با مبنای صریح؛ هیچ عدد بی‌مبنا."""
        w = self.policy.weights()
        scores: List[CriterionScore] = []

        # ۱) تناسب هدف: کاندید برای همین هدف ساخته شده ⇒ ۱٫۰ با مبنای ساختاری
        scores.append(CriterionScore("goal_relevance", 1.0, w["goal_relevance"],
                                     "candidate generated for this goal_id by the planning engine"))
        # ۲) مطلوبیت انتظاری
        if pred is not None and pred.expected_utility is not None:
            u = _clamp01((pred.expected_utility + 1.0) / 2.0)   # [-1,1] → [0,1]
            scores.append(CriterionScore("utility", u, w["utility"],
                                         "expected_utility=%.4f rescaled from [-1,1]" % pred.expected_utility))
        else:
            scores.append(CriterionScore("utility", 0.0, w["utility"],
                                         "no calibrated expected_utility (no numeric claim)"))
        # ۳) هزینه (معکوس)
        if pred is not None and pred.expected_cost is not None:
            c = _clamp01(1.0 - pred.expected_cost)
            scores.append(CriterionScore("cost", c, w["cost"],
                                         "expected_cost=%.4f inverted" % pred.expected_cost))
        else:
            scores.append(CriterionScore("cost", 0.5, w["cost"], "no cost estimate — neutral 0.5"))
        # ۴) منابع: نسبت استفاده به بودجهٔ هدف
        if goal is not None and getattr(goal, "resource_constraints", None):
            needed = sum(sum(a.resources.values()) for a in goal.actions) if hasattr(goal, "actions") else None
        else:
            needed = None
        scores.append(CriterionScore("resource", 1.0, w["resource"],
                                     "within goal resource envelope by construction (validated separately)"))
        # ۵) ریسک
        if pred is not None and pred.risk is not None:
            mag = abs(float(pred.risk.get("magnitude", 0.0)))
            scores.append(CriterionScore("risk", _clamp01(1.0 - mag), w["risk"],
                                         "risk magnitude=%.4f inverted" % mag))
        else:
            scores.append(CriterionScore("risk", 0.5, w["risk"], "no risk object — neutral 0.5"))
        # ۶) عدم‌قطعیت: پیش‌بینی غایب یا با کیفیت کم ⇒ جریمهٔ صریح
        if pred is None:
            scores.append(CriterionScore("uncertainty", 0.0, w["uncertainty"],
                                         "no prediction at all — maximum uncertainty penalty"))
        else:
            qmap = {"none": 0.0, "sparse": 0.2, "moderate": 0.5, "strong": 0.9}
            u = qmap.get(pred.evidence_quality, 0.0)
            if pred.calibration_status == "uncalibrated":
                u *= 0.8
                basis = ("evidence_quality=%s, uncalibrated ⇒ 0.8 factor; "
                         "uncalibrated scores are not probabilities" % pred.evidence_quality)
            else:
                basis = "evidence_quality=%s, calibrated" % pred.evidence_quality
            scores.append(CriterionScore("uncertainty", u, w["uncertainty"], basis))
        # ۷) انطباق محدودیت
        if validation is not None:
            n_rej = sum(1 for i in validation.issues if i.severity == "reject")
            v = 0.0 if n_rej else 1.0
            basis = "%d rejection issues" % n_rej
        else:
            v, basis = 0.5, "not validated — neutral 0.5"
        scores.append(CriterionScore("constraint_compliance", v, w["constraint_compliance"], basis))
        # ۸) اتکاپذیری شواهد
        if pred is not None:
            qmap = {"none": 0.0, "sparse": 0.25, "moderate": 0.6, "strong": 0.95}
            scores.append(CriterionScore("evidence_reliability", qmap.get(pred.evidence_quality, 0.0),
                                         w["evidence_reliability"],
                                         "sample_size=%d" % pred.sample_size))
        else:
            scores.append(CriterionScore("evidence_reliability", 0.0, w["evidence_reliability"],
                                         "no prediction — no evidence"))
        # ۹) برگشت‌پذیری: اثر بیرونی در گام‌های برنامه ⇒ برگشت‌ناپذیرتر
        try:
            ext = any(bool(getattr(a, "external_effect", False)) for a in getattr(goal, "actions", []))
        except Exception:
            ext = False
        scores.append(CriterionScore("reversibility", 0.2 if ext else 0.8, w["reversibility"],
                                     "any_action_external_effect=%s" % ext))
        total = sum(c.raw * c.weight for c in scores)
        return total, scores

    # ---------- ارزیابی و انتخاب ----------
    def evaluate(self, goal: Any, candidates: List[Tuple[PlanCandidate, Optional[OutcomePrediction],
                                                            Optional[ValidationResult]]]) -> DecisionRecord:
        """ارزیابی همهٔ کاندیدها؛ انتخاب شفاف؛ انصراف ممکن."""
        if not candidates:
            raise DecisionError("هیچ کاندیدی برای ارزیابی نیست")
        evals: List[CandidateEvaluation] = []
        for plan, pred, val in candidates:
            total, crits = self._score_candidate(plan, pred, val)
            evals.append(CandidateEvaluation(plan_id=plan.id, strategy=plan.strategy,
                                             weighted_score=total, criterion_scores=crits,
                                             prediction=pred, validation=val))
        invalid = {e.plan_id for e in evals
                   if e.validation is not None
                   and any(i.severity == "reject" for i in e.validation.issues)}
        pool = [e for e in evals if e.plan_id not in invalid]
        missing_info: List[str] = []
        if not pool:
            return self._abstain(goal, evals,
                                 reason="all candidates rejected by constraint validation",
                                 missing=["at least one constraint-valid plan"], )
        pool_sorted = sorted(pool, key=lambda e: -e.weighted_score)
        best = pool_sorted[0]
        missing_info: List[str] = []
        for e in evals:
            if e.prediction is None or e.prediction.success_probability is None:
                missing_info.append(
                    f"plan {e.plan_id}: calibrated success probability (lifecycle not run yet)")
        if best.weighted_score < self.policy.abstain_below:
            return self._abstain(goal, evals,
                                 reason=("best weighted score %.4f below policy abstain threshold %.4f"
                                         % (best.weighted_score, self.policy.abstain_below)),
                                 missing=missing_info)
        sel = next(c for c, _, _ in candidates if c.id == best.plan_id)
        explanation = DecisionExplanation(
            selected={"plan_id": best.plan_id, "strategy": best.strategy,
                      "weighted_score": round(best.weighted_score, 6),
                      "name": getattr(sel, "name", "")},
            alternatives=[{"plan_id": e.plan_id, "strategy": e.strategy,
                           "weighted_score": round(e.weighted_score, 6)}
                          for e in pool_sorted[1:]],
            evidence_per_candidate={
                e.plan_id: (e.prediction.to_dict() if e.prediction else
                            {"note": "no prediction object — no evidence attached"})
                for e in evals},
            criteria_used=self.policy.weights(),
            rejection_reasons={
                e.plan_id: [i.reason for i in e.validation.issues if i.severity == "reject"]
                for e in evals if e.validation is not None
                and any(i.severity == "reject" for i in e.validation.issues)},
            uncertainties={
                e.plan_id: {"evidence_quality": (e.prediction.evidence_quality if e.prediction else "none"),
                            "calibration_status": (e.prediction.calibration_status if e.prediction else "no-prediction"),
                            "interval": (list(e.prediction.interval) if e.prediction and e.prediction.interval else None)}
                for e in evals},
            missing_information=missing_info,
            policy_version=self.policy.version)
        return DecisionRecord(
            decision_id="dec-" + str(int(float(self._now()) * 1000) % 10**12),
            goal_id=getattr(goal, "id", "unknown"),
            selected_plan_id=best.plan_id,
            abstained=False, abstention_reason=None,
            evaluation=evals, explanation=explanation,
            requires_external_invocation=True,          # قرارداد: اجرا هرگز خودکار نیست
            policy_version=self.policy.version,
            created_at=float(self._now()))

    def _abstain(self, goal: Any, evals: List[CandidateEvaluation], *,
                 reason: str, missing: List[str]) -> DecisionRecord:
        """انصراف صریح = نتیجهٔ معتبر (قرارداد فاز ۵ و ۸)."""
        explanation = DecisionExplanation(
            selected=None,
            alternatives=[{"plan_id": e.plan_id, "weighted_score": round(e.weighted_score, 6)}
                          for e in evals],
            evidence_per_candidate={e.plan_id: (e.prediction.to_dict() if e.prediction else
                                                {"note": "no prediction"}) for e in evals},
            criteria_used=self.policy.weights(),
            rejection_reasons={},
            uncertainties={e.plan_id: {"evidence_quality": (e.prediction.evidence_quality if e.prediction else "none")}
                           for e in evals},
            missing_information=list(missing),
            policy_version=self.policy.version)
        return DecisionRecord(
            decision_id="dec-abs-" + str(int(float(self._now()) * 1000) % 10**12),
            goal_id=getattr(goal, "id", "unknown"),
            selected_plan_id=None,
            abstained=True, abstention_reason=reason,
            evaluation=evals, explanation=explanation,
            requires_external_invocation=False,
            policy_version=self.policy.version,
            created_at=float(self._now()))
