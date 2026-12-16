"""فراشناخت برنامه‌ریزی و انصراف (Metacognition & Abstention) — TEK01.7 فاز ۸.

مرز J معماری (docs/tek01.7/ARCHITECTURE.md).

قراردادها:
- گزارش کفایت شواهد: کافی/ناقص/بحرانی + محاسبه‌پذیر و مستند
- امکان‌سنجی: همهٔ محدودیت‌ها برآورده؟ پیش‌شرط‌ها؟ منابع؟ مهلت؟
- فهرست فرض‌های نامطمئن و اطلاعات مفقود
- درخواست شفاف‌سازی (clarification request) صریح و ساختاریافته
- انصراف (abstention) نتیجهٔ معتبر است، نه شکست:
  «I cannot reliably evaluate this plan under the current policy and
  available evidence» — این جمله قراردادی است و در خروجی می‌آید
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from teka_brain.planning.engine import PlanCandidate, ValidationResult
from teka_brain.planning.prediction import OutcomePrediction

METACOG_VERSION = "tek01.7-metacog-v1"

ABSTENTION_PHRASE = ("I cannot reliably evaluate this plan under the current "
                     "policy and available evidence — abstaining is the honest outcome.")

SUFFICIENCY_LEVELS = ("insufficient", "marginal", "adequate", "strong")


class MetacogError(RuntimeError):
    """خطای کنترل‌شدهٔ فراشناخت."""


@dataclass
class ClarificationRequest:
    """درخواست شفاف‌سازی ساختاریافته."""

    field: str                    # کدام اطلاعات لازم است
    why: str                      # چرا بدون آن نمی‌توان ارزیابی کرد
    blocking: bool = True         # آیا مانع تصمیم است

    def to_dict(self) -> Dict[str, Any]:
        return {"field": self.field, "why": self.why, "blocking": self.blocking}


@dataclass
class SufficiencyReport:
    """گزارش کفایت + امکان‌سنجی + انصراف."""

    goal_id: str
    plan_id: Optional[str]
    evidence_sufficiency: str                # one of SUFFICIENCY_LEVELS
    feasibility: str                         # feasible | infeasible | unknown
    uncertain_assumptions: List[str]
    missing_information: List[str]
    clarification_requests: List[ClarificationRequest]
    abstained: bool
    abstention_phrase: Optional[str]
    reasons: List[str]
    version: str = METACOG_VERSION
    created_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"goal_id": self.goal_id, "plan_id": self.plan_id,
                "evidence_sufficiency": self.evidence_sufficiency,
                "feasibility": self.feasibility,
                "uncertain_assumptions": self.uncertain_assumptions,
                "missing_information": self.missing_information,
                "clarification_requests": [c.to_dict() for c in self.clarification_requests],
                "abstained": self.abstained,
                "abstention_phrase": self.abstention_phrase,
                "reasons": self.reasons,
                "version": self.version,
                "created_at": float(self.created_at)}


def sufficiency_from_sample_size(n: int) -> str:
    """آستانه‌های مستند — همان سلسله‌مراتب prediction module."""
    if n == 0:
        return "insufficient"
    if n < 5:
        return "insufficient"
    if n < 30:
        return "marginal"
    if n < 100:
        return "adequate"
    return "strong"


class PlanningMetacognition:
    """تولید گزارش کفایت برای یک کاندید و تصمیم انصراف."""

    def __init__(self, *, now: Optional[Any] = None) -> None:
        self._now = now or (lambda: 0.0)

    def assess(self, goal: Any, plan: PlanCandidate,
               prediction: Optional[OutcomePrediction],
               validation: Optional[ValidationResult]) -> SufficiencyReport:
        reasons: List[str] = []
        n = prediction.sample_size if prediction is not None else 0
        suff = sufficiency_from_sample_size(n)
        reasons.append("sample_size=%d ⇒ sufficiency=%s" % (n, suff))
        # امکان‌سنجی
        if validation is None:
            feas = "unknown"
            reasons.append("plan not validated ⇒ feasibility unknown")
        elif any(i.severity == "reject" for i in validation.issues):
            feas = "infeasible"
            reasons.append("%d rejection issues" % sum(1 for i in validation.issues
                                                       if i.severity == "reject"))
        else:
            feas = "feasible"
        # فرض‌های نامطمئن
        assumptions: List[str] = []
        if prediction is not None and prediction.calibration_status == "uncalibrated":
            assumptions.append(
                "prediction uses uncalibrated scoring — treated as unvalidated, not probability")
        if prediction is None:
            assumptions.append("no outcome prediction exists for this plan")
        if any(a.external_effect for a in plan.actions):
            assumptions.append("plan includes external-effect actions whose real-world behavior is assumed, not verified")
        # اطلاعات مفقود + درخواست شفاف‌سازی
        missing: List[str] = []
        requests: List[ClarificationRequest] = []
        if goal is not None and getattr(goal, "deadline", None) is None:
            missing.append("goal deadline (affects temporal feasibility)")
            requests.append(ClarificationRequest("deadline",
                                                 "without a deadline temporal feasibility is unknown",
                                                 blocking=False))
        if n < 5:
            missing.append("at least 5 verified outcome observations for a point estimate")
            requests.append(ClarificationRequest(
                "outcome_history",
                "point estimates are withheld below 5 observations (anti-fabrication contract)",
                blocking=True))
        for issue in (validation.issues if validation else []):
            if issue.severity == "reject" and issue.constraint_class == "resource":
                missing.append("larger resource budget or a leaner plan")
                requests.append(ClarificationRequest(
                    "resource_budget",
                    "plan exceeds documented budget: " + issue.reason, blocking=True))
        # انصراف؟
        abstain = (feas == "infeasible") or (suff == "insufficient" and n == 0) or \
                  (prediction is not None and prediction.success_probability is None
                   and n < MIN_OBS)
        phrase = ABSTENTION_PHRASE if abstain else None
        if abstain:
            reasons.append("abstention conditions met — recorded as a valid outcome")
        return SufficiencyReport(
            goal_id=getattr(goal, "id", "unknown"),
            plan_id=plan.id, evidence_sufficiency=suff, feasibility=feas,
            uncertain_assumptions=assumptions, missing_information=missing,
            clarification_requests=requests, abstained=abstain,
            abstention_phrase=phrase, reasons=reasons,
            created_at=float(self._now()))


MIN_OBS = 1  # با n=0 و بدون هیچ پیش‌بینی عددی ⇒ انصراف
