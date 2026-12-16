"""پیش‌بینی نتیجه (Outcome Prediction) — TEK01.7 فاز ۴.

مرز D معماری (docs/tek01.7/ARCHITECTURE.md).

قراردادهای غیرقابل‌مذاکرهٔ این فاز:
- تفکیک صریح و دائمی: احتمال موفقیت / مطلوبیت انتظاری / هزینهٔ انتظاری /
  ریسک / عدم‌قطعیت / کیفیت شواهد — هیچ‌کدام به دیگری «فشرده» نمی‌شود
- هر پیش‌بینی شامل: هدف، روش، شواهد، حجم نمونه، نسخهٔ مدل، وضعیت کالیبراسیون،
  مُهر زمانی
- تا پیش از شواهد کافی، وضعیت «uncalibrated» الزامی است
- ممنوعیت دقت ساختگی: اگر داده نمی‌تواند ۶۰٪ و ۷۰٪ را تفکیک کند،
  ما هم ادعای تفکیک نمی‌کنیم (گِرِینولاریتی نمونه‌آگاه)
- روش‌های مجاز: فرکانس تجربی، به‌روزرسانی بیزی با پیشینِ مستند
  (Beta–binomial)، فاصلهٔ اطمینان (Wilson) — و همین‌ها
- عدم‌قطعیت شناختی (epistemic) از واریانس مشاهده (aleatory) جدا می‌شود
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PREDICTION_VERSION = "tek01.7-prediction-v1"
# حداقل نمونه برای انتشار عدد نقطه‌ای (کمتر ⇒ عدد ممنوع، فقط بازه/ابstinence)
MIN_SAMPLES_FOR_POINT_ESTIMATE = 5
# گِرِینولاریتی: زیر این نمونه، گزارش فقط روی شبکهٔ ۱۰٪ مجاز است
COARSE_GRAIN_SAMPLES = 30


class PredictionError(RuntimeError):
    """خطای کنترل‌شدهٔ پیش‌بینی."""


@dataclass
class Evidence:
    """شواهد مشاهده‌شده (هیچ عدد بدون منبعش پذیرفته نمی‌شود)."""

    successes: int
    failures: int
    source_refs: List[str] = field(default_factory=list)
    window: Optional[str] = None        # بازهٔ زمانی شواهد؛ None = همه

    @property
    def n(self) -> int:
        return int(self.successes) + int(self.failures)

    def to_dict(self) -> Dict[str, Any]:
        return {"successes": int(self.successes), "failures": int(self.failures),
                "n": self.n, "source_refs": list(self.source_refs), "window": self.window}


@dataclass
class OutcomePrediction:
    """پیش‌بینی نتیجه با تفکیک کامل کمیّت‌ها و provenance کامل."""

    goal_id: str
    plan_id: str
    # --- کمیّت‌های تفکیک‌شده ---
    success_probability: Optional[float]      # None ⇒ عددی ادعا نشده
    expected_utility: Optional[float]         # فقط وقتی probability و utility جدول موجود
    expected_cost: Optional[float]
    risk: Optional[Dict[str, Any]]            # {"type":..., "magnitude":...}
    epistemic_uncertainty: Optional[float]    # کاهش‌پذیر با داده
    aleatory_uncertainty: Optional[float]     # واریانس ذاتی مشاهده
    evidence_quality: str                     # none | sparse | moderate | strong
    # --- provenance الزامی ---
    method: str                               # frequency | beta_binomial | prior_only
    evidence: Optional[Evidence]
    sample_size: int
    version: str = PREDICTION_VERSION
    calibration_status: str = "uncalibrated"  # تا اثبات کالیبراسیون همین می‌ماند
    interval: Optional[Tuple[float, float]] = None
    granularity_note: Optional[str] = None
    created_at: float = 0.0
    prediction_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_id": self.prediction_id, "goal_id": self.goal_id,
            "plan_id": self.plan_id,
            "success_probability": self.success_probability,
            "expected_utility": self.expected_utility,
            "expected_cost": self.expected_cost,
            "risk": self.risk,
            "epistemic_uncertainty": self.epistemic_uncertainty,
            "aleatory_uncertainty": self.aleatory_uncertainty,
            "evidence_quality": self.evidence_quality,
            "method": self.method,
            "evidence": self.evidence.to_dict() if self.evidence else None,
            "sample_size": int(self.sample_size),
            "version": self.version,
            "calibration_status": self.calibration_status,
            "interval": list(self.interval) if self.interval else None,
            "granularity_note": self.granularity_note,
            "created_at": float(self.created_at),
        }


def _quality_label(n: int) -> str:
    if n == 0:
        return "none"
    if n < MIN_SAMPLES_FOR_POINT_ESTIMATE:
        return "sparse"
    if n < COARSE_GRAIN_SAMPLES:
        return "moderate"
    return "strong"


def _granularity_note(n: int) -> Optional[str]:
    """سیاست صداقت عددی: نمونهٔ کم ⇒ شبکهٔ درشت‌تر یا سکوت عددی."""
    if n == 0:
        return "no observations — numeric probability withheld entirely"
    if n < MIN_SAMPLES_FOR_POINT_ESTIMATE:
        return None
    if n < COARSE_GRAIN_SAMPLES:
        return ("sample size %d < %d: probability reported on a 0.10 grid "
                "(finer precision would be fabricated)" % (n, COARSE_GRAIN_SAMPLES))
    return None


def _coarse(p: float) -> float:
    return round(round(p / 0.10) * 0.10, 2)


def _wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """فاصلهٔ اطمینان Wilson برای نسبت — فرمول مستند و قطعی."""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


class OutcomePredictor:
    """تولید پیش‌بینی از شواهد؛ هیچ عددی بدون شواهد یا پیشینِ مستند."""

    def __init__(self, *, prior_alpha: float = 1.0, prior_beta: float = 1.0,
                 prior_documentation: str = "Beta(1,1) uniform — deliberately weak, documented",
                 now: Optional[Any] = None) -> None:
        if prior_alpha <= 0 or prior_beta <= 0:
            raise PredictionError("پارامترهای پیشین باید مثبت باشند")
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.prior_documentation = prior_documentation
        self._now = now or (lambda: 0.0)

    # ---------- روش‌ها ----------
    def from_evidence(self, goal_id: str, plan_id: str, ev: Evidence, *,
                      utility_table: Optional[Dict[str, float]] = None,
                      cost_estimate: Optional[float] = None) -> OutcomePrediction:
        """مسیر اصلی: فرکانس تجربی + بیزی مستند + Wilson؛ با ممنوعیت دقت ساختگی."""
        ts = float(self._now())
        n = ev.n
        quality = _quality_label(n)
        p: Optional[float] = None
        interval: Optional[Tuple[float, float]] = None
        note = _granularity_note(n)
        method = "frequency"
        if n == 0:
            method = "prior_only"
            interval = (0.0, 1.0)              # فقط بازه؛ نقطه‌ای ممنوع
        elif n < MIN_SAMPLES_FOR_POINT_ESTIMATE:
            method = "beta_binomial"
            interval = _wilson_interval(int(ev.successes), n)
        else:
            # ترکیب فرکانس با پیشین مستند (پس‌توزیع Beta میانگین)
            method = "beta_binomial"
            post = (ev.successes + self.prior_alpha) / (n + self.prior_alpha + self.prior_beta)
            p = _coarse(post) if note else round(post, 4)
            interval = _wilson_interval(int(ev.successes), n)
        epistemic = None
        aleatory = None
        if n > 1:
            phat = ev.successes / n
            aleatory = round(phat * (1 - phat), 6)          # واریانس برنولی مشاهده
            epistemic = round(1.0 / (n + self.prior_alpha + self.prior_beta), 6)  # کاهش‌پذیر
        eu: Optional[float] = None
        if p is not None and utility_table:
            eu = round(p * float(utility_table.get("success", 0.0))
                       + (1 - p) * float(utility_table.get("failure", 0.0)), 4)
        risk = None
        if cost_estimate is not None:
            risk = {"type": "cost_of_failure",
                    "magnitude": round(float(cost_estimate) * (1.0 - (p if p is not None else 0.5)), 6),
                    "basis": ("documented cost x (1-p)" if p is not None
                              else "documented cost x 0.5 (no calibrated p — explicit placeholder NOT a probability)")}
        return OutcomePrediction(
            goal_id=goal_id, plan_id=plan_id,
            success_probability=p,
            expected_utility=eu,
            expected_cost=(round(float(cost_estimate), 6) if cost_estimate is not None else None),
            risk=risk,
            epistemic_uncertainty=epistemic,
            aleatory_uncertainty=aleatory,
            evidence_quality=quality,
            method=method,
            evidence=ev,
            sample_size=n,
            calibration_status="uncalibrated",   # تا فاز ۷ کالیبره نمی‌شود
            interval=interval,
            granularity_note=note,
            created_at=ts,
            prediction_id=f"pred-{uuid.uuid4().hex[:10]}")

    def from_documented_prior(self, goal_id: str, plan_id: str, *,
                              prior_name: str, prior_success_rate: float,
                              prior_sample_size: int,
                              source_ref: str) -> OutcomePrediction:
        """پیش‌بینی فقط از پیشینِ مستند (منبع بیرونی ثبت‌شده) — هرگز از هوا."""
        if not (0.0 <= prior_success_rate <= 1.0) or prior_sample_size <= 0:
            raise PredictionError("پیشین مستند نامعتبر است")
        pseudo = int(prior_sample_size)
        ev = Evidence(successes=int(round(prior_success_rate * pseudo)), failures=pseudo - int(round(prior_success_rate * pseudo)),
                      source_refs=[source_ref], window="documented prior")
        pred = self.from_evidence(goal_id, plan_id, ev)
        pred.method = "documented_prior:" + prior_name
        pred.provenance_note = {  # type: ignore[attr-defined]
            "prior_name": prior_name, "source_ref": source_ref,
            "prior_sample_size": pseudo}
        return pred

    # ---------- معنای عدد ----------
    @staticmethod
    def interpret(pred: OutcomePrediction) -> str:
        """تفسیر صادقانه؛ هرگز عدد uncalibrated را احتمال واقعی نمی‌نامیم."""
        if pred.success_probability is None:
            return ("No numeric success probability is claimed: evidence is "
                    f"'{pred.evidence_quality}' (n={pred.sample_size}). "
                    "This is an explicit abstention, not a hidden estimate.")
        base = (f"Point estimate {pred.success_probability:.2f} from {pred.method} "
                f"(n={pred.sample_size}, quality={pred.evidence_quality})")
        if pred.interval:
            base += f", {95:.0f}% interval [{pred.interval[0]:.2f}, {pred.interval[1]:.2f}]"
        base += ". Calibration status: " + pred.calibration_status
        if pred.calibration_status == "uncalibrated":
            base += " — treat as an unvalidated score, NOT a probability."
        if pred.granularity_note:
            base += " " + pred.granularity_note
        return base
