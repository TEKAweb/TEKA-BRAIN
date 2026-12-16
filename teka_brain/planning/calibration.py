"""کالیبراسیون پیش‌بینی (Prediction Calibration) — TEK01.7 فاز ۷ (بخش H).

قراردادها:
- Brier score و log loss (proper scoring rules) با فرمول مستند
- ECE با binning ثابت و مستند (۱۰ bin مساوی — قابل بازتولید)
- دادهٔ reliability diagram (bins با count و میانگین پیش‌بینی/واقعیت)
- تاریخچهٔ کالیبراسیون «نسخه‌بندی‌شده»: وضعیت قبلی همیشه برای ممیزی محفوظ است
- نمونهٔ کم ⇒ هیچ ادعای «بهبود»؛ حداقل نمونه برای تغییر وضعیت کالیبراسیون: ۳۰
- فقط نتایج باینری راستی‌آزمایی‌شده و غیرتکراری وارد می‌شوند
  (دفتر مشاهده تکراری‌ها را رد می‌کند؛ اینجا هم دوباره چک می‌شود)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

CALIBRATION_VERSION = "tek01.7-calibration-v1"
N_BINS = 10                                  # binning ثابت و مستند
MIN_SAMPLES_FOR_CALIBRATED = 30              # زیر این ⇒ uncalibrated می‌ماند
MIN_SAMPLES_FOR_IMPROVEMENT_CLAIM = 30       # زیر این ⇒ ادعای بهبود ممنوع


class CalibrationError(RuntimeError):
    """خطای کنترل‌شدهٔ کالیبراسیون."""


@dataclass
class CalibrationSample:
    """جفت (پیش‌بینی، واقعیت) — فقط از نتایج verified."""

    prediction_id: str
    probability_claimed: Optional[float]     # None ⇒ در کالیبراسیون عددی وارد نمی‌شود
    observed_success: Optional[bool]         # None برای delayed/missing/invalid
    sample_weight: float = 1.0


@dataclass
class CalibrationState:
    """وضعیت کالیبراسیون نسخه‌بندی‌شده."""

    version_id: str
    computed_at: float
    n_samples: int
    brier: Optional[float]
    log_loss: Optional[float]
    ece: Optional[float]
    reliability_bins: List[Dict[str, Any]]
    status: str                              # uncalibrated | calibrated
    source: str                              # توضیح دادهٔ ورودی
    previous_version_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"version_id": self.version_id, "computed_at": float(self.computed_at),
                "n_samples": int(self.n_samples),
                "brier": self.brier, "log_loss": self.log_loss, "ece": self.ece,
                "reliability_bins": self.reliability_bins, "status": self.status,
                "source": self.source, "previous_version_id": self.previous_version_id}


def brier_score(pairs: List[Tuple[float, bool]]) -> float:
    """Brier = mean((p - y)^2) — proper scoring rule."""
    if not pairs:
        raise CalibrationError("نمونه‌ای برای Brier نیست")
    return round(sum((p - (1.0 if y else 0.0)) ** 2 for p, y in pairs) / len(pairs), 6)


def log_loss(pairs: List[Tuple[float, bool]], eps: float = 1e-12) -> float:
    """Log loss = -mean(y·ln p + (1-y)·ln(1-p)) با کلیپ epsilon."""
    if not pairs:
        raise CalibrationError("نمونه‌ای برای log loss نیست")
    total = 0.0
    for p, y in pairs:
        pc = min(max(p, eps), 1.0 - eps)
        total += -((1.0 if y else 0.0) * math.log(pc)
                   + (0.0 if y else 1.0) * math.log(1.0 - pc))
    return round(total / len(pairs), 6)


def reliability_bins(pairs: List[Tuple[float, bool]], n_bins: int = N_BINS) -> List[Dict[str, Any]]:
    """binning ثابت: مرزها i/n_bins؛ خروجی قطعی و مستند."""
    out: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [(p, y) for p, y in pairs if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        out.append({
            "bin_index": b, "lower": lo, "upper": hi,
            "count": len(bucket),
            "mean_predicted": (round(sum(p for p, _ in bucket) / len(bucket), 6) if bucket else None),
            "observed_frequency": (round(sum(1 for _, y in bucket if y) / len(bucket), 6) if bucket else None),
        })
    return out


def expected_calibration_error(pairs: List[Tuple[float, bool]], n_bins: int = N_BINS) -> float:
    """ECE = Σ (n_b/N) · |acc_b − conf_b| — با همان binning مستند."""
    if not pairs:
        raise CalibrationError("نمونه‌ای برای ECE نیست")
    bins = reliability_bins(pairs, n_bins)
    n = len(pairs)
    ece = 0.0
    for b in bins:
        if b["count"] == 0:
            continue
        conf = b["mean_predicted"]
        acc = b["observed_frequency"]
        ece += (b["count"] / n) * abs(acc - conf)
    return round(ece, 6)


class CalibrationTracker:
    """ردیاب کالیبراسیون با تاریخچهٔ نسخه‌بندی‌شده (وضعیت قبلی برای ممیزی)."""

    def __init__(self, *, now: Optional[Any] = None) -> None:
        self._history: List[CalibrationState] = []
        self._seen_prediction_ids: set = set()     # محافظت دوم از تکرار
        self._now = now or (lambda: 0.0)

    def ingest(self, pairs: List[Tuple[str, Optional[float], Optional[bool]]], *,
               source: str = "observation ledger") -> Optional[CalibrationState]:
        """ورودی: (prediction_id, p_claimed, observed_success).

        قواعد سخت‌گیرانه:
        - بدون p عددی ⇒ نمونه وارد محاسبهٔ عددی نمی‌شود
        - بدون observed (delayed/missing) ⇒ وارد نمی‌شود
        - prediction_id تکراری ⇒ وارد نمی‌شود (double-count ممنوع)
        """
        clean: List[Tuple[float, bool]] = []
        for pid, p, y in pairs:
            if pid in self._seen_prediction_ids:
                continue
            self._seen_prediction_ids.add(pid)
            if p is None or y is None:
                continue
            if not (0.0 <= p <= 1.0):
                raise CalibrationError(f"احتمال خارج از [0,1] برای {pid}")
            clean.append((float(p), bool(y)))
        if not clean:
            return None
        n = len(clean)
        state = CalibrationState(
            version_id="cal-" + str(len(self._history) + 1),
            computed_at=float(self._now()), n_samples=n,
            brier=brier_score(clean), log_loss=log_loss(clean),
            ece=expected_calibration_error(clean),
            reliability_bins=reliability_bins(clean),
            status=("calibrated" if n >= MIN_SAMPLES_FOR_CALIBRATED else "uncalibrated"),
            source=source,
            previous_version_id=(self._history[-1].version_id if self._history else None))
        self._history.append(state)
        return state

    def latest(self) -> Optional[CalibrationState]:
        return self._history[-1] if self._history else None

    def improvement_claim(self) -> str:
        """ادعای بهبود فقط با نمونهٔ کافی؛ صادقانه."""
        if len(self._history) < 2:
            return "No improvement claim: fewer than two calibration snapshots exist."
        prev, curr = self._history[-2], self._history[-1]
        if curr.n_samples < MIN_SAMPLES_FOR_IMPROVEMENT_CLAIM or prev.n_samples < MIN_SAMPLES_FOR_IMPROVEMENT_CLAIM:
            return ("No improvement claim: sample size below the documented minimum "
                    f"({MIN_SAMPLES_FOR_IMPROVEMENT_CLAIM}); reporting raw numbers only.")
        if curr.brier is None or prev.brier is None:
            return "No improvement claim: Brier score unavailable."
        delta = round(prev.brier - curr.brier, 6)
        if delta > 0:
            return f"Brier improved by {delta} ({prev.brier} → {curr.brier}, n={curr.n_samples})."
        if delta < 0:
            return f"Brier worsened by {abs(delta)} ({prev.brier} → {curr.brier}, n={curr.n_samples})."
        return f"Brier unchanged ({prev.brier}, n={curr.n_samples})."

    def history(self) -> List[Dict[str, Any]]:
        return [h.to_dict() for h in self._history]
