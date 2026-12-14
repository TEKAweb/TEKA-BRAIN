"""پایش فراشناختی (Metacognitive Monitoring) - نسخهٔ آغازین TEK01.3.

این سامانه فقط «اندازه‌گیری» است، نه تجربهٔ زیسته:
- اطمینانِ اندازه‌گیری‌شده (measured confidence): از کالیبراسیون پیش‌بینی‌ها
  و کفایت شواهد محاسبه می‌شود - عددی و قابل راستی‌آزمایی.
- برچسب عاطفی (affective tag): صرفاً یک متغیر گزارش‌دهی نتیجه (مثلاً
  «روند در حال بهبود») است و به‌صراحت «احساس واقعی» نیست. (الزام فاز ۹)

پایش‌ها (فاز ۳.۷):
- پیش‌بینی در برابر نتیجهٔ واقعی (prediction error per episode)
- تاریخچهٔ موفقیت/شکست به تفکیک زمینه
- کالیبراسیون اطمینان (صندوق‌بندی + Brier score)
- اشتباهات مکرر (همان (حالت، اکشن) که مکرر به شکست رسیده)
- شکاف دانش (حالت‌های کم‌بازدید، واقعیت‌های کم‌اطمینان)
- روند عملکرد (شیب میانگین متحرک)
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.config import MetacogConfig
from teka_brain.memory.store import MemoryStore


@dataclass
class PredictionRecord:
    ts: float
    context: str
    predicted: float            # پیش‌بینی عامل (مثلاً max Q)
    actual: float               # نتیجهٔ واقعی (بازده اپیزود)
    confidence: float           # اطمینان اندازه‌گیری‌شده در لحظهٔ پیش‌بینی
    success: bool


class MetacognitiveMonitor:
    """ناظر فراشناختی مبتنی بر اندازه‌گیری - با ثبت در store برای رد ممیزی."""

    def __init__(self, store: Optional[MemoryStore] = None,
                 cfg: Optional[MetacogConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or MetacogConfig()
        self.predictions: List[PredictionRecord] = []
        self._fail_counts: Counter = Counter()          # (state_key, action) => شکست‌ها
        self._visit_counts: Counter = Counter()         # state_key => بازدید
        self._context_outcomes: Dict[str, deque] = defaultdict(lambda: deque(maxlen=200))

    # ---------- ثبت ----------
    def record_prediction(self, context: str, predicted: float, actual: float,
                          confidence: float, success: bool) -> None:
        rec = PredictionRecord(time.time(), context, float(predicted), float(actual),
                               float(confidence), bool(success))
        self.predictions.append(rec)
        self._context_outcomes[context].append(actual)
        if self.store:
            self.store.record_event("metacog", "prediction", data={
                "context": context, "predicted": rec.predicted, "actual": rec.actual,
                "confidence": rec.confidence, "success": rec.success})

    def record_visit(self, state_key: str) -> None:
        self._visit_counts[state_key] += 1

    def record_mistake(self, state_key: str, action: int) -> None:
        self._fail_counts[(state_key, action)] += 1

    # ---------- تحلیل‌ها ----------
    def prediction_error_stats(self) -> Dict[str, float]:
        if not self.predictions:
            return {"n": 0, "mean_abs_error": 0.0, "mean_signed_error": 0.0}
        errs = [p.predicted - p.actual for p in self.predictions]
        return {
            "n": len(errs),
            "mean_abs_error": sum(abs(e) for e in errs) / len(errs),
            "mean_signed_error": sum(errs) / len(errs),   # مثبت = بیش‌برآوردی
        }

    def calibration(self) -> Dict[str, Any]:
        """کالیبراسیون: صندوق‌بندی اطمینان در برابر نرخ موفقیت واقعی + Brier."""
        n_bins = self.cfg.calibration_bins
        bins: List[List[bool]] = [[] for _ in range(n_bins)]
        brier = 0.0
        for p in self.predictions:
            c = min(0.999, max(0.001, p.confidence))
            bi = min(n_bins - 1, int(c * n_bins))
            bins[bi].append(p.success)
            brier += (p.confidence - (1.0 if p.success else 0.0)) ** 2
        calibration_rows = []
        for i, outcomes in enumerate(bins):
            if outcomes:
                calibration_rows.append({
                    "bin": i,
                    "confidence_range": [i / n_bins, (i + 1) / n_bins],
                    "n": len(outcomes),
                    "observed_success_rate": sum(outcomes) / len(outcomes),
                })
        return {"rows": calibration_rows,
                "brier_score": brier / len(self.predictions) if self.predictions else None}

    def success_failure_history(self, context: Optional[str] = None) -> Dict[str, Any]:
        """تاریخچهٔ موفقیت/شکست (کل یا یک زمینه)."""
        recs = [p for p in self.predictions if context is None or p.context == context]
        succ = sum(1 for p in recs if p.success)
        return {"n": len(recs), "successes": succ, "failures": len(recs) - succ,
                "success_rate": succ / len(recs) if recs else None}

    def repeated_mistakes(self, limit: int = 10) -> List[Dict[str, Any]]:
        out = []
        for (sk, a), n in self._fail_counts.most_common(limit):
            if n >= self.cfg.repeated_mistake_min:
                out.append({"state_key": sk, "action": a, "failures": n})
        return out

    def knowledge_gaps(self, semantic_gaps: Optional[List[Dict[str, Any]]] = None,
                       min_visits: int = 2) -> Dict[str, Any]:
        """شکاف دانش: حالت‌های کم‌بازدید + (اختیاری) واقعیت‌های کم‌اطمینان."""
        low_visit = [sk for sk, c in self._visit_counts.items() if c < min_visits]
        return {"low_visit_states": low_visit[:50], "n_low_visit": len(low_visit),
                "semantic_gaps": semantic_gaps or []}

    def performance_trend(self, context: Optional[str] = None) -> Dict[str, Any]:
        """شیب روند عملکرد: مقایسهٔ میانگین نیمهٔ اخیر با نیمهٔ پیشین."""
        recs = [p.actual for p in self.predictions if context is None or p.context == context]
        n = len(recs)
        if n < 2 * max(2, self.cfg.performance_window // 2):
            return {"trend": "insufficient_data", "slope": 0.0}
        half = max(2, n // 2)
        early = sum(recs[:half]) / half
        late = sum(recs[-half:]) / half
        slope = (late - early) / max(1.0, n)
        trend = "improving" if slope > 1e-4 else "declining" if slope < -1e-4 else "stable"
        return {"trend": trend, "slope": slope, "early_mean": early, "late_mean": late}

    def measured_confidence(self, context: str) -> float:
        """اطمینان اندازه‌گیری‌شده = نرخ موفقیت تاریخی زمینه (نه احساس)."""
        hist = self.success_failure_history(context)
        return hist["success_rate"] if hist["success_rate"] is not None else 0.5

    def report(self) -> Dict[str, Any]:
        return {
            "prediction_errors": self.prediction_error_stats(),
            "calibration": self.calibration(),
            "history": self.success_failure_history(),
            "repeated_mistakes": self.repeated_mistakes(),
            "performance_trend": self.performance_trend(),
            "measured_confidence_is_statistical_not_feeling": True,
        }
