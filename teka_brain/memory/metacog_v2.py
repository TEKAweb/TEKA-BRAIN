"""گسترش فراشنویت - TEK01.4.1 فاز ۶.

افزودن‌ها بر پایهٔ MetacognitiveMonitor موجود (هیچ چیزِ کارکردی بازنویسی نمی‌شود):
- شکست‌های بازیابی حافظه (کدام نشانه نتیجه نداد)
- شکست‌های انتخاب روتین (لغو/بازگشت امن/کم‌شواهدی)
- اثربخشی راهبرد (نرخ موفقیت هر راهبرد: policy / routine / explore)
- پیشرفت یادگیری (روند نرخ موفقیت پنجره‌ای)
- **امتناع**: با شواهد ناکافی یا کالیبراسیون ضعیف، پاسخ نمی‌سازد

مرز اخلاقی ثابت: امتناعِ صادقانه بهتر از پاسخِ ساختگی است؛ هیچ «احساس» یا
«آگاهی» ادعا نمی‌شود - همهٔ کمیت‌ها آماری و قابل‌راستی‌آزمایی‌اند.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.store import MemoryStore


@dataclass
class AbstentionDecision:
    """تصمیم امتناع با دلیل صریح - یا پاسخ با شواهد، یا «نمی‌دانم»."""

    abstained: bool
    reason: str
    confidence: float
    evidence_count: int
    answer: Any = None


class ExtendedMetacognition(MetacognitiveMonitor):
    """فراشنویت گسترش‌یافته - همهٔ پایش‌های تازه + امتناع."""

    def __init__(self, store: Optional[MemoryStore] = None,
                 cfg: Any = None, *,
                 retrieval_window: int = 200) -> None:
        super().__init__(store, cfg)
        self._retrieval_failures: Counter = Counter()      # (kind, key) => n
        self._retrieval_successes: Counter = Counter()
        self._routine_failures: Counter = Counter()        # (routine_id, reason)
        self._strategy_outcomes: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100))
        self.retrieval_window = retrieval_window
        self.memory_quality: Optional[Dict[str, Any]] = None

    # ---------- ثبت‌های تازه ----------
    def record_retrieval(self, kind: str, key: str, success: bool) -> None:
        """ثبت نتیجهٔ یک بازیابی حافظه/دانش (شکست‌ها برای کشف شکاف دانش)."""
        if success:
            self._retrieval_successes[(kind, key)] += 1
        else:
            self._retrieval_failures[(kind, key)] += 1
            if self.store:
                self.store.record_event("metacog_v2", "retrieval_failure",
                                        data={"kind": kind, "key": key})

    def record_routine_failure(self, routine_id: str, reason: str) -> None:
        """ثبت شکست انتخاب/اجرای روتین (abort / fallback / کم‌شواهدی)."""
        self._routine_failures[(routine_id, reason)] += 1
        if self.store:
            self.store.record_event("metacog_v2", "routine_failure",
                                    data={"routine_id": routine_id,
                                          "reason": reason})

    def record_strategy_outcome(self, strategy: str, success: bool) -> None:
        """ثبت نتیجهٔ هر راهبرد برای انتخاب آینده مبتنی بر شواهد."""
        self._strategy_outcomes[strategy].append(bool(success))

    # ---------- تحلیل‌های تازه ----------
    def retrieval_failure_rate(self, kind: Optional[str] = None) -> float:
        """سهم شکست بازیابی (کل یا یک نوع) - شاخص شکاف دانش/شاخص‌گذاری."""
        f = sum(n for (k, _), n in self._retrieval_failures.items()
                if kind is None or k == kind)
        s = sum(n for (k, _), n in self._retrieval_successes.items()
                if kind is None or k == kind)
        total = f + s
        return f / total if total else 0.0

    def top_retrieval_failures(self, limit: int = 10) -> List[Dict[str, Any]]:
        out = []
        for (kind, key), n in self._retrieval_failures.most_common(limit):
            out.append({"kind": kind, "key": key, "failures": n})
        return out

    def routine_failure_summary(self) -> Dict[str, Any]:
        by_reason: Dict[str, int] = defaultdict(int)
        for (_rid, reason), n in self._routine_failures.items():
            by_reason[reason] += n
        by_routine: Dict[str, int] = defaultdict(int)
        for (rid, _reason), n in self._routine_failures.items():
            by_routine[rid] += n
        return {"by_reason": dict(by_reason),
                "by_routine": dict(sorted(by_routine.items(),
                                          key=lambda kv: -kv[1])[:10])}

    def strategy_effectiveness(self) -> Dict[str, Dict[str, float]]:
        """نرخ موفقیت هر راهبرد - انتخاب راهبرد بر پایهٔ این آمار انجام می‌شود."""
        out: Dict[str, Dict[str, float]] = {}
        for strat, outcomes in self._strategy_outcomes.items():
            n = len(outcomes)
            out[strat] = {"n": n,
                          "success_rate": sum(outcomes) / n if n else 0.0}
        return out

    def best_strategy(self, min_n: int = 5) -> Optional[str]:
        stats = self.strategy_effectiveness()
        eligible = {s: v for s, v in stats.items() if v["n"] >= min_n}
        if not eligible:
            return None
        return max(eligible.items(), key=lambda kv: kv[1]["success_rate"])[0]

    def learning_progress(self, window: int = 20) -> Dict[str, Any]:
        """روند نرخ موفقیت: نیمهٔ اخیر در برابر نیمهٔ پیشین (پیشرفت یادگیری)."""
        recs = [p.success for p in self.predictions]
        n = len(recs)
        if n < 2 * window:
            return {"trend": "insufficient_data", "delta": 0.0}
        early = sum(recs[:window]) / window
        late = sum(recs[-window:]) / window
        return {"trend": "improving" if late > early + 1e-4
                else "declining" if late < early - 1e-4 else "stable",
                "delta": round(late - early, 4),
                "early_rate": round(early, 4), "late_rate": round(late, 4)}

    # ---------- امتناع ----------
    def should_abstain(self, *, confidence: float, evidence_count: int,
                       min_evidence: int = 3, min_confidence: float = 0.35
                       ) -> Tuple[bool, str]:
        """آیا با این شواهد باید امتناع کرد؟ (قاعدهٔ صریح و آزمون‌پذیر)

        - شواهد زیر کف => امتناع (ساختِ پاسخ ممنوع)
        - اطمینان زیر کف => امتناع
        - اطمینانِ ثبت‌شدهٔ زمینه اگر تاریخچه دارد و کالیبراسیون ضعیف است
          (Brier بالای ۰٫۲۵) => آستانهٔ سخت‌گیرانه‌تر
        """
        if evidence_count < min_evidence:
            return True, f"insufficient_evidence:{evidence_count}<{min_evidence}"
        if not (0.0 <= confidence <= 1.0) or math.isnan(confidence):
            return True, "invalid_confidence"
        cal = self.calibration()
        brier = cal.get("brier_score")
        thr = min_confidence
        if brier is not None and brier > 0.25:
            thr = min_confidence + 0.15   # کالیبراسیون ضعیف => سخت‌گیرانه‌تر
        if confidence < thr:
            return True, f"low_confidence:{confidence:.2f}<{thr:.2f}"
        return False, "answer_with_evidence"

    def answer_or_abstain(self, answer_fn: Callable[[], Any], *,
                          confidence: float, evidence_count: int,
                          min_evidence: int = 3,
                          min_confidence: float = 0.35) -> AbstentionDecision:
        """امتناع یا پاسخ - پاسخ فقط با شواهد کافی و اطمینان کافی ساخته می‌شود."""
        abstain, reason = self.should_abstain(
            confidence=confidence, evidence_count=evidence_count,
            min_evidence=min_evidence, min_confidence=min_confidence)
        if abstain:
            return AbstentionDecision(True, reason, confidence, evidence_count)
        return AbstentionDecision(False, reason, confidence, evidence_count,
                                  answer=answer_fn())

    def extended_report(self) -> Dict[str, Any]:
        base = self.report()
        base.update({
            "retrieval_failure_rate": self.retrieval_failure_rate(),
            "top_retrieval_failures": self.top_retrieval_failures(),
            "routine_failures": self.routine_failure_summary(),
            "strategy_effectiveness": self.strategy_effectiveness(),
            "best_strategy": self.best_strategy(),
            "learning_progress": self.learning_progress(),
            "abstention_is_policy_not_feeling": True,
        })
        if self.memory_quality is not None:
            base["memory_quality"] = self.memory_quality
        return base

    # ---------- TEK01.6 فاز ۳: کیفیت حافظه (فقط خواندنی) ----------
    def record_memory_quality(self, quality: Dict[str, Any]) -> None:
        """Digest of the memory lifecycle quality report (Phase 3.4).

        Read-only consumption: metacognition OBSERVES memory quality
        (lifecycle state distribution, growth, archived ratio) and may
        report it; it can never modify memory or bypass trust boundaries.
        """
        self.memory_quality = dict(quality)

    def memory_quality_digest(self) -> Optional[Dict[str, Any]]:
        """Last recorded memory-quality digest (None = never recorded)."""
        return self.memory_quality
