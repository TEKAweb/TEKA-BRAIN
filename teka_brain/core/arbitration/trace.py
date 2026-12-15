"""TEK01.6 فاز ۲ — رد داوری کامل (ArbitrationTrace).

همه‌چیز ثبت می‌شود: پیشنهادهای دریافتی، ارزیابی اعتماد، فیلتر قانونی بودن،
امتیازها، تعارض‌ها، امتناع، انتخاب نهایی و زمان‌بندی. رد قابل‌سریالیزه و
سقف‌دار است (تلمتری محدود) — قابل‌بازپخش برای ممیزی و آزمون قطعیت.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .abstention import Abstention
from .candidate import ActionCandidate
from .conflict import ConflictSet
from .scoring import ScoreBreakdown


@dataclass
class ArbitrationTrace:
    """رد کامل یک فراخوانی داوری."""

    cycle_step: int = 0
    context: str = ""
    model_version: str = "arbitration-v1"
    deterministic: bool = True
    candidates_received: List[Dict[str, Any]] = field(default_factory=list)
    expired_ids: List[str] = field(default_factory=list)
    invalid_ids: List[str] = field(default_factory=list)
    trust_evaluations: List[Dict[str, Any]] = field(default_factory=list)
    legality_filtered: List[Dict[str, Any]] = field(default_factory=list)
    scores: List[Dict[str, Any]] = field(default_factory=list)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    abstention: Optional[Dict[str, Any]] = None
    selected_id: Optional[str] = None
    selected_action: Optional[int] = None
    elapsed_ms: float = 0.0

    def add_received(self, cands: List[ActionCandidate]) -> None:
        self.candidates_received = [c.to_dict() for c in cands]

    def to_dict(self, *, max_scores: int = 8,
                include_timing: bool = False) -> Dict[str, Any]:
        """رد سریالیزه — به‌صورت پیش‌فرض بدون تایمینگ تا مقایسهٔ قطعیت
        (ورودی یکسان → رد یکسان) ممکن باشد؛ تایمینگ ویژگی خود رد است."""
        out = {
            "cycle_step": int(self.cycle_step), "context": self.context,
            "model_version": self.model_version,
            "deterministic": self.deterministic,
            "n_received": len(self.candidates_received),
            "candidates_received": self.candidates_received,
            "expired_ids": self.expired_ids,
            "invalid_ids": self.invalid_ids,
            "trust_evaluations": self.trust_evaluations,
            "legality_filtered": self.legality_filtered,
            "scores": self.scores[:max_scores],
            "conflicts": self.conflicts,
            "abstention": self.abstention,
            "selected_id": self.selected_id,
            "selected_action": self.selected_action,
        }
        if include_timing:
            out["elapsed_ms"] = round(self.elapsed_ms, 3)
        return out
