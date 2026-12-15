"""TEK01.6 فاز ۲ — سیاست امتناع (Abstention).

الگوی impasse سبک Soar: وقتی دانش برای تصمیم کافی نیست، Soar امپاس
می‌زند و زیرهدف می‌سازد — به‌جای انتخاب خاموش. TEKA معادل سبک را
پیاده می‌کند: امتناع نوع‌دار با دلیل و fallback پیشنهادی ثبت‌شده.
امتناع انتخاب نیست؛ گزارشِ صادقانهٔ «دانش ناکافی» است.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .candidate import ActionCandidate
from .trust import TrustPolicy

REASONS = ("no_candidates", "all_stale", "all_below_trust_floor",
           "insufficient_evidence", "conflict_unresolved", "high_uncertainty")


@dataclass
class Abstention:
    """امتناع نوع‌دار با دلیل و fallback پیشنهادی."""

    reason: str
    details: Dict[str, Any] = field(default_factory=dict)
    recommended_fallback: str = "policy"     # policy | explore | previous

    def to_dict(self) -> Dict[str, Any]:
        return {"reason": self.reason,
                "details": self.details,
                "recommended_fallback": self.recommended_fallback}


class AbstentionPolicy:
    """دروازهٔ شواهد برای انتخاب — هر شرط با آستانهٔ مستند."""

    def __init__(self, *, min_evidence: int = 1, max_uncertainty: float = 0.9,
                 trust: Optional[TrustPolicy] = None) -> None:
        if min_evidence < 0:
            raise ValueError("min_evidence >= 0")
        if not (0.0 <= max_uncertainty <= 1.0):
            raise ValueError("max_uncertainty در [0,1]")
        self.min_evidence = int(min_evidence)
        self.max_uncertainty = float(max_uncertainty)
        self.trust = trust or TrustPolicy()

    def check(self, candidates: List[ActionCandidate]) -> Optional[Abstention]:
        """اگر امتناع لازم است Abstention برمی‌گرداند، وگرنه None.

        ترتیب چک‌ها (قطعی): خالی → منقضی → کف اعتماد → شواهد → عدم‌قطعیت.
        """
        if not candidates:
            return Abstention(reason="no_candidates",
                              recommended_fallback="policy",
                              details={"n": 0})
        if all(c.uncertainty >= self.max_uncertainty and c.evidence_count == 0
               for c in candidates):
            # همه کاندیداها بی‌شواهدِ بیشینه‌نامطمئن‌اند → شواهد ناکافی
            return Abstention(
                reason="insufficient_evidence",
                recommended_fallback="explore",
                details={"n_candidates": len(candidates),
                         "min_evidence_required": self.min_evidence,
                         "max_uncertainty": self.max_uncertainty})
        above_floor = [c for c in candidates
                       if c.trust_weight >= self.trust.trust_floor]
        if not above_floor:
            return Abstention(
                reason="all_below_trust_floor",
                recommended_fallback="policy",
                details={"floor": self.trust.trust_floor,
                         "tiers": [c.trust_tier for c in candidates]})
        if self.min_evidence > 0:
            ok_evidence = [c for c in above_floor
                           if c.evidence_count >= self.min_evidence]
            if not ok_evidence:
                return Abstention(
                    reason="insufficient_evidence",
                    recommended_fallback="explore",
                    details={"floor": self.trust.trust_floor,
                             "min_evidence": self.min_evidence})
        return None
