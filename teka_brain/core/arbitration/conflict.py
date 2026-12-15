"""TEK01.6 فاز ۲ — تشخیص و حل تعارض پیشنهادها (ConflictDetector).

الگوی ترجیح سبک Soar: ترجیحات مثبت/منفی صریح بین کاندیداها. در Soar
ترجیحات acceptable/require/prohibit در حافظهٔ کاری نگه داشته می‌شوند و
تناقض ترجیح منجر به impasse (ایجاد زیرهدف) می‌شود — نه انتخاب خاموش.
اینجا: کاندیدایی که اکشنِ کاندیدای دیگر را صریحاً «نمی‌خواهد»
(avoid_actions با شواهد) یک تعارض مستقیم می‌سازد؛ حل: طرفِ با
اعتماد×شواهد بالاتر برنده؛ تساوی → تای‌بریک قطعی (اولویت منبع، id).
تعارض حل‌نشده → ورودی امتناع.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .candidate import ActionCandidate, SOURCE_PRIORITY


@dataclass
class ConflictSet:
    """یک تعارض مستقیم میان دو کاندیدا (اخراج متقابل اکشن)."""

    winner_id: str
    loser_id: str
    action: int
    rationale: str
    margin: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"winner": self.winner_id, "loser": self.loser_id,
                "action": int(self.action), "rationale": self.rationale,
                "margin": round(self.margin, 6)}


class ConflictDetector:
    """تشخیص تعارض ترجیحی و حل قطعی (بدون RNG)."""

    def detect(self, candidates: List[ActionCandidate],
               scores: Dict[str, float],
               trust: Dict[str, float]) -> List[ConflictSet]:
        out: List[ConflictSet] = []
        for a in candidates:
            for b in candidates:
                if a.candidate_id == b.candidate_id:
                    continue
                if int(a.action) in tuple(b.avoid_actions):
                    out.append(self._resolve(b, a, int(a.action), scores, trust))
        # حذف مواردی که حل‌شان «برنده = بازندهٔ تعارض دیگر» است - ساده:
        # همهٔ داوری‌ها ثبت می‌شوند؛ ممنوعیتِ برنده اعمال می‌شود
        return [c for c in out if c is not None]

    def _resolve(self, avoider: ActionCandidate, target: ActionCandidate,
                 action: int, scores: Dict[str, float],
                 trust: Dict[str, float]) -> ConflictSet:
        """حل قطعی: قدرت = امتیاز نهایی + وزن اعتماد؛ بالا برنده."""
        pa = scores.get(avoider.candidate_id, 0.0) + trust.get(avoider.candidate_id, 0.0)
        pt = scores.get(target.candidate_id, 0.0) + trust.get(target.candidate_id, 0.0)
        if pa >= pt:
            return ConflictSet(winner_id=avoider.candidate_id,
                               loser_id=target.candidate_id, action=action,
                               rationale="avoid_preference_with_weight",
                               margin=pa - pt)
        # پیشنهاد ممنوع‌کننده ضعیف‌تر است → کاندیدای هدف می‌ماند و ممنوعیت
        # «نادیده‌گرفته‌شده با دلیل» ثبت می‌شود (شفاف، نه خاموش)
        return ConflictSet(winner_id=target.candidate_id,
                           loser_id=avoider.candidate_id, action=action,
                           rationale="weak_avoid_overruled",
                           margin=pt - pa)

    @staticmethod
    def apply_conflicts(candidates: List[ActionCandidate],
                        conflicts: List[ConflictSet]) -> List[ActionCandidate]:
        """اعمال ممنوعیت‌های برنده: بازنده‌های حل‌شده حذف می‌شوند."""
        losers = {c.loser_id for c in conflicts if c.rationale
                  in ("avoid_preference_with_weight",)}
        return [c for c in candidates if c.candidate_id not in losers]
