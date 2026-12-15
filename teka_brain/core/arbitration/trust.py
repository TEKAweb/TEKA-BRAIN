"""TEK01.6 فاز ۲ — سیاست اعتماد (TrustPolicy).

مرز اعتماد معنایی در سطح داوری: هر پیشنهاد فقط به اندازهٔ اعتمادِ
شواهدش صداست. جدول نگاشت (origin, validation_status, سازگاری زمینه)
→ وزن اعتماد [0,1]، صریح و آزمون‌پذیر:

- اطمینان ≠ اعتبار ≠ اعتماد: confidence زیرسیستم جدا از
  validation_status فکت است و جدا از وزن اعتماد داوری.
- فکت contradicted/superseded: اعتماد صفر — هرگز.
- unverified: حداکثر «فرضیه» — وزن کم؛ با کف اعتماد می‌تواند
  کاندیدا را از انتخاب خارج کند (امتناع به‌جای ریسک).
- ناسازگاری زمینه: ضریب تخفیف (انتقال نادرست دانش ممنوع — درس فاز ۱.۱).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .candidate import ActionCandidate
from .evidence import Evidence

TRUST_TABLE: Dict[Tuple[str, str], float] = {
    # (origin, validation_status) -> وزن پایه
    ("internal", "verified"): 1.00,
    ("external", "verified"): 0.50,      # دفاعی: در جریان عادی هرگز ساخته نمی‌شود
    ("internal", "unverified"): 0.35,    # فرضیهٔ درونی
    ("external", "unverified"): 0.10,    # فرضیهٔ خارجی - کم‌اعتمادترین
    ("internal", "contradicted"): 0.00,
    ("external", "contradicted"): 0.00,
}

CONTEXT_MISMATCH_FACTOR = 0.5


class TrustPolicy:
    """ارزیابی اعتماد کاندیدا از روی شواهد پیوندی‌اش (قطعی)."""

    def __init__(self, trust_floor: float = 0.25,
                 context_mismatch_factor: float = CONTEXT_MISMATCH_FACTOR,
                 table: Dict[Tuple[str, str], float] | None = None) -> None:
        if not (0.0 <= trust_floor <= 1.0):
            raise ValueError("trust_floor باید در [0,1] باشد")
        self.trust_floor = float(trust_floor)
        self.context_mismatch_factor = float(context_mismatch_factor)
        self.table = dict(table) if table is not None else dict(TRUST_TABLE)

    def evaluate(self, cand: ActionCandidate, evidences: List[Evidence],
                 *, current_context: str = "") -> Tuple[float, str]:
        """وزن اعتماد + لایهٔ اعتماد برای یک کاندیدا.

        - وزن = بیشینهٔ وزن جدول روی شواهد پیوندی (بالاترین شواهد می‌پذیرد؛
          سخت‌گیرتر: میانگین — انتخاب مستند: کاندیدا به اندازهٔ بهترین
          شواهدش قابل‌استناد است، اما شواهد contradicted صفرش می‌کند).
        - ناسازگاری زمینهٔ کاندیدا با زمینهٔ جاری → ضریب تخفیف.
        - لایه: verified | hypothesis | untrusted
        """
        if not evidences:
            return 0.0, "untrusted"
        weights = []
        for ev in evidences:
            w = self.table.get((ev.origin, ev.validation_status), 0.0)
            weights.append(w)
        base = max(weights)
        if any(ev.validation_status == "contradicted" for ev in evidences):
            base = 0.0                        # هر شواهد نقض‌شده = صفر قطعی
        if current_context and cand.context and cand.context != current_context:
            base *= self.context_mismatch_factor
        if base >= 0.9:
            tier = "verified"
        elif base >= self.trust_floor:
            tier = "hypothesis"
        else:
            tier = "untrusted"
        return float(min(1.0, max(0.0, base))), tier

    def passes_floor(self, cand: ActionCandidate) -> bool:
        """کف اعتماد برای انتخاب مستقیم (untrusted انتخاب نمی‌شود)."""
        return cand.trust_weight >= self.trust_floor
