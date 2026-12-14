"""استدلال زمانی (Temporal Reasoning) - فاز ۵.C TEK01.3.

تفکیک صریح سه لایهٔ زمانی:
- گذشته (PAST)   : تجربه‌های ثبت‌شده با مهر زمانی
- اکنون (PRESENT): مشاهدهٔ جاری سیستم (در حافظهٔ کاری)
- انتظار (EXPECTED): پیش‌بینی‌های آیندهٔ عامل (max Q = بازده موردانتظار)

هیچ ادعای «درک زمان» به‌معنای انسانی نمی‌شود؛ فقط برچسب‌گذاری و پرس‌وجوی
ساخت‌یافتهٔ رویدادها بر پایهٔ مهر زمانی و وضعیت ثبت‌شده.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, List, Optional

from teka_brain.memory.store import MemoryStore


class TemporalContext(str, Enum):
    PAST = "past"
    PRESENT = "present"
    EXPECTED = "expected"


class TemporalIndex:
    """پرس‌وجوهای زمانی روی تجربه‌ها و پیش‌بینی‌ها."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.now_provider = time.time  # قابل تزریق برای آزمون قطعی

    def now(self) -> float:
        return self.now_provider()

    def past_experiences(self, before: Optional[float] = None,
                         limit: int = 100) -> List[Any]:
        """تجربه‌های گذشته در بازه (پیش‌فرض: تا اکنون)."""
        return self.store.query_experiences(
            temporal_state=TemporalContext.PAST.value,
            until=before if before is not None else self.now(),
            limit=limit, order="created_at DESC")

    def present_context(self, working_items: List[Any]) -> Dict[str, Any]:
        """بستهٔ «اکنون»: مشاهده‌های جاری از حافظهٔ کاری + مهر زمانی."""
        return {"temporal": TemporalContext.PRESENT.value, "ts": self.now(),
                "items": working_items}

    def expected_outcomes(self, agent, states: List[int]) -> List[Dict[str, Any]]:
        """پیش‌بینی‌های آینده: بازده موردانتظار هر حالت از Q عامل."""
        import numpy as np

        out = []
        ts = self.now()
        for s in states:
            if hasattr(agent, "Q"):
                exp_return = float(np.max(agent.Q[s]))
            else:
                exp_return = None  # عامل بدون پیش‌بینی (RandomAgent) - صادقانه
            out.append({"temporal": TemporalContext.EXPECTED.value,
                        "ts": ts, "state": s, "expected_return": exp_return})
        return out

    def timeline(self, tag: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        """خط زمانی یکپارچه: تجربه‌ها مرتب بر مهر زمانی با برچسب past."""
        exps = self.store.query_experiences(tag=tag, limit=limit, order="created_at ASC")
        return [{"ts": e.created_at, "temporal": e.temporal_state,
                 "state_key": e.state_key, "id": e.id} for e in exps]
