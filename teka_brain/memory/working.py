"""حافظهٔ کاری (Working Memory) - بافر محدود با برجستگی.

حفظ محدودیت ظرفیت (نگاشت زیستی: محدودیت حافظهٔ کاری انسان، Miller 1956 /
Cowan 2001): هر آیتم با «برجستگی» (salience) ذخیره می‌شود؛ در سرریز، آیتمی
حذف می‌شود که کمترین نرخ برجستگی×تازگی را دارد. هیچ پایگاه‌داده‌ای در کار
نیست - حافظهٔ کاری موقتی و فرّار است و پس از نشست از بین می‌رود.

رفتار اندازه‌پذیر:
- ظرفیت هرگز نقض نمی‌شود (آزمون)
- آیتم‌های پربرجستگی/تازه‌تر دست‌خورده، بیشتر باقی می‌مانند (آزمون)
- بازبینی (touch) برجستگی را بازمی‌گرداند (شبیه «تکرار ذهنی» rehearsal)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class WorkingItem:
    """یک آیتم در حافظهٔ کاری."""

    id: str
    content: Any
    salience: float          # 0..1
    created_at: float
    last_touched: float

    def effective_score(self, decay: float, now: float) -> float:
        """امتیاز ماندگاری: برجستگی واپاشیده × تازگی خطی."""
        age = max(0.0, now - self.created_at)
        steps = int(age * 10)  # واپاشی گسستهٔ سبک (هر ۰.۱ ثانیه یک گام)
        s = self.salience * (decay ** steps)
        recency = 1.0 / (1.0 + max(0.0, now - self.last_touched))
        return s * (0.5 + 0.5 * recency)


class WorkingMemory:
    """حافظهٔ کاری با ظرفیت محدود و مدیریت برجستگی."""

    def __init__(self, capacity: int = 12, salience_decay: float = 0.92,
                 *, now_provider: Optional[Callable[[], float]] = None) -> None:
        if capacity < 1:
            raise ValueError("ظرفیت حافظهٔ کاری باید >= 1 باشد")
        if not (0.0 < salience_decay <= 1.0):
            raise ValueError("salience_decay باید در (0,1] باشد")
        self.capacity = capacity
        self.salience_decay = salience_decay
        # ترمیم TD-04 (ممیزی TEK01.5): ساعت تزریق‌پذیر — پیش‌فرض همان رفتار
        # قبلی (time.time) است، اما آزمون‌ها و حلقهٔ یکپارچه می‌توانند ساعت
        # قطعی تزریق کنند تا ترتیب تخلیه مستقل از سرعت اجرا شود.
        self._now = now_provider if now_provider is not None else time.time
        self._items: Dict[str, WorkingItem] = {}
        self.stats = {"pushed": 0, "evicted": 0, "rejected": 0}

    def push(self, content: Any, salience: float = 0.5, item_id: Optional[str] = None) -> str:
        """درج آیتم؛ در سرریز، کم‌ارزش‌ترین آیتم تخلیه می‌شود."""
        if not (0.0 <= salience <= 1.0):
            self.stats["rejected"] += 1
            raise ValueError("برجستگی باید در [0,1] باشد")
        now = self._now()
        wid = item_id or uuid.uuid4().hex
        if wid in self._items:  # به‌روزرسانی آیتم موجود
            self._items[wid].content = content
            self._items[wid].salience = salience
            self._items[wid].last_touched = now
            return wid
        if len(self._items) >= self.capacity:
            victim = min(self._items.values(), key=lambda it: it.effective_score(self.salience_decay, now))
            del self._items[victim.id]
            self.stats["evicted"] += 1
        self._items[wid] = WorkingItem(id=wid, content=content, salience=float(salience),
                                       created_at=now, last_touched=now)
        self.stats["pushed"] += 1
        return wid

    def touch(self, item_id: str, salience_boost: float = 0.1) -> bool:
        """بازبینی آیتم (تکرار ذهنی): تازگی و برجستگی بالا می‌رود."""
        it = self._items.get(item_id)
        if it is None:
            return False
        it.last_touched = self._now()
        it.salience = min(1.0, it.salience + salience_boost)
        return True

    def get(self, item_id: str) -> Optional[Any]:
        it = self._items.get(item_id)
        return it.content if it else None

    def items(self) -> List[WorkingItem]:
        """آیتم‌ها به ترتیب امتیاز ماندگاری نزولی."""
        now = self._now()
        return sorted(self._items.values(),
                      key=lambda it: it.effective_score(self.salience_decay, now), reverse=True)

    def snapshot_contents(self) -> List[Any]:
        return [it.content for it in self.items()]

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
