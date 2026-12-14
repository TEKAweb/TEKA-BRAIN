"""توضیح‌پذیری تصمیم (Explainable Decisions) - فاز ۵.E TEK01.3.

برای هر تصمیم مهم، یک «رد تصمیم» ثبت می‌شود:
- حافظه‌های مرتبط استفاده‌شده (شناسه‌ها)
- شواهد بازیابی‌شده
- راهبرد انتخاب‌شده (مثلاً epsilon-greedy / warm-start / replay)
- اطمینان اندازه‌گیری‌شده در لحظهٔ تصمیم
- نتیجهٔ موردانتظار و نتیجهٔ واقعی (پس از تکمیل، به‌روزرسانی می‌شود)

هیچ «توضیح شاعرانه»ای تولید نمی‌شود؛ فقط دادهٔ ثبت‌شده و بازیابی‌پذیر.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from teka_brain.memory.store import MemoryStore


class Explainer:
    """ثبت و بازیابی ردهای تصمیم روی جدول decision_log."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def record(self, context: str, memories: List[str], evidence: List[str],
               strategy: str, confidence: float, expected: Optional[float],
               *, success: Optional[bool] = None, steps: Optional[int] = None,
               actual: Optional[float] = None) -> str:
        """ثبت رد تصمیم؛ اگر نتیجهٔ واقعی در دسترس است، همان‌جا ثبت می‌شود."""
        actual_str = ""
        if actual is not None:
            actual_str = f"return={actual:.4f}, success={success}, steps={steps}"
        did = self.store.log_decision(
            context=context, memories=memories, evidence=evidence, strategy=strategy,
            confidence=float(confidence),
            expected=("None" if expected is None else f"{expected:.4f}"),
            actual=actual_str)
        return did

    def complete(self, decision_id: str, actual: float, success: bool, steps: int) -> None:
        self.store.update_decision_actual(
            decision_id, f"return={actual:.4f}, success={success}, steps={steps}")

    def explain(self, decision_id: str) -> Optional[Dict[str, Any]]:
        for d in self.store.get_decisions(limit=10000):
            if d["id"] == decision_id:
                return d
        return None

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self.store.get_decisions(limit=limit)

    def render(self, decision_id: str) -> str:
        """خروجی متنی خوانا برای CLI - فقط داده‌های ثبت‌شده، بدون تزئین."""
        d = self.explain(decision_id)
        if not d:
            return "تصمیم یافت نشد."
        lines = [
            f"تصمیم {d['id'][:8]} | زمان {time.strftime('%Y-%m-%d %H:%M', time.localtime(d['ts']))}",
            f"زمینه: {d['context']}",
            f"راهبرد: {d['strategy']} | اطمینان اندازه‌گیری‌شده: {d['confidence']:.2f}",
            f"انتظار: {d['expected']} | واقعی: {d['actual'] or 'ثبت نشده'}",
            f"حافظه‌های مرتبط: {len(d['memories'])} مورد | شواهد: {len(d['evidence'])} مورد",
        ]
        return "\n".join(lines)
