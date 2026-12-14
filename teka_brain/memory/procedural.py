"""حافظهٔ رویه‌ای (Procedural Memory) - مهارت‌های نسخه‌دار با بنچمارک.

هر «مهارت» یک آرتیفکت آموخته‌شدهٔ سریال‌شده است (مثلاً جدول Q) با:
- نسخه (v1, v2, ...) و والد نسخه
- بنچمارک ذخیره‌شده در زمان ذخیره (بازده ارزیابی، نرخ موفقیت، ...)
- وابستگی‌ها (نام محیط/پیکربندی که مهارت به آن گره خورده است)
- بازگشت به نسخهٔ پیشین (rollback) بدون از دست رفتن تاریخچه

نگاشت زیستی: تثبیت مهارت در نوار مرکزی/عادت - «دانش چگونگی» جدا از
«دانش چه» (حافظهٔ معنایی). (Squire & Doyon خطوط کلاسیک)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from teka_brain.memory.store import MemoryStore


class ProceduralMemory:
    """مدیریت مهارت‌ها با نسخه، بنچمارک و بازگشت‌پذیری."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def save_skill(self, name: str, payload: str, benchmark: Dict[str, Any],
                   dependencies: Optional[List[str]] = None) -> int:
        """ذخیرهٔ نسخهٔ جدید مهارت؛ نسخهٔ قبلی فعال‌بودنش را از دست می‌دهد ولی حفظ می‌شود."""
        if not name:
            raise ValueError("نام مهارت نباید خالی باشد")
        # اعتبارسنجی اینکه payload واقعاً JSON است (فاز ۲.۴ - قرارداد ورودی)
        json.loads(payload)
        self.store.record_event("procedural", "save_skill",
                                data={"name": name, "benchmark": benchmark})
        return self.store.save_skill(name, payload, benchmark, dependencies or [])

    def load_skill(self, name: str, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        return self.store.load_skill(name, version)

    def rollback(self, name: str, to_version: int) -> bool:
        """بازگشت به نسخهٔ پیشین؛ تاریخچه کامل می‌ماند."""
        ok = self.store.rollback_skill(name, to_version)
        if ok:
            self.store.record_event("procedural", "rollback",
                                    data={"name": name, "to_version": to_version})
        return ok

    def history(self, name: str) -> List[Dict[str, Any]]:
        """تاریخچهٔ کامل نسخه‌ها + بنچمارک هر نسخه (عملکرد تاریخی مهارت)."""
        return self.store.skill_history(name)

    def best_version(self, name: str, metric: str = "success_rate") -> Optional[Dict[str, Any]]:
        """بهترین نسخه بر اساس معیار بنچمارک (انتخاب بر پایهٔ اندازه‌گیری)."""
        hist = self.history(name)
        scored = [(h, h["benchmark"].get(metric)) for h in hist if h["benchmark"].get(metric) is not None]
        if not scored:
            return None
        return max(scored, key=lambda t: t[1])[0]

    def has_skill(self, name: str) -> bool:
        return self.store.load_skill(name) is not None
