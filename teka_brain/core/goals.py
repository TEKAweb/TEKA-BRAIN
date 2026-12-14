"""مدیریت هدف (Goal Management) - سبک، صریح و محدود به مجوز.

الزامات فاز ۵.D:
- ساخت هدف با معیار موفقیت صریح
- تجزیه به زیرهدف (گرهٔ والد)
- ردیابی پیشرفت [0,1]
- ارزیابی تکمیل بر پایهٔ معیار (نه «احساس»)
- اولویت‌بندی (priority + رتبه‌بندی)

محدودیت اخلاقی (فاز ۹): هدفِ دارای «اثر بیرونی» (تماس با سیستم‌های بیرون)
بدون مجوز صریح `authorized=True` ساخته نمی‌شود. اهداف داخلیِ یادگیری
پیش‌فرض مجازند چون هیچ اثر بیرونی‌ای ندارند.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from teka_brain.memory.store import MemoryStore


@dataclass
class Goal:
    """یک هدف صریح با معیار موفقیت."""

    id: str
    title: str
    priority: float
    parent_id: Optional[str]
    progress: float
    criteria: Dict[str, Any]
    authorization: str          # 'internal' یا 'authorized-external'
    status: str = "active"
    created_at: float = 0.0


class GoalManager:
    """مدیریت اهداف روی جدول goal در store."""

    def __init__(self, store: MemoryStore, *, max_active: int = 8,
                 require_authorization: bool = True) -> None:
        self.store = store
        self.max_active = max_active
        self.require_authorization = require_authorization

    def create(self, title: str, *, priority: float = 0.5, parent_id: Optional[str] = None,
               criteria: Optional[Dict[str, Any]] = None,
               external_effect: bool = False, authorized: bool = False) -> str:
        """ساخت هدف؛ هدف با اثر بیرونی بدون مجوز صریح رد می‌شود (الزام فاز ۹)."""
        if external_effect and self.require_authorization and not authorized:
            raise PermissionError("هدف دارای اثر بیرونی بدون مجوز صریح ساخته نمی‌شود")
        active = self.store.get_goals(status="active")
        if parent_id is None and len(active) >= self.max_active:
            raise RuntimeError(f"سقف اهداف فعال ({self.max_active}) پر است")
        if not (0.0 <= priority <= 1.0):
            raise ValueError("اولویت باید در [0,1] باشد")
        gid = self.store.add_goal(title, priority=priority, parent_id=parent_id,
                                  criteria=criteria or {},
                                  authorization=("authorized-external"
                                                 if external_effect and authorized else "internal"))
        self.store.record_event("goals", "created", data={"id": gid, "title": title,
                                                          "external_effect": external_effect})
        return gid

    def decompose(self, parent_id: str, subgoals: List[str]) -> List[str]:
        """تجزیهٔ هدف به زیرهدف‌های صریح (همه داخلی پیش‌فرض)."""
        parent = next((g for g in self.store.get_goals() if g["id"] == parent_id), None)
        if not parent:
            raise KeyError(f"هدف والد یافت نشد: {parent_id}")
        ids = []
        for t in subgoals:
            ids.append(self.create(t, parent_id=parent_id,
                                   priority=parent["priority"]))
        return ids

    def update_progress(self, goal_id: str, progress: float) -> None:
        if not (0.0 <= progress <= 1.0):
            raise ValueError("پیشرفت باید در [0,1] باشد")
        self.store.update_goal(goal_id, progress=progress)

    def evaluate_completion(self, goal_id: str) -> Optional[bool]:
        """ارزیابی تکمیل فقط بر پایهٔ معیار ثبت‌شده.

        معیار قابل‌سنجش: {"metric": "<کلید آمار>", ">=": <آستانه>}
        بدون معیار => None (هرگز حدس زده نمی‌شود).
        """
        goal = next((g for g in self.store.get_goals() if g["id"] == goal_id), None)
        if not goal:
            return None
        crit = goal["criteria"] or {}
        metric, thr = crit.get("metric"), crit.get(">=")
        if metric is None or thr is None:
            return None
        # معیار پیش‌فرض قابل‌سنجش: پیشرفت ثبت‌شده
        value = goal["progress"] if metric == "progress" else None
        if value is None:
            return None
        completed = value >= float(thr)
        if completed and goal["status"] == "active":
            self.store.update_goal(goal_id, status="completed")
            self.store.record_event("goals", "completed", data={"id": goal_id})
        return completed

    def prioritize(self) -> List[Dict[str, Any]]:
        """رتبه‌بندی اهداف فعال بر پایهٔ اولویت و پیشرفت (پیشرفت > ۰ تقدم جزئی)."""
        active = self.store.get_goals(status="active")
        ranked = sorted(active, key=lambda g: (-g["priority"], -g["progress"]))
        return ranked

    def stats(self) -> Dict[str, Any]:
        goals = self.store.get_goals()
        return {"total": len(goals),
                "active": sum(1 for g in goals if g["status"] == "active"),
                "completed": sum(1 for g in goals if g["status"] == "completed"),
                "external_authorized": sum(1 for g in goals
                                           if g["authorization"] == "authorized-external")}
