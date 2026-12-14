"""حلقه شناختی TEK01 - اسکلت ارکستراسیون چرخه یادگیری خودکار.

چرخه هفت‌مرحله‌ای:
OBSERVE -> REPRESENT -> REMEMBER -> PREDICT -> ACT -> EVALUATE -> ADAPT

در TEK01.2 فقط دو حلقه پیاده‌سازی کامل دارند:
- ACT    : انتخاب اکشن توسط عامل RL
- EVALUATE: ثبت پاداش واقعی
- ADAPT  : به‌روزرسانی جدول Q
بقیه مراحل، رابط‌های آماده برای TEK01.3 به بعد هستند تا معماری از روز اول
درست شکل بگیرد (هیچ شابه‌زیستی؛ هر مرحله یا واقعی است یا به‌صراحت TODO).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from teka_brain.learning.rl.agents import BaseAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode


@dataclass
class CycleRecord:
    """خروجی یک دور کامل حلقه شناختی."""

    observation: Any
    prediction_error: Optional[float]
    action: Optional[int]
    evaluation: Dict[str, Any]
    adapted: bool


class CognitiveLoop:
    """ارکستراتور سبک چرخه OBSERVE..ADAPT روی هر محیط تیک-باکس."""

    def __init__(self, env: GridWorld, agent: BaseAgent,
                 represent: Optional[Callable[[Any], Any]] = None,
                 remember: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.env = env
        self.agent = agent
        self._represent = represent            # TEK01.3: بازنمایی واقعی
        self._remember = remember              # TEK01.3: اتصال به MemoryStore

    def run(self, episodes: int = 1) -> list:
        """اجرای حداقلی حلقه: در این نسخه، هر اپیزود = یک چرخه کامل."""
        records = []
        for _ in range(episodes):
            s = self.env.reset()
            obs = s if self._represent is None else self._represent(s)
            rec = run_episode(self.env, self.agent, greedy=False)
            # فراشناخت مینیمال: ثبت خطای پیش‌بینی متوسط زمان‌ها در TEK01.6
            records.append(CycleRecord(
                observation=obs,
                prediction_error=None,
                action=None,
                evaluation={"return": rec.ret, "steps": rec.steps, "success": rec.success},
                adapted=True,
            ))
        return records
