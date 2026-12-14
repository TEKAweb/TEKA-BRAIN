"""اجرای کنترل‌شدهٔ روتین (Routine Execution) - TEK01.4.1 فاز ۲.

روتینِ کشف‌شده «دستورِ کور» نیست: هر گام با مشاهدهٔ در دسترسِ عامل
(دیوارهای همسایه) اعتبارسنجی می‌شود، نتیجهٔ انتظار ثبت می‌شود، اجرا
مانیتور می‌شود و در شکست، کنترل با بازگشتِ امن به سیاستِ خودِ عامل ادامه
می‌یابد. هیچ گامی بدون اعتبارسنجی انجام نمی‌شود.

دو مسیر پس از پایان روتین (موفق یا لغو‌شده):
- continue_with_policy : ادامهٔ طبیعی اپیزود با سیاست عامل
- در لغو، همان مکانیزم است اما report.fallback_used=True می‌شود تا
  «شکستِ روتین» از «تحویلِ موفق» جدا بماند.

قرارداد خروجی: RoutineExecutionReport - همهٔ میدان‌ها از دادهٔ واقعی
پر می‌شوند؛ هیچ‌چیز شبیه‌سازیِ موفقیت نیست.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.learning.rl.agents import BaseAgent
from teka_brain.learning.rl.gridworld import ACTION_DELTAS, GridWorld
from teka_brain.memory.routine_registry import (
    RoutineRegistry, RoutineSelector, SelectionResult, RoutineRecord,
)
from teka_brain.memory.working import WorkingMemory

# نمادهای اکشن (همان قرارداد cognitive_loop.ACTION_NAMES_F)
SYMBOL_TO_ACTION = {"up": 0, "down": 1, "left": 2, "right": 3}
ACTION_TO_SYMBOL = {v: k for k, v in SYMBOL_TO_ACTION.items()}


class RoutineExecutionError(RuntimeError):
    """خطای کنترل‌شدهٔ اجرای روتین."""


@dataclass
class ExecutionStep:
    step: int
    state: int
    symbol: str
    precondition_ok: bool
    moved: bool
    reward: float
    done: bool


@dataclass
class RoutineExecutionReport:
    """خروجی ساخت‌یافتهٔ یک اجرای کنترل‌شده."""

    routine_id: Optional[str]
    selection: SelectionResult
    planned_len: int = 0
    actions_taken: int = 0
    bumps: int = 0
    aborted_at: Optional[int] = None          # اندیس گامِ لغو (۰ مبنا)
    completed: bool = False                   # دنباله تا آخر اجرا شد
    fallback_used: bool = False               # شکست روتین => بازگشت امن
    expected_success: float = 0.0             # اطمینانِ روتین پیش از اجرا
    steps_log: List[ExecutionStep] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routine_id": self.routine_id,
            "selection_reason": self.selection.reason,
            "selection_score": round(self.selection.score, 4),
            "planned_len": self.planned_len,
            "actions_taken": self.actions_taken,
            "bumps": self.bumps,
            "aborted_at": self.aborted_at,
            "completed": self.completed,
            "fallback_used": self.fallback_used,
            "expected_success": round(self.expected_success, 4),
            "duration_ms": round(self.duration_ms, 3),
        }


class RoutineExecutor:
    """اجرای کنترل‌شدهٔ روتین انتخابی روی محیط واقعی.

    - پیش‌شرط هر گام: خانهٔ هدف داخل مرزها و دیوار نباشد (قابل‌مشاهده از وضعیت فعلی)
    - پیش‌بینی نتیجه: اطمینانِ ثبت‌شدهٔ روتین (نه امید!)
    - مانیتورینگ: برخورد دیوار => لغو + بازگشت امن؛ سقف گام محیط محترم است
    - ارزیابی نتیجه: پاداش واقعی و پایان واقعی محیط
    """

    def __init__(self, registry: RoutineRegistry, selector: RoutineSelector,
                 working: Optional[WorkingMemory] = None) -> None:
        self.registry = registry
        self.selector = selector
        self.working = working

    # ---------- پیش‌شرط ----------
    def precondition_ok(self, env: GridWorld, state: int, symbol: str) -> bool:
        """خانهٔ هدفِ گام بعدی باید آزاد و داخل مرزها باشد (مشاهدهٔ مجاز)."""
        a = SYMBOL_TO_ACTION.get(symbol)
        if a is None:
            return False
        r, c = env._to_rc(state)
        dr, dc = ACTION_DELTAS[a]
        nr, nc = r + dr, c + dc
        return 0 <= nr < env.rows and 0 <= nc < env.cols and (nr, nc) not in env.walls

    def select_routine(self, *, context: str,
                       max_len: Optional[int] = None) -> SelectionResult:
        return self.selector.select(self.registry, context=context, max_len=max_len)

    # ---------- اجرای دنباله ----------
    def execute(self, env: GridWorld, agent: BaseAgent, state: int,
                rec: RoutineRecord, *, replay_push: Optional[Callable] = None
                ) -> Tuple[RoutineExecutionReport, int, float, bool]:
        """دنبالهٔ روتین را گام‌به‌گام با اعتبارسنجی اجرا می‌کند.

        خروجی: (گزارش، وضعیت نهایی، بازده جمع‌شده، پایان اپیزود؟)
        هر انتقال واقعی با learn() به عامل منتقل می‌شود (یادگیری از اجرای روتین
        مجاز است - روتین فقط «راهنمای کنش» است، نه جایگزین یادگیری).
        start_episode/end_episode با عهدهٔ caller است.
        """
        t0 = time.perf_counter()
        rep = RoutineExecutionReport(
            routine_id=rec.routine_id,
            selection=SelectionResult(rec.routine_id, rec.confidence(), "selected"),
            planned_len=len(rec.sequence),
            expected_success=rec.confidence())
        total, done, success = 0.0, False, False
        s = state
        for i, sym in enumerate(rec.sequence):
            if done or env.steps >= env.cfg.max_steps:
                # سقف گام محیط => تحویل به سیاست عامل (نه شکست روتین)
                break
            ok = self.precondition_ok(env, s, sym)
            if not ok:
                # پیش‌شرط رد شد => شکستِ کنترل‌شده؛ بازگشت امن
                rep.aborted_at = i
                rep.fallback_used = True
                rep.steps_log.append(ExecutionStep(
                    i, s, sym, False, False, 0.0, False))
                break
            a = SYMBOL_TO_ACTION[sym]
            step = env.step(a)
            total += step.reward
            rep.actions_taken += 1
            moved = step.obs != s
            if not moved and not step.done:
                rep.bumps += 1
            rep.steps_log.append(ExecutionStep(
                i, s, sym, True, moved, step.reward, step.done))
            a2 = None if step.done else agent.act(step.obs, greedy=False)
            agent.learn(s, a, step.reward, step.obs, step.done, a2)
            if replay_push is not None and not step.done:
                replay_push(s, a, step.reward, step.obs, False)
            if self.working is not None:
                self.working.push({"kind": "routine_step", "routine": rec.routine_id,
                                   "step": i, "symbol": sym},
                                  salience=0.6 if moved else 0.4)
            if step.done:
                done, success = True, step.success
                break
            s = step.obs
        rep.completed = (rep.aborted_at is None
                         and rep.actions_taken == len(rec.sequence))
        rep.duration_ms = (time.perf_counter() - t0) * 1000.0
        return rep, s, total, done

    # ---------- ادامهٔ اپیزود با سیاست عامل ----------
    def continue_with_policy(self, env: GridWorld, agent: BaseAgent, state: int,
                             report: RoutineExecutionReport,
                             *, replay_push: Optional[Callable] = None
                             ) -> Tuple[int, float, bool]:
        """ادامهٔ اپیزود با سیاست خودِ عامل تا پایان یا سقف گام."""
        total, done, success = 0.0, False, False
        s = state
        a = agent.act(s, greedy=False)
        while env.steps < env.cfg.max_steps:
            step = env.step(a)
            total += step.reward
            report.steps_log.append(ExecutionStep(
                -1, s, ACTION_TO_SYMBOL.get(a, "?"), True,
                step.obs != s, step.reward, step.done))
            if step.done:
                agent.learn(s, a, step.reward, step.obs, True, None)
                done, success = True, step.success
                break
            a2 = agent.act(step.obs, greedy=False)
            agent.learn(s, a, step.reward, step.obs, False, a2)
            if replay_push is not None:
                replay_push(s, a, step.reward, step.obs, False)
            s = step.obs
            a = a2
        return total, done, success
