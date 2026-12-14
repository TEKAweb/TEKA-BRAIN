"""حلقهٔ شناختی TEK01 - پیاده‌سازی کامل هفت مرحله (ترمیم B5).

چرخهٔ هفت‌مرحله‌ای در هر گام محیط:
OBSERVE -> REPRESENT -> REMEMBER -> PREDICT -> ACT -> EVALUATE -> ADAPT

در TEK01.3 همهٔ مراحل «واقعی»اند:
- OBSERVE  : مشاهدهٔ خام حالت + اعتبارسنجی (خطا => استثنای کنترل‌شده)
- REPRESENT: بازنمایی ساخت‌یافته (موقعیت، دیوارهای همسایه، علامت فاصلهٔ هدف)
- REMEMBER : ثبت تجربهٔ اپیزودیک با منشأ؛ تجربهٔ نامعتبر هرگز وارد نمی‌شود
- PREDICT  : پیش‌بینی بازده از جدول Q عامل + ثبت در فراشناخت
- ACT      : انتخاب اکشن توسط عامل
- EVALUATE : پاداش/پایان واقعی محیط؛ خطای پیش‌بینی واقعی محاسبه می‌شود
- ADAPT    : به‌روزرسانی Q (+ بازپخش اولویت‌دار اختیاری)

هر چرخه ردپای رویداد ساخت‌یافته می‌گذارد (رد ممیزی کامل - فاز ۹) و
تصمیم‌های مهم با Explainer ثبت می‌شوند (فاز ۵.E). هیچ مرحله‌ای شابه‌زیستی
نیست: هر خروجی از دادهٔ واقعی می‌آید یا صریحاً None می‌ماند.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from teka_brain.config import TEKConfig
from teka_brain.learning.rl.agents import BaseAgent, QLearningAgent
from teka_brain.learning.rl.gridworld import ACTION_DELTAS, GridWorld
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.replay import PrioritizedReplayBuffer, ReplayTransition
from teka_brain.memory.working import WorkingMemory


class CognitiveLoopError(RuntimeError):
    """خطای کنترل‌شدهٔ حلقهٔ شناختی - بدون کرش خام."""


@dataclass
class CycleRecord:
    """خروجی یک دور کامل حلقهٔ شناختی (یک اپیزود)."""

    observation: Any
    representation: Dict[str, Any]
    prediction: Optional[float]
    prediction_error: Optional[float]
    action: Optional[int]
    evaluation: Dict[str, Any]
    adapted: bool
    memory_ids: List[str] = field(default_factory=list)
    steps: int = 0


def represent_state(env: GridWorld, state: int) -> Dict[str, Any]:
    """بازنمایی ساخت‌یافتهٔ حالت (مرحلهٔ REPRESENT - واقعی و سبک).

    ویژگی‌ها: موقعیت (r,c)، دیوار در چهار جهت، علامت مؤلفهٔ فاصلهٔ هدف.
    """
    r, c = env._to_rc(state)
    gr, gc = env.goal
    walls = []
    for a, (dr, dc) in ACTION_DELTAS.items():
        nr, nc = r + dr, c + dc
        if not (0 <= nr < env.rows and 0 <= nc < env.cols) or (nr, nc) in env.walls:
            walls.append(ACTION_NAMES_F[a])
    return {
        "state": int(state),
        "row": r, "col": c,
        "walls_nearby": walls,
        "goal_delta_row": gr - r, "goal_delta_col": gc - c,
        "is_goal": (r, c) == env.goal,
    }


ACTION_NAMES_F = {0: "up", 1: "down", 2: "left", 3: "right"}


class CognitiveLoop:
    """ارکستراتور واقعی چرخهٔ OBSERVE..ADAPT با حافظه، فراشناخت و بازپخش."""

    def __init__(self, env: GridWorld, agent: BaseAgent, *, episodic: EpisodicMemory,
                 working: WorkingMemory, metacog: MetacognitiveMonitor,
                 replay: Optional[PrioritizedReplayBuffer] = None,
                 store=None, explain=None, context: str = "gridworld",
                 replay_every: int = 1) -> None:
        self.env = env
        self.agent = agent
        self.episodic = episodic
        self.working = working
        self.metacog = metacog
        self.replay = replay
        self.store = store
        self.explain = explain
        self.context = context
        self.replay_every = replay_every
        self.episodes_done = 0
        self.last_decision_id: Optional[str] = None

    # ---------- قراردادهای ورودی/خروجی ----------
    def _validate_state(self, s: int) -> None:
        if not isinstance(s, (int,)) or s < 0 or s >= self.env.n_states:
            raise CognitiveLoopError(f"مشاهدهٔ نامعتبر: state={s!r}")

    def _predict_return(self, state: int) -> Optional[float]:
        """پیش‌بینی بازده از Q عامل (برای RandomAgent: None - صادقانه)."""
        if isinstance(self.agent, QLearningAgent):
            return float(self.agent.Q[state].max())
        return None

    # ---------- چرخهٔ کامل ----------
    def run_cycle(self) -> CycleRecord:
        """یک اپیزود کامل با هفت مرحلهٔ واقعی در هر گام."""
        env, agent = self.env, self.agent
        agent.start_episode()
        s = env.reset()
        self._validate_state(s)

        # OBSERVE + REPRESENT
        rep = represent_state(env, s)
        self.metacog.record_visit(f"{self.context}|s{s}")
        self.working.push({"kind": "observation", "state": s, "repr": rep},
                          salience=0.6 if rep["is_goal"] else 0.4)

        memory_ids: List[str] = []
        a = agent.act(s, greedy=False)
        total, steps, success = 0.0, 0, False
        pred_first = self._predict_return(s)

        for _ in range(env.cfg.max_steps):
            step = env.step(a)
            total += step.reward
            steps += 1

            # REMEMBER: ثبت تجربهٔ انتقال (اعتبارسنجی داخلی؛ خطا => قطع ثبت)
            try:
                exp_id, _dup = self.episodic.add_transition(
                    s, a, step.reward, step.obs, step.done,
                    context=self.context, episode_id=f"ep{self.episodes_done}",
                    importance=0.8 if step.success else 0.4,
                    confidence=1.0 if step.done else 0.5)
                memory_ids.append(exp_id)
                # تداعی هم‌رخدادی در پنجرهٔ کوتاه حافظهٔ کاری
                self.working.push({"kind": "experience", "id": exp_id, "state": s},
                                  salience=0.7 if step.success else 0.35)
            except ValueError as exc:
                # تجربهٔ نامعتبر هرگز وارد حافظه نمی‌شود؛ رویداد ثبت می‌شود
                if self.store:
                    self.store.record_event("loop", "invalid_experience_rejected",
                                            level="error", data={"error": str(exc)})
                self.episodic.rejected += 1

            # EVALUATE: خطای پیش‌بینی گام بر پایهٔ Q پیش از به‌روزرسانی
            pred = self._predict_return(s)
            if pred is not None and self.store:
                pe = step.reward + (0.0 if step.done else pred) - pred
                self.store.record_event("loop", "prediction_error",
                                        data={"state": s, "error": round(pe, 6)})

            s2 = step.obs
            self._validate_state(s2)
            if step.done:
                # انتقال پایانی: یادگیری با done=True و بدون اکشن بعدی
                success = step.success
                if isinstance(agent, QLearningAgent):
                    agent.learn(s, a, step.reward, s2, True, None)
                if self.replay is not None:
                    td = step.reward - float(self.agent.Q[s, a])
                    self.replay.push(ReplayTransition(s, a, step.reward, s2, True), td)
                break

            # ADAPT: به‌روزرسانی Q با اکشن واقعی بعدی (قطع‌سازی واتکینز درست)
            a2 = agent.act(s2, greedy=False)
            if isinstance(agent, QLearningAgent):
                agent.learn(s, a, step.reward, s2, False, a2)
            if self.replay is not None:
                td = step.reward + self.agent.gamma * float(self.agent.Q[s2].max()) \
                     - float(self.agent.Q[s, a])
                self.replay.push(ReplayTransition(s, a, step.reward, s2, False), td)
            # حافظهٔ کاری: نگه‌داشت زمینهٔ اخیر
            self.working.push({"kind": "transition", "s": s, "a": a, "r": step.reward},
                              salience=0.5)
            s, a = s2, a2

        # بازپخش اولویت‌دار (بدون تعامل تازه با محیط)
        replay_report = None
        if (self.replay is not None and self.replay.ready()
                and self.episodes_done % self.replay_every == 0):
            replay_report = self.replay.replay_into(self.agent)

        # فراشناخت در سطح اپیزود
        self.metacog.record_prediction(
            self.context, predicted=pred_first if pred_first is not None else 0.0,
            actual=total, confidence=self.metacog.measured_confidence(self.context),
            success=success)
        if not success and steps > 0:
            self.metacog.record_mistake(f"{self.context}|s{s}", a)

        # توضیح‌پذیری تصمیم (فاز ۵.E) - ثبت مهم‌ترین تصمیم اپیزود
        if self.explain is not None and self.store is not None:
            self.last_decision_id = self.explain.record(
                context=f"episode:{self.episodes_done}",
                memories=memory_ids[-3:], evidence=[],
                strategy=f"{agent.name}+epsilon-greedy",
                confidence=self.metacog.measured_confidence(self.context),
                expected=pred_first, actual=total,
                success=success, steps=steps)

        self.episodes_done += 1
        agent.end_episode()
        if self.store:
            self.store.record_event("loop", "cycle_complete", data={
                "episode": self.episodes_done - 1, "return": round(total, 4),
                "steps": steps, "success": success,
                "replay_td_before": replay_report.mean_td_before if replay_report else None,
                "replay_td_after": replay_report.mean_td_after if replay_report else None})
        return CycleRecord(
            observation=s, representation=rep, prediction=pred_first,
            prediction_error=(total - pred_first) if pred_first is not None else None,
            action=a, evaluation={"return": total, "steps": steps, "success": success,
                                  "replay": replay_report.__dict__ if replay_report else None},
            adapted=True, memory_ids=memory_ids, steps=steps)

    def run(self, episodes: int = 1) -> List[CycleRecord]:
        return [self.run_cycle() for _ in range(episodes)]
