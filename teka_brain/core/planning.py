"""برنامه‌ریز سبک درونی - TEK01.4.1 فاز ۵.

قلمرو صادقانه: این «استدلال سبک» مبتنی بر شواهد است، نه استدلال نمادین عمومی.
- تجزیهٔ مسئله به زیرهدف صریح (با وابستگی DAG)
- تولید جایگزین: (۱) برنامهٔ روتین‌محور، (۲) برنامهٔ سیاست‌محور، (۳) اکتشاف محض
- مقایسهٔ شواهد: نتیجهٔ انتظار هر جایگزین از دادهٔ واقعی (اطمینان روتین،
  ارزش Q شبیه‌سازی‌شده، هیچ) می‌آید - نه از «توضیح تولیدشده»
- ارزیابی تصمیم با نتیجهٔ واقعی (نه با زیبایی روایت)
- پایش برنامه: انحراف از مسیر موردانتظار => اصلاح/بازبرنامه‌ریزی
- انتخاب راهبرد: بر پایهٔ آمار فراشناختی (نرخ موفقیت هر راهبرد)

هشدار پروژه: توضیحِ تولیدشده شاهد کیفیت استدلال نیست؛ فقط نتیجه و شواهد.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from teka_brain.learning.rl.gridworld import ACTION_DELTAS, GridWorld
from teka_brain.learning.rl.agents import BaseAgent, QLearningAgent
from teka_brain.memory.routine_registry import (RoutineRegistry,
                                                RoutineSelector,
                                                SelectionResult)


class PlanningError(RuntimeError):
    """خطای کنترل‌شدهٔ برنامه‌ریزی."""


@dataclass
class Subgoal:
    """زیرهدف صریح با وابستگی و معیار ارزیابی."""

    id: str
    description: str
    target: Tuple[int, int]                 # (r,c) هدف مکانی
    depends_on: List[str] = field(default_factory=list)
    done: bool = False
    progress: float = 0.0                   # [0,1] - از فاصلهٔ واقعی


@dataclass
class PlanCandidate:
    """یک جایگزین برنامه با شواهدِ قابل‌بررسی."""

    strategy: str                       # routine | policy | explore
    steps: List[str]                    # دنبالهٔ نماد اکشن ("up"...)
    expected_success: float             # از دادهٔ واقعی
    expected_steps: int
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    """برنامهٔ انتخاب‌شده + جایگزین‌های ردشده (شفافیت کامل)."""

    chosen: PlanCandidate
    alternatives: List[PlanCandidate]
    subgoals: List[Subgoal]
    decided_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chosen": {"strategy": self.chosen.strategy,
                       "steps": list(self.chosen.steps),
                       "expected_success": round(self.chosen.expected_success, 4),
                       "evidence": self.chosen.evidence},
            "alternatives": [{"strategy": a.strategy,
                              "expected_success": round(a.expected_success, 4)}
                             for a in self.alternatives],
            "n_subgoals": len(self.subgoals),
        }


@dataclass
class PlanMonitorReport:
    """گزارش پایش اجرای برنامه - انحراف واقعی، نه تصور."""

    followed: int
    deviations: int
    replanned: bool
    success: Optional[bool] = None


class LightweightPlanner:
    """برنامه‌ریز سبک با تولید جایگزین، مقایسهٔ شواهد و پایش انحراف.

    TEK01.5.1 (سازوکار meta_steering): با تزریق ``metacog``، امیدِ ریاضی
    کاندیداهای policy/explore با نرخ موفقیت واقعی همان راهبرد (ثبت‌شدهٔ
    درون‌حلقه‌ای) تعدیل می‌شود: adj = expected + w × (rate − 0.5)؛ با
    shrinkage امن (فقط وقتی n ≥ min_n، اطمینان روتین هرگز دست‌نخورده —
    زنجیرهٔ شواهد خودش را دارد). بدون metacog، رفتار دقیقاً legacy است.
    """

    META_W = 0.2
    META_MIN_N = 5

    def __init__(self, registry: Optional[RoutineRegistry] = None,
                 selector: Optional[RoutineSelector] = None,
                 *, horizon: int = 6, max_candidates: int = 3,
                 metacog: Any = None) -> None:
        self.registry = registry
        self.selector = selector or RoutineSelector()
        self.horizon = horizon
        self.max_candidates = max_candidates
        self.metacog = metacog

    # ---------- تجزیه ----------
    def decompose(self, env: GridWorld, state: int) -> List[Subgoal]:
        """تجزیهٔ رسیدن به هدف: تعیین موقعیت فعلی نسبت به هدف (زیرهدف مکانی)."""
        r, c = env._to_rc(state)
        gr, gc = env.goal
        subs: List[Subgoal] = []
        # راهبرد تجزیهٔ صریح: نخست هم‌ترازی سطر، سپس هم‌ترازی ستون
        # (معیار ارزیابی واقعی: فاصلهٔ چبیشف کاهش‌یافته)
        if r != gr:
            subs.append(Subgoal(
                id="sg_row", description=f"هم‌ترازی سطر با هدف ({gr})",
                target=(gr, c), depends_on=[],
                progress=1.0 - abs(gr - r) / max(1, env.rows)))
        if c != gc:
            deps = ["sg_row"] if subs else []
            subs.append(Subgoal(
                id="sg_col", description=f"هم‌ترازی ستون با هدف ({gc})",
                target=(gr, gc), depends_on=deps,
                progress=1.0 - abs(gc - c) / max(1, env.cols)))
        return subs

    # ---------- تولید جایگزین ----------
    def _candidate_routine(self, env: GridWorld, state: int, context: str
                           ) -> Optional[PlanCandidate]:
        if self.registry is None:
            return None
        sel: SelectionResult = self.selector.select(self.registry,
                                                    context=context,
                                                    max_len=self.horizon)
        if sel.routine_id is None:
            return None
        rec = self.registry.load(sel.routine_id)
        if rec is None:
            return None
        return PlanCandidate(
            strategy="routine", steps=list(rec.sequence),
            expected_success=rec.confidence(),
            expected_steps=len(rec.sequence),
            evidence={"routine_id": rec.routine_id,
                      "validated_outcomes": rec.occurrences,
                      "selection_score": sel.score})

    def _candidate_policy(self, env: GridWorld, agent: BaseAgent,
                          state: int) -> PlanCandidate:
        """شبیه‌سازی حریصانهٔ سیاست تا افق - بدون تعامل با محیط واقعی."""
        steps: List[str] = []
        s = state
        expected = 0.0
        look = env
        if isinstance(agent, QLearningAgent):
            for _ in range(self.horizon):
                a = agent.greedy_action(s)
                r, c = look._to_rc(s)
                dr, dc = ACTION_DELTAS[a]
                nr, nc = r + dr, c + dc
                blocked = (not (0 <= nr < look.rows and 0 <= nc < look.cols)
                           or (nr, nc) in look.walls)
                if blocked:
                    break
                s = look._to_idx((nr, nc))
                expected += look.cfg.step_reward
                steps.append({0: "up", 1: "down", 2: "left", 3: "right"}[a])
                if (nr, nc) == look.goal:
                    expected += look.cfg.goal_reward
                    break
        return PlanCandidate(strategy="policy", steps=steps,
                             expected_success=min(1.0, max(0.0, 0.5 + expected)),
                             expected_steps=len(steps),
                             evidence={"simulated_return": round(expected, 4)})

    def _candidate_explore(self) -> PlanCandidate:
        return PlanCandidate(strategy="explore", steps=[],
                             expected_success=0.1, expected_steps=0,
                             evidence={"rationale": "بدون شواهد کافی - اکتشاف"})

    def _meta_adjusted(self, cand: PlanCandidate) -> Tuple[float, Optional[Dict[str, Any]]]:
        """تعدیل فراشنویتی امید ریاضی کاندیدا (policy/explore؛ روتین مستثنی)."""
        if self.metacog is None or cand.strategy == "routine":
            return cand.expected_success, None
        try:
            eff = self.metacog.strategy_effectiveness().get(cand.strategy)
        except Exception:  # noqa: BLE001 - فراشنویت گزینه است نه وابستگی حیاتی
            eff = None
        if not eff or int(eff.get("n", 0)) < self.META_MIN_N:
            return cand.expected_success, None
        rate = float(eff.get("success_rate", 0.5))
        adj = cand.expected_success + self.META_W * (rate - 0.5)
        return adj, {"meta_rate": round(rate, 4), "meta_n": int(eff["n"]),
                     "meta_adjusted": round(adj, 4)}

    def generate(self, env: GridWorld, agent: BaseAgent, state: int,
                 context: str = "gridworld") -> Plan:
        """تولید جایگزین‌ها، مقایسهٔ شواهد، انتخاب شفاف."""
        cands: List[PlanCandidate] = []
        cr = self._candidate_routine(env, state, context)
        if cr is not None:
            cands.append(cr)
        cp = self._candidate_policy(env, agent, state)
        if cp.steps:
            cands.append(cp)
        cands.append(self._candidate_explore())
        scored: List[Tuple[float, PlanCandidate]] = []
        for c in cands:
            adj, meta = self._meta_adjusted(c)
            if meta is not None:
                c.evidence = {**c.evidence, **meta}
            scored.append((adj, c))
        scored.sort(key=lambda t: -t[0])
        chosen = scored[0][1]
        plan = Plan(chosen=chosen,
                    alternatives=[c for _, c in scored[1:self.max_candidates]],
                    subgoals=self.decompose(env, state),
                    decided_at=time.time())
        return plan

    # ---------- پایش و اصلاح ----------
    def monitor_step(self, plan: Plan, step_index: int, expected_symbol: str,
                     actually_moved: bool) -> PlanMonitorReport:
        """پایش یک گام: انحراف = گامِ برنامه اجرا نشد یا حرکت ممنوع رخ داد."""
        deviation = (step_index >= len(plan.chosen.steps)
                     or plan.chosen.steps[step_index] != expected_symbol
                     or not actually_moved)
        return PlanMonitorReport(followed=0 if deviation else 1,
                                 deviations=1 if deviation else 0,
                                 replanned=False)

    def replan_on_deviation(self, env: GridWorld, agent: BaseAgent, state: int,
                            context: str = "gridworld") -> Plan:
        """بازبرنامه‌ریزی از وضعیت واقعی فعلی (نه وضعیت موردانتظار)."""
        return self.generate(env, agent, state, context)
