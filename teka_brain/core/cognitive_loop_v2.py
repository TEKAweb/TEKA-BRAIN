"""حلقهٔ شناختی یکپارچهٔ چهارده‌مرحله‌ای - TEK01.4.1 فاز ۴.

ارتقای حلقهٔ هفت‌مرحله‌ای TEK01.3 به چرخهٔ عملیاتیِ یکپارچه؛ در هر گام محیط:

 PERCEIVE -> IDENTIFY_CONTEXT -> WM_RETRIEVE -> ASSOCIATIVE_RETRIEVE ->
 ROUTINE_SELECT -> KNOWLEDGE_RETRIEVE -> PLAN -> ACT -> EXECUTE ->
 OBSERVE -> STORE -> LEARN_EVALUATE || (پایان اپیزود) CONSOLIDATE -> METACOGNITION

قرارداد هر مرحله: StageResult (نام، موفقیت، خروجی، خطای کنترل‌شده، زمان).
- هر مرحله مستقل و جایگزین‌پذیر است (StageProtocol) - هیچ مرحله‌ای شابه‌زیستی نیست.
- خطا در هر مرحله هرگز کرش خام نیست: ثبت + تداوم با خروجی degrade‌شدهٔ صادقانه.
- کارایی هر مرحله اندازه‌گیری می‌شود (میانگین میلی‌ثانیه به‌ازای گام).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

import numpy as np

from teka_brain.config import derive_seed
from teka_brain.core.decision import CognitiveDecisionPolicy
from teka_brain.core.planning import LightweightPlanner, Plan
from teka_brain.core.routine_exec import RoutineExecutor, SYMBOL_TO_ACTION
from teka_brain.learning.rl.agents import BaseAgent, QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld, ACTION_DELTAS
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import LogicalStepClock, WorkingMemory

ACTION_TO_SYMBOL = {0: "up", 1: "down", 2: "left", 3: "right"}


@dataclass
class StageResult:
    """قرارداد خروجی هر مرحله - هیچ میدانی بدون دادهٔ واقعی پر نمی‌شود."""

    stage: str
    ok: bool
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0


class Stage(Protocol):
    """قرارداد مرحله - جایگزین‌پذیر و مستقلاً آزمون‌پذیر."""

    name: str

    def run(self, ctx: "CycleContext") -> StageResult: ...


@dataclass
class CycleContext:
    """حمل‌کنندهٔ وضعیت یک گام میان مراحل (قرارداد ورودی/خروجی میان مراحل)."""

    env: GridWorld
    agent: BaseAgent
    state: int
    context_name: str = "gridworld"
    episode_idx: int = 0
    step_idx: int = 0
    # خروجی‌های مراحل (هر مرحله می‌تواند از خروجی مراحل پیشین استفاده کند)
    perception: Dict[str, Any] = field(default_factory=dict)
    wm_items: List[Any] = field(default_factory=list)
    associated: List[Any] = field(default_factory=list)
    selection: Any = None                      # SelectionResult
    routine_record: Any = None                 # RoutineRecord یا None
    knowledge: List[Dict[str, Any]] = field(default_factory=list)
    plan: Optional[Plan] = None
    action: Optional[int] = None
    step_result: Any = None                    # StepResult محیط
    stage_timings: Dict[str, float] = field(default_factory=dict)


class BaseStage:
    """زیرساخت مشترک مراحل: زمان‌سنجی + خطای کنترل‌شده + ثبت رویداد."""

    name = "base"

    def __init__(self, store: Optional[MemoryStore] = None) -> None:
        self.store = store

    def run(self, ctx: "CycleContext") -> StageResult:
        t0 = time.perf_counter()
        try:
            out = self._run(ctx)
            res = StageResult(self.name, True, output=out)
        except Exception as exc:  # noqa: BLE001 - خطای کنترل‌شده، هرگز کرش خام
            res = StageResult(self.name, False, error=f"{type(exc).__name__}: {exc}")
            if self.store:
                self.store.record_event("loop_v2", f"{self.name}_error",
                                        level="error", data={"error": res.error})
        res.duration_ms = (time.perf_counter() - t0) * 1000.0
        ctx.stage_timings[self.name] = (ctx.stage_timings.get(self.name, 0.0)
                                        + res.duration_ms)
        return res

    def _run(self, ctx: "CycleContext") -> Any:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# مراحل ۱..۷
# ---------------------------------------------------------------------------

class PerceiveStage(BaseStage):
    """۱) مشاهدهٔ خام + اعتبارسنجی (خطا => استثنای کنترل‌شدهٔ مرحله)."""

    name = "perceive"

    def _run(self, ctx: CycleContext) -> Dict[str, Any]:
        if not isinstance(ctx.state, int) or not (0 <= ctx.state < ctx.env.n_states):
            raise ValueError(f"مشاهدهٔ نامعتبر: {ctx.state!r}")
        from teka_brain.core.cognitive_loop import represent_state
        rep = represent_state(ctx.env, ctx.state)
        ctx.perception = rep
        return rep


class IdentifyContextStage(BaseStage):
    """۲) شناسایی زمینه - نام چیدمان/وظیفه برای انتخاب روتین."""

    name = "identify_context"

    def _run(self, ctx: CycleContext) -> str:
        ctx.context_name = f"gridworld:{ctx.env.cfg.wall_layout}"
        return ctx.context_name


class WorkingMemoryStage(BaseStage):
    """۳) بازیابی حافظهٔ کاری: پنجرهٔ کوتاه زمینهٔ اخیر."""

    name = "wm_retrieve"

    def __init__(self, working: WorkingMemory, store=None) -> None:
        super().__init__(store)
        self.working = working

    def _run(self, ctx: CycleContext) -> List[Any]:
        self.working.push({"kind": "observation", "state": ctx.state,
                           "step": ctx.step_idx}, salience=0.4)
        ctx.wm_items = self.working.snapshot_contents()[-5:]
        return ctx.wm_items


class AssociativeStage(BaseStage):
    """۴) بازیابی تداعی از وضعیت فعلی (گراف تداعی).

    ترمیم TEK01.5.1-A2 (ممیزی فاز ۰): کلید بازیابی با فرمت
    ``EpisodicMemory.state_key`` ساخته می‌شود (زمینه|sN)؛ نسخهٔ قبلی کلید خام
    ``str(state)`` را می‌پرسید و cue همیشه تهی بود.
    """

    name = "associative_retrieve"

    def __init__(self, associations: Optional[AssociationEngine],
                 store=None) -> None:
        super().__init__(store)
        self.associations = associations

    def _run(self, ctx: CycleContext) -> List[Any]:
        if self.associations is None:
            ctx.associated = []
            return []
        hits = self.associations.retrieve_for_state(int(ctx.state),
                                                    ctx.context_name, k=5)
        ctx.associated = hits
        return hits


class RoutineStage(BaseStage):
    """۵) انتخاب روتین زمینه‌آگاه - با شواهد ناکافی امتناع می‌کند."""

    name = "routine_select"

    def __init__(self, executor: RoutineExecutor, store=None) -> None:
        super().__init__(store)
        self.executor = executor

    def _run(self, ctx: CycleContext) -> Any:
        sel = self.executor.select_routine(context=ctx.context_name)
        ctx.selection = sel
        if sel.routine_id is not None:
            ctx.routine_record = self.executor.registry.load(sel.routine_id)
        return sel


class KnowledgeStage(BaseStage):
    """۶) بازیابی دانش معنایی مرتبط با زمینه و وضعیت جاری.

    ترمیم TEK01.5.1-A3 (ممیزی فاز ۰): تثبیت واقعیت‌ها را با subject
    ``state:<s>`` می‌نویسد؛ پرسشِ وضعیت-محور (هم‌فرمت با تثبیت) به پرسشِ
    زمینه-محور افزوده شد (اولویت با واقعیت‌های زمینه، سقف ۵ حفظ شده).
    """

    name = "knowledge_retrieve"

    def __init__(self, semantic: Optional[SemanticMemory], store=None) -> None:
        super().__init__(store)
        self.semantic = semantic

    def _run(self, ctx: CycleContext) -> List[Dict[str, Any]]:
        if self.semantic is None:
            ctx.knowledge = []
            return []
        facts = self.semantic.query(subject=ctx.context_name)
        facts = facts + self.semantic.facts_for_state(int(ctx.state))
        ctx.knowledge = facts[:5]
        return ctx.knowledge


class PlanStage(BaseStage):
    """۷) استدلال و برنامه‌ریزی: تولید جایگزین + مقایسهٔ شواهد."""

    name = "plan"

    def __init__(self, planner: LightweightPlanner, store=None) -> None:
        super().__init__(store)
        self.planner = planner

    def _run(self, ctx: CycleContext) -> Plan:
        plan = self.planner.generate(ctx.env, ctx.agent, ctx.state,
                                     ctx.context_name)
        ctx.plan = plan
        return plan


# ---------------------------------------------------------------------------
# مراحل ۸..۱۲
# ---------------------------------------------------------------------------

class ActStage(BaseStage):
    """۸) انتخاب اکشن: اولویت با برنامهٔ روتینِ اعتبارسنجی‌شده،
    در غیاب آن یا ردِ پیش‌شرط، سیاست عامل (بازگشت امن داخل گام).

    TEK01.5.1: با نصب ``decision`` (سیاست تصمیم شناختی، opt-in) گام‌های
    policy/explore معنای واقعی می‌گیرند و خروجی مراحل شناختی وارد تصمیم
    می‌شود؛ در غیاب آن رفتار دقیقاً legacy است.
    """

    name = "act"

    def __init__(self, store=None,
                 decision: Optional[CognitiveDecisionPolicy] = None) -> None:
        super().__init__(store)
        self.decision = decision

    def _run(self, ctx: CycleContext) -> int:
        plan = ctx.plan
        if (plan is not None and plan.chosen.strategy == "routine"
                and ctx.routine_record is not None):
            i = ctx.step_idx
            seq = ctx.routine_record.sequence
            if i < len(seq):
                sym = seq[i]
                a = SYMBOL_TO_ACTION.get(sym)
                if a is not None:
                    # پیش‌شرط: خانهٔ هدف آزاد (مشاهدهٔ مجاز) - وگرنه بازگشت به سیاست
                    r, c = ctx.env._to_rc(ctx.state)
                    dr, dc = ACTION_DELTAS[a]
                    nr, nc = r + dr, c + dc
                    inside = 0 <= nr < ctx.env.rows and 0 <= nc < ctx.env.cols
                    if inside and (nr, nc) not in ctx.env.walls:
                        ctx.action = a
                        if self.decision is not None:
                            self.decision.note_routine_step(
                                ctx, ctx.routine_record.routine_id,
                                len(seq), True)
                        return a
                    if self.decision is not None:
                        self.decision.note_routine_step(
                            ctx, ctx.routine_record.routine_id,
                            len(seq), False)
        if self.decision is not None:
            a, _trace = self.decision.decide(ctx)
            ctx.action = a
            return a
        a = ctx.agent.act(ctx.state, greedy=False)
        ctx.action = a
        return a


class ExecuteStage(BaseStage):
    """۹) اجرای کنترل‌شده: گام واقعی محیط (نتیجه از محیط می‌آید، نه از امید)."""

    name = "execute"

    def _run(self, ctx: CycleContext) -> Any:
        if ctx.action is None:
            raise ValueError("اکشنی برای اجرا وجود ندارد")
        step = ctx.env.step(ctx.action)
        ctx.step_result = step
        return {"reward": step.reward, "obs": step.obs, "done": step.done,
                "success": step.success, "moved": step.obs != ctx.state}


class ObserveStage(BaseStage):
    """۱۰) مشاهدهٔ نتیجه: ارزیابی واقعی در برابر انتظار برنامه.

    TEK01.5.1: برخورد واقعی (عدم جابه‌جایی) با سیاست تصمیم شناختی در
    حافظهٔ کاری ثبت می‌شود (ورودی سازوکار wm_guard)؛ در حالت legacy
    هیچ ثبت جدیدی رخ نمی‌دهد.
    """

    name = "observe"

    def __init__(self, store=None,
                 decision: Optional[CognitiveDecisionPolicy] = None) -> None:
        super().__init__(store)
        self.decision = decision

    def _run(self, ctx: CycleContext) -> Dict[str, Any]:
        step = ctx.step_result
        plan = ctx.plan
        expected_deviation = None
        if plan is not None and plan.chosen.strategy == "routine":
            i = ctx.step_idx
            expected_deviation = (i >= len(plan.chosen.steps)
                                  or plan.chosen.steps[i]
                                  != ACTION_TO_SYMBOL.get(ctx.action))
        if self.decision is not None:
            self.decision.record_bump(ctx)
        return {"reward": step.reward, "done": step.done,
                "success": step.success, "plan_deviation": expected_deviation}


class StoreStage(BaseStage):
    """۱۱) ذخیرهٔ تجربه (اپیزودیک + تداعی هم‌رخدادی)."""

    name = "store_experience"

    def __init__(self, episodic: EpisodicMemory,
                 associations: Optional[AssociationEngine],
                 working: WorkingMemory, store=None) -> None:
        super().__init__(store)
        self.episodic = episodic
        self.associations = associations
        self.working = working

    def _run(self, ctx: CycleContext) -> Any:
        step = ctx.step_result
        exp_id, _dup = self.episodic.add_transition(
            ctx.state, ctx.action, step.reward, step.obs, step.done,
            context=ctx.context_name, episode_id=f"ep{ctx.episode_idx}",
            importance=0.8 if step.success else 0.4,
            confidence=1.0 if step.done else 0.5)
        self.working.push({"kind": "experience", "id": exp_id, "state": ctx.state},
                          salience=0.7 if step.success else 0.35)
        if self.associations is not None:
            # ترمیم TD-17 (ممیزی TEK01.5): جفت‌سازی تجربهٔ قبلی و فعلی —
            # فراخوانی تک‌عضوی قبلی هرگز یالی نمی‌ساخت و جدول association
            # درون حلقه همیشه خالی می‌ماند.
            prev = getattr(self, "_prev_exp_id", None)
            if ctx.step_idx == 0 or prev is None:
                self._prev_exp_id = exp_id
            else:
                self.associations.associate_co_occurrence([prev, exp_id])
                self._prev_exp_id = exp_id
        return {"experience_id": exp_id}


class LearnEvaluateStage(BaseStage):
    """۱۲) یادگیری و ارزیابی: به‌روزرسانی Q با انتقال واقعی."""

    name = "learn_evaluate"

    def __init__(self, store: Optional[MemoryStore] = None) -> None:
        super().__init__(store)
        self.pending: Optional[Dict[str, Any]] = None

    def _run(self, ctx: CycleContext) -> Any:
        step = ctx.step_result
        if isinstance(ctx.agent, QLearningAgent):
            ctx.agent.learn(ctx.state, ctx.action, step.reward, step.obs,
                            step.done, None)
        return {"learned": isinstance(ctx.agent, QLearningAgent),
                "reward": step.reward, "done": step.done}


# ---------------------------------------------------------------------------
# مراحل پایانی اپیزود ۱۳..۱۴
# ---------------------------------------------------------------------------

class ConsolidateStage(BaseStage):
    """۱۳) تثبیت حافظه (پایان اپیزود) - اتصال به زیرسیستم تثبیت موجود."""

    name = "consolidate"

    def __init__(self, consolidate_fn: Optional[Callable] = None,
                 store=None) -> None:
        super().__init__(store)
        self.consolidate_fn = consolidate_fn

    def _run(self, ctx: CycleContext) -> Any:
        if self.consolidate_fn is None:
            return {"consolidated": 0}
        return self.consolidate_fn()


class MetacognitionStage(BaseStage):
    """۱۴) فراشنویت: ثبت پیش‌بینی/نتیجهٔ اپیزود با اطمینان اندازه‌گیری‌شده."""

    name = "metacognition"

    def __init__(self, metacog: MetacognitiveMonitor, store=None) -> None:
        super().__init__(store)
        self.metacog = metacog
        self.episode_prediction: Optional[float] = None

    def _run(self, ctx: CycleContext) -> Any:
        step = ctx.step_result
        success = bool(step.success) if step is not None else False
        actual = float(step.reward) if step is not None else 0.0
        pred = self.episode_prediction or 0.0
        self.metacog.record_prediction(
            ctx.context_name, predicted=pred, actual=actual,
            confidence=self.metacog.measured_confidence(ctx.context_name),
            success=success)
        return {"recorded": True, "success": success}


# ---------------------------------------------------------------------------
# حلقهٔ یکپارچه
# ---------------------------------------------------------------------------

@dataclass
class StageStats:
    """آمار کارایی هر مرحله (میانگین میلی‌ثانیه به‌ازای گام)."""

    calls: Dict[str, int] = field(default_factory=dict)
    total_ms: Dict[str, float] = field(default_factory=dict)

    def add(self, name: str, ms: float) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        self.total_ms[name] = self.total_ms.get(name, 0.0) + ms

    def mean_ms(self, name: str) -> float:
        c = self.calls.get(name, 0)
        return self.total_ms.get(name, 0.0) / c if c else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {name: {"calls": self.calls.get(name, 0),
                       "mean_ms": round(self.mean_ms(name), 4)}
                for name in self.total_ms}


class IntegratedCognitiveLoop:
    """چرخهٔ عملیاتی ۱۴ مرحله‌ای با مراحل جایگزین‌پذیر و رد ممیزی کامل."""

    def __init__(self, env: GridWorld, agent: BaseAgent, *,
                 working: WorkingMemory, episodic: EpisodicMemory,
                 metacog: MetacognitiveMonitor,
                 associations: Optional[AssociationEngine] = None,
                 semantic: Optional[SemanticMemory] = None,
                 executor: Optional[RoutineExecutor] = None,
                 planner: Optional[LightweightPlanner] = None,
                 consolidate_fn: Optional[Callable] = None,
                 store: Optional[MemoryStore] = None,
                 decision: Optional[CognitiveDecisionPolicy] = None,
                 lifecycle=None,
                 lifecycle_every: int = 25) -> None:
        self.env = env
        self.agent = agent
        self.store = store
        self.decision = decision
        self.working = working
        # ترمیم قطعیت اجرا (root-cause: test_decision_mode_deterministic_same_seed):
        # تخلیه/برجستگی حافظهٔ کاری با ساعت پیش‌فرض (زمان واقعی) به سرعت اجرا
        # وابسته بود؛ چون سیگنال نگهبان وزنی تصمیم فقط از برخوردهای زنده‌ماندهٔ
        # همین اپیزود تغذیه می‌شود، دو نمونهٔ مستقل با یک seed می‌توانستند واگرا
        # شوند. حلقه وقتی مصرف‌کننده ساعت صریحی نداده باشد، ساعت منطقی گامی
        # تزریق می‌کند (قرارداد TD-04) تا سنّ آیتم‌ها بر حسب گام شناختی باشد —
        # قطعی و مستقل از سرعت اجرا. ساعت صریحِ داده‌شده محترم شمرده می‌شود.
        self._wm_clock = None
        if getattr(working, "uses_default_clock", False):
            self._wm_clock = LogicalStepClock()
            working.set_now_provider(self._wm_clock)
        # TEK01.6 فاز ۳.۴: چرخهٔ نگهداشت حافظه (opt-in) — هر
        # lifecycle_every اپیزود یک بار در پایان اپیزود اجرا می‌شود؛
        # None = رفتار legacy (هیچ چرخه‌ای درون حلقه اجرا نمی‌شود).
        self.lifecycle = lifecycle
        self.lifecycle_every = max(1, int(lifecycle_every))
        self.last_lifecycle_report = None
        self.stage_stats = StageStats()
        self.errors: List[Dict[str, Any]] = []
        # مراحل پیش‌فرض - هر یک جایگزین‌پذیر با نصب نمونهٔ دیگر
        self.stages: List[Stage] = [
            PerceiveStage(store),
            IdentifyContextStage(store),
            WorkingMemoryStage(working, store),
            AssociativeStage(associations, store),
            RoutineStage(executor, store) if executor else _NullStage("routine_select", store),
            KnowledgeStage(semantic, store),
            PlanStage(planner, store) if planner else _NullStage("plan", store),
            ActStage(store, decision),
            ExecuteStage(store),
            ObserveStage(store, decision),
            StoreStage(episodic, associations, working, store),
            LearnEvaluateStage(store),
            ConsolidateStage(consolidate_fn, store),
            MetacognitionStage(metacog, store),
        ]
        self.episodes_done = 0
        self.episode_records: List[Dict[str, Any]] = []

    def replace_stage(self, name: str, stage: Stage) -> None:
        """جایگزینی صریح یک مرحله (قابلیت تعویض‌پذیری - قرارداد فاز ۴)."""
        for i, s in enumerate(self.stages):
            if s.name == name:
                self.stages[i] = stage
                return
        raise KeyError(f"مرحله‌ای به نام {name} وجود ندارد")

    def run_step_cycle(self, ctx: CycleContext, *, episode_end: bool = False
                       ) -> List[StageResult]:
        """یک دور کامل ۱۴ مرحله‌ای برای گام جاری.

        قرارداد پایان اپیزود (ترمیم TD-01، ممیزی TEK01.5): در پایان اپیزود فقط
        مراحل ۱۳–۱۴ (تثبیت/فراشنویت) اجرا می‌شوند؛ مراحل ۱–۱۲ هرگز دوباره اجرا
        نمی‌شوند (در نسخهٔ قبلی، پایان اپیزود یک گام واقعی اضافی به محیط و حافظه
        تحمیل می‌کرد).
        """
        results: List[StageResult] = []
        if not episode_end and self._wm_clock is not None:
            # یک تیک زمان منطقی به‌ازای هر گام شناختی (نه پایان اپیزود):
            # سنّ آیتم‌های حافظهٔ کاری = فاصلهٔ گامی، مستقل از زمان دیوار.
            self._wm_clock.advance()
        for stage in self.stages:
            is_end_stage = stage.name in ("consolidate", "metacognition")
            if is_end_stage and not episode_end:
                continue          # مراحل ۱۳-۱۴ فقط در پایان اپیزود
            if episode_end and not is_end_stage:
                continue          # ترمیم TD-01: پایان اپیزود => فقط ۱۳-۱۴
            res = stage.run(ctx)
            self.stage_stats.add(stage.name, res.duration_ms)
            if not res.ok:
                self.errors.append({"stage": stage.name, "error": res.error,
                                    "episode": ctx.episode_idx,
                                    "step": ctx.step_idx})
            results.append(res)
        return results

    def run_episode(self) -> Dict[str, Any]:
        """یک اپیزود کامل: هر گام چرخهٔ ۱۴ مرحله‌ای (پایان اپیزود: ۱۳-۱۴).

        TEK01.5.1: در حالت تصمیم شناختی، ابتدا/انتهای اپیزود قرارداد
        سیاست تصمیم اجرا می‌شود (تغذیهٔ اطمینان روتین با معناشناسی اصلاح‌شدهٔ
        E15 + ثبت اثربخشی راهبرد فراشنویت).
        """
        self.agent.start_episode()
        if self.decision is not None:
            self.decision.begin_episode()
        s = self.env.reset()
        total, success = 0.0, False
        # پیش‌بینی اپیزود از Q عامل (صادقانه: برای غیر-Q None => ۰ ثبت نمی‌شود)
        meta_stage = next((st for st in self.stages if st.name == "metacognition"), None)
        if meta_stage is not None and isinstance(self.agent, QLearningAgent):
            meta_stage.episode_prediction = float(self.agent.Q[s].max())
        for step_i in range(self.env.cfg.max_steps):
            ctx = CycleContext(env=self.env, agent=self.agent, state=s,
                               episode_idx=self.episodes_done, step_idx=step_i)
            results = self.run_step_cycle(ctx)
            step = ctx.step_result
            if step is None:
                # خطای اجرا => قطع امن اپیزود (بدون کرش خام)
                break
            total += step.reward
            s = step.obs
            if step.done:
                success = step.success
                end_ctx = CycleContext(env=self.env, agent=self.agent, state=s,
                                       episode_idx=self.episodes_done,
                                       step_idx=step_i)
                end_ctx.step_result = step
                self.run_step_cycle(end_ctx, episode_end=True)
                break
        self.episodes_done += 1
        self.agent.end_episode()
        decision_record = None
        if self.decision is not None:
            decision_record = self.decision.after_episode(
                episode_idx=self.episodes_done - 1,
                context=f"gridworld:{self.env.cfg.wall_layout}",
                episode_success=success, episode_return=total)
        if self.store:
            self.store.record_event("loop_v2", "episode_complete", data={
                "episode": self.episodes_done - 1, "return": round(total, 4),
                "success": success})
        # TEK01.6 فاز ۳.۴: چرخهٔ نگهداشت حافظه (opt-in، پایان اپیزود)
        if (self.lifecycle is not None
                and self.episodes_done % self.lifecycle_every == 0):
            try:
                rep = self.lifecycle.cycle()
                self.last_lifecycle_report = rep.to_dict()
                if self.decision is not None and self.decision.metacog is not None:
                    self.decision.metacog.record_memory_quality(
                        rep.quality)
            except Exception as exc:  # noqa: BLE001 - نگهداشت حیاتی نیست
                if self.store:
                    self.store.record_event(
                        "loop_v2", "lifecycle_error", level="error",
                        data={"error": str(exc)})
        out = {"return": total, "success": success,
               "stage_stats": self.stage_stats.to_dict(),
               "errors": list(self.errors)}
        if decision_record is not None:
            out["decision"] = decision_record
            self.episode_records.append(decision_record)
        return out


class _NullStage(BaseStage):
    """مرحلهٔ خالی صادقانه: زیرسیستم اختیاری نصب نشده - خروجی None با دلیل."""

    name = "null"

    def __init__(self, name: str, store=None) -> None:
        super().__init__(store)
        self.name = name

    def _run(self, ctx: CycleContext) -> Any:
        return None
