"""سیاست تصمیم شناختی (Cognitive Decision Policy) - TEK01.5.1 فاز ۱.

ممیزی TEK01.5 (ABLATION_STUDY.md) نشان داد هفت مؤلفهٔ شناختی در مسیر تصمیم
هیچ ترافیکی ندارند: خروجی مراحل ۳/۴/۶ هرگز مصرف نمی‌شود، راهبرد explore
معنای عملیاتی ندارد و فراشنویت فقط «می‌نویسد». این ماژول مصرف‌کنندهٔ
تصمیم را - به‌صورت opt-in و با کلید جداگانه برای هر سازوکار - می‌سازد.

اصل طراحی (الزام فاز ۱ TEK01.5.1): هر سازوکار فقط از دادهٔ واقعی همان
زیرسیستم استفاده می‌کند و اثرش از مسیرِ مستند زیرسیستم می‌گذرد؛ هیچ
پاداش/جریمهٔ مصنوعی برای «غیرصفر شدن نتیجهٔ ablation» معرفی نشده است.

سازوکارها (هر یک جداگانه خاموش/روشن‌شدنی برای ablation):
- wm_guard          : نگهبان تکرار برخورد — برخورد همین اپیزود در همین وضعیت
                      (ثبت‌شده در حافظهٔ کاری با برجستگی بالا) در همین گام
                      ممنوع می‌شود (وظیفهٔ طبیعی حافظهٔ کاری: اصلاح حرکتی کوتاه‌مدت).
- plan_execution    : راهبردهای برنامه معنای واقعی می‌گیرند — «policy» گام‌های
                      شبیه‌سازی‌شده را با پیش‌شرط هر گام اجرا می‌کند؛ «explore»
                      نمونه‌گیری یکنواخت است (اکتشاف صادقانه)؛ در غیر این صورت
                      بازگشت امن به سیاست عامل (قرارداد روتین، دست‌نخورده).
- assoc_prior       : پیشین تداعی‌ای زیر عدم‌قطعیت Q — وقتی شکاف Q بالای
                      آستانه نیست (وضعیت کم‌شاهد/سرد)، بازیابی تداعی با کلید
                      درست (ترمیم A2) کنش ادامهٔ مسیر را پیشنهاد می‌دهد.
- fact_guidance     : راهنمای دانش تجمیع‌شده — واقعیت‌های وضعیت‌-محور
                      (ترمیم A3) با محدودهٔ زمینه: کنش با «outcome:reward»
                      تأییدشده در حالت عدم‌قطعیت ترجیح می‌گیرد؛ کنش با واقعیت
                      شکستِ بااطمینانِ بالا کنار می‌رود (اگر جایگزین داشته باشد).
- meta_steering     : فرمان فراشنویت — نرخ موفقیت واقعی هر راهبرد (ثبت درون‌حلقه‌ای)
                      امیدِ ریاضی کاندیداهای policy/explore را با shrinkage تعدیل می‌کند.

قرارداد E15 (اصلاح فاز ۴): نتیجهٔ روتین فقط از «تحویل» ساخته می‌شود —
completed AND success → success؛ شکست پیش‌شرط → failure؛ «completed ولی اپیزود
ناکام» نه موفقیت است نه شکست (رویداد خنثیِ قابل‌ردیابی) — همان تفکیکی که
E15_ROOT_CAUSE_ANALYSIS.md خواستار آن بود.

حالت legacy: وقتی ``decision=None`` به حلقه داده شود، هیچ‌یک از این مسیرها
فعال نیست و رفتار/جریان RNG دقیقاً TEK01.5 می‌ماند (بازتولیدپذیری مصون).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from teka_brain.core.routine_exec import ACTION_DELTAS  # noqa: F401 (contract)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

if TYPE_CHECKING:  # noqa: F401 - فقط برای تایپ‌هینت؛ چرخهٔ واردات نمی‌سازد
    from teka_brain.core.cognitive_loop_v2 import CycleContext


@dataclass
class CognitiveDecisionConfig:
    """پیکربندی سیاست تصمیم - هر سازوکار کلید مستقل دارد (ablation سازوکار-محور)."""

    wm_guard: bool = True
    plan_execution: bool = True
    assoc_prior: bool = True
    fact_guidance: bool = True
    meta_steering: bool = True
    # آستانهٔ «سیاست سرد»: وقتی همهٔ مقادیر Q وضعیت جاری درون این کران باشند
    # (وضعیت بازدیدنشده / سیاست سرد پس از بازیابی) پیشین‌های حافظه وارد می‌شوند؛
    # وقتی Q اطلاعات دارد، انتخاب با سیاست عامل است (بدون ربودن اکتشاف).
    q_cold_abs: float = 1e-9
    # اطمینان واقعیتِ شکست برای پرهیز (K2) - بالای این => «خطر آموخته‌شده»
    fact_failure_confidence: float = 0.70
    # وزن فرمان فراشنویت: adj = expected + w * (rate - 0.5) وقتی n >= min_n
    meta_w: float = 0.2
    meta_min_n: int = 5
    # سقف تجربه‌های بازیابی‌شدهٔ تداعی برای ساخت پیشین
    assoc_k: int = 8
    # بازطراحی بر پایهٔ شواهد فاز ۲ (نتایج منفی labyrinth): گام‌های برنامهٔ
    # policy فقط وقتی اجرا می‌شوند که امید ریاضی کاندیدا حداقلِ این شواهد را
    # داشته باشد؛ زیر آن، مسیر امنِ بازگشت به سیاست عامل (اکتشاف محفوظ).
    # 0.0 = رفتار v1 اندازه‌گیری‌شده (همیشه-اجرا)؛ 0.35..0.45 = گated.
    plan_min_evidence: float = 0.0
    # دامنهٔ ممنوعیت نگهبان برخورد (بازطراحی فاز ۳ بر پایهٔ فکتوریل labyrinth):
    # "episode" = v1 اندازه‌گیری‌شده — همهٔ برخوردهای همین اپیزود همان وضعیت
    #   ممنوع می‌مانند؛ در مارپیچ متراکم انباشته و حلقهٔ اجباری می‌سازد
    #   (موفقیت 0.41 در برابر legacy 0.77 — نتیجهٔ منفی مستند)
    # "recent" = فقط آخرین برخوردِ هر وضعیت ممنوع است (حداکثر یک اکشن به‌ازای
    #   وضعیت) — ارزش ضدتکرار فوری حفظ می‌شود، حلقهٔ اجباری نمی‌سازد.
    wm_ban_scope: str = "episode"

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "wm_guard", "plan_execution", "assoc_prior", "fact_guidance",
            "meta_steering", "q_cold_abs", "fact_failure_confidence",
            "meta_w", "meta_min_n", "assoc_k", "plan_min_evidence",
            "wm_ban_scope")}


@dataclass
class DecisionTrace:
    """رد تصمیم: هر انتخاب اکشن از کدام سازوکار آمده (شفافیت کامل، بدون ادعا)."""

    source: str                       # plan_routine | plan_policy_step | plan_explore |
                                      # policy_fallback | assoc_prior | fact_reward |
                                      # fact_avoid | wm_guard_replaced | routine_precondition_break
    action: int
    excluded: Set[int] = field(default_factory=set)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "action": self.action,
                "excluded": sorted(self.excluded),
                "details": {k: (v if not isinstance(v, float) else round(v, 6))
                            for k, v in self.details.items()}}


class CognitiveDecisionPolicy:
    """مصرف‌کنندهٔ تصمیم: خروجی مراحل شناختی را وارد انتخاب اکشن می‌کند.

    لایه‌بندی مستند اولویت‌ها (هر گام):
      ۱. مسیر روتین: پیش از این سیاست، در ActStage با همان قرارداد legacy اجرا می‌شود.
      ۲. گام برنامه (policy) با اعتبارسنجی پیش‌شرط؛ در تخطی واقعیتِ شکستِ
         بااطمینان => جایگزینی؛ در ممنوعیت WM => جایگزینی امن.
      ۳. explore واقعی: نمونه‌گیری یکنواخت از کنش‌های مجاز.
      ۴. بازگشت امن: سیاست عامل (با ممنوعیت‌های WM) + پیشین تداعی/دانش زیر
         عدم‌قطعیت Q.
    """

    def __init__(self, *, cfg: Optional[CognitiveDecisionConfig] = None,
                 working: WorkingMemory, episodic, store: Optional[MemoryStore],
                 associations: Optional[AssociationEngine] = None,
                 semantic: Optional[SemanticMemory] = None,
                 metacog: Optional[ExtendedMetacognition] = None,
                 registry: Optional[RoutineRegistry] = None) -> None:
        self.cfg = cfg or CognitiveDecisionConfig()
        self.working = working
        self.episodic = episodic
        self.store = store
        self.associations = associations
        self.semantic = semantic
        self.metacog = metacog
        self.registry = registry
        self.traces: List[Dict[str, Any]] = []
        self.counts: Dict[str, int] = {}
        self._episode_routine: Dict[str, Any] = {}
        self._episode_strategies: set = set()

    # ---------- ثبت رخدادهای ورودی ----------
    def record_bump(self, ctx: CycleContext) -> None:
        """برخورد این گام را در حافظهٔ کاری ثبت می‌کند (ورودی سازوکار wm_guard).

        در حالت legacy (decision نصب نیست) این متد اصلاً فراخوانی نمی‌شود —
        محتوای حافظهٔ کاری دست‌نخورده می‌ماند.
        """
        step = ctx.step_result
        if step is None or step.done:
            return
        if step.obs == ctx.state:            # برخورد: مشاهده تغییر نکرد
            self.working.push(
                {"kind": "bump", "state": int(ctx.state), "action": int(ctx.action),
                 "episode": int(ctx.episode_idx), "step": int(ctx.step_idx)},
                salience=0.9, item_id=f"bump:{ctx.episode_idx}:{ctx.step_idx}")

    def _wm_excluded(self, ctx: CycleContext) -> Set[int]:
        """ممنوعیت‌های wm_guard بر پایهٔ دامنهٔ پیکربندی.

        "episode": همهٔ برخوردهای همین اپیزود در همین وضعیت (v1).
        "recent"  : فقط آخرین برخورد هر وضعیت — بازطراحی فاز ۳؛ در مارپیچ
                    متراکم، دامنهٔ اپیزود-کامل مجموعهٔ ممنوع را آن‌قدر بزرگ
                    می‌کرد که نمونه‌گیری به حلقهٔ اجباری می‌افتاد.
        """
        if not self.cfg.wm_guard:
            return set()
        best: Dict[int, Tuple[int, int]] = {}   # state -> (step, action)
        out: Set[int] = set()
        for it in self.working.items():      # ترتیب ماندگاری نزولی
            c = it.content
            if not (isinstance(c, dict) and c.get("kind") == "bump"
                    and c.get("state") == int(ctx.state)
                    and c.get("episode") == int(ctx.episode_idx)):
                continue
            if self.cfg.wm_ban_scope == "recent":
                st_i, a_i = int(c.get("step", 0)), int(c.get("action", -1))
                prev = best.get(int(ctx.state))
                if prev is None or st_i > prev[0]:
                    best[int(ctx.state)] = (st_i, a_i)
            else:
                out.add(int(c.get("action", -1)))
        if self.cfg.wm_ban_scope == "recent":
            for _s, (_st, a) in best.items():
                out.add(a)
        return out

    # ---------- پیشین‌های حافظه ----------
    def _assoc_prior(self, ctx: CycleContext) -> Optional[Tuple[int, Dict[str, Any]]]:
        """پیشین تداعی زیر سیاست سرد (سازوکار A).

        درس اجرای اول: آستانهٔ «شکاف Q کوچک» در میانهٔ یادگیری بیش‌ازحد شلیک
        می‌کرد و اکتشاف عامل را می‌ربود (10k+ فراخوانی، فروپاشی یادگیری).
        قرارداد اصلاح‌شده: حافظهٔ تداعی فقط وقتی راهنمایی می‌کند که Q دربارهٔ
        این وضعیت هیچ اطلاعاتی ندارد (سطر سرد/بازدیدنشده) — «بوت‌استرپ حافظه»،
        نه رقابت با سیاست در حال یادگیری.
        """
        if not (self.cfg.assoc_prior and self.associations is not None):
            return None
        q = getattr(ctx.agent, "Q", None)
        if q is None or not self._q_cold(ctx):
            return None
        hits = self.associations.retrieve_for_state(
            int(ctx.state), ctx.context_name, spread=2, k=self.cfg.assoc_k)
        if not hits or self.store is None:
            return None
        prior: Dict[int, float] = {}
        n_exp = 0
        for exp_id, energy in hits:
            e = self.store.get_experience(exp_id)
            if e is None or e.action is None:
                continue
            a = int(e.action)
            r = float(e.reward) if e.reward is not None else 0.0
            # وزن = انرژی فعال‌سازی × (۱ + سهم پاداش مثبت مشاهده‌شده)
            prior[a] = prior.get(a, 0.0) + energy * (1.0 + max(0.0, r))
            n_exp += 1
        if not prior:
            return None
        best_a = max(sorted(prior.keys()), key=lambda a: prior[a])
        # تجربه‌های استفاده‌شده ثبت می‌شوند (ورودی «فایده» در فراموشی سازگار)
        try:
            self.episodic.mark_retrieved([h[0] for h in hits])
        except Exception:  # noqa: BLE001 - ثبت فایده حیاتی نیست
            pass
        return best_a, {"prior": {str(k): round(v, 4)
                                  for k, v in prior.items()},
                        "retrieved": n_exp}

    def _state_facts(self, ctx: CycleContext) -> List[Dict[str, Any]]:
        """واقعیت‌های وضعیت-محور با محدودهٔ زمینهٔ جاری (سازوکار K)."""
        if not (self.cfg.fact_guidance and self.semantic is not None):
            return []
        facts = self.semantic.facts_for_state(int(ctx.state))
        out = []
        for f in facts:
            pred = str(f.get("predicate", ""))
            if not pred.startswith("action:"):
                continue
            rest = pred[len("action:"):]
            if "@ctx:" in rest:
                a_part, ctx_part = rest.split("@ctx:", 1)
            else:
                a_part, ctx_part = rest, ""
            if ctx_part and ctx_part != ctx.context_name:
                continue                      # دانش زمینهٔ دیگر - انتقال نادرست ممنوع
            try:
                a = int(a_part)
            except ValueError:
                continue
            out.append({"action": a, "object": str(f.get("object", "")),
                        "confidence": float(f.get("confidence", 0.0)),
                        "fact_id": f.get("id", "")})
        return out

    # ---------- تصمیم ----------
    def decide(self, ctx: CycleContext) -> Tuple[int, DecisionTrace]:
        excluded = self._wm_excluded(ctx)
        plan = ctx.plan
        strat = plan.chosen.strategy if plan is not None else "no_plan"
        self._episode_strategies.add("policy" if strat in ("policy", "no_plan")
                                     else strat)

        # ۲) اجرای گام برنامهٔ policy با پیش‌شرط (سازوکار plan_execution)
        #    + دروازهٔ شواهد (بازطراحی فاز ۲): فقط وقتی کاندیدای برنامه شواهد
        #    کافی دارد (expected_success >= plan_min_evidence)
        if (strat == "policy" and self.cfg.plan_execution and plan is not None
                and ctx.step_idx < len(plan.chosen.steps)
                and plan.chosen.expected_success >= self.cfg.plan_min_evidence):
            sym = plan.chosen.steps[ctx.step_idx]
            a = {"up": 0, "down": 1, "left": 2, "right": 3}.get(sym)
            if a is not None:
                r, c = ctx.env._to_rc(int(ctx.state))
                dr, dc = ACTION_DELTAS[a]
                nr, nc = r + dr, c + dc
                free = (0 <= nr < ctx.env.rows and 0 <= nc < ctx.env.cols
                        and (nr, nc) not in ctx.env.walls)
                if free:
                    # K2: پرهیز از «خطر آموخته‌شده» - واقعیت شکست بااطمینان
                    facts = self._state_facts(ctx)
                    bad = {f["action"] for f in facts
                           if f["object"].startswith("outcome:failure")
                           and f["confidence"] >= self.cfg.fact_failure_confidence}
                    if a in bad:
                        alt = self._alternative(ctx, excluded | bad)
                        if alt is not None and alt != a:
                            self._trace(ctx, "fact_avoid", alt,
                                        excluded=excluded,
                                        details={"avoided": a, "planned": sym,
                                                 "facts": len(facts)})
                            return alt, self.last_trace
                    if a in excluded:
                        alt = self._alternative(ctx, excluded)
                        if alt is not None and alt != a:
                            self._trace(ctx, "wm_guard_replaced", alt,
                                        excluded=excluded,
                                        details={"planned": sym,
                                                 "bump_blocked": a})
                            return alt, self.last_trace
                    self._trace(ctx, "plan_policy_step", a, excluded=excluded,
                                details={"planned": sym})
                    return a, self.last_trace

        # ۳) explore واقعی: نمونه‌گیری یکنواخت از مجازها (اکتشاف صادقانه)
        if (strat == "explore" and self.cfg.plan_execution
                and plan is not None
                and plan.chosen.expected_success >= self.cfg.plan_min_evidence
                and isinstance(ctx.agent, QLearningAgent)):
            allowed = [x for x in range(ctx.agent.n_actions) if x not in excluded]
            if allowed:
                a = int(allowed[ctx.agent.rng.integers(0, len(allowed))])
                self._trace(ctx, "plan_explore", a, excluded=excluded,
                            details={"n_allowed": len(allowed)})
                return a, self.last_trace

        # ۴) بازگشت امن + پیشین‌های حافظه زیر سیاست سرد
        ap = self._assoc_prior(ctx)
        facts = self._state_facts(ctx)
        cold = self._q_cold(ctx)
        if cold and facts:
            reward_facts = {f["action"]: f["confidence"] for f in facts
                            if f["object"] == "outcome:reward"}
            bad = {f["action"] for f in facts
                   if f["object"].startswith("outcome:failure")
                   and f["confidence"] >= self.cfg.fact_failure_confidence}
            if reward_facts:
                best = max(sorted(reward_facts.keys()),
                           key=lambda a: reward_facts[a])
                if best not in bad and best not in excluded:
                    self._trace(ctx, "fact_reward", best, excluded=excluded,
                                details={"confidence": reward_facts[best],
                                         "cold": cold})
                    return best, self.last_trace
        if ap is not None:
            a, det = ap
            if a not in excluded:
                det["cold"] = cold
                self._trace(ctx, "assoc_prior", a, excluded=excluded, details=det)
                return a, self.last_trace
        act = ctx.agent.act
        try:
            import inspect as _ins
            supports = ("exclude" in _ins.signature(act).parameters)
        except (TypeError, ValueError):  # noqa: BLE001
            supports = False
        a = act(int(ctx.state), greedy=False,
                exclude=excluded) if supports else act(int(ctx.state), greedy=False)
        src = "policy_fallback"
        det: Dict[str, Any] = {"cold": cold}
        if ap is not None:
            det["assoc_prior_skipped"] = "action_excluded"
        if excluded and supports:
            src = "wm_guard_active"
            det["excluded"] = sorted(excluded)
        self._trace(ctx, src, int(a), excluded=excluded, details=det)
        return int(a), self.last_trace

    # ---------- کمکی‌ها ----------
    def _q_cold(self, ctx: CycleContext) -> bool:
        """آیا Q دربارهٔ این وضعیت هیچ اطلاعاتی ندارد؟ (سطر سرد/بازدیدنشده)"""
        q = getattr(ctx.agent, "Q", None)
        if q is None:
            return False
        row = q[ctx.state]
        return bool(float(np.max(np.abs(row))) <= self.cfg.q_cold_abs)

    def _alternative(self, ctx: CycleContext, banned: Set[int]) -> Optional[int]:
        """جایگزین امن: اکشن حریصانهٔ مجاز با تای‌بریک کمترین اندیس."""
        act = ctx.agent.act
        try:
            import inspect as _ins
            supports = ("exclude" in _ins.signature(act).parameters)
        except (TypeError, ValueError):  # noqa: BLE001
            supports = False
        if supports:
            return int(act(int(ctx.state), greedy=True, exclude=banned))
        return None

    def _trace(self, ctx: CycleContext, source: str, action: int,
               excluded: Set[int], details: Dict[str, Any]) -> None:
        self.last_trace = DecisionTrace(source=source, action=int(action),
                                        excluded=set(excluded),
                                        details=dict(details))
        self.counts[source] = self.counts.get(source, 0) + 1
        self.traces.append({"episode": int(ctx.episode_idx),
                            "step": int(ctx.step_idx),
                            "state": int(ctx.state), **self.last_trace.to_dict()})

    # ---------- قرارداد پایان اپیزود (E15 اصلاح‌شده) ----------
    def begin_episode(self) -> None:
        self._episode_routine = {}
        self._episode_strategies = set()

    def note_routine_step(self, ctx: CycleContext, routine_id: str,
                          seq_len: int, precondition_ok: bool) -> None:
        """هر گامِ اجراشده از روتین ثبت می‌شود (شمارش و شکست پیش‌شرط)."""
        st = self._episode_routine
        st["routine_id"] = routine_id
        st["seq_len"] = int(seq_len)
        st["steps"] = int(st.get("steps", 0)) + (1 if precondition_ok else 0)
        if not precondition_ok:
            st["precondition_broken"] = True

    def after_episode(self, *, episode_idx: int, context: str,
                      episode_success: bool, episode_return: float) -> Dict[str, Any]:
        """نتیجهٔ اپیزود: تغذیهٔ اطمینان روتین (قرارداد E15) + آمار راهبرد فراشنویت.

        - روتین: فقط «تحویل» (کامل AND موفق) success ثبت می‌شود؛ شکست پیش‌شرط
          failure؛ «کامل ولی اپیزود ناکام» رویداد خنثیِ قابل‌ردیابی است (نه جریمه).
        - راهبرد: هر راهبردِ واقعاً استفاده‌شده در اپیزود، نتیجهٔ اپیزود می‌گیرد.
        """
        st = dict(self._episode_routine)
        rid = st.get("routine_id")
        recorded: Dict[str, Any] = {"routine": None, "strategies": sorted(self._episode_strategies)}
        if rid is not None and self.registry is not None:
            steps = int(st.get("steps", 0))
            seq_len = int(st.get("seq_len", 0))
            broken = bool(st.get("precondition_broken", False))
            delivered = (not broken) and steps >= seq_len and bool(episode_success)
            failed = broken
            if failed:
                self.registry.record_outcome(rid, success=False, context=context,
                                             episode_idx=episode_idx,
                                             reward=episode_return)
            elif delivered:
                self.registry.record_outcome(rid, success=True, context=context,
                                             episode_idx=episode_idx,
                                             reward=episode_return)
            ev = {"episode": episode_idx, "routine_id": rid,
                  "steps_taken": steps, "seq_len": seq_len,
                  "precondition_broken": broken,
                  "episode_success": bool(episode_success),
                  "semantics": ("failure" if failed
                                else "success" if delivered
                                else "neutral_completed_but_episode_failed")}
            if self.store is not None:
                self.store.record_event("decision", "routine_outcome", data=ev)
            recorded["routine"] = ev
        if self.metacog is not None:
            for s in sorted(self._episode_strategies):
                self.metacog.record_strategy_outcome(s, bool(episode_success))
        return recorded
