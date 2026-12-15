"""سیاست تصمیم شناختی (Cognitive Decision Policy) - TEK01.5.1 فاز ۱ + TEK01.6 فاز ۱.

ممیزی TEK01.5 (ABLATION_STUDY.md) نشان داد هفت مؤلفهٔ شناختی در مسیر تصمیم
هیچ ترافیکی ندارند: خروجی مراحل ۳/۴/۶ هرگز مصرف نمی‌شود، راهبرد explore
معنای عملیاتی ندارد و فراشنویت فقط «می‌نویسد». این ماژول مصرف‌کنندهٔ
تصمیم را - به‌صورت opt-in و با کلید جداگانه برای هر سازوکار - می‌سازد.

اصل طراحی (الزام فاز ۱ TEK01.5.1): هر سازوکار فقط از دادهٔ واقعی همان
زیرسیستم استفاده می‌کند و اثرش از مسیرِ مستند زیرسیستم می‌گذرد؛ هیچ
پاداش/جریمهٔ مصنوعی برای «غیرصفر شدن نتیجهٔ ablation» معرفی نشده است.

════════════════════════════ TEK01.6 فاز ۱ ════════════════════════════

ترمیم ۱.۱ - مرز اعتماد معنایی (Semantic Trust Boundary):
  ``_state_facts`` قبلاً وضعیت اعتبار فکت‌ها را فیلتر نمی‌کرد؛ پروب اثبات
  کرده بود فکتِ external-unverified می‌توانست به‌عنوان ``fact_reward`` انتخاب
  اکشن را مستقیماً عوض کند. قرارداد جدید:
  - فقط فکت‌های verified (تولیدِ تثبیت درونی با شواهد کافی) مستقیماً
    کنش/پرهیز را انتخاب می‌کنند (``fact_direct_trust="verified"``).
  - unverified فقط «فرضیه» است: در رد تصمیم ثبت می‌شود اما هرگز انتخاب
    اکشن را عوض نمی‌کند. (``"any"`` = رفتار ناایمن legacy، فقط برای
    مقایسهٔ ablation باز است.)
  - contradicted هرگز؛ superseded از پرسش پایگاه‌داده خارج است و
    دوباره چک می‌شود.
  - اطمینان ≠ اعتبار: confidence تنها میان فکت‌های قابل‌اعتماد رتبه‌سازی
    می‌کند، نه جایگزین وضعیت اعتبار است.
  - منشأ (origin)، شمار شواهد و سازگاری زمینه در رد تصمیم حفظ می‌شوند.

ترمیم ۱.۳ - بازطراحی نگهبان حافظهٔ کاری (Weighted WM Guard):
  ممنوعیت اپیزود-کامل سخت (v1) در مارپیچ متراکم انباشته می‌شد (فکتوریل
  مستند: موفقیت 0.41 در برابر 0.77). دامنهٔ "recent" هم فقط آخرین برخورد
  هر وضعیت را ممنوع می‌کرد. طراحی جدید (``wm_ban_scope="weighted"``،
  پیش‌فرض):
  - ممنوعیت سخت فقط برای «تکرار فوری»: آخرین برخورد همین اپیزود در همین
    وضعیت (حداکثر یک اکشن؛ مجموعهٔ مجاز هرگز خالی نمی‌شود).
  - برخوردهای قدیمی‌تر «سیگنال وزنی» اند نه ممنوعیت: جریمهٔ
    recency-واپاشیده  s(a) = Σ salience×(1/(1+age))^d  روی امتیاز
    اکشن‌ها اثر می‌گذارد (age بر حسب گام - قطعی، نه ساعت دیواری).
  - تشخیص حلقه: بازدید مکرر از همان وضعیت + جرم جریمهٔ فعال.
  - تشخیص بی‌پیشرفتی: بهبودنیافتن بهترین فاصلهٔ تا هدف در پنجرهٔ اخیر.
  - در تشخیص هرکدام: بازبرنامه‌ریزیِ کنترل‌شده = یک گام اکتشاف مجاز با
    ثبت رویداد (فرار از حلقه)؛ خود-پایان‌ده چون با دورشدن، جریمه‌ها
    واپاشیده و سیگنال‌ها پاک می‌شوند.
  - شکاف مستند "recent" در مارپیچ به‌عنوان آزمون پذیرش باقی می‌ماند.

قرارداد ۱.۲ (ماسک اکشن): مسیر بازگشت امن از ``act_with_recovery`` عامل
می‌گذرد؛ اگر همهٔ اکشن‌ها ممنوع باشند، بازگشایی صریح و ثبت‌شده رخ می‌دهد -
هیچ انتخاب ممنوعِ خاموشی وجود ندارد (استثنای ``NoValidActionError``).

سازوکارها (هر یک جداگانه خاموش/روشن‌شدنی برای ablation):
- wm_guard          : نگهبان وزنی تکرار (بالا).
- plan_execution    : راهبردهای برنامه معنای واقعی می‌گیرند - «policy» گام‌های
                      شبیه‌سازی‌شده را با پیش‌شرط هر گام اجرا می‌کند؛ «explore»
                      نمونه‌گیری یکنواخت است (اکتشاف صادقانه)؛ در غیر این صورت
                      بازگشت امن به سیاست عامل (قرارداد روتین، دست‌نخورده).
- assoc_prior       : پیشین تداعی‌ای زیر عدم‌قطعیت Q - وقتی شکاف Q بالای
                      آستانه نیست (وضعیت کم‌شاهد/سرد)، بازیابی تداعی با کلید
                      درست (ترمیم A2) کنش ادامهٔ مسیر را پیشنهاد می‌دهد.
- fact_guidance     : راهنمای دانش تجمیع‌شده - فقط فکت‌های verified (ترمیم
                      ۱.۱) با محدودهٔ زمینه: کنش با «outcome:reward» تأییدشده
                      در حالت عدم‌قطعیت ترجیح می‌گیرد؛ کنش با واقعیت شکستِ
                      بااطمینانِ بالایِ verified کنار می‌رود (اگر جایگزین
                      داشته باشد). فکت‌های unverified به‌عنوان فرضیه ثبت
                      می‌شوند، نه راهنما.
- meta_steering     : فرمان فراشنویت - نرخ موفقیت واقعی هر راهبرد (ثبت
                      درون‌حلقه‌ای) امید ریاضی کاندیداهای policy/explore را
                      با shrinkage تعدیل می‌کند.

قرارداد E15 (اصلاح فاز ۴): نتیجهٔ روتین فقط از «تحویل» ساخته می‌شود -
completed AND success → success؛ شکست پیش‌شرط → failure؛ «completed ولی اپیزود
ناکام» نه موفقیت است نه شکست (رویداد خنثیِ قابل‌ردیابی).

حالت legacy: وقتی ``decision=None`` به حلقه داده شود، هیچ‌یک از این مسیرها
فعال نیست و رفتار/جریان RNG دقیقاً TEK01.5 می‌ماند (بازتولیدپذیری مصون).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from teka_brain.core.routine_exec import ACTION_DELTAS  # noqa: F401 (contract)
from teka_brain.core.arbitration import (
    ActionCandidate, ArbitrationEngine, Evidence,
    evidence_from_association, evidence_from_episodic, evidence_from_fact,
    evidence_from_q)
from teka_brain.learning.rl.agents import QLearningAgent, NoValidActionError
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
    # TEK01.6 فاز ۳.۲ — حالت پیشین تداعی:
    #   "evidence" (پیش‌فرض) = برآوردگر شواهد-آگاه (مثبت + منفی، ESS کیش،
    #     منشأ کامل، دروازهٔ نمونهٔ مؤثر) از outcome_prior موتور تداعی.
    #   "legacy" = رفتار TEK01.5.1 (فقط پاداش مثبت × انرژی فعال‌سازی) —
    #     فقط برای مقایسهٔ ablation.
    # هر دو فقط وقتی Q سرد است فعال می‌شوند (قرارداد بازیابی سیاست).
    assoc_prior_mode: str = "evidence"
    # بازطراحی بر پایهٔ شواهد فاز ۲ TEK01.5.1 (نتایج منفی labyrinth): گام‌های
    # برنامهٔ policy فقط وقتی اجرا می‌شوند که امید ریاضی کاندیدا حداقلِ این
    # شواهد را داشته باشد؛ زیر آن، مسیر امنِ بازگشت به سیاست عامل
    # 0.0 = رفتار v1 اندازه‌گیری‌شده (همیشه-اجرا)؛ 0.35..0.45 = گated.
    plan_min_evidence: float = 0.0
    # دامنهٔ ممنوعیت نگهبان برخورد:
    #   "weighted" (پیش‌فرض TEK01.6 فاز ۱.۳) - ممنوعیت سخت فقط تکرارِ فوری
    #     آخرین برخوردِ همین وضعیت؛ برخوردهای قدیمی‌تر سیگنال وزنی
    #     واپاشیده روی امتیاز اکشن‌ها؛ تشخیص حلقه/بی‌پیشرفتی + بازبرنامه‌ریزی
    #     کنترل‌شده با ثبت.
    #   "episode" = v1 اندازه‌گیری‌شده — همهٔ برخوردهای همین اپیزود همان وضعیت
    #     ممنوع می‌مانند؛ در مارپیچ متراکم انباشته و حلقهٔ اجباری می‌سازد
    #     (موفقیت 0.41 در برابر legacy 0.77 — نتیجهٔ منفی مستند).
    #   "recent" = فقط آخرین برخوردِ هر وضعیت ممنوع است (حداکثر یک اکشن
    #     به‌ازای وضعیت) — شکاف مستند در مارپیچ متراکم (آزمون پذیرش باقی
    #     می‌ماند؛ نتیجهٔ بازو در results/tek01_5_1/wm_scope ثبت است).
    wm_ban_scope: str = "weighted"
    # وزن سیگنال برخورد در امتیازدهی وزنی: score(a) = q(a) - w * penalty(a)
    # (0.35: هم‌مقیاس با دامنهٔ Q گدورلد؛ 0.6 در مارپیچ جریمه‌ها را
    # بیش‌ازحد قوی می‌کرد — نتیجهٔ منفی اندازه‌گیری‌شده، probe)
    wm_weight: float = 0.35
    # نرخ واپاشی جریمه بر حسب گام: penalty_j *= (1/(1+age))^decay (قطعی)
    wm_decay: float = 0.5
    # ممنوعیت سختِ تکرار فوری: آخرین برخوردِ همین وضعیت در همین اپیزود
    wm_immediate_ban: bool = True
    # پنجرهٔ تشخیص بی‌پیشرفتی (گام) - بهترین فاصلهٔ تا هدف در این پنجره
    # نباید از بهترین فاصلهٔ پیش از آن بدتر نشده باشد
    wm_progress_window: int = 8
    # آستانهٔ تشخیص حلقه: بازدید از همین وضعیت >= این مقدار با جرم جریمهٔ فعال
    wm_loop_revisits: int = 3
    # TEK01.6 فاز ۱.۱ - مرز اعتماد معنایی: وضعیت اعتبار لازم برای کنترل
    # مستقیم اکشن. "verified" (پیش‌فرض ایمن) | "any" (رفتار ناایمن legacy،
    # فقط برای مقایسهٔ ablation - هرگز در تولید استفاده نشود)
    fact_direct_trust: str = "verified"

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "wm_guard", "plan_execution", "assoc_prior", "fact_guidance",
            "meta_steering", "q_cold_abs", "fact_failure_confidence",
            "meta_w", "meta_min_n", "assoc_k", "plan_min_evidence",
            "wm_ban_scope",
            "wm_weight", "wm_decay", "wm_immediate_ban",
            "wm_progress_window", "wm_loop_revisits", "fact_direct_trust",
            "assoc_prior_mode")}


@dataclass
class DecisionTrace:
    """رد تصمیم: هر انتخاب اکشن از کدام سازوکار آمده (شفافیت کامل، بدون ادعا)."""

    source: str                       # plan_routine | plan_policy_step | plan_explore |
                                      # policy_fallback | policy_weighted | wm_replan_explore |
                                      # assoc_prior | fact_reward | fact_avoid |
                                      # wm_guard_replaced | routine_precondition_break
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
         بااطمینانِ verified (فاز ۱.۱) => جایگزینی؛ در ممنوعیت سخت WM =>
         جایگزینی امن.
      ۳. explore واقعی: نمونه‌گیری یکنواخت از کنش‌های مجاز.
      ۴. بازگشت امن: نگهبان وزنی WM (فاز ۱.۳) + پیشین تداعی/دانشِ verified
         زیر عدم‌قطعیت Q.
    """

    def __init__(self, *, cfg: Optional[CognitiveDecisionConfig] = None,
                 working: WorkingMemory, episodic, store: Optional[MemoryStore],
                 associations: Optional[AssociationEngine] = None,
                 semantic: Optional[SemanticMemory] = None,
                 metacog: Optional[ExtendedMetacognition] = None,
                 registry: Optional[RoutineRegistry] = None,
                 arbitration: Optional[ArbitrationEngine] = None) -> None:
        if cfg is not None and cfg.fact_direct_trust not in ("verified", "any"):
            raise ValueError("fact_direct_trust فقط 'verified' یا 'any' است")
        self.cfg = cfg or CognitiveDecisionConfig()
        self.working = working
        self.episodic = episodic
        self.store = store
        self.associations = associations
        self.semantic = semantic
        self.metacog = metacog
        self.registry = registry
        # TEK01.6 فاز ۲: موتور داوری (opt-in) — وقتی نصب شده باشد، مسیر
        # بازگشت امن به‌جای انتخاب مستقیم، پیشنهادهای ساختاریافتهٔ زیرسیستم‌ها
        # را داوری می‌کند (انتخاب توجیه‌شده یا امتناع ثبت‌شده).
        self.arbitration = arbitration
        self.last_arbitration_trace: Optional[Dict[str, Any]] = None
        self.traces: List[Dict[str, Any]] = []
        self.counts: Dict[str, int] = {}
        self._episode_routine: Dict[str, Any] = {}
        self._episode_strategies: set = set()
        # TEK01.6 فاز ۱.۳ - وضعیت اپیزود-محور نگهبان وزنی (قطعی، سبک)
        self._ep_visits: Dict[int, int] = {}
        self._ep_dist: List[float] = []
        self._ep_recoveries: int = 0
        self._last_replan_step: int = -10**9
        # نقشهٔ فاصلهٔ BFS واقعی تا هدف (کش بر محیط) — متریک صادقانهٔ
        # پیشرفت در محیط‌های کریدور (منهتن در مارپیچ گمراه‌کننده است:
        # مسیر درست فاصلهٔ منهتن را زیاد می‌کند و سیگنال کاذب می‌سازد)
        self._bfs_cache: Dict[int, Dict[int, float]] = {}

    # ---------- ثبت رخدادهای ورودی ----------
    def record_bump(self, ctx: "CycleContext") -> None:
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

    def _episode_bumps(self, ctx: "CycleContext") -> List[Tuple[int, int]]:
        """برخوردهای همین اپیزود در همین وضعیت، مرتب بر اساس گام صعودی."""
        out: List[Tuple[int, int]] = []
        for it in self.working.items():      # ترتیب ماندگاری نزولی
            c = it.content
            if not (isinstance(c, dict) and c.get("kind") == "bump"
                    and c.get("state") == int(ctx.state)
                    and c.get("episode") == int(ctx.episode_idx)):
                continue
            out.append((int(c.get("step", 0)), int(c.get("action", -1))))
        out.sort(key=lambda t: t[0])
        return out

    def _wm_excluded(self, ctx: "CycleContext") -> Set[int]:
        """ممنوعیت‌های سخت wm_guard بر پایهٔ دامنهٔ پیکربندی.

        "weighted" (پیش‌فرض فاز ۱.۳): فقط تکرارِ فوری - اکشنِ آخرین برخورد
        همین وضعیت در همین اپیزود (حداکثر یک اکشن؛ مجموعهٔ مجاز خالی
        نمی‌شود و راه‌حل ساختاری فاز ۱.۲ برای مجموعهٔ تهی باقی است).
        "episode" / "recent": رفتار اندازه‌گیری‌شدهٔ v1/v2 (برای ablation و
        بازتولید نتایج مستند).
        """
        if not self.cfg.wm_guard:
            return set()
        bumps = self._episode_bumps(ctx)
        if self.cfg.wm_ban_scope == "weighted":
            if not (self.cfg.wm_immediate_ban and bumps):
                return set()
            _last_step, last_a = bumps[-1]
            return {last_a}
        out: Set[int] = set()
        if self.cfg.wm_ban_scope == "recent":
            best_step = -1
            best_a = -1
            for st_i, a_i in bumps:
                if st_i > best_step:
                    best_step, best_a = st_i, a_i
            if best_step >= 0:
                out.add(best_a)
        else:                                # "episode" (v1)
            for _st_i, a_i in bumps:
                out.add(a_i)
        return out

    def _dist_to_goal(self, ctx: "CycleContext", state: int) -> Optional[float]:
        """فاصلهٔ واقعی تا هدف: BFS روی خانه‌های آزاد (کش‌شده بر محیط).

        در محیط‌های بدون هدف/مختصات None (سیگنال غیرفعال). BFS دقیق،
        قطعی و یک‌بار-محاسبه در برابر هر محیط است — نه متریک تقریبی.
        """
        try:
            goal_rc = tuple(ctx.env.goal)
            key = id(ctx.env)
            dmap = self._bfs_cache.get(key)
            if dmap is None:
                from collections import deque as _dq
                r, c = goal_rc
                goal_idx = ctx.env._to_idx((r, c))
                dmap = {goal_idx: 0.0}
                q = _dq([goal_idx])
                while q:
                    cur = q.popleft()
                    cr, cc = ctx.env._to_rc(cur)
                    for dr, dc in ACTION_DELTAS.values():   # dict: (dr, dc)
                        nr, nc = cr + dr, cc + dc
                        if not (0 <= nr < ctx.env.rows and 0 <= nc < ctx.env.cols):
                            continue
                        if (nr, nc) in ctx.env.walls:
                            continue
                        ni = ctx.env._to_idx((nr, nc))
                        if ni not in dmap:
                            dmap[ni] = dmap[cur] + 1.0
                            q.append(ni)
                self._bfs_cache[key] = dmap
            return dmap.get(int(state))
        except Exception:  # noqa: BLE001 - محیط بدون هدف: سیگنال غیرفعال
            return None

    def _wm_signal(self, ctx: "CycleContext") -> Dict[str, Any]:
        """سیگنال وزنی نگهبان (فاز ۱.۳): جریمهٔ واپاشیده + تشخیص حلقه/بی‌پیشرفتی.

        - penalty(a): برخوردهای همین وضعیت در همین اپیزود، وزن هر یک
          salience × (1/(1+age))^wm_decay با age بر حسب گام (قطعی).
        - loop: بازدید همین وضعیت >= wm_loop_revisits با جرم جریمهٔ فعال.
        - no_progress: بهترین فاصلهٔ تا هدف در پنجرهٔ اخیر نسبت به پیش از آن
          بهبود نیافته باشد (فقط در محیط‌های دارای هدف/مختصات).
        """
        sig: Dict[str, Any] = {"penalty": {}, "penalty_mass": 0.0,
                               "loop": False, "no_progress": False}
        if not self.cfg.wm_guard:
            return sig
        # جریمهٔ وزنی برخوردها
        if self.cfg.wm_ban_scope == "weighted":
            for st_i, a_i in self._episode_bumps(ctx):
                age = max(0, int(ctx.step_idx) - st_i)
                w = 0.9 * (1.0 / (1.0 + age)) ** self.cfg.wm_decay
                sig["penalty"][a_i] = sig["penalty"].get(a_i, 0.0) + w
            sig["penalty_mass"] = float(sum(sig["penalty"].values()))
        # تشخیص حلقه
        visits = self._ep_visits.get(int(ctx.state), 0)
        if visits >= self.cfg.wm_loop_revisits and sig["penalty_mass"] > 0.0:
            sig["loop"] = True
        # تشخیص بی‌پیشرفتی (فقط محیط هدف‌دار): فاصلهٔ BFS واقعی تا هدف
        dist = self._dist_to_goal(ctx, int(ctx.state))
        if dist is not None:
            self._ep_dist.append(float(dist))
            w = self.cfg.wm_progress_window
            if len(self._ep_dist) > w:
                best_before = min(self._ep_dist[:-w])
                best_window = min(self._ep_dist[-w:])
                if best_window >= best_before:
                    sig["no_progress"] = True
        return sig

    # ---------- پیشین‌های حافظه ----------
    def _assoc_prior(self, ctx: "CycleContext") -> Optional[Tuple[int, Dict[str, Any]]]:
        """پیشین تداعی زیر سیاست سرد (سازوکار A) — TEK01.6 فاز ۳.۲.

        درس اجرای اول (TEK01.5.1): آستانهٔ «شکاف Q کوچک» در میانهٔ یادگیری
        بیش‌ازحد شلیک می‌کرد و اکتشاف عامل را می‌ربود. قرارداد ثابت: حافظهٔ
        تداعی فقط وقتی راهنمایی می‌کند که Q دربارهٔ این وضعیت هیچ اطلاعاتی
        ندارد (سطر سرد/بازدیدنشده) — «بوت‌استرپ حافظه»، نه رقابت با سیاست.

        حالت پیش‌فرض "evidence" (فاز ۳.۲): برآوردگر شواهد-آگاه موتور تداعی
        — شواهد مثبت و منفی با واپاشی تازگی، ESS کیش، منشأ کامل،
        اعتماد کران پایین بتا و دروازهٔ نمونهٔ مؤثر (ESS >= min_ess).
        حالت "legacy": وزن انرژی×(۱+پاداش مثبت) TEK01.5.1، فقط برای
        ablation — مثبت‌سوزاریِ مستندش، نتیجهٔ اندازه‌گیری‌شدهٔ فاز ۳.
        """
        if not (self.cfg.assoc_prior and self.associations is not None):
            return None
        q = getattr(ctx.agent, "Q", None)
        if q is None or not self._q_cold(ctx):
            return None
        mode = getattr(self.cfg, "assoc_prior_mode", "evidence")
        if mode == "evidence" and hasattr(self.associations, "outcome_prior"):
            pr = self.associations.outcome_prior(int(ctx.state),
                                                 ctx.context_name)
            if pr is None:
                return None
            # تجربه‌های استفاده‌شده ثبت می‌شوند (ورودی «فایده» فراموشی سازگار)
            try:
                self.episodic.mark_retrieved(list(pr.provenance))
            except Exception:  # noqa: BLE001 - ثبت فایده حیاتی نیست
                pass
            return int(pr.action), {
                "prior": {str(pr.action): round(pr.p_success, 4)},
                "retrieved": max(1, int(round(pr.ess))),
                "mode": "evidence",
                "p_success": round(pr.p_success, 4),
                "ess": round(pr.ess, 4),
                "confidence": round(pr.confidence, 4),
                "provenance": list(pr.provenance[:8]),
            }
        # legacy path (رفتار TEK01.5.1 — فقط برای ablation)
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
                        "retrieved": n_exp, "mode": "legacy"}

    def _state_facts(self, ctx: "CycleContext") -> List[Dict[str, Any]]:
        """واقعیت‌های وضعیت-محور با محدودهٔ زمینهٔ جاری (سازوکار K).

        TEK01.6 فاز ۱.۱: خروجی شامل فرادادهٔ اعتماد است؛ فیلتر نهایی در
        ``_split_facts`` انجام می‌شود تا منشأ و وضعیت اعتبار در رد تصمیم
        حفظ شود و فرضیه‌ها بدون کنترل مستقیم، قابل‌مشاهده بمانند.
        """
        if not (self.cfg.fact_guidance and self.semantic is not None):
            return []
        facts = self.semantic.facts_for_state(int(ctx.state))
        out = []
        for f in facts:
            if f.get("superseded_by"):       # دفاع دوم خارج از پرسش SQL
                continue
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
                        "fact_id": f.get("id", ""),
                        "origin": str(f.get("origin", "internal")),
                        "validation_status": str(f.get("validation_status",
                                                       "unverified")),
                        "evidence_count": int(f.get("evidence_count", 0) or 0)})
        return out

    def _split_facts(self, facts: List[Dict[str, Any]]
                     ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """مرز اعتماد معنایی (فاز ۱.۱): جداسازی فکت‌های قابل‌اعتماد از فرضیه.

        - contradicted: هرگز راهنما نیست (نه اعتماد، نه فرضیهٔ فعال).
        - verified: در حالت پیش‌فرض راهنمای مستقیم.
        - unverified: فقط فرضیه - ثبت‌شدنی، هرگز انتخاب‌کنندهٔ اکشن نیست.
        - اطمینان ≠ اعتبار: confidence تنها میان اعضای یک لایه رتبه‌سازی می‌کند.
        """
        trusted: List[Dict[str, Any]] = []
        hyps: List[Dict[str, Any]] = []
        direct = self.cfg.fact_direct_trust
        for f in facts:
            status = f.get("validation_status", "unverified")
            if status == "contradicted":
                continue                     # هرگز - حتی به‌عنوان فرضیهٔ فعال
            if direct == "any":
                trusted.append(f)            # حالت legacy ناایمن (فقط ablation)
            elif status == "verified":
                trusted.append(f)
            else:
                hyps.append(f)
        return trusted, hyps

    @staticmethod
    def _hypothesis_summary(hyps: List[Dict[str, Any]]) -> Dict[str, Any]:
        """خلاصهٔ سقف‌دار فرضیه‌ها برای رد تصمیم (شفافیت بدون ربودن تصمیم)."""
        if not hyps:
            return {}
        return {"n_hypotheses": len(hyps),
                "hypothesis_ids": [h["fact_id"] for h in hyps[:3]]}

    # ---------- تصمیم ----------
    def decide(self, ctx: "CycleContext") -> Tuple[int, DecisionTrace]:
        excluded = self._wm_excluded(ctx)
        plan = ctx.plan
        strat = plan.chosen.strategy if plan is not None else "no_plan"
        self._episode_strategies.add("policy" if strat in ("policy", "no_plan")
                                     else strat)
        # فاز ۱.۳: شمارش بازدید اپیزود-محور (ورودی تشخیص حلقه)
        self._ep_visits[int(ctx.state)] = self._ep_visits.get(int(ctx.state), 0) + 1
        sig = self._wm_signal(ctx)

        # ۲) اجرای گام برنامهٔ policy با پیش‌شرط (سازوکار plan_execution)
        #    + دروازهٔ شواهد: فقط وقتی کاندیدای برنامه شواهد کافی دارد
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
                    # K2: پرهیز از «خطر آموخته‌شده» - فقط فکت شکستِ verified (فاز ۱.۱)
                    trusted, hyps = self._split_facts(self._state_facts(ctx))
                    bad = {f["action"] for f in trusted
                           if f["object"].startswith("outcome:failure")
                           and f["confidence"] >= self.cfg.fact_failure_confidence}
                    if a in bad:
                        alt, rec = self._alternative(ctx, excluded | bad)
                        if alt is not None and alt != a:
                            self._trace(ctx, "fact_avoid", alt,
                                        excluded=excluded,
                                        details={"avoided": a, "planned": sym,
                                                 "facts": len(trusted),
                                                 **self._hypothesis_summary(hyps),
                                                 **(rec or {})})
                            return alt, self.last_trace
                        # جایگزین امن نبود: اکشنِ نشانه‌گذاری‌شده با شکستِ
                        # verified به‌صورت آگاهانه اجرا نمی‌شود - بازگشت به
                        # مسیر بازگشت امن با کنارگذاشتن آن اکشن
                        return self._safe_fallback(
                            ctx, excluded | bad, sig,
                            {"cold": False, "avoid_degenerate": a,
                             "planned": sym,
                             **self._hypothesis_summary(hyps)})
                    if a in excluded:
                        alt, rec = self._alternative(ctx, excluded)
                        if alt is not None and alt != a:
                            self._trace(ctx, "wm_guard_replaced", alt,
                                        excluded=excluded,
                                        details={"planned": sym,
                                                 "bump_blocked": a,
                                                 **(rec or {})})
                            return alt, self.last_trace
                        return self._safe_fallback(
                            ctx, excluded, sig,
                            {"planned": sym, "bump_blocked_degenerate": a,
                             **(rec or {})})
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
        trusted, hyps = self._split_facts(self._state_facts(ctx))
        cold = self._q_cold(ctx)
        if cold and trusted:
            reward_facts = {f["action"]: f for f in trusted
                            if f["object"] == "outcome:reward"}
            bad = {f["action"] for f in trusted
                   if f["object"].startswith("outcome:failure")
                   and f["confidence"] >= self.cfg.fact_failure_confidence}
            if reward_facts:
                best = max(sorted(reward_facts.keys()),
                           key=lambda a: reward_facts[a]["confidence"])
                if best not in bad and best not in excluded:
                    f_best = reward_facts[best]
                    self._trace(ctx, "fact_reward", best, excluded=excluded,
                                details={"confidence": f_best["confidence"],
                                         "cold": cold,
                                         # منشأ حفظ می‌شود (الزام فاز ۱.۱)
                                         "fact_id": f_best["fact_id"],
                                         "origin": f_best["origin"],
                                         "evidence_count":
                                             f_best["evidence_count"],
                                         **self._hypothesis_summary(hyps)})
                    return best, self.last_trace
        if ap is not None:
            a, det = ap
            if a not in excluded:
                det["cold"] = cold
                self._trace(ctx, "assoc_prior", a, excluded=excluded, details=det)
                return a, self.last_trace

        # ۵) بازگشت امن نهایی - داوری (فاز ۲) یا نگهبان وزنی (فاز ۱.۳)
        return self._safe_fallback(ctx, excluded, sig,
                                   {"cold": cold,
                                    **self._hypothesis_summary(hyps)},
                                   assoc=ap, trusted_facts=trusted)

    # ---------- بازگشت امن نهایی (فاز ۱.۳ + داوری فاز ۲) ----------
    def _goal_relevance(self, ctx: "CycleContext", action: int) -> float:
        """ارتباط با هدف از هندسهٔ واقعی محیط: نزدیک‌شدن = ۱، دورشدن = ۰."""
        try:
            r, c = ctx.env._to_rc(int(ctx.state))
            gr, gc = ctx.env.goal
            dr, dc = ACTION_DELTAS[int(action)]
            d_now = abs(r - gr) + abs(c - gc)
            d_next = abs(r + dr - gr) + abs(c + dc - gc)
            return 1.0 if d_next < d_now else (0.0 if d_next > d_now else 0.5)
        except Exception:  # noqa: BLE001 - محیط بدون هدف: مقدار خنثی
            return 0.5

    def _arbitration_fallback(self, ctx: "CycleContext", excluded: Set[int],
                              sig: Dict[str, Any],
                              assoc: Optional[Tuple[int, Dict[str, Any]]],
                              trusted: List[Dict[str, Any]]
                              ) -> Optional[Tuple[int, DecisionTrace]]:
        """مسیر داوری فاز ۲: پیشنهادهای ساختاریافته → موتور داوری.

        خروجی: (اکشن، رد) اگر داوری انتخاب کرد؛ None اگر امتناع کرد یا
        داوری نصب نیست (مسیر وزنی/legacy ادامه می‌یابد).
        شواهد هر منبع از دادهٔ واقعی همان زیرسیستم می‌آید (بدون اختراع):
        - rl_policy: Q واقعی + شمار به‌روزرسانی واقعی (n_backups)
        - semantic_fact: فکت verified با منشأ؛ ترجیح منفی سبک Soar برای
          اکشن‌های شکستِ verified (avoid_actions)
        - association: انرژی فعال‌سازی واقعی تداعی (unverified — پیشین کم‌شاهد)
        - planner: خروجی شبیه‌سازی (unverified — نه تعامل واقعی)
        """
        engine = self.arbitration
        if engine is None:
            return None
        agent = ctx.agent
        state = int(ctx.state)
        step = int(ctx.step_idx)
        props: List[Tuple[ActionCandidate, List[Evidence]]] = []

        # rl_policy - فقط وقتی Q این وضعیت اطلاعاتی دارد
        if isinstance(agent, QLearningAgent) and not self._q_cold(ctx):
            a = agent.greedy_action(state)
            n_bu = int(agent.n_backups[state, a])
            ev = evidence_from_q(state, a, float(agent.Q[state, a]), n_bu,
                                 context=ctx.context_name, step=step)
            props.append((ActionCandidate(
                candidate_id=f"rl_policy:{a}:{step}", source="rl_policy",
                action=a, expected_utility=max(-1.0, min(1.0, float(agent.Q[state, a]))),
                confidence=min(1.0, n_bu / 50.0),
                uncertainty=1.0 / (1.0 + n_bu) ** 0.5,
                goal_relevance=self._goal_relevance(ctx, a),
                context=ctx.context_name, created_step=step,
                evidence_ids=(ev.id,), evidence_count=1,
                provenance={"q": round(float(agent.Q[state, a]), 4),
                            "n_backups": n_bu}), [ev]))

        # semantic_fact - فکت‌های verified (مرز اعتماد فاز ۱.۱)
        reward_facts = [f for f in trusted if f["object"] == "outcome:reward"]
        fail_actions = tuple({f["action"] for f in trusted
                              if f["object"].startswith("outcome:failure")
                              and f["confidence"] >= self.cfg.fact_failure_confidence})
        if reward_facts:
            f = max(sorted(reward_facts, key=lambda x: (x["action"],)),
                    key=lambda x: x["confidence"])
            ev = evidence_from_fact(f, context=ctx.context_name, step=step)
            props.append((ActionCandidate(
                candidate_id=f"semantic_fact:{f['action']}:{step}",
                source="semantic_fact", action=int(f["action"]),
                expected_utility=max(-1.0, min(1.0, f["confidence"])),
                # خطر واقعی: اگر همان اکشن با فکت شکست verified هم
                # نشانه‌گذاری شده باشد (شواهد متناقض) خطر کامل ثبت می‌شود
                estimated_risk=(1.0 if int(f["action"]) in fail_actions
                                else 0.0),
                confidence=f["confidence"],
                uncertainty=1.0 / (1.0 + max(1, f["evidence_count"])) ** 0.5,
                goal_relevance=self._goal_relevance(ctx, int(f["action"])),
                context=ctx.context_name, created_step=step,
                avoid_actions=fail_actions,
                evidence_ids=(ev.id,), evidence_count=max(1, f["evidence_count"]),
                provenance={"fact_id": f["fact_id"], "origin": f["origin"],
                            "validation_status": f["validation_status"]}), [ev]))

        # association - پیشین تداعی (کم‌شاهد)
        if assoc is not None:
            a, det = assoc
            prior = det.get("prior", {})
            val = float(prior.get(str(a), 0.0))
            n_ret = int(det.get("retrieved", 1))
            ev = evidence_from_association(f"state:{state}:a{a}", min(1.0, val),
                                           val, context=ctx.context_name,
                                           step=step)
            props.append((ActionCandidate(
                candidate_id=f"association:{a}:{step}", source="association",
                action=int(a), expected_utility=min(1.0, val),
                confidence=min(1.0, max(0.0, val)),
                uncertainty=1.0 / (1.0 + n_ret) ** 0.5,
                goal_relevance=self._goal_relevance(ctx, int(a)),
                context=ctx.context_name, created_step=step,
                evidence_ids=(ev.id,), evidence_count=n_ret,
                provenance={"prior": prior, "retrieved": n_ret,
                            "mode": det.get("mode", "legacy")}), [ev]))

        # episodic - بازیابی اپیزودیک با فعال‌سازی ACT-R (فاز ۳.۱، فقط Q سرد)
        # حافظهٔ اپیزودیک هم مثل پیشین تداعی فقط «بوت‌استرپ» است: هرگز با
        # سیاست یادگرفته رقابت نمی‌کند و هرگز مرز اعتماد را دور نمی‌زند.
        if (self.cfg.assoc_prior and self.episodic is not None
                and hasattr(self.episodic, "retrieve")
                and self._q_cold(ctx)):
            try:
                hits = self.episodic.retrieve(
                    state=state, context=ctx.context_name,
                    k=max(2, self.cfg.assoc_k // 2))
            except Exception:  # noqa: BLE001 - بازیابی حیاتی نیست
                hits = []
            if hits:
                votes: Dict[int, float] = {}
                for e, act, _br in hits:
                    if e.action is None:
                        continue
                    votes[int(e.action)] = votes.get(int(e.action), 0.0) + act
                if votes:
                    best_a = max(sorted(votes.keys()), key=lambda x: votes[x])
                    top_exp, top_act, _br = hits[0]
                    reward = float(top_exp.reward) if top_exp.reward is not None else 0.0
                    # utility basis (documented): observed outcome quality of
                    # the top retrieved experience, NOT a return estimate.
                    u = 1.0 if reward > 0 else (0.0 if reward < 0 else 0.5)
                    conf = self.episodic.retrieval_confidence(top_exp)
                    ev = evidence_from_episodic(
                        top_exp.id, float(top_act), reward,
                        validation_status=top_exp.validation_status,
                        origin=top_exp.origin, retrieval_confidence=conf,
                        context=ctx.context_name, step=step)
                    props.append((ActionCandidate(
                        candidate_id=f"episodic:{best_a}:{step}",
                        source="episodic", action=int(best_a),
                        expected_utility=u,
                        confidence=max(0.0, min(1.0, conf)),
                        uncertainty=1.0 / (1.0 + len(hits)) ** 0.5,
                        goal_relevance=self._goal_relevance(ctx, int(best_a)),
                        context=ctx.context_name, created_step=step,
                        evidence_ids=(ev.id,), evidence_count=len(hits),
                        provenance={"utility_basis": "observed_outcome_quality",
                                    "activation": round(float(top_act), 4),
                                    "n_hits": len(hits),
                                    "top_exp": top_exp.id}), [ev]))

        # planner - گام برنامهٔ policy (شبیه‌سازی، نه تعامل واقعی)
        plan = ctx.plan
        if (plan is not None and plan.chosen.strategy == "policy"
                and step < len(plan.chosen.steps)):
            sym = plan.chosen.steps[step]
            a = {"up": 0, "down": 1, "left": 2, "right": 3}.get(sym)
            if a is not None:
                ev = Evidence(id=f"ev-probe:{state}:{a}:{step}", kind="probe",
                              source_ref="planner_simulation",
                              value=float(plan.chosen.expected_success),
                              confidence=0.5, validation_status="unverified",
                              origin="internal", context=ctx.context_name,
                              created_step=step,
                              meta={"simulated_return":
                                    plan.chosen.evidence.get("simulated_return")})
                props.append((ActionCandidate(
                    candidate_id=f"planner:{a}:{step}", source="planner",
                    action=int(a),
                    expected_utility=max(-1.0, min(1.0,
                        float(plan.chosen.expected_success) - 0.5)),
                    confidence=0.5,
                    uncertainty=1.0 / (1.0 + 1) ** 0.5,
                    goal_relevance=self._goal_relevance(ctx, int(a)),
                    context=ctx.context_name, created_step=step,
                    evidence_ids=(ev.id,), evidence_count=1,
                    provenance={"strategy": "policy", "expected_success":
                                round(plan.chosen.expected_success, 4)}), [ev]))

        if not props:
            return None
        res = engine.arbitrate(props, current_step=step, context=ctx.context_name)
        self.last_arbitration_trace = res.to_dict()
        interesting = (res.abstention is not None
                       or (res.selected is not None
                           and res.selected.source != "rl_policy"))
        if interesting and self.store is not None:
            self.store.record_event("decision", "arbitration",
                                    data=res.to_dict())
        if res.abstention is not None:
            return None                     # امتناع → مسیر وزنی ادامه می‌یابد
        cand = res.selected
        det = {"arbitration": True, "selected_source": cand.source,
               "score": round(res.selected_score.final, 4),
               "n_proposals": len(props),
               "trust_tier": cand.trust_tier,
               "trace": {k: v for k, v in res.to_dict()["trace"].items()
                         if k in ("n_received", "expired_ids", "invalid_ids",
                                  "legality_filtered", "conflicts")}}
        self._trace(ctx, "arbitration", int(cand.action), excluded=excluded,
                    details=det)
        return int(cand.action), self.last_trace

    def _safe_fallback(self, ctx: "CycleContext", excluded: Set[int],
                       sig: Dict[str, Any], base_det: Dict[str, Any],
                       *, assoc: Optional[Tuple[int, Dict[str, Any]]] = None,
                       trusted_facts: Optional[List[Dict[str, Any]]] = None
                       ) -> Tuple[int, DecisionTrace]:
        """انتخاب نهایی با داوری (فاز ۲) یا نگهبان وزنی/بازیابی ثبت‌شده.

        - arbitration نصب شده باشد: پیشنهادهای ساختاریافته داوری می‌شوند؛
          امتناعِ داوری → مسیر وزنی با ثبت دلیل امتناع.
        - weighted: score(a) = q(a) − wm_weight × penalty(a) میان اکشن‌های
          مجاز؛ اکتشاف با همان احتمال epsilon عامل؛ در تشخیص حلقه/بی‌پیشرفتی
          یک گام اکتشاف مجازِ ثبت‌شده (بازبرنامه‌ریزی کنترل‌شده).
        - episode/recent: ``act_with_recovery`` - اگر همهٔ اکشن‌ها ممنوع
          باشند، بازگشایی صریح و ثبت‌شده رخ می‌دهد (فاز ۱.۲)، نه انتخاب خاموش.
        """
        agent = ctx.agent
        state = int(ctx.state)
        loop = sig.get("loop", False)
        stall = sig.get("no_progress", False)

        # فاز ۲: مسیر داوری (اگر نصب و موفق باشد)
        if self.arbitration is not None:
            got = self._arbitration_fallback(ctx, excluded, sig, assoc,
                                             trusted_facts or [])
            if got is not None:
                return got

        if self.cfg.wm_ban_scope == "weighted" and isinstance(agent, QLearningAgent):
            allowed = [a for a in range(agent.n_actions) if a not in excluded]
            if not allowed:                  # دفاعی: با ممنوعیت تک‌اکشنی رخ نمی‌دهد
                a, rec = agent.act_with_recovery(state, greedy=False,
                                                 exclude=excluded,
                                                 reason="wm_weighted_empty_allowed")
                self._ep_recoveries += int(bool(rec.get("recovery")))
                det = {**base_det, **rec}
                self._trace(ctx, "policy_fallback", a, excluded=excluded,
                            details=det)
                return a, self.last_trace
            # بازبرنامه‌ریزی کنترل‌شده: فرار از حلقه با یک گام اکتشاف ثبت‌شده.
            # گیت عطفی: حلقه کافی است؛ بی‌پیشرفتیِ تنها فقط با بازدید مکرر
            # از همین وضعیت (در کریدورهای بلند حرکت درست متریک را لحظه‌ای
            # بدتر می‌کند — BFS این را رفع می‌کند و این گیت دفاع دوم است).
            # + cooldown بین اجراها تا اکتشاف اجباری غالب نشود.
            forced = loop or (stall and self._ep_visits.get(state, 0)
                              >= self.cfg.wm_loop_revisits)
            if (self.cfg.wm_guard and forced
                    and (int(ctx.step_idx) - self._last_replan_step
                         >= self.cfg.wm_progress_window)):
                a = int(allowed[agent.rng.integers(0, len(allowed))])
                det = {**base_det, "loop": loop, "no_progress": stall,
                       "penalty_mass": round(sig["penalty_mass"], 4),
                       "replan": True,
                       "replan_gate": ("loop" if loop else "stall+revisit")}
                if (int(ctx.step_idx) - self._last_replan_step
                        >= self.cfg.wm_progress_window) and self.store is not None:
                    self.store.record_event(
                        "decision", "wm_replan",
                        data={"episode": int(ctx.episode_idx),
                              "step": int(ctx.step_idx), "state": state,
                              "loop": loop, "no_progress": stall})
                    self._last_replan_step = int(ctx.step_idx)
                self._trace(ctx, "wm_replan_explore", a, excluded=excluded,
                            details=det)
                return a, self.last_trace
            # انتخاب وزنی: اکتشاف epsilon-گونه یا بیشینهٔ امتیاز وزنی
            penalty = sig.get("penalty", {})
            if agent.rng.random() < agent.epsilon:
                a = int(allowed[agent.rng.integers(0, len(allowed))])
                det = {**base_det, "weighted": "explore"}
            else:
                q = agent.Q[state]
                scored = [(a, float(q[a]) - self.cfg.wm_weight
                           * penalty.get(a, 0.0)) for a in allowed]
                best_v = max(v for _a, v in scored)
                # تای‌بریک هم‌ساز legacy: میان اکشن‌های هم‌امتیاز تصادفی
                # (تنوع اکتشاف در جدول Q سرد حفظ می‌شود — تای‌بریک
                # قطعیِ کمترین‌اندیس در مارپیچ اکتشاف را یکنواخت می‌کرد:
                # نتیجهٔ منفی اندازه‌گیری‌شده در probe_after_weighted)
                ties = [a for a, v in scored if v >= best_v - 1e-9]
                a = (int(ties[agent.rng.integers(0, len(ties))])
                     if len(ties) > 1 else int(ties[0]))
                det = {**base_det, "weighted": True,
                       "penalty_mass": round(sig["penalty_mass"], 4)}
                top = sorted(scored, key=lambda t: (-t[1], t[0]))[:2]
                det["wm_top"] = {str(a_): round(v, 4) for a_, v in top}
            # نام رد تصمیم: وقتی نگهبان وزنی هیچ اثری نداشته (بدون جریمه و
            # بدون ممنوعیت سخت) نام legacy «policy_fallback» حفظ می‌شود؛
            # فقط وقتی سیگنال وزنی/ممنوعیت در انتخاب نقش داشت نام جدید.
            if sig.get("penalty_mass", 0.0) > 0.0 or excluded:
                src = "policy_weighted"
            else:
                src = "policy_fallback"
            self._trace(ctx, src, a, excluded=excluded, details=det)
            return a, self.last_trace

        # دامنه‌های legacy: بازیابی کنترل‌شدهٔ ماسک (فاز ۱.۲)
        act = getattr(agent, "act", None)
        if act is None:
            raise NoValidActionError("عامل بدون act در دسترس نیست")
        if hasattr(agent, "act_with_recovery"):
            a, rec = agent.act_with_recovery(state, greedy=False,
                                             exclude=excluded if excluded else None,
                                             reason="wm_guard_all_excluded")
            self._ep_recoveries += int(bool(rec.get("recovery")))
            src = "policy_fallback"
            if excluded:
                src = "wm_guard_active"
            det = {**base_det, **rec}
            self._trace(ctx, src, a, excluded=excluded, details=det)
            return a, self.last_trace
        # مسیر duck-typed: بدون ماسک سخت، فقط خطای نوع‌دار روی مجموعهٔ تهی
        try:
            a = int(act(state, greedy=False, exclude=excluded) if excluded
                    else act(state, greedy=False))
        except (NoValidActionError, TypeError):
            a = int(act(state, greedy=False))
            self._ep_recoveries += 1
            rec = {"recovery": True, "reason": "all_excluded_legacy_agent"}
            self._trace(ctx, "wm_guard_active", a, excluded=excluded,
                        details={**base_det, **rec})
            return a, self.last_trace
        src = "policy_fallback"
        det: Dict[str, Any] = dict(base_det)
        if excluded:
            src = "wm_guard_active"
            det["excluded"] = sorted(excluded)
        self._trace(ctx, src, a, excluded=excluded, details=det)
        return a, self.last_trace

    # ---------- کمکی‌ها ----------
    def _q_cold(self, ctx: "CycleContext") -> bool:
        """آیا Q دربارهٔ این وضعیت هیچ اطلاعاتی ندارد؟ (سطر سرد/بازدیدنشده)"""
        q = getattr(ctx.agent, "Q", None)
        if q is None:
            return False
        row = q[ctx.state]
        return bool(float(np.max(np.abs(row))) <= self.cfg.q_cold_abs)

    def _alternative(self, ctx: "CycleContext",
                     banned: Set[int]) -> Tuple[Optional[int], Dict[str, Any]]:
        """جایگزین امن: اکشن حریصانهٔ مجاز با تای‌بریک کمترین اندیس.

        فاز ۱.۲: اگر همهٔ اکشن‌ها ممنوع باشند، بازیابی کنترل‌شدهٔ ثبت‌شده
        رخ می‌دهد و گزارش آن در جزئیات رد تصمیم می‌آید (هیچ انتخاب خاموشی).
        """
        agent = ctx.agent
        if hasattr(agent, "act_with_recovery"):
            a, rec = agent.act_with_recovery(int(ctx.state), greedy=True,
                                             exclude=banned,
                                             reason="alternative_replacement")
            self._ep_recoveries += int(bool(rec.get("recovery")))
            return a, ({"recovery": True, "relaxed_bans": sorted(banned)}
                       if rec.get("recovery") else {})
        act = getattr(agent, "act", None)
        if act is None:
            return None, {}
        try:
            return int(act(int(ctx.state), greedy=True, exclude=banned)), {}
        except NoValidActionError:
            return None, {"no_alternative": True}

    def _trace(self, ctx: "CycleContext", source: str, action: int,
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
        # فاز ۱.۳: ریست وضعیت اپیزود-محور نگهبان وزنی
        self._ep_visits = {}
        self._ep_dist = []
        self._ep_recoveries = 0
        self._last_replan_step = -10**9

    def note_routine_step(self, ctx: "CycleContext", routine_id: str,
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
        - فاز ۱.۳: شمار بازیابی‌های ثبت‌شدهٔ همین اپیزود در خروجی می‌آید.
        """
        st = dict(self._episode_routine)
        rid = st.get("routine_id")
        recorded: Dict[str, Any] = {"routine": None,
                                    "strategies": sorted(self._episode_strategies),
                                    "wm_recoveries": self._ep_recoveries}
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
