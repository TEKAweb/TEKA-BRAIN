"""پیکربندی متمرکز TEK01 (نسخهٔ TEK01.3).

همه پارامترهای قابل تغییر در یک جا؛ بارگذاری از JSON نیز پشتیبانی می‌شود
تا آزمایش‌ها کاملاً قابل بازتولید باشند (فایل پیکربندی + seed کافی است).

ترمیم B7 (ممیزی TEK01.3): همهٔ مقادیر پیکربندی اکنون در `__post_init__`
اعتبارسنجی می‌شوند و `from_dict` با پیام خطای روشن، بخش ناموجود/کلید ناشناخته
را گزارش می‌کند (به‌جای KeyError خام).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Tuple


class ConfigError(ValueError):
    """پیکربندی نامعتبر - پیام روشن به‌جای کرش دیرهنگام."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _require_finite(name: str, value: float) -> None:
    _require(isinstance(value, (int, float)) and math.isfinite(float(value)),
             f"مقدار {name} باید عدد متناهی باشد (دریافت‌شده: {value!r})")


@dataclass
class GridWorldConfig:
    """پیکربندی محیط GridWorld."""

    rows: int = 9
    cols: int = 9
    step_reward: float = -0.04       # جریمه هر گام (هزینه انرژی، انگیزه برای مسیر کوتاه)
    goal_reward: float = 1.0         # پاداش رسیدن به هدف
    max_steps: int = 200             # سقف طول اپیزود
    slip_prob: float = 0.0           # احتمال لغزش تصادفی (نویز محیط، پیش‌فرض صفر)
    wall_layout: str = "classic"     # چیدمان دیوار (TEK01.4) - پیش‌فرض دقیقاً چیدمان TEK01.2

    def __post_init__(self) -> None:
        _require(isinstance(self.rows, int) and self.rows >= 2, "rows باید صحیح و >= 2 باشد")
        _require(isinstance(self.cols, int) and self.cols >= 2, "cols باید صحیح و >= 2 باشد")
        for nm in ("step_reward", "goal_reward", "slip_prob"):
            _require_finite(nm, getattr(self, nm))
        _require(self.max_steps >= 1, "max_steps باید >= 1 باشد")
        _require(0.0 <= self.slip_prob <= 1.0, "slip_prob باید در [0,1] باشد")
        _require(self.goal_reward != 0.0, "goal_reward نباید صفر باشد")
        _require(isinstance(self.wall_layout, str) and self.wall_layout,
                 "wall_layout باید رشتهٔ غیرخالی باشد")


@dataclass
class QLearningConfig:
    """پیکربندی عامل Q-learning جدولی."""

    alpha: float = 0.2               # نرخ یادگیری
    gamma: float = 0.99              # ضریب تنزیل
    epsilon_start: float = 1.0       # اکتشاف اولیه
    epsilon_min: float = 0.05        # حداقل اکتشاف
    epsilon_decay: float = 0.99      # واپاشی نمایی در هر اپیزود
    n_episodes: int = 600

    def __post_init__(self) -> None:
        _require_finite("alpha", self.alpha)
        _require_finite("gamma", self.gamma)
        _require(0.0 < self.alpha <= 1.0, "alpha باید در (0,1] باشد")
        _require(0.0 <= self.gamma <= 1.0, "gamma باید در [0,1] باشد")
        _require(0.0 <= self.epsilon_min <= self.epsilon_start <= 1.0,
                 "باید 0 <= epsilon_min <= epsilon_start <= 1 باشد")
        _require(0.0 < self.epsilon_decay <= 1.0, "epsilon_decay باید در (0,1] باشد")
        _require(isinstance(self.n_episodes, int) and self.n_episodes >= 1, "n_episodes باید >= 1 باشد")


@dataclass
class QLambdaConfig(QLearningConfig):
    """پیکربندی Watkins Q(lambda) با اثرهای واجدیت (eligibility traces)."""

    lam: float = 0.8                 # فاکتور واجدیت؛ متناظر با «برچسب سیناپسی» زیستی

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_finite("lam", self.lam)
        _require(0.0 <= self.lam <= 1.0, "lam باید در [0,1] باشد")


@dataclass
class EvalConfig:
    """پیکربندی ارزیابی - جدا از آموزش (اصل جداسازی train/eval)."""

    eval_episodes: int = 60          # اپیزودهای ارزیابی میانی
    eval_every: int = 25             # هر چند اپیزود آموزش، یک ارزیابی
    final_eval_episodes: int = 200   # ارزیابی نهایی (بدون یادگیری، سیاست حریصانه)

    def __post_init__(self) -> None:
        _require(isinstance(self.eval_episodes, int) and self.eval_episodes >= 1, "eval_episodes >= 1")
        _require(isinstance(self.eval_every, int) and self.eval_every >= 1, "eval_every >= 1")
        _require(isinstance(self.final_eval_episodes, int) and self.final_eval_episodes >= 1,
                 "final_eval_episodes >= 1")


@dataclass
class ExperimentConfig:
    """پیکربندی کامل آزمایش TEK01.2 (سازگار رو به عقب).

    کلید success_criteria فایل TEK01.2 پذیرفته و نگهداری می‌شود
    (قضاوت خودکار آزمایش) ولی در بخش‌های داخلی دخالت داده‌ای ندارد.
    """

    seed: int = 20260314             # seed واحد؛ همه جریان‌های تصادفی از آن مشتق می‌شوند
    grid: GridWorldConfig = field(default_factory=GridWorldConfig)
    q_learning: QLearningConfig = field(default_factory=QLearningConfig)
    q_lambda: QLambdaConfig = field(default_factory=QLambdaConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    success_criteria: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.seed, int) and self.seed >= 0, "seed باید صحیح غیرمنفی باشد")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), "utf-8")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """ساخت از دیکشنری؛ بخش‌های ناموجود با پیش‌فرض جایگزین و کلیدهای ناشناخته خطا می‌دهند."""
        _require(isinstance(d, dict), "پیکربندی باید یک شیء JSON باشد")
        known_top = {"seed", "grid", "q_learning", "q_lambda", "evaluation", "success_criteria"}
        unknown = set(d) - known_top
        _require(not unknown, f"کلیدهای ناشناخته در پیکربندی: {sorted(unknown)}")
        def _section(name: str, cls) -> Any:
            if name not in d or d[name] is None:
                return cls()
            sub_unknown = set(d[name]) - set(cls().__dict__)
            _require(not sub_unknown, f"کلیدهای ناشناخته در {name}: {sorted(sub_unknown)}")
            return cls(**d[name])
        return cls(
            seed=d.get("seed", 20260314),
            grid=_section("grid", GridWorldConfig),
            q_learning=_section("q_learning", QLearningConfig),
            q_lambda=_section("q_lambda", QLambdaConfig),
            evaluation=_section("evaluation", EvalConfig),
            success_criteria=d.get("success_criteria", {}),
        )

    @classmethod
    def load(cls, path: Path | str) -> "ExperimentConfig":
        d = json.loads(Path(path).read_text("utf-8"))
        return cls.from_dict(d)


# ---------------------------------------------------------------------------
# پیکربندی‌های تازهٔ TEK01.3 (حافظه، تداعی، تثبیت، فراموشی، بازپخش، ...)
# ---------------------------------------------------------------------------

@dataclass
class MemoryConfig:
    """پیکربندی زیرساخت حافظه (فروشگاه SQLite)."""

    db_path: str = "data/brain.db"     # مسیر پایگاه‌داده (نسبت به ریشهٔ اجرا)
    dedup_window: int = 1              # همیشه فعال؛ تکرار محتوا => occurrences += 1
    wal_mode: bool = True              # ژورنال WAL برای مقاومت و هم‌زمانی سبک
    busy_timeout_ms: int = 5000
    allow_recovery: bool = True        # فایل خراب => کمانچه به *.corrupt-<ts> و بازسازی


@dataclass
class WorkingMemoryConfig:
    capacity: int = 12                 # ظرفیت محدود (شبیه‌سازی محدودیت حافظه کاری)
    salience_decay: float = 0.92       # واپاشی برجستگی در هر گام


@dataclass
class AssociationsConfig:
    eta: float = 0.35                  # نرخ تقویت هبیایی وزن تداعی
    decay_rate: float = 0.01           # واپاشی وزن در هر چرخهٔ نگهداشت
    min_weight: float = 0.05           # زیر این وزن، تداعی «ضعیف/غیرقابل‌اعتماد» علامت می‌خورد
    prune_weight: float = 0.02         # زیر این وزن، تداعی کانديدا حذف نرم است
    co_occurrence_window: int = 3      # پنجرهٔ هم‌رخدادی تجربه‌ها در یک زمینه
    max_degree: int = 64               # سقف همسایه‌های هر گره (مهار رشد گراف)
    # --- TEK01.6 Phase 3.2 (evidence-aware associative prior) ---
    # Decay exponent for outcome evidence weights, same power-law family
    # as the ACT-R base level (w_i = (t - t_i)^(-d)); scale-free ranking.
    outcome_decay: float = 0.5
    # Beta prior for the success estimator (identical semantics to the
    # Consolidator's beta prior — one coherent estimator across phases).
    beta_prior: Tuple[float, float] = (2.0, 2.0)
    # Minimum effective sample size (Kish n_eff of recency-decayed
    # RESOLVED-outcome evidence) before an associative prior may guide
    # anything. The Q-cold-row contract is the primary safety gate; this
    # floor requires at least one effective resolved outcome. A single
    # observation still yields a conservative posterior (beta 2,2 prior
    # keeps p_success near 0.5-0.6) — measured, not assumed.
    min_ess: float = 1.0
    # Trust weight of unverified experiences inside the prior
    # (verified=1.0, unverified=0.5, contradicted=0.0 — Phase 1.1 tiers).
    unverified_trust: float = 0.5
    # Context transfer for cross-context spreading delivery (matches the
    # activation model's ctx_transfer; one nat in log space).
    ctx_transfer: float = 0.5
    # Discount applied to edges/nodes flagged unreliable or contradictory.
    unreliable_discount: float = 0.5
    # Minority share of contradictory outcomes that flags a state/action
    # node (same margin semantics as ConsolidationConfig.conflict_margin).
    conflict_margin: float = 0.15
    # Total association-edge budget (bounded graph growth; maintenance
    # cycle removes the weakest edges above this budget).
    edge_budget: int = 20000


@dataclass
class ConsolidationConfig:
    min_repeats: int = 3               # حداقل تکرار الگوی اپیزودیک برای کاندیدای تثبیت
    min_confidence: float = 0.60       # حداقل اطمینان (کران پایین بتا) برای ثبت واقعیت معنایی
    conflict_margin: float = 0.15      # اختلاف بیشینهٔ میانگین‌ها برای «سازگار» بودن شواهد
    beta_prior: Tuple[float, float] = (2.0, 2.0)  # پیشین بتا برای برآورد اطمینان
    require_verified: bool = True      # فقط تجربه‌های verified تثبیت می‌شوند (دروازهٔ فاز ۴)


@dataclass
class ForgettingConfig:
    weights: Tuple[float, float, float, float, float] = (0.25, 0.25, 0.2, 0.15, 0.15)
    # وزن‌ها: recency, usefulness, importance, confidence, relevance(درجهٔ گراف تداعی)
    protect_importance: float = 0.85   # بالای این اهمیت، هرگز حذف نمی‌شود (فقط کمانچه)
    archive_policy: str = "archive"    # "archive" (بازیابی‌پذیر) یا "delete"
    retention_days: float = 30.0       # مرجع سیاست نگهداشت پیش‌فرض


@dataclass
class ReplayConfig:
    capacity: int = 5000
    priority_alpha: float = 0.6        # نمایی اولویت‌بندی بر پایهٔ |TD-error|
    recency_bonus: float = 0.05        # پاداش تازگی برای جلوگیری از گرسنگی نمونه‌های قدیمی
    sample_size: int = 32              # اندازهٔ هر دستهٔ بازپخش
    replay_every: int = 1              # هر چند اپیزود یک مرحلهٔ بازپخش
    min_buffer: int = 64               # تا پیش از این حجم، بازپخش آغاز نمی‌شود


@dataclass
class MetacogConfig:
    calibration_bins: int = 5          # تعداد صندوقهٔ کالیبراسیون اطمینان
    repeated_mistake_min: int = 3      # حداقل تکرار خطای یکسان برای ثبت «اشتباه مکرر»
    performance_window: int = 50       # پنجرهٔ میانگین متحرک روندهای عملکرد


@dataclass
class AdapterConfig:
    enabled: bool = False              # لایهٔ خارجی به‌صورت پیش‌فرض خاموش (هسته آفلاین)
    timeout_sec: float = 5.0
    max_retries: int = 1
    offline_mode: bool = True          # True => هیچ تماس شبکه‌ای واقعی برقرار می‌شود
    validation_required: bool = True   # خروجی بیرونی بدون اعتبارسنجی وارد حافظه نمی‌شود


@dataclass
class GoalsConfig:
    max_active: int = 8                # سقف اهداف فعال (مهار منابع)
    require_authorization: bool = True # هدفِ دارای اثر بیرونی بدون مجوز صریح ساخته نمی‌شود


@dataclass
class TEKConfig:
    """پیکربندی ریشه‌ای TEK01.3 - تجمیع همهٔ بخش‌ها."""

    version: str = "0.4.0"
    seed: int = 20260314
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    working: WorkingMemoryConfig = field(default_factory=WorkingMemoryConfig)
    associations: AssociationsConfig = field(default_factory=AssociationsConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    forgetting: ForgettingConfig = field(default_factory=ForgettingConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    metacog: MetacogConfig = field(default_factory=MetacogConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    goals: GoalsConfig = field(default_factory=GoalsConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), "utf-8")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TEKConfig":
        mapping = {
            "memory": MemoryConfig, "working": WorkingMemoryConfig,
            "associations": AssociationsConfig, "consolidation": ConsolidationConfig,
            "forgetting": ForgettingConfig, "replay": ReplayConfig,
            "metacog": MetacogConfig, "adapter": AdapterConfig, "goals": GoalsConfig,
        }
        _require(isinstance(d, dict), "پیکربندی باید شیء JSON باشد")
        unknown = set(d) - set(mapping) - {"version", "seed"}
        _require(not unknown, f"کلیدهای ناشناخته در پیکربندی TEK01.3: {sorted(unknown)}")
        kwargs: Dict[str, Any] = {"version": d.get("version", "0.3.0"), "seed": d.get("seed", 20260314)}
        for name, cls in mapping.items():
            if name in d and d[name]:
                sub_unknown = set(d[name]) - set(cls().__dict__)
                _require(not sub_unknown, f"کلیدهای ناشناخته در {name}: {sorted(sub_unknown)}")
                kwargs[name] = cls(**d[name])
            else:
                kwargs[name] = cls()
        return cls(**kwargs)

    @classmethod
    def load(cls, path: Path | str) -> "TEKConfig":
        return cls.from_dict(json.loads(Path(path).read_text("utf-8")))


# ---------------------------------------------------------------------------
# جریان‌های تصادفی مستقل
# ---------------------------------------------------------------------------

# ثبت رسمی نام جریان‌ها (ممیزی B2/P3): هر مصرف‌کننده باید نام جریان خود را از
# این ثابت بردارد تا اشتباه تایپی => جریان اشتراکی رخ ندهد.
STREAMS: Tuple[str, ...] = (
    "env:train",          # محیط آموزش (به‌ازای هر عامل پسوند نام عامل می‌گیرد)
    "eval-env",           # محیط ارزیابی (paired در همهٔ عامل‌ها)
    "agent:random",
    "agent:q",
    "agent:ql",
    "agent:replay",       # نمونه‌گیری بازپخش
    "experiment:bootstrap",  # بوت‌استرپ آماری
    "memory:generator",   # مولد دادهٔ مصنوعی حافظه
    # ثبت رسمی نام‌های مصرف‌شدهٔ واقعی (ترمیم TD-11، ممیزی TEK01.5):
    "error:corrupt",      # سناریوی خرابی عمدی (tek01_4_evaluation)
    "eval-retention",     # ارزیابی نگه‌داشت (tek01_4_evaluation)
    "eval-calib",         # ارزیابی کالیبراسیون (tek01_4_evaluation)
    "rb:semantic",        # بازپخش معنایی (tek01_4_evaluation)
)


def derive_seed(base_seed: int, stream: str) -> int:
    """مشتق‌سازی seed جریان‌های تصادفی مستقل از یک seed پایه.

    همه شبه‌تصادفی‌های آزمایش از یک seed واحد مشتق می‌شوند تا بازتولیدپذیری کامل باشد.
    اگر stream در فهرست رسمی STREAMS نباشد، هشدار داده می‌شود (تشخیص اشتباه نام).
    """
    import hashlib
    import warnings

    official = any(stream == s or stream.startswith(s + ":") for s in STREAMS)
    if not official:
        warnings.warn(
            f"نام جریان تصادفی «{stream}» در فهرست رسمی STREAMS نیست؛ "
            "برای جداسازی جریان‌ها از STREAMS استفاده کنید.",
            stacklevel=2,
        )
    digest = hashlib.sha256(f"{base_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:4], "little")
