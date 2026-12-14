"""پیکربندی متمرکز TEK01.

همه پارامترهای قابل تغییر در یک جا؛ بارگذاری از JSON نیز پشتیبانی می‌شود
تا آزمایش‌ها کاملاً قابل بازتولید باشند (فایل پیکربندی + seed کافی است).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict


@dataclass
class GridWorldConfig:
    """پیکربندی محیط GridWorld."""

    rows: int = 9
    cols: int = 9
    step_reward: float = -0.04       # جریمه هر گام (هزینه انرژی، انگیزه برای مسیر کوتاه)
    goal_reward: float = 1.0         # پاداش رسیدن به هدف
    max_steps: int = 200             # سقف طول اپیزود
    slip_prob: float = 0.0           # احتمال لغزش تصادفی (نویز محیط، پیش‌فرض صفر)


@dataclass
class QLearningConfig:
    """پیکربندی عامل Q-learning جدولی."""

    alpha: float = 0.2               # نرخ یادگیری
    gamma: float = 0.99              # ضریب تنزیل
    epsilon_start: float = 1.0       # اکتشاف اولیه
    epsilon_min: float = 0.05        # حداقل اکتشاف
    epsilon_decay: float = 0.99      # واپاشی نمایی در هر اپیزود
    n_episodes: int = 600


@dataclass
class QLambdaConfig(QLearningConfig):
    """پیکربندی Watkins Q(lambda) با اثرهای واجدیت (eligibility traces)."""

    lam: float = 0.8                 # فاکتور واجدیت؛ متناظر با «برچسب سیناپسی» زیستی


@dataclass
class EvalConfig:
    """پیکربندی ارزیابی - جدا از آموزش (اصل جداسازی train/eval)."""

    eval_episodes: int = 60          # اپیزودهای ارزیابی میانی
    eval_every: int = 25             # هر چند اپیزود آموزش، یک ارزیابی
    final_eval_episodes: int = 200   # ارزیابی نهایی (بدون یادگیری، سیاست حریصانه)


@dataclass
class ExperimentConfig:
    """پیکربندی کامل آزمایش TEK01.2."""

    seed: int = 20260314             # seed واحد؛ همه جریان‌های تصادفی از آن مشتق می‌شوند
    grid: GridWorldConfig = field(default_factory=GridWorldConfig)
    q_learning: QLearningConfig = field(default_factory=QLearningConfig)
    q_lambda: QLambdaConfig = field(default_factory=QLambdaConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), "utf-8")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            seed=d["seed"],
            grid=GridWorldConfig(**d["grid"]),
            q_learning=QLearningConfig(**d["q_learning"]),
            q_lambda=QLambdaConfig(**d["q_lambda"]),
            evaluation=EvalConfig(**d["evaluation"]),
        )

    @classmethod
    def load(cls, path: Path | str) -> "ExperimentConfig":
        d = json.loads(Path(path).read_text("utf-8"))
        return cls.from_dict(d)


def derive_seed(base_seed: int, stream: str) -> int:
    """مشتق‌سازی seed جریان‌های تصادفی مستقل (env / agent / eval).

    همه شبه‌تصادفی‌های آزمایش از یک seed واحد مشتق می‌شوند تا بازتولیدپذیری کامل باشد.
    """
    import hashlib

    digest = hashlib.sha256(f"{base_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:4], "little")
