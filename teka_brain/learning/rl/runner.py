"""اجرای آموزش و ارزیابی - با جداسازی کامل train/eval.

اصول:
1. آموزش و ارزیابی دو فاز کاملاً مجزا هستند:
   - آموزش: سیاست اکتشافی epsilon-greedy + به‌روزرسانی Q
   - ارزیابی: بدون یادگیری، سیاست حریصانه (epsilon=0) و Q ثابت
2. هر فاز جریان RNG مستقل دارد (seed مشتق‌شده) تا نتایج دقیقاً بازتولیدپذیر باشد.
3. خروجی‌ها ساخت‌یافته‌اند (dataclass) تا metrics.py بدون مفسر آن‌ها را خلاصه کند.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from teka_brain.config import EvalConfig, derive_seed
from teka_brain.learning.rl.agents import BaseAgent, QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld


@dataclass
class EpisodeRecord:
    """خلاصه یک اپیزود."""

    ret: float          # مجموع پاداش (return)
    steps: int          # طول اپیزود
    success: bool       # رسیدن به هدف


@dataclass
class TrainLog:
    """گزارش آموزش: منحنی یادگیری + نقاط ارزیابی میانی."""

    episode_returns: List[float] = field(default_factory=list)
    episode_steps: List[int] = field(default_factory=list)
    eval_points: List[int] = field(default_factory=list)          # شماره اپیزود
    eval_mean_returns: List[float] = field(default_factory=list)  # میانگین return ارزیابی
    eval_success_rates: List[float] = field(default_factory=list)


@dataclass
class EvalStats:
    """آماره‌های ارزیابی نهایی."""

    mean_return: float
    std_return: float
    success_rate: float
    mean_steps: float
    n_episodes: int
    returns: List[float] = field(default_factory=list)


def run_episode(env: GridWorld, agent: BaseAgent, greedy: bool = False) -> EpisodeRecord:
    """اجرای یک اپیزود کامل.

    greedy=True => ارزیابی (بدون اکتشاف و بدون یادگیری).
    اکشن بعدی «قبل از» learn انتخاب می‌شود تا قطع‌سازی واتکینز بر اساس
    اکشن واقعی بعدی انجام شود (نه حدس حریصانه).
    """
    agent.start_episode()
    s = env.reset()
    a = agent.act(s, greedy=greedy)
    total, success = 0.0, False
    for _ in range(env.cfg.max_steps):
        step = env.step(a)
        total += step.reward
        if not greedy:  # در ارزیابی عامل یاد نمی‌گیرد
            a2 = None if step.done else agent.act(step.obs, greedy=greedy)
            agent.learn(s, a, step.reward, step.obs, step.done, a2)
        s = step.obs
        if step.done:
            success = step.success
            break
        if not greedy:
            a = a2 if a2 is not None else agent.act(s, greedy=greedy)
        else:
            a = agent.act(s, greedy=greedy)
    return EpisodeRecord(total, env.steps, success)


def train(env: GridWorld, agent: BaseAgent, n_episodes: int, cfg: EvalConfig, base_seed: int,
          log: Optional[TrainLog] = None) -> TrainLog:
    """حلقه آموزش با ارزیابی‌های میانی دوره‌ای (از یک عامل جدا و با seed جدا)."""
    log = log or TrainLog()
    eval_env = GridWorld(env.cfg, seed=derive_seed(base_seed, "eval-env"))

    for ep in range(1, n_episodes + 1):
        rec = run_episode(env, agent, greedy=False)
        log.episode_returns.append(rec.ret)
        log.episode_steps.append(rec.steps)
        agent.end_episode()

        if ep % cfg.eval_every == 0:
            stats = evaluate(eval_env, agent, cfg.eval_episodes, base_seed)
            log.eval_points.append(ep)
            log.eval_mean_returns.append(stats.mean_return)
            log.eval_success_rates.append(stats.success_rate)
    return log


def evaluate(env: GridWorld, agent: BaseAgent, n_episodes: int, base_seed: int) -> EvalStats:
    """ارزیابی خالص: سیاست حریصانه، بدون یادگیری، با seed ارزیابی مستقل.

    نکته: RNG ارزیابی از seed پایه مشتق می‌شود تا هر دو اجرا با seed یکسان
    دقیقاً همان اپیزودهای ارزیابی را ببینند.
    """
    seed = derive_seed(base_seed, "eval-env")
    env.rng = np.random.default_rng(seed)  # محیط ارزیابی با جریان مستقل
    returns, successes, steps = [], [], []
    for _ in range(n_episodes):
        rec = run_episode(env, agent, greedy=True)
        returns.append(rec.ret)
        successes.append(rec.success)
        steps.append(rec.steps)
    arr = np.asarray(returns)
    return EvalStats(
        mean_return=float(arr.mean()),
        std_return=float(arr.std(ddof=1)) if n_episodes > 1 else 0.0,
        success_rate=float(np.mean(successes)),
        mean_steps=float(np.mean(steps)),
        n_episodes=n_episodes,
        returns=returns,
    )
