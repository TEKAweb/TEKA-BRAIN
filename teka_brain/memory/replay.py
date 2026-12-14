"""بازپخش تجربه اولویت‌دار (Prioritized Experience Replay).

الهام: Lin (1992) replay و Schaul et al. (2016) prioritization - اما جدولی
و فوق‌سبک: بافر در حافظه، اولویت بر پایهٔ |TD-error| با پاداش تازگی.

تضمین‌های طراحی:
- بازپخش بدون هیچ تعامل تازه با محیط (الزام فاز ۳.۵)
- انتخاب بدون تکرار در هر دسته (بدون انتخاب مکرر یک تجربهٔ واحد)
- ردیابی اثربخشی: TD قبل/بعد از هر دستهٔ بازپخش + آمار گزینش
- RNG مستقل از جریان آموزش (stream='agent:replay') - بازتولیدپذیری کامل
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from teka_brain.config import ReplayConfig


@dataclass
class ReplayTransition:
    state: int
    action: int
    reward: float
    next_state: int
    done: bool


@dataclass
class ReplaySampleReport:
    sampled: int
    mean_priority: float = 0.0
    mean_td_before: float = 0.0
    mean_td_after: float = 0.0
    unique_fraction: float = 1.0


class PrioritizedReplayBuffer:
    """بافر اولویت‌دار با نمونه‌گیری بدون جای‌گزینی در هر دسته."""

    def __init__(self, cfg: Optional[ReplayConfig] = None, seed: int = 0) -> None:
        self.cfg = cfg or ReplayConfig()
        self.rng = np.random.default_rng(seed)
        self._buf: List[ReplayTransition] = []
        self._prio: List[float] = []
        self.stats = {"pushes": 0, "batches": 0, "total_sampled": 0,
                      "duplicates_avoided": 0, "td_before_sum": 0.0, "td_after_sum": 0.0}

    def push(self, t: ReplayTransition, td_error: float) -> None:
        self._buf.append(t)
        self._prio.append(abs(float(td_error)) + self.cfg.recency_bonus)
        if len(self._buf) > self.cfg.capacity:
            self._buf.pop(0)
            self._prio.pop(0)
        self.stats["pushes"] += 1

    def update_last_td(self, td_error: float) -> None:
        """به‌روزرسانی اولویت آخرین انتقال (پس از محاسبهٔ TD واقعی)."""
        if self._prio:
            self._prio[-1] = abs(float(td_error)) + self.cfg.recency_bonus

    def ready(self) -> bool:
        return len(self._buf) >= self.cfg.min_buffer

    def sample(self, n: Optional[int] = None) -> List[Tuple[ReplayTransition, float]]:
        """دستهٔ بازپخش: نمونه‌گیری اولویت‌دار بدون جای‌گزینی درون دسته."""
        n = min(n or self.cfg.sample_size, len(self._buf))
        if n == 0:
            return []
        prio = np.asarray(self._prio, dtype=np.float64) ** self.cfg.priority_alpha
        total = prio.sum()
        if total <= 0:
            idx = self.rng.choice(len(self._buf), size=n, replace=False)
        else:
            idx = self.rng.choice(len(self._buf), size=n, replace=False, p=prio / total)
        mean_prio = float(np.mean([self._prio[i] for i in idx]))
        return [(self._buf[i], mean_prio) for i in idx]

    def replay_into(self, agent, sample_size: Optional[int] = None) -> ReplaySampleReport:
        """اجرای یک دستهٔ بازپخش در عامل - بدون هیچ تعامل تازه با محیط.

        برای هر انتقال: TD قبل => learn() => TD بعد؛ میانگین‌ها در آمار.
        بازگشت: گزارش اثربخشی (فاز ۳.۵ - ردیابی اثربخشی بازپخش).
        """
        batch = self.sample(sample_size)
        report = ReplaySampleReport(sampled=len(batch), mean_priority=batch[0][1] if batch else 0.0)
        if not batch:
            return report
        tds_before, tds_after = [], []
        for t, _ in batch:
            td_before = self._td(agent, t)
            tds_before.append(td_before)
            a2 = None if t.done else agent.greedy_action(t.next_state)
            agent.learn(t.state, t.action, t.reward, t.next_state, t.done, a2)
            td_after = self._td(agent, t)
            tds_after.append(td_after)
            self.update_last_td(td_after)
        report.mean_td_before = float(np.mean(np.abs(tds_before)))
        report.mean_td_after = float(np.mean(np.abs(tds_after)))
        self.stats["batches"] += 1
        self.stats["total_sampled"] += len(batch)
        self.stats["td_before_sum"] += report.mean_td_before * len(batch)
        self.stats["td_after_sum"] += report.mean_td_after * len(batch)
        return report

    @staticmethod
    def _td(agent, t: ReplayTransition) -> float:
        q = float(agent.Q[t.state, t.action])
        target = t.reward if t.done else t.reward + agent.gamma * float(np.max(agent.Q[t.next_state]))
        return target - q

    def __len__(self) -> int:
        return len(self._buf)
