"""محیط GridWorld - کوچک‌ترین محیط آزمایشی TEK01.2.

چرا GridWorld؟
- بار محاسباتی ناچیز (مناسب RAM ۴ گیگابایت و اجرای بدون GPU)
- پویایی مارکوف کاملاً قابل مشاهده؛ برای اعتبارسنجی ریاضی Q-learning ایده‌آل است
- جبر ساختارشده (پاداش، دیوار، هدف) شبیه‌سازی مینیمال «محیط فیزیکی» است

نگاشت زیستی:
- پاداش هدف ~ سیگنال پاداش اولیه (مثل غذا)؛ TD-error عامل ~ فعالیت دوپامین
  (Schultz, Dayan & Montague, 1997)
- دیوارها ~ محدودیت‌های فیزیکی محیط؛ جریمه گام ~ هزینه فرصت/انرژی
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from teka_brain.config import GridWorldConfig

# اکشن‌ها: 0=بالا 1=پایین 2=چپ 3=راست
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
ACTION_NAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right"}


@dataclass
class StepResult:
    """نتیجه یک گام محیط."""

    obs: int          # حالت بعدی (اندیس یک‌بعدی)
    reward: float     # پاداش دریافتی
    done: bool        # پایان اپیزود (رسیدن به هدف)
    success: bool     # آیا اپیزود با رسیدن به هدف تمام شد


class GridWorld:
    """GridWorld جدولی با دیوار ثابت و هدف؛ دارای seed مستقل و بازتولیدپذیر.

    دیوارها چیدمانی ثابت دارند تا مسیر بهینه منحصربه‌فرد و قابل تحلیل باشد.
    """

    def __init__(self, cfg: GridWorldConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or GridWorldConfig()
        self.rng = np.random.default_rng(seed)
        self.rows, self.cols = self.cfg.rows, self.cfg.cols

        # چیدمان دیوار بر پایهٔ wall_layout (TEK01.4) - پیش‌فرض دقیقاً چیدمان TEK01.2
        from teka_brain.learning.rl.environments import WALL_LAYOUTS
        layout = WALL_LAYOUTS.get(self.cfg.wall_layout)
        if layout is None:
            known = ", ".join(sorted(WALL_LAYOUTS))
            raise ValueError(f"چیدمان دیوار ناشناخته: {self.cfg.wall_layout!r} (شناخته‌ها: {known})")
        self.walls: Set[Tuple[int, int]] = {
            (r, c) for (r, c) in layout["walls"]          # type: ignore[union-attr]
            if 0 <= r < self.rows and 0 <= c < self.cols
        }

        self.start = tuple(layout["start"])               # type: ignore[assignment]
        self.goal = tuple(layout["goal"])                 # type: ignore[assignment]
        assert self.start not in self.walls and self.goal not in self.walls

        self.n_states = self.rows * self.cols
        self.n_actions = len(ACTION_DELTAS)
        self.reset()

    # ---------- helpers ----------
    def _to_idx(self, rc: Tuple[int, int]) -> int:
        return rc[0] * self.cols + rc[1]

    def _to_rc(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.cols)

    def state_is_wall(self, idx: int) -> bool:
        return self._to_rc(idx) in self.walls

    def optimal_path_length(self) -> int:
        """کوتاه‌ترین طول مسیر از شروع تا هدف (BFS) - معیار مرجع برای تحلیل سیاست."""
        from collections import deque

        dist = {self.start: 0}
        q = deque([self.start])
        while q:
            rc = q.popleft()
            if rc == self.goal:
                return dist[rc]
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = rc[0] + dr, rc[1] + dc
                nxt = (nr, nc)
                if 0 <= nr < self.rows and 0 <= nc < self.cols and nxt not in self.walls and nxt not in dist:
                    dist[nxt] = dist[rc] + 1
                    q.append(nxt)
        raise RuntimeError("هدف غیرقابل‌دسترس است - چیدمان دیوار نامعتبر است")

    # ---------- gym-like API ----------
    def reset(self) -> int:
        self.pos = self.start
        self.steps = 0
        return self._to_idx(self.pos)

    def step(self, action: int) -> StepResult:
        """یک گام محیط. با احتمال slip_prob جهت تصادفی جایگزین می‌شود (نویز سنجشی-حرکتی)."""
        if self.rng.random() < self.cfg.slip_prob:
            action = int(self.rng.integers(0, self.n_actions))

        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            nr, nc = self.pos          # برخورد با دیوار/مرز: بی‌حرکت + جریمه
        self.pos = (nr, nc)
        self.steps += 1

        if self.pos == self.goal:
            return StepResult(self._to_idx(self.pos), self.cfg.goal_reward, True, True)
        reward = self.cfg.step_reward
        done = self.steps >= self.cfg.max_steps
        return StepResult(self._to_idx(self.pos), reward, done, False)

    def greedy_shortest_path(self, Q: np.ndarray) -> List[Tuple[int, int]]:
        """بازسازی مسیر سیاست حریصانه از Q (برای تحلیل/تصویرسازی)."""
        path = [self.start]
        seen = {self.start}
        for _ in range(self.cfg.max_steps):
            s = self._to_idx(path[-1])
            a = int(np.argmax(Q[s]))
            dr, dc = ACTION_DELTAS[a]
            nr, nc = path[-1][0] + dr, path[-1][1] + dc
            if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
                break
            if (nr, nc) in seen:
                break                   # جلوگیری از حلقه در سیاست ناقص
            path.append((nr, nc))
            if (nr, nc) == self.goal:
                break
        return path
