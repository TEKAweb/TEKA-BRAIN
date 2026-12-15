"""واریانت‌های GridWorld برای آزمایش انتقال - TEK01.4 فاز ۴.

«غریبه اما مرتبط»: محیط‌هایی با ساختار مشترک (همان سازوکار گام/جریمه/پاداش)
اما جزئیات متفاوت (چیدمان دیوار، جای هدف). همهٔ چیدمان‌ها با BFS اعتبارسنجی
می‌شوند (مسیر بهینه موجود باشد).

سازگاری رو به عقب: پیش‌فرض wall_layout="classic" دقیقاً همان دیوارهای TEK01.2
را می‌سازد؛ هیچ نتیجهٔ قبلی تغییر نمی‌کند.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

from teka_brain.config import GridWorldConfig
from teka_brain.learning.rl.gridworld import GridWorld

# چیدمان کلاسیک (مرجع TEK01.2) - مستندسازی صریح برای تولید واریانت‌ها
_CLASSIC_WALLS: Set[Tuple[int, int]] = (
    {(2, c) for c in range(1, 6)}
    | {(r, 5) for r in range(5, 9)}
    | {(6, 7)}
)


def _shift_layout(walls: Set[Tuple[int, int]], dr: int, dc: int, rows: int, cols: int
                  ) -> Set[Tuple[int, int]]:
    """انتقال یکپارچهٔ چیدمان با چک مرزها."""
    out = set()
    for (r, c) in walls:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.add((nr, nc))
    return out


def _mirror_layout(walls: Set[Tuple[int, int]], cols: int) -> Set[Tuple[int, int]]:
    return {(r, cols - 1 - c) for (r, c) in walls}


WALL_LAYOUTS: Dict[str, Dict[str, object]] = {
    # هر مدخل: دیوارها، شروع، هدف، توضیح
    "classic": {"walls": _CLASSIC_WALLS, "start": (0, 0), "goal": (8, 8),
                "desc": "چیدمان مرجع TEK01.2"},
    "shifted": {"walls": _shift_layout(_CLASSIC_WALLS, 1, 1, 9, 9),
                "start": (0, 0), "goal": (8, 8),
                "desc": "همان کریدورها با انتقال (۱و۱) - ساختار مرتبط، مسیرهای محلی تغییر"},
    "goalflip": {"walls": _CLASSIC_WALLS, "start": (0, 0), "goal": (0, 8),
                 "desc": "همان دیوارها، هدف در گوشهٔ دیگر - انتقال سخت‌تر"},
    "mirror": {"walls": _mirror_layout(_CLASSIC_WALLS, 9), "start": (0, 0), "goal": (8, 0),
               "desc": "آینهٔ افقی کلاسیک با هدف قرینه"},
    "open": {"walls": set(), "start": (0, 0), "goal": (8, 8),
             "desc": "بدون دیوار - ساده‌سازی برای آزمون تعمیم"},
    # TEK01.5.1 (فاز ۲ - سناریوی S3): مارپیچ مار-گونه با دیوارهای بلند؛
    # اعتبارسنجی: همهٔ ۵۷ خانهٔ آزاد قابل‌دسترس، مسیر بهینه ۳۲ گام
    "labyrinth": {"walls": ({(2, c) for c in range(0, 8)}
                            | {(4, c) for c in range(1, 9)}
                            | {(6, c) for c in range(0, 8)}),
                  "start": (0, 0), "goal": (8, 8),
                  "desc": "کریدورهای اجباری طولانی - سناریوی برخورد-محور TEK01.5.1"},
}


def validate_layouts() -> Dict[str, int]:
    """همهٔ چیدمان‌ها باید قابل‌حل باشند؛ طول مسیر بهینه هرکدام برمی‌گردد."""
    out = {}
    for name, spec in WALL_LAYOUTS.items():
        cfg = GridWorldConfig(wall_layout=name)
        env = GridWorld(cfg, seed=0)
        out[name] = env.optimal_path_length()
    return out
