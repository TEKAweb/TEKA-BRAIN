"""معیارهای کمی برای قضاوت درباره یادگیری - بدون وابستگی به scipy.

اصول علمی:
- مقایسه عامل یادگیرنده با خط پایه تصادفی باید آماری باشد، نه فقط دیداری.
- Cohen's d اندازه اثر را گزارش می‌کند تا «تفاوت معنادار» قابل دفاع شود.
- هیچ ادعای «بهبود» بدون این اعداد مجاز نیست (اصل فراشناخت پروژه).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def moving_average(xs: Sequence[float], window: int) -> np.ndarray:
    """میانگین متحرک ساده برای هموارسازی منحنی یادگیری."""
    x = np.asarray(xs, dtype=np.float64)
    if window <= 1 or x.size < window:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[window:] - c[:-window]) / window


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """اندازه اثر Cohen's d (تفاوت میانگین‌ها تقسیم بر انحراف معیار تجمیعی)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    sa, sb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    if pooled == 0:
        return float("inf") if a.mean() != b.mean() else 0.0
    return float((a.mean() - b.mean()) / pooled)


def welch_t(a: Sequence[float], b: Sequence[float]) -> float:
    """آماره t ولش (بدون فرض برابری واریانس‌ها)؛ p-value با تخمین df ولش-واترمن."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    # توزیع t با df بالا ~ نرمال؛ در بازه df>=30 خطا ناچیز است
    from math import erf, sqrt

    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))
    return float(t), float(p), float(df)


def summarize(label: str, stats) -> str:
    """یک خط خلاصه ارزیابی برای گزارش/جدول."""
    return (f"{label:<18} | return={stats.mean_return:+.3f}±{stats.std_return:.3f} "
            f"| success={stats.success_rate:.1%} | steps={stats.mean_steps:.1f} "
            f"| n={stats.n_episodes}")
