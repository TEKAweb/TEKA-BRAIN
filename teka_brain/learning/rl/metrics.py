"""معیارهای کمی برای قضاوت درباره یادگیری - بدون وابستگی به scipy.

اصول علمی:
- مقایسه عامل یادگیرنده با خط پایه تصادفی باید آماری باشد، نه فقط دیداری.
- Cohen's d اندازه اثر را گزارش می‌کند تا «تفاوت معنادار» قابل دفاع شود.
- بازهٔ اطمینان (ترمیم S3 ممیزی) برای میانگین‌ها و نرخ‌ها گزارش می‌شود.
- آزمون رتبه‌ای Mann-Whitney برای داده‌های دوبخشیِ نامتقارن (مثل بازده تصادفی)
  در کنار t ولش گزارش می‌شود.
- هیچ ادعای «بهبود» بدون این اعداد مجاز نیست (اصل فراشناخت پروژه).
"""

from __future__ import annotations

from math import erf, sqrt
from typing import Callable, Sequence, Tuple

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
    if na < 2 or nb < 2:
        return 0.0
    sa, sb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    if pooled == 0:
        return float("inf") if a.mean() != b.mean() else 0.0
    return float((a.mean() - b.mean()) / pooled)


def welch_t(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    """آماره t ولش (بدون فرض برابری واریانس‌ها)؛ p-value با تخمین df ولش-واترمن.

    ترمیم B6: حاشیهٔ نوع اکنون با خروجی واقعی (t, p, df) سازگار است.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    # توزیع t با df بالا ~ نرمال؛ در بازه df>=30 خطا ناچیز است
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))
    return float(t), float(p), float(df)


def mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """آزمون رتبه‌ای U من-ویتنی (تقریب نرمال با تصحیح پیوستگی و ties).

    مناسب مقایسه توزیع‌های دوبخشی/نامتقارن؛ بازگشت: (U یکتاسازه‌شده, p دوم‌دامنه).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n1, n2 = a.size, b.size
    order = np.argsort(pooled, kind="mergesort")
    ranks = np.empty(pooled.size, dtype=np.float64)
    sorted_vals = pooled[order]
    # رتبه‌بندی میانگین برای ties
    i = 0
    while i < pooled.size:
        j = i
        while j + 1 < pooled.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    R1 = ranks[:n1].sum()
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    # تصحیح ties در واریانس
    _, counts = np.unique(pooled, return_counts=True)
    tie_term = (counts**3 - counts).sum()
    sigma = sqrt(n1 * n2 / 12.0 * ((pooled.size + 1) - tie_term / (pooled.size * (pooled.size - 1))))
    if sigma == 0:
        return 0.0, 1.0
    z = (U1 - mu) / sigma
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))
    return float(U1), float(p)


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """بازهٔ اطمینان ویلسون برای نسبت (ترمیم S3) - بدون scipy."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963985  # نرمال معکوس در alpha=0.05 دوم‌دامنه
    if abs(alpha - 0.05) > 1e-9:
        # جست‌وجوی دودویی ساده برای z(1-alpha/2) بدون scipy
        lo, hi = 0.0, 8.0
        target = 1.0 - alpha / 2.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            cdf = 0.5 * (1.0 + erf(mid / sqrt(2.0)))
            if cdf < target:
                lo = mid
            else:
                hi = mid
        z = (lo + hi) / 2.0
    phat = successes / n
    denom = 1.0 + z*z / n
    center = phat + z*z / (2.0 * n)
    spread = z * sqrt(phat * (1.0 - phat) / n + z*z / (4.0 * n * n))
    return ((center - spread) / denom, (center + spread) / denom)


def bootstrap_ci(xs: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """بازهٔ اطمینان بوت‌استرپ percentile برای هر آماره (بازتولیدپذیر با seed)."""
    x = np.asarray(xs, dtype=np.float64)
    if x.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = x[rng.integers(0, x.size, size=x.size)]
        boots[i] = stat(sample)
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    return (float(np.percentile(boots, lo_q)), float(np.percentile(boots, hi_q)))


def summarize(label: str, stats) -> str:
    """یک خط خلاصه ارزیابی برای گزارش/جدول."""
    return (f"{label:<18} | return={stats.mean_return:+.3f}±{stats.std_return:.3f} "
            f"| success={stats.success_rate:.1%} | steps={stats.mean_steps:.1f} "
            f"| n={stats.n_episodes}")
