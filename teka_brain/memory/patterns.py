"""الگویابی داخلی سبک (Pattern Recognition) - ماژولار و جایگزین‌پذیر.

چهار تشخیص‌دهندهٔ مستقل (فاز ۳.۶) - همگی روی دادهٔ ساخت‌یافته/عددی:
- SequenceDetector    : دنباله‌های تکرارشونده (n-گرم) روی جریان نمادها
- SimilarityMeasurer  : شباهت ساختاری تجربه‌ها (ژاکارد مجموعه‌ویژگی)
- AnomalyDetector     : ناهنجاری آنلاین با z-score (متن بازهٔ متحرک)
- ExperienceClusterer : خوشه‌بندی یک‌گذرهٔ «رهبر-محور» (سبک، بدون K ثابت)
- FailurePatternRegistry: ثبت الگوهای منتهی به شکست (پیش‌درآمدهای شکست)

هر مؤلفه کلاس مستقلی است تا در TEKهای بعد، مدل عصبی بتواند همان رابط را
جایگزین کند (الزام ماژولار بودن فاز ۳.۶). هیچ GPU و وکتور دیتابیسی نیست.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------- ۱) دنباله‌های تکرارشونده ----------
class SequenceDetector:
    """شمارندهٔ n-گرم روی جریان‌های نماد (مثلاً اکشن‌های اپیزود)."""

    def __init__(self, max_n: int = 3, min_support: int = 3) -> None:
        self.max_n = max_n
        self.min_support = min_support
        self._counts: Dict[Tuple[str, ...], int] = Counter()

    def observe_stream(self, symbols: Sequence[str]) -> None:
        for n in range(2, self.max_n + 1):
            for i in range(len(symbols) - n + 1):
                self._counts[tuple(symbols[i:i + n])] += 1

    def recurring(self, n: Optional[int] = None, min_support: Optional[int] = None
                  ) -> List[Tuple[Tuple[str, ...], int]]:
        ms = min_support if min_support is not None else self.min_support
        out = []
        for seq, c in self._counts.items():
            if n is not None and len(seq) != n:
                continue
            if c >= ms:
                out.append((seq, c))
        out.sort(key=lambda t: (-t[1], t[0]))
        return out

    def top_patterns(self, k: int = 10) -> List[Tuple[Tuple[str, ...], int]]:
        return sorted(self._counts.items(), key=lambda t: -t[1])[:k]


# ---------- ۲) شباهت ساختاری ----------
class SimilarityMeasurer:
    """شباهت ژاکارد روی مجموعه‌ویژگی‌های استخراج‌شده از تجربه."""

    @staticmethod
    def features_of(exp_dict: Dict[str, Any]) -> frozenset:
        """ویژگی‌های ساخت‌یافته: نوع، علامت پاداش، پایان، کلیدهای زمینه."""
        feats = {"type:" + str(exp_dict.get("type", "?"))}
        r = exp_dict.get("reward")
        if r is not None:
            feats.add("reward_sign:" + ("pos" if r > 0 else "neg" if r < 0 else "zero"))
        feats.add("done:" + str(bool(exp_dict.get("done"))))
        for k in ("context", "kind"):
            if exp_dict.get(k):
                feats.add(f"{k}:{exp_dict[k]}")
        return frozenset(feats)

    @classmethod
    def jaccard(cls, a: Dict[str, Any], b: Dict[str, Any]) -> float:
        fa, fb = cls.features_of(a), cls.features_of(b)
        if not fa or not fb:
            return 0.0
        inter = len(fa & fb)
        union = len(fa | fb)
        return inter / union if union else 0.0

    @classmethod
    def most_similar(cls, target: Dict[str, Any], pool: Iterable[Dict[str, Any]],
                     k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        scored = [(c, cls.jaccard(target, c)) for c in pool]
        scored.sort(key=lambda t: -t[1])
        return scored[:k]


# ---------- ۳) ناهنجاری آنلاین ----------
class AnomalyDetector:
    """z-score آنلاین روی یک سنجهٔ عددی با پنجرهٔ مرجع متحرک."""

    def __init__(self, window: int = 100, z_threshold: float = 3.0) -> None:
        self.window = window
        self.z_threshold = z_threshold
        self._buf: deque = deque(maxlen=window)

    def observe(self, value: float) -> Optional[Dict[str, Any]]:
        """ثبت مقدار؛ اگر ناهنجار بود، گزارش می‌دهد (None = عادی)."""
        if len(self._buf) >= 10:
            arr = list(self._buf)
            mu = sum(arr) / len(arr)
            var = sum((x - mu) ** 2 for x in arr) / len(arr)
            sd = math.sqrt(var)
            if sd <= 1e-9:
                # واریانس صفر: هر مقدار متفاوت، ناهنجاری قطعی است
                if value != mu:
                    self._buf.append(value)
                    return {"value": value, "z": float("inf"), "mean": mu, "std": 0.0}
            else:
                z = abs(value - mu) / sd
                if z >= self.z_threshold:
                    self._buf.append(value)
                    return {"value": value, "z": z, "mean": mu, "std": sd}
        self._buf.append(value)
        return None


# ---------- ۴) خوشه‌بندی یک‌گذره ----------
class ExperienceClusterer:
    """خوشه‌بندی رهبر-محور: اولین نمونهٔ هر خوشه «رهبر» است؛ نمونهٔ جدید
    به نزدیک‌ترین رهبر با شباهت >= آستانه می‌پیوندد، وگرنه خوشهٔ تازه.
    پیچیدگی O(N×K) و حافظه O(K) - مناسب منابع محدود."""

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self.leaders: List[Dict[str, Any]] = []
        self.assignments: List[int] = []

    def add(self, exp_dict: Dict[str, Any]) -> int:
        best_id, best_sim = -1, -1.0
        for i, leader in enumerate(self.leaders):
            sim = SimilarityMeasurer.jaccard(leader, exp_dict)
            if sim > best_sim:
                best_id, best_sim = i, sim
        if best_id >= 0 and best_sim >= self.threshold:
            self.assignments.append(best_id)
            return best_id
        self.leaders.append(exp_dict)
        self.assignments.append(len(self.leaders) - 1)
        return len(self.leaders) - 1

    def clusters(self) -> List[List[int]]:
        out: Dict[int, List[int]] = defaultdict(list)
        for idx, cid in enumerate(self.assignments):
            out[cid].append(idx)
        return list(out.values())


# ---------- ۵) الگوهای شکست ----------
@dataclass
class FailurePattern:
    prelude: Tuple[str, ...]     # دنبالهٔ نماد پیش از شکست
    occurrences: int = 0
    failures: int = 0

    @property
    def failure_rate(self) -> float:
        return self.failures / self.occurrences if self.occurrences else 0.0


class FailurePatternRegistry:
    """ثبت «پیش‌درآمدهای شکست»: دنباله‌هایی که پیش از نتیجهٔ ناموفق دیده شده‌اند."""

    def __init__(self, prelude_len: int = 3, min_occurrences: int = 3,
                 failure_threshold: float = 0.5) -> None:
        self.prelude_len = prelude_len
        self.min_occurrences = min_occurrences
        self.failure_threshold = failure_threshold
        self._patterns: Dict[Tuple[str, ...], FailurePattern] = {}

    def observe_outcome(self, prelude: Sequence[str], failed: bool) -> None:
        key = tuple(list(prelude)[-self.prelude_len:])
        pat = self._patterns.setdefault(key, FailurePattern(prelude=key))
        pat.occurrences += 1
        if failed:
            pat.failures += 1

    def failure_prone(self) -> List[FailurePattern]:
        out = [p for p in self._patterns.values()
               if p.occurrences >= self.min_occurrences
               and p.failure_rate >= self.failure_threshold]
        out.sort(key=lambda p: -p.failure_rate)
        return out
