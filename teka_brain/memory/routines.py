"""کشف روتین (Routine Discovery) - TEK01.4 فاز ۲.

زیرسیستم اختصاصی کشف الگوهای چندمرحله‌ایِ تکرارشونده در جریان تجربهٔ عامل.
این ماژول بر پایهٔ الگویابی سادهٔ TEK01.3 (memory/patterns.py) ساخته شده اما
خشودگی‌های تازهٔ فاز ۲ TEK01.4 را دارد:

۱) کشف دنباله (Sequence Discovery)     - n-گرم با پالایش «زیرمجموعه‌ بودن»
۲) الگوی زمانی (Temporal Pattern)      - جفت‌رخداد با فاصلهٔ زمانی منظّم
۳) روتین وابسته به زمینه (Context)     - پشتیبانی جداگانه به‌ازای هر زمینه
۴) تحلیل تکرار موفقیت/شکست            - هر رخدادِ روتین به نتیجهٔ اپیزود گره می‌خورد
۵) برآورد اطمینان (Confidence)        - کران پایین ویلسون نرخ موفقیت + پشتیبان
۶) تعمیم الگو (Generalization)        - ادغام دنباله‌های با فاصلهٔ همینگ ≤۱ به الگوی عام
۷) آشکارسازی روتین بی‌اعتبار/کهنه     - ردیابی لغزش اخیر در برابر تاریخچه

خط پایه‌های مقایسه:
- FrequencyBaseline : شمارش خام n-گرم (بدون پالایش زیرمجموعه، بدون نتیجه‌سنجی)
- RandomBaseline    : پیشنهاد تصادفی دنباله (انتظار: دقت نزدیک صفر)

هیچ وابستگی خارجی سنگینی وجود ندارد؛ فقط پایتون استاندارد + numpy.
محاسبات حافظهٔ O(#کاندیدا) و زمانی O(L×n) به‌ازای هر اپیزود.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# کمکی آماری
# ---------------------------------------------------------------------------

WILSON_Z = 1.959963984540054  # z برای پوشش ۹۵٪


def wilson_lower_bound(successes: int, trials: int, z: float = WILSON_Z) -> float:
    """کران پایین ویلسون برای نرخ موفقیت (پوشش تقریبی ۹۵٪).

    برای trials==0 مقدار 0.0 برمی‌گرداند (هیچ شاهدی => هیچ اطمینانی).
    گارد دفاعی: نسبت‌های خارج از [0,1] (دادهٔ ناسازگار) محدود می‌شوند.
    """
    if trials <= 0:
        return 0.0
    n = float(trials)
    p = max(0.0, min(1.0, successes / n))
    # شواهد ناسازگار (successes > trials) به سقف trials محدود می‌شود
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    lower = (center - margin) / denom
    return max(0.0, min(1.0, lower))


# ---------------------------------------------------------------------------
# ساختارهای داده
# ---------------------------------------------------------------------------

@dataclass
class Routine:
    """یک روتین کشف‌شده: دنبالهٔ نماد با آمار نتیجه و وضعیت."""

    sequence: Tuple[str, ...]              # دنبالهٔ عینی
    wildcard: Tuple[Optional[str], ...]    # الگوی تعمیم‌یافته (None = جایگاه عام)
    contexts: Dict[str, int]               # پشتیبان به‌ازای هر زمینه
    occurrences: int                       # تعداد رخداد در اپیزودها
    successes: int                         # اپیزودهای موفق حاوی روتین
    failures: int                          # اپیزودهای ناموفق حاوی روتین
    first_seen: int = -1                   # اندیس نخستین اپیزود
    last_seen: int = -1                    # اندیس آخرین اپیزود
    status: str = "active"                 # active | stale | invalid
    status_reason: str = ""

    @property
    def support(self) -> int:
        return self.occurrences

    @property
    def success_rate(self) -> float:
        return self.successes / self.occurrences if self.occurrences else 0.0

    @property
    def routine_id(self) -> str:
        base = "|".join(w if w is not None else "*" for w in self.wildcard)
        return f"R({base})"

    @property
    def failure_prone(self) -> bool:
        """الگوی «پیش‌درآمد شکست»: رخداد کافی + نرخ موفقیت پایین پایدار."""
        return self.occurrences >= 5 and self.success_rate <= 0.35

    def confidence(self, z: float = WILSON_Z) -> float:
        """اطمینان ترکیبی: کران پایین ویلسون نرخ موفقیت × ضریب پشتیبان.

        ضریب پشتیبان = s/(s+min_support) با سقف ۱؛ روتینِ نادر هرگز اطمینان کامل نمی‌گیرد.
        """
        wl = wilson_lower_bound(self.successes, self.occurrences, z)
        support_factor = self.occurrences / (self.occurrences + 3.0)
        return wl * support_factor

    def matches(self, seq: Sequence[str]) -> bool:
        """آیا دنبالهٔ داده‌شده با الگوی (شاید تعمیم‌یافته) منطبق است؟"""
        if len(seq) != len(self.wildcard):
            return False
        for w, s in zip(self.wildcard, seq):
            if w is not None and w != s:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routine_id": self.routine_id,
            "sequence": list(self.sequence),
            "wildcard": ["*" if w is None else w for w in self.wildcard],
            "contexts": dict(self.contexts),
            "occurrences": self.occurrences,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": self.success_rate,
            "confidence": self.confidence(),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "status": self.status,
            "status_reason": self.status_reason,
        }


@dataclass
class TimedRoutine:
    """الگوی زمانی: رخداد B به‌دنبال A در پنجرهٔ زمانی منظّم."""

    before: str
    after: str
    count: int                 # تعداد جفت‌رخداد معتبر
    total_before: int          # کل رخدادهای A
    mean_gap: float            # میانگین فاصلهٔ زمانی
    gap_std: float             # انحراف معیار فاصله
    first_seen: int = -1
    last_seen: int = -1

    @property
    def routine_id(self) -> str:
        return f"T({self.before}~>{self.after})"

    @property
    def conditional_rate(self) -> float:
        return self.count / self.total_before if self.total_before else 0.0

    def confidence(self, z: float = WILSON_Z) -> float:
        """اطمینان = کران پایین ویلسون P(B در پنجره | A) × ضریب انتظام فاصله."""
        wl = wilson_lower_bound(self.count, self.total_before, z)
        if self.count < 2:
            return wl
        cv = self.gap_std / self.mean_gap if self.mean_gap > 0 else 1.0
        regularity = 1.0 / (1.0 + cv)   # cv کوچک => انتظام بالا
        return wl * regularity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routine_id": self.routine_id,
            "before": self.before,
            "after": self.after,
            "count": self.count,
            "total_before": self.total_before,
            "mean_gap": self.mean_gap,
            "gap_std": self.gap_std,
            "conditional_rate": self.conditional_rate,
            "confidence": self.confidence(),
        }


@dataclass
class _Episode:
    context: str
    sequence: Tuple[str, ...]
    success: bool
    episode_idx: int
    timestamps: Tuple[float, ...]


@dataclass
class RoutineDiscoveryConfig:
    """پیکربندی کشف روتین - همهٔ آستانه‌ها از پیش ثبت می‌شوند."""

    min_len: int = 2                # کوتاه‌ترین دنبالهٔ روتین
    max_len: int = 6                # بلندترین دنبالهٔ بررسی‌شده
    min_support: int = 3            # حداقل پشتیبان برای کاندیدایی
    subsumption_ratio: float = 0.85  # اگر ابرمجموعهٔ بلندتر ≥۸۵٪ پشتیبان را دارد، کاندیدا زیرتکه است
    hamming_generalize: int = 1     # بیشینهٔ فاصلهٔ همینگ برای ادغام تعمیمی
    # آستانه‌های وضعیت
    drift_margin: float = 0.25      # افت نرخ اخیر نسبت به کلی => stale
    min_recent: int = 3             # حداقل رخداد اخیر برای قضاوت لغزش
    staleness_gap: int = 20         # چند اپیزود بدون رخداد => کهنه
    failure_threshold: float = 0.35  # نرخ موفقیت اخیر زیر این => invalid
    # الگوی زمانی
    temporal_max_gap: float = 10.0  # بیشینهٔ فاصلهٔ زمانی معتبر
    temporal_cv_max: float = 0.35   # بیشینهٔ ضریب تغییرات فاصله برای «منظّم»
    temporal_min_count: int = 3
    lift_min: float = 1.3           # بیشینهٔ نسبت پشتیبان به مورد انتظار تحت استقلال (فیلتر فرگمنت مرزی)

    def __post_init__(self) -> None:
        for nm in ("min_len", "max_len", "min_support"):
            v = getattr(self, nm)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"{nm} باید صحیح >= 1 باشد")
        if not (1 <= self.min_len <= self.max_len):
            raise ValueError("باید 1 <= min_len <= max_len باشد")
        for nm in ("subsumption_ratio", "drift_margin", "failure_threshold"):
            v = getattr(self, nm)
            if not (isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0):
                raise ValueError(f"{nm} باید در [0,1] باشد")
        if self.min_recent < 1 or self.staleness_gap < 1:
            raise ValueError("min_recent و staleness_gap باید >= 1 باشند")


# ---------------------------------------------------------------------------
# موتور کشف روتین
# ---------------------------------------------------------------------------

class RoutineDiscovery:
    """کشف روتین‌های چندمرحله‌ای از جریان اپیزودهای (زمینه، دنباله، نتیجه).

    استفاده:
        rd = RoutineDiscovery(cfg)
        for ep in episodes:
            rd.observe_episode(context, actions, success)
        routines = rd.discover()
    """

    def __init__(self, cfg: Optional[RoutineDiscoveryConfig] = None) -> None:
        self.cfg = cfg or RoutineDiscoveryConfig()
        self._episodes: List[_Episode] = []
        self._episode_counter = 0

    # ---------- ثبت ----------
    def observe_episode(self, context: str, sequence: Sequence[str], success: bool,
                        timestamps: Optional[Sequence[float]] = None,
                        episode_idx: Optional[int] = None) -> None:
        """ثبت یک اپیزود مشاهده‌شده (دنبالهٔ نماد + نتیجه)."""
        if len(sequence) == 0:
            return
        idx = self._episode_counter if episode_idx is None else int(episode_idx)
        self._episode_counter = max(self._episode_counter, idx + 1)
        ts = tuple(float(t) for t in timestamps) if timestamps is not None else ()
        self._episodes.append(_Episode(
            context=str(context), sequence=tuple(str(s) for s in sequence),
            success=bool(success), episode_idx=idx, timestamps=ts,
        ))

    # ---------- کشف ----------
    def discover(self) -> List[Routine]:
        """کشف کامل از روی همهٔ اپیزودهای ثبت‌شده (بدون حالت پنهان - تابعی و بازتولیدپذیر).

        سه فیلتر متوالی:
        ۱) پشتیبان حداقلی (min_support)
        ۲) lift (نسبت پشتیبان مشاهداتی به مورد انتظار تحت استقلال) - حذف فرگمنت‌های
           مرزیِ روتین‌های بلند و ترکیب‌های نویزِ بی‌ارتباط
        ۳) پالایش زیرتکه (substring + نسبت پشتیبان) - حذف تکه‌های روتین‌های بلندتر
        """
        cfg = self.cfg
        # ۱) شمارش سراسری کاندیداها (سهم زمینه‌ها بعداً در گره‌زدن نتیجه ثبت می‌شود)
        counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        first_seen: Dict[Tuple[str, ...], int] = {}
        last_seen: Dict[Tuple[str, ...], int] = {}
        # مدل یک-گرمی موقعیت‌ها برای lift (به‌ازای هر طول پنجره جداگانه)
        sym_freq: Dict[str, int] = defaultdict(int)
        total_positions = 0
        windows_per_len: Dict[int, int] = defaultdict(int)
        for ep in self._episodes:
            seq = ep.sequence
            for s in seq:
                sym_freq[s] += 1
            total_positions += len(seq)
            for n in range(cfg.min_len, min(cfg.max_len, len(seq)) + 1):
                for i in range(len(seq) - n + 1):
                    key = seq[i:i + n]
                    counts[key] += 1
                    windows_per_len[n] += 1
                    if key not in first_seen or ep.episode_idx < first_seen[key]:
                        first_seen[key] = ep.episode_idx
                    if key not in last_seen or ep.episode_idx > last_seen[key]:
                        last_seen[key] = ep.episode_idx

        def expected_count(seq: Tuple[str, ...]) -> float:
            """تعداد مورد انتظار تحت استقلال، مدل یک-گرمی موقعیت:

            E[count(seq)] = W_n × Π (freq(s_i) / P_total)
            که W_n تعداد پنجره‌های همان طول است؛ این مدل دقیق‌تر از یک W مشترک
            برای همهٔ طول‌هاست (فرگمنت‌های مرزی را درست حذف می‌کند).
            """
            n = len(seq)
            w_n = windows_per_len.get(n, 0)
            if w_n == 0 or total_positions == 0:
                return 0.0
            num = 1.0
            for s in seq:
                num *= sym_freq.get(s, 0) / float(total_positions)
            return w_n * num

        # ۲) بازماندگان: پشتیبان حداقلی + lift حداقلی (شمارش سراسری)
        survivors: Dict[Tuple[str, ...], int] = {}
        for k, c in counts.items():
            if c < cfg.min_support:
                continue
            exp = expected_count(k)
            lift = c / exp if exp > 1e-12 else float("inf")
            if lift >= cfg.lift_min:
                survivors[k] = c

        # ۳) پالایش زیرتکه: اگر ابرمجموعهٔ بلندترِ پوشاننده با پشتیبانِ نزدیک وجود دارد، کاندیدا فرگمنت است
        pruned: Set[Tuple[str, ...]] = set()
        for seq, c in survivors.items():
            n = len(seq)
            if n >= cfg.max_len:
                continue
            for seq2, c2 in survivors.items():
                if len(seq2) != n + 1:
                    continue
                contains = any(seq2[i:i + n] == seq for i in range(n + 1))
                if contains and c2 >= cfg.subsumption_ratio * c:
                    pruned.add(seq)
                    break
        core = {k: v for k, v in survivors.items() if k not in pruned}

        # ۴) ادغام تعمیمی: دنباله‌های هم‌طول با فاصلهٔ همینگ ≤ hamming_generalize
        merged = self._generalize(core)

        # ۵) گره‌زدن نتیجه‌ها: هر (اپیزود، روتین) یک‌بار
        routines = self._credit_outcomes(merged, core)

        # ۶) وضعیت‌گذاری (لغزش اخیر / کهنگی)
        self._assign_status(routines)
        return routines

    # ---------- تعمیم ----------
    def _generalize(self, core: Dict[Tuple[str, Tuple[str, ...]], int]
                    ) -> List[Tuple[Tuple[Optional[str], ...], Dict[str, int], List[Tuple[str, Tuple[str, ...]]]]]:
        """ادغام حریصانهٔ همسایه‌های همینگ-کوچک به الگوهای عام.

        خروجی: فهرست (الگوی عام، پشتیبان به‌ازای زمینه، اعضای ادغام‌شده)
        """
        cfg = self.cfg
        by_len: Dict[int, List[Tuple[str, ...]]] = defaultdict(list)
        for seq in core:
            by_len[len(seq)].append(seq)

        assigned: Dict[Tuple[str, ...], int] = {}   # عضو => شناسهٔ خوشه
        clusters: List[Dict[str, Any]] = []
        for n in sorted(by_len):
            members = sorted(by_len[n], key=lambda m: (-core[m], m))
            for m in members:
                if m in assigned:
                    continue
                # خوشهٔ تازه حول m؛ فقط همسایه‌های با پشتیبانِ هم‌رده (≥۵۰٪ هسته) ادغام می‌شوند
                # تا فرگمنت‌های نویز، الگوی قوی را «پخش» نکنند (درسِ ممیزی E8).
                cid = len(clusters)
                wildcard: List[Optional[str]] = [s for s in m]
                cluster_members = [m]
                assigned[m] = cid
                min_support_to_merge = max(cfg.min_support, 0.5 * core[m])
                wildcard_positions: Set[int] = set()
                for other in members:
                    if other in assigned or core[other] < min_support_to_merge:
                        continue
                    diffs = [i for i in range(n) if other[i] != m[i]
                             and wildcard[i] is not None]   # فقط جایگاه‌های هنوز عینی
                    # سقف جایگاه عام کل الگو = hamming_generalize؛ از آن عبور => ادغام نشود
                    new_positions = [i for i in diffs if wildcard[i] is not None]
                    if len(wildcard_positions) + len(new_positions) > cfg.hamming_generalize:
                        continue
                    for i in new_positions:
                        wildcard[i] = None       # جایگاه عام
                        wildcard_positions.add(i)
                    assigned[other] = cid
                    cluster_members.append(other)
                clusters.append({
                    "wildcard": tuple(wildcard),
                    "members": cluster_members,
                })

        out = []
        for cl in clusters:
            ctx_support: Dict[str, int] = defaultdict(int)
            for seq in cl["members"]:
                ctx_support["__global__"] += core[seq]
            out.append((cl["wildcard"], dict(ctx_support), cl["members"]))
        return out

    # ---------- گره‌زدن نتیجه ----------
    def _credit_outcomes(self, clusters, core) -> List[Routine]:
        """هر روتین: تعداد اپیزودهای حاویِ منطبق، تفکیک موفق/ناموفق."""
        cfg = self.cfg
        routines: List[Routine] = []
        for wildcard, ctx_support, members in clusters:
            occurrences = 0
            successes = 0
            failures = 0
            contexts: Dict[str, int] = {}
            first_seen, last_seen = -1, -1
            concrete = set(members)
            for ep in self._episodes:
                seq = ep.sequence
                hit = False
                if seq in concrete:
                    hit = True
                else:
                    n = len(wildcard)
                    if n <= len(seq):
                        for i in range(len(seq) - n + 1):
                            ok = True
                            for w, s in zip(wildcard, seq[i:i + n]):
                                if w is not None and w != s:
                                    ok = False
                                    break
                            if ok:
                                hit = True
                                break
                if not hit:
                    continue
                occurrences += 1
                contexts[ep.context] = contexts.get(ep.context, 0) + 1
                if ep.success:
                    successes += 1
                else:
                    failures += 1
                if first_seen < 0 or ep.episode_idx < first_seen:
                    first_seen = ep.episode_idx
                if ep.episode_idx > last_seen:
                    last_seen = ep.episode_idx
            # نمونهٔ عینی نماینده: پرتکرارترین عضو
            rep = max(members, key=lambda m: core.get(m, 0))
            r = Routine(
                sequence=rep, wildcard=wildcard, contexts=contexts,
                occurrences=occurrences, successes=successes, failures=failures,
                first_seen=first_seen, last_seen=last_seen,
            )
            routines.append(r)
        return routines

    # ---------- وضعیت‌گذاری ----------
    def _assign_status(self, routines: List[Routine]) -> None:
        """آشکارسازی روتین بی‌اعتبار/کهنه بر پایهٔ پنجرهٔ اولیه در برابر اخیر.

        تمایز کلیدی (درسِ E8):
        - روتینِ «همیشه-شکست‌خورده» یک الگوی معتبرِ پیش‌بینِ شکست است (failure_prone)
          و نباید بی‌اعتبار علامت بخورد.
        - بی‌اعتباری فقط وقتی است که روتین «قبلاً کار می‌کرد و حالا نه»:
          پنجرهٔ اولیه (early) نرخ بالا و پنجرهٔ اخیر نرخ پایین داشته باشد.
        - stale(reason=drift): افت معنادار اولیه→اخیر (زیر آستانهٔ شکست نیست)
        - stale(reason=outdated): مدت‌ها رخداد نداشته
        - invalid(reason=collapse): نرخ اخیر زیر آستانهٔ شکست با پیشینهٔ سالم
        """
        cfg = self.cfg
        last_episode = max((e.episode_idx for e in self._episodes), default=0)
        early_k = max(cfg.min_recent, 5)
        for r in routines:
            history: List[Tuple[int, bool]] = []
            for ep in self._episodes:
                seq = ep.sequence
                n = len(r.wildcard)
                hit = seq in {r.sequence}
                if not hit and n <= len(seq):
                    for i in range(len(seq) - n + 1):
                        ok = True
                        for w, s in zip(r.wildcard, seq[i:i + n]):
                            if w is not None and w != s:
                                ok = False
                                break
                        if ok:
                            hit = True
                            break
                if hit:
                    history.append((ep.episode_idx, ep.success))
            if len(history) >= early_k + cfg.min_recent:
                early = [s for _, s in history[:early_k]]
                recent = [s for _, s in history[-cfg.min_recent:]]
                early_rate = sum(early) / len(early)
                recent_rate = sum(recent) / len(recent)
                if (recent_rate <= cfg.failure_threshold
                        and early_rate >= cfg.failure_threshold + 0.2):
                    r.status = "invalid"
                    r.status_reason = (f"collapse: early={early_rate:.2f} "
                                       f"recent={recent_rate:.2f}")
                    continue
                if early_rate - recent_rate >= cfg.drift_margin:
                    r.status = "stale"
                    r.status_reason = (f"drift: early={early_rate:.2f} "
                                       f"recent={recent_rate:.2f}")
                    continue
            if r.last_seen >= 0 and (last_episode - r.last_seen) > cfg.staleness_gap:
                r.status = "stale"
                r.status_reason = f"outdated: last_seen={r.last_seen} now={last_episode}"

    # ---------- الگوی زمانی ----------
    def timed_patterns(self) -> List[TimedRoutine]:
        """کشف جفت‌رخدادهای زمانی منظّم A~>B روی اپیزودهای دارای timestamp.

        نیاز: هنگام observe_episode، timestamps همان طول sequence داده شود.
        """
        cfg = self.cfg
        stats: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
            lambda: {"gaps": [], "total": 0})
        sym_total: Dict[str, int] = defaultdict(int)   # کل رخداد هر نماد (فرصت‌های A)
        first_seen: Dict[Tuple[str, str], int] = {}
        last_seen: Dict[Tuple[str, str], int] = {}
        for ep in self._episodes:
            if len(ep.timestamps) != len(ep.sequence) or len(ep.sequence) < 2:
                continue
            for sym in ep.sequence:
                sym_total[sym] += 1
            for j, (sym, t) in enumerate(zip(ep.sequence, ep.timestamps)):
                # همهٔ پیشینه‌های داخل پنجره ثبت می‌شوند (نه فقط نزدیک‌ترین)
                # تا الگوی «A → تأخیر → B» با گام‌های میانی هم دیده شود.
                for i in range(j - 1, -1, -1):
                    gap = t - ep.timestamps[i]
                    if gap <= 0:
                        continue
                    if gap > cfg.temporal_max_gap:
                        break   # زمان‌ها صعودی‌اند؛ قدیمی‌ترها حتماً بیرون پنجره‌اند
                    key = (ep.sequence[i], sym)
                    stats[key]["gaps"].append(gap)
                    if key not in first_seen or ep.episode_idx < first_seen[key]:
                        first_seen[key] = ep.episode_idx
                    if key not in last_seen or ep.episode_idx > last_seen[key]:
                        last_seen[key] = ep.episode_idx
        out: List[TimedRoutine] = []
        for (before, after), d in stats.items():
            gaps = d["gaps"]
            if len(gaps) < cfg.temporal_min_count:
                continue
            mean_gap = sum(gaps) / len(gaps)
            var = sum((g - mean_gap) ** 2 for g in gaps) / (len(gaps) - 1) if len(gaps) > 1 else 0.0
            std = math.sqrt(var)
            if mean_gap > 0 and (std / mean_gap) > cfg.temporal_cv_max:
                continue   # فاصله‌ها بی‌انتظام؛ الگوی زمانی نیست
            t = TimedRoutine(before=before, after=after, count=len(gaps),
                             total_before=sym_total.get(before, 0), mean_gap=mean_gap,
                             gap_std=std, first_seen=first_seen.get((before, after), -1),
                             last_seen=last_seen.get((before, after), -1))
            out.append(t)
        out.sort(key=lambda t: -t.confidence())
        return out

    # ---------- خلاصه ----------
    def summary(self) -> Dict[str, Any]:
        routines = self.discover()
        timed = self.timed_patterns()
        return {
            "episodes": len(self._episodes),
            "routines_total": len(routines),
            "routines_active": sum(1 for r in routines if r.status == "active"),
            "routines_stale": sum(1 for r in routines if r.status == "stale"),
            "routines_invalid": sum(1 for r in routines if r.status == "invalid"),
            "timed_patterns": len(timed),
            "top_routines": [r.to_dict() for r in sorted(routines, key=lambda x: -x.confidence())[:10]],
            "top_timed": [t.to_dict() for t in timed[:10]],
        }


# ---------------------------------------------------------------------------
# خط پایه‌ها
# ---------------------------------------------------------------------------

class FrequencyBaseline:
    """خط پایهٔ فراوانی: شمارش خام n-گرم، بدون پالایش زیرتکه و بدون نتیجه‌سنجی.

    همان چیزی که SequenceDetector در TEK01.3 می‌کرد - اینجا به‌عنوان مقایسهٔ رسمی.
    """

    def __init__(self, min_len: int = 2, max_len: int = 6, min_support: int = 3) -> None:
        self.min_len = min_len
        self.max_len = max_len
        self.min_support = min_support
        self._counts: Dict[Tuple[str, ...], int] = defaultdict(int)

    def observe_episode(self, context: str, sequence: Sequence[str], success: bool,
                        timestamps: Optional[Sequence[float]] = None,
                        episode_idx: Optional[int] = None) -> None:
        seq = tuple(str(s) for s in sequence)
        for n in range(self.min_len, min(self.max_len, len(seq)) + 1):
            for i in range(len(seq) - n + 1):
                self._counts[seq[i:i + n]] += 1

    def discover(self) -> List[Tuple[Tuple[str, ...], int]]:
        return sorted(((k, c) for k, c in self._counts.items() if c >= self.min_support),
                      key=lambda t: (-t[1], t[0]))


class RandomBaseline:
    """خط پایهٔ تصادفی: پیشنهاد تصادفی دنباله از روی الفبای دیده‌شده.

    برای سنجش دقتِ مورد انتظارِ «هیچ دانشی»: در آزمایش E8 دقت آن باید نزدیک صفر باشد.
    """

    def __init__(self, min_len: int = 2, max_len: int = 6, min_support: int = 3,
                 seed: int = 0) -> None:
        import numpy as np
        self.min_len = min_len
        self.max_len = max_len
        self.min_support = min_support
        self.rng = np.random.default_rng(seed)
        self._alphabet: List[str] = []
        self._n_episodes = 0

    def observe_episode(self, context: str, sequence: Sequence[str], success: bool,
                        timestamps: Optional[Sequence[float]] = None,
                        episode_idx: Optional[int] = None) -> None:
        self._n_episodes += 1
        for s in sequence:
            if s not in self._alphabet:
                self._alphabet.append(str(s))

    def discover(self, k: int = 50) -> List[Tuple[Tuple[str, ...], int]]:
        """k دنبالهٔ تصادفی می‌سازد؛ پشتیبانِ نمایشی = تصادفی زیر min_support*(k/50)."""
        if not self._alphabet:
            return []
        out = []
        for _ in range(k):
            n = int(self.rng.integers(self.min_len, self.max_len + 1))
            seq = tuple(str(self._alphabet[i]) for i in self.rng.integers(0, len(self._alphabet), n))
            out.append((seq, int(self.rng.integers(self.min_support, self.min_support + 2))))
        return out
