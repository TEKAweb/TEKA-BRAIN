"""Q(λ) با فهرست فعال (Active-List Eligibility Traces) - TEK01.4 فاز ۳.

ایده: نسخهٔ مرجع WatkinsQLambdaAgent در هر learn() یک به‌روزرسانی برداری کامل
روی ماتریس e و Q انجام می‌دهد (O(S×A) به‌ازای هر گام). وقتی ردها کم‌تراکم‌اند
(پس از قطع واتکینز، یا lam کوچک، یا محیط بزرگ)، بیشتر این کار صفر-اضافه‌کردن است.

نسخهٔ فهرست-فعال فقط مدخل‌های ناصفرِ trace را نگه می‌دارد (دیکشنری = تنها منبع
حقیقت) و همان عملیات را روی آن‌ها انجام می‌دهد - با تضمین «هم‌ارزی عددی دقیق»
(bit-exact) با مرجع:

۱) سلول‌های e=0 در مرجع Q += alpha*delta*0 می‌شوند که در IEEE-754 مقدار را
   عیناً حفظ می‌کند (x+0.0 == x و x+(-0.0) == x) => حذف آن‌ها بی‌اثر است.
۲) مدخل‌ها در میانهٔ اپیزود حذف نمی‌شوند (حتی وقتی ~۱e-300 شده‌اند) تا دنبالهٔ
   عملیات اعشاری دقیقاً همان مرجع باشد؛ پایان اپیزود همه صفر می‌شوند.
۳) clip فقط روی مدخل‌های لمس‌شده اعمال می‌شود؛ سلول‌های دیگر قبلاً در بازه‌اند
   و clip روی آن‌ها همانی است.
۴) ترتیب به‌روزرسانی سلول‌ها مهم نیست (عملیات elementwise با کلید یکتا).
۵) ماتریس e در این کلاس فقط «نمای تنبل» است: در learn() دست نمی‌خورد و
   پیش از snapshot/مقایسه با materialize_traces() هم‌گام می‌شود.

قضاوت برتری فقط با اندازه‌گیری انجام می‌شود، نه پیش‌فرض (الزام فاز ۳).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from teka_brain.learning.rl.agents import WatkinsQLambdaAgent, _Q_CLIP


class ActiveListWatkinsAgent(WatkinsQLambdaAgent):
    """Watkins Q(λ) با نگهداشت sparse اثرهای واجدیت - هم‌ارز عددی با مرجع.

    رابط کاملاً یکسان با WatkinsQLambdaAgent است؛ فقط نمای درونی trace فرق دارد.
    """

    name = "q_lambda_active"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0, lam: float = 0.8, **kw) -> None:
        super().__init__(n_states, n_actions, seed, lam=lam, **kw)
        # فقط مدخل‌های ناصفر؛ کلید (s,a) => مقدار trace
        self._active: Dict[Tuple[int, int], float] = {}

    # ---------- نمای تنبل ماتریس e ----------
    def materialize_traces(self) -> None:
        """هم‌گام‌سازی ماتریس e از فهرست فعال (پیش از snapshot یا مقایسه)."""
        self.e.fill(0.0)
        for (s, a), v in self._active.items():
            self.e[s, a] = v

    # ---------- چرخهٔ اپیزود ----------
    def start_episode(self) -> None:
        self._active.clear()

    def end_episode(self) -> None:
        # معادل super().end_episode() بدون fill ماتریس (نمای تنبل است)
        self._active.clear()
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ---------- یادگیری ----------
    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        """همان معناشناسی مرجع؛ فقط اجرا sparse است."""
        self._validate_transition(s, a, r, s2, done, a2)
        greedy_next = done or a2 is None or (a2 == self.greedy_action(s2))
        max_q2 = 0.0 if done else float(np.max(self.Q[s2]))

        delta = r + self.gamma * max_q2 - self.Q[s, a]

        # e[s,a] += 1 (سپس به‌روزرسانی - همان ترتیب مرجع)
        key = (s, a)
        self._active[key] = self._active.get(key, 0.0) + 1.0

        # به‌روزرسانی Q فقط روی مدخل‌های فعال - مقدارِ هر سلول دقیقاً مثل مرجع
        coeff = self.alpha * delta
        for (qs, qa), e_val in self._active.items():
            v = self.Q[qs, qa] + coeff * e_val
            self.Q[qs, qa] = min(_Q_CLIP, max(-_Q_CLIP, v))

        if greedy_next:
            # واپاشی همهٔ مدخل‌ها (صفرهای مرجع صفر می‌مانند => فقط مدخل‌ها کافی است)
            decay = self.gamma * self.lam
            for k in self._active:
                self._active[k] *= decay
        else:
            # قطع واتکینز: همهٔ اعتبار از دست می‌رود
            self._active.clear()

    # ---------- ابزار مشاهده ----------
    def trace_active_entries(self) -> int:
        """تعداد مدخل‌های فعال trace (برای سنجش تراکم و حافظه)."""
        return len(self._active)

    def trace_active_list(self) -> List[Tuple[int, int, float]]:
        """نمای فهرست فعال: [(s, a, e), ...] به ترتیب درج."""
        return [(s, a, v) for (s, a), v in self._active.items()]

    # ---------- سریال‌سازی ----------
    def snapshot(self) -> Dict[str, Any]:
        self.materialize_traces()   # نمای ماتریس مرجع پیش از سریال‌سازی تازه شود
        snap = super().snapshot()
        snap["active_traces"] = {f"{s},{a}": v for (s, a), v in self._active.items()}
        return snap

    def restore(self, snap: Dict[str, Any]) -> None:
        # پذیرش اسنپ‌شاتِ مرجع Q(λ): معناشناسی دو پیاده‌سازی bit-exact هم‌ارز است
        # (الزام تعامل حافظهٔ رویه‌ای TEK01.4)
        snap = dict(snap)
        if snap.get("class") in ("WatkinsQLambdaAgent", type(self).__name__):
            snap["class"] = type(self).__name__
        super().restore(snap)
        self._active.clear()
        traces = snap.get("active_traces")
        if traces:
            for k, v in traces.items():
                s_str, a_str = k.split(",")
                self._active[(int(s_str), int(a_str))] = float(v)
        else:
            # اسنپ‌شاتِ مرجع: بازسازی فهرست فعال از سلول‌های ناصفر ماتریس
            nz = np.nonzero(self.e)
            for s_i, a_i in zip(nz[0].tolist(), nz[1].tolist()):
                self._active[(s_i, a_i)] = float(self.e[s_i, a_i])


def assert_numerically_equivalent(ref: WatkinsQLambdaAgent,
                                  act: ActiveListWatkinsAgent,
                                  msg: str = "") -> None:
    """ادعای هم‌ارزی عددی دقیق Q و e بین مرجع و فهرست-فعال."""
    act.materialize_traces()
    if not np.array_equal(ref.Q, act.Q):
        diff = float(np.max(np.abs(ref.Q - act.Q)))
        raise AssertionError(f"جدول Q هم‌ارز نیست ({msg}): بیشینه اختلاف={diff}")
    if not np.array_equal(ref.e, act.e):
        diff = float(np.max(np.abs(ref.e - act.e)))
        raise AssertionError(f"ماتریس e هم‌ارز نیست ({msg}): بیشینه اختلاف={diff}")
