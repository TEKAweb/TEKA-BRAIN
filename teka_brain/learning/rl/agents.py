"""عامل‌های RL جدولی TEK01 (نسخهٔ TEK01.3).

سه عامل با یک رابط مشترک:
- RandomAgent        : خط پایه (baseline) - اکتشاف صرف، بدون یادگیری
- QLearningAgent     : Q-learning جدولی (Watkins & Dayan, 1992)
- WatkinsQLambdaAgent: Q-learning با اثرهای واجدیت (eligibility traces)

نگاشت زیستی روشن و شفاف:
- خطای TD  delta = r + gamma*maxQ(s') - Q(s,a)  ~ پاسخ دوپامینی به پاداش
  پیش‌بینی‌نشده (Reward Prediction Error; Schultz et al., 1997)
- اثر واجدیت e(s,a) ~ «برچسب سیناپسی» (synaptic tag) که در Frey & Morris
  (1997) توصیف شده: فعالیت اخیر یک سیناپس آن را موقتاً مستعد تثبیت می‌کند.
  Izhikevich (2007) نشان داد اتصال STDP به سیگنال دوپامین، مسئله پاداش
  دور را حل می‌کند؛ Q(lambda) قرینه جدولیِ همین ایده است.

ترمیم‌های ممیزی TEK01.3 (بدون تغییر چیدمان محیط و بدون شکستن نتایج TEK01.2):
- B1: تعریف واحد «اکشن حریصانه» در greedy_action() و استفاده از همان در
  act() حریصانه و در شرط قطع واتکینز (تای‌بریک قطعیِ کمترین اندیس).
- B2: act() در حالت حریصانه هیچ مصرفی از RNG عامل ندارد => ارزیابی دیگر
  جریان اکتشاف آموزش را جابه‌جا نمی‌کند.
- پایداری عددی: اعتبارسنجی ورودی learn() و گیرهٔ بازهٔ مقادیر Q.
- سریال‌سازی عامل برای حافظهٔ پایدار بین نشست‌ها (پیش‌نیاز آزمایش E1).
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from pathlib import Path
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# گیرهٔ عددی برای مقادیر Q (پایداری در برابر پاداش‌های افراطی)
_Q_CLIP = 1e6


class AgentError(ValueError):
    """انتقال تجربهٔ نامعتبر یا پیکربندی نادرست عامل."""


class NoValidActionError(AgentError):
    """TEK01.6 فاز ۱.۲ - هیچ اکشن مجازی برای انتخاب باقی نمانده است.

    قرارداد ماسک اکشن: وقتی همهٔ اکشن‌های محیط برای گام جاری ممنوع/حذف
    شده‌اند، عامل هرگز «بی‌صدا» اکشن ممنوع برنمی‌گزیند؛ به‌جای آن این
    استثنای نوع‌دار پرتاب می‌شود تا لایهٔ بالاتر (سیاست تصمیم/داوری)
    دربارهٔ بازیابی کنترل‌شده تصمیم بگیرد و آن را ثبت کند.
    """


class BaseAgent(ABC):
    """رابط مشترک همه عامل‌ها؛ RNG مستقل برای بازتولیدپذیری.

    TEK01.6 فاز ۱.۲ - قرارداد یکنواخت ماسک اکشن برای همهٔ عامل‌ها:
    ``act(state, greedy, exclude)`` هرگز اکشن ممنوع را بی‌صدا برنمی‌گزیند؛
    با مجموعهٔ خالیِ اکشن‌های مجاز استثنای نوع‌دار ``NoValidActionError``
    پرتاب می‌شود. بازیابی کنترل‌شده فقط از مسیر صریح
    ``act_with_recovery`` رخ می‌دهد و همیشه ثبت می‌شود.
    """

    name = "base"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0) -> None:
        if n_states < 1 or n_actions < 1:
            raise AgentError("n_states و n_actions باید >= 1 باشند")
        self.n_states = n_states
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        # TEK01.6: گزارش بازیابی‌های ثبت‌شده (سقف‌دار - تلمتری محدود)
        self.recovery_log: Deque[Dict[str, Any]] = deque(maxlen=1000)

    def _mask_allowed(self, exclude: Optional["Any"]) -> List[int]:
        """محاسبهٔ اکشن‌های مجاز از ماسک (ورودی نامعتبر => خطای کنترل‌شده)."""
        if exclude is None:
            return list(range(self.n_actions))
        try:
            banned = {int(a) for a in exclude}
        except (TypeError, ValueError) as exc:
            raise AgentError(f"ماسک اکشن نامعتبر: {exclude!r}") from exc
        allowed = [a for a in range(self.n_actions) if a not in banned]
        if not allowed:
            raise NoValidActionError(
                f"همهٔ {self.n_actions} اکشن ممنوع‌اند؛ اکشن مجازی باقی نمانده "
                f"(ممنوع: {sorted(banned)})")
        return allowed

    def act_with_recovery(self, state: int, greedy: bool = False,
                          exclude: Optional["Any"] = None,
                          *, reason: str = "unspecified") -> Tuple[int, Dict[str, Any]]:
        """انتخاب اکشن با بازیابی کنترل‌شده و ثبت‌شده (TEK01.6 فاز ۱.۲).

        - اگر اکشن مجاز موجود باشد: رفتار ``act`` عیناً اجرا می‌شود و
          هیچ بازیابی‌ای ثبت نمی‌شود.
        - اگر همهٔ اکشن‌ها ممنوع باشند: یک بازگشایی صریح رخ می‌دهد
          (انتخاب انگار ماسکی وجود ندارد)، اما این تصمیم در
          ``recovery_log`` با دلیل ثبت می‌شود - هیچ انتخابِ ممنوعِ خاموشی
          وجود ندارد.
        خروجی: (اکشن، گزارش‌فراشنویت بازیابی)
        """
        try:
            a = self.act(state, greedy=greedy, exclude=exclude)
            return int(a), {"recovery": False, "reason": reason,
                            "state": int(state), "greedy": bool(greedy),
                            "excluded": sorted(int(x) for x in exclude) if exclude else []}
        except NoValidActionError as exc:
            a = self.act(state, greedy=greedy, exclude=None)   # بازگشایی صریح
            rec = {"recovery": True, "reason": str(reason),
                   "state": int(state), "greedy": bool(greedy),
                   "relaxed_bans": sorted(int(x) for x in exclude) if exclude else [],
                   "error": str(exc)}
            self.recovery_log.append(rec)
            return int(a), rec

    @abstractmethod
    def act(self, state: int, greedy: bool = False) -> int:
        """انتخاب اکشن؛ greedy=True فقط در ارزیابی استفاده می‌شود."""

    @abstractmethod
    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        """به‌روزرسانی با یک انتقال تجربه؛ a2 = اکشن واقعی انتخابی در s2 (در صورت وجود)."""

    def start_episode(self) -> None:
        """هر چیزی که لازم است در شروع اپیزود ریست شود."""

    def end_episode(self) -> None:
        """به‌روزرسانی‌های پایان اپیزود (مثلاً واپاشی epsilon)؛ پیش‌فرض: هیچ."""

    # ---------- اعتبارسنجی انتقال (هستهٔ دفاع TEK01.3) ----------
    def _validate_transition(self, s: int, a: int, r: float, s2: int, done: bool,
                             a2: int | None) -> None:
        if not (0 <= s < self.n_states) or not (0 <= s2 < self.n_states):
            raise AgentError(f"حالت خارج از بازه: s={s}, s2={s2}, n_states={self.n_states}")
        if not (0 <= a < self.n_actions):
            raise AgentError(f"اکشن خارج از بازه: a={a}")
        if a2 is not None and not (0 <= a2 < self.n_actions):
            raise AgentError(f"اکشن بعدی خارج از بازه: a2={a2}")
        if not (isinstance(r, (int, float)) and math.isfinite(float(r))):
            raise AgentError(f"پاداش نامعتبر (باید متناهی باشد): {r!r}")

    # ---------- سریال‌سازی (حافظهٔ پایدار) ----------
    def snapshot(self) -> Dict[str, Any]:
        """وضعیت کامل عامل به‌صورت دیکشنری JSON-پذیر."""
        return {"class": type(self).__name__, "name": self.name}

    def restore(self, snap: Dict[str, Any]) -> None:
        cls = snap.get("class")
        if cls != type(self).__name__:
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")


class RandomAgent(BaseAgent):
    """خط پایه: انتخاب یکنواخت تصادفی؛ هیچ یادگیری‌ای رخ نمی‌دهد.

    TEK01.6 فاز ۱.۲: ``exclude`` با قرارداد یکنواخت ماسک پشتیبانی می‌شود
    (نمونه‌گیری یکنواخت فقط از اکشن‌های مجاز).
    """

    name = "random"

    def act(self, state: int, greedy: bool = False,
            exclude: Optional["Any"] = None) -> int:
        allowed = self._mask_allowed(exclude)
        return int(allowed[self.rng.integers(0, len(allowed))])

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        self._validate_transition(s, a, r, s2, done, a2)
        return None


class QLearningAgent(BaseAgent):
    """Q-learning جدولی با سیاست epsilon-greedy واپاشی‌دار.

    به‌روزرسانی:  Q(s,a) += alpha * [r + gamma*max_a' Q(s',a') - Q(s,a)]

    قرارداد حریصانه (ترمیم B1): اکشن حریصانه = نخستین اندیسِ بیشینهٔ Q
    (تای‌بریک قطعی کمترین اندیس). این قرارداد در act(greedy=True) و در شرط
    قطع واتکینز یکسان است؛ در حالت اکتشافی، تای‌بریک بین اکشن‌های برتر
    تصادفی می‌ماند تا پیوستگی اکتشاف حفظ شود.
    """

    name = "q_learning"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 alpha: float = 0.2, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.99) -> None:
        super().__init__(n_states, n_actions, seed)
        if not (0.0 < alpha <= 1.0):
            raise AgentError("alpha باید در (0,1] باشد")
        if not (0.0 <= gamma <= 1.0):
            raise AgentError("gamma باید در [0,1] باشد")
        self.alpha, self.gamma = alpha, gamma
        self.epsilon = epsilon_start
        self.epsilon_min, self.epsilon_decay = epsilon_min, epsilon_decay
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        # TEK01.6 فاز ۲: شمار به‌روزرسانی واقعی هر (s,a) — ورودی عدم‌قطعیت
        # صادقانه در داوری (uncertainty = 1/sqrt(1+n)) و فازهای بعدی.
        self.n_backups = np.zeros((n_states, n_actions), dtype=np.int64)

    # ---------- تعریف واحد اکشن حریصانه ----------
    def greedy_action(self, state: int) -> int:
        """اکشن حریصانه با تای‌بریک قطعی (کمترین اندیس) - مبنای مشترک act و قطع واتکینز."""
        return int(np.argmax(self.Q[state]))

    def act(self, state: int, greedy: bool = False,
            exclude: Optional["Any"] = None) -> int:
        """انتخاب اکشن؛ greedy=True فقط در ارزیابی استفاده می‌شود.

        TEK01.5.1 (سازوکار نگهبان تکرار حافظهٔ کاری): ``exclude`` مجموعه‌ای از
        اکشن‌های ممنوع برای همین گام است (مثلاً برخوردی که همین اپیزود در همین
        وضعیت رخ داده). وقتی ``exclude`` تهی/None باشد، مسیر اجرا و جریان RNG
        دقیقاً همان رفتار legacy است (قرارداد بازتولیدپذیری حفظ می‌شود).

        ترمیم TEK01.6 فاز ۱.۲ (قرارداد ماسک اکشن):
        - اکشن ممنوع هرگز بی‌صدا انتخاب نمی‌شود؛ در هر سه مسیر
          (حریصانه/اکتشافی/بهره‌برداری) فقط از ``allowed`` انتخاب می‌شود.
        - اگر ``allowed`` تهی باشد، استثنای نوع‌دار ``NoValidActionError``
          پرتاب می‌شود (نسخهٔ قبلی در این حالت بی‌صدا اکشن ممنوع می‌گزید).
          بازیابی کنترل‌شده فقط از ``act_with_recovery`` و با ثبت.
        """
        if not (0 <= state < self.n_states):
            raise AgentError(f"حالت خارج از بازه: {state}")
        # TEK01.6: محاسبهٔ واحد اکشن‌های مجاز + خطای نوع‌دار روی مجموعهٔ تهی
        allowed = self._mask_allowed(exclude)
        banned = len(allowed) < self.n_actions
        if greedy:
            # ترمیم B2: در ارزیابی هیچ مصرفی از RNG عامل رخ نمی‌دهد.
            if banned:
                q = self.Q[state]
                best_a, best_v = None, None
                for a in allowed:          # تای‌بریک قطعی کمترین اندیس مجاز
                    v = float(q[a])
                    if best_v is None or v > best_v:
                        best_a, best_v = a, v
                if best_a is not None:
                    return best_a
            return self.greedy_action(state)
        if self.rng.random() < self.epsilon:
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        q = self.Q[state]
        if banned:
            best = float(max(q[a] for a in allowed))
            ties = [a for a in allowed if np.isclose(q[a], best)]
        else:
            best = float(np.max(q))
            # تای‌بریک تصادفی بین اکشن‌های برتر (تنوع اکتشاف)
            ties = np.flatnonzero(np.isclose(q, best))
        return int(self.rng.choice(ties))

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        self._validate_transition(s, a, r, s2, done, a2)
        target = r if done else r + self.gamma * float(np.max(self.Q[s2]))
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.n_backups[s, a] += 1          # TEK01.6: آمار واقعی به‌روزرسانی
        # پایداری عددی: گیرهٔ بازه
        self.Q[s, a] = float(np.clip(self.Q[s, a], -_Q_CLIP, _Q_CLIP))

    def end_episode(self) -> None:
        """واپاشی اکتشاف در پایان هر اپیزود آموزشی."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ---------- سریال‌سازی ----------
    def snapshot(self) -> Dict[str, Any]:
        return {
            **super().snapshot(),
            "alpha": self.alpha, "gamma": self.gamma,
            "epsilon": self.epsilon, "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "Q": self.Q.tolist(),
            "n_backups": self.n_backups.tolist(),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        super().restore(snap)
        Q = np.asarray(snap["Q"], dtype=np.float64)
        if Q.shape != self.Q.shape:
            raise AgentError(f"ناسازگاری ابعاد جدول Q: {Q.shape} در برابر {self.Q.shape}")
        self.Q = Q
        self.epsilon = float(snap.get("epsilon", self.epsilon_min))
        # TEK01.6: اسنپ‌شات‌های قدیمی بدون n_backups پذیرفته می‌شوند
        # (فیلد الحاقی — سازگاری رو به عقب)
        nb = snap.get("n_backups")
        if nb is not None:
            nb_arr = np.asarray(nb, dtype=np.int64)
            if nb_arr.shape != self.n_backups.shape:
                raise AgentError(f"ناسازگاری ابعاد n_backups: {nb_arr.shape}")
            self.n_backups = nb_arr

    def save_state(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.snapshot(), ensure_ascii=False), "utf-8")

    def load_state(self, path: Path | str) -> None:
        self.restore(json.loads(Path(path).read_text("utf-8")))


class WatkinsQLambdaAgent(QLearningAgent):
    """Watkins Q(lambda): Q-learning با اثرهای واجدیت و قطع‌سازی در اکشن غیرحریصانه.

    credit assignment طولانی: پاداش تأخیری به زنجیره‌ای از (s,a)های اخیر
    با وزن واپاشی gamma*lam اختصاص می‌یابد - قرینه جدولیِ برچسب‌گذاری سیناپسی.

    ترمیم B1: شرط قطع از همان greedy_action() استفاده می‌کند تا با سیاست
    انتخاب حریصانه همیشه سازگار باشد. اگر اکشن بعدی نامعلوم باشد (a2=None)،
    قطع انجام نمی‌شود (قطع فقط وقتی معتبر است که بدانیم اکشن بعدی واقعاً
    غیرحریصانه بوده است).
    """

    name = "q_lambda"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0, lam: float = 0.8, **kw) -> None:
        super().__init__(n_states, n_actions, seed, **kw)
        if not (0.0 <= lam <= 1.0):
            raise AgentError("lam باید در [0,1] باشد")
        self.lam = lam
        self.e = np.zeros((n_states, n_actions), dtype=np.float64)

    def start_episode(self) -> None:
        self.e.fill(0.0)

    def end_episode(self) -> None:
        """پاک‌سازی اثرهای باقی‌مانده در پایان اپیزود (رفتار مرجع Sutton & Barto)."""
        self.e.fill(0.0)
        super().end_episode()

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        """قطع‌سازی واتکینز: اگر اکشن واقعی بعدی غیرحریصانه باشد، همه اثرها صفر می‌شوند."""
        self._validate_transition(s, a, r, s2, done, a2)
        # ترمیم B1: تعریف حریصانه از greedy_action() (تای‌بریک کمترین اندیس)
        greedy_next = done or a2 is None or (a2 == self.greedy_action(s2))
        max_q2 = 0.0 if done else float(np.max(self.Q[s2]))

        delta = r + self.gamma * max_q2 - self.Q[s, a]
        self.e[s, a] += 1.0
        self.Q += self.alpha * delta * self.e
        self.n_backups[s, a] += 1          # TEK01.6: آمار واقعی به‌روزرسانی
        np.clip(self.Q, -_Q_CLIP, _Q_CLIP, out=self.Q)

        if greedy_next:
            self.e *= self.gamma * self.lam
        else:
            self.e.fill(0.0)   # قطع واتکینز: مسیر غیرحریصانه اعتبار را از دست می‌دهد

    def snapshot(self) -> Dict[str, Any]:
        return {**super().snapshot(), "lam": self.lam, "e": self.e.tolist()}

    def restore(self, snap: Dict[str, Any]) -> None:
        # TEK01.4: اسنپ‌شات ActiveListWatkinsAgent نیز پذیرفته می‌شود؛ معناشناسی
        # learn() دو پیاده‌سازی bit-exact هم‌ارز است (فقط نمای trace فرق دارد).
        cls = snap.get("class")
        if cls not in (type(self).__name__, "ActiveListWatkinsAgent"):
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")
        snap = dict(snap)
        snap["class"] = type(self).__name__   # چکِ پایه هم بگذرد
        super().restore(snap)
        self.lam = float(snap["lam"])
        e = np.asarray(snap.get("e", np.zeros_like(self.e)), dtype=np.float64)
        if e.shape != self.e.shape:
            raise AgentError(f"ناسازگاری ابعاد اثر واجدیت: {e.shape}")
        self.e = e


def agent_from_snapshot(snap: Dict[str, Any], seed: int = 0) -> BaseAgent:
    """بازسازی عامل از اسنپ‌شات (کارخانهٔ بارگذاری حافظهٔ رویه‌ای).

    TEK01.4: کلاس ActiveListWatkinsAgent نیز پشتیبانی می‌شود (هم‌ارز عددی با
    مرجع تضمین‌شده است؛ بارگذاری متقابل در هر دو جهت مجاز است).
    """
    from teka_brain.learning.rl.agents import (QLearningAgent, RandomAgent,   # noqa: F401
                                               WatkinsQLambdaAgent)
    cls_name = snap["class"]
    if cls_name == "ActiveListWatkinsAgent":
        from teka_brain.learning.rl.active_list import ActiveListWatkinsAgent
        cls = ActiveListWatkinsAgent
        fallback_cls = WatkinsQLambdaAgent
    else:
        cls = {"QLearningAgent": QLearningAgent, "WatkinsQLambdaAgent": WatkinsQLambdaAgent,
               "RandomAgent": RandomAgent}.get(cls_name)
        fallback_cls = None
    if cls is None:
        raise AgentError(f"کلاس عامل ناشناخته در اسنپ‌شات: {cls_name}")
    n_states = len(snap["Q"]) if "Q" in snap else 1
    n_actions = len(snap["Q"][0]) if "Q" in snap else 1
    agent: BaseAgent
    if cls is RandomAgent:
        agent = RandomAgent(n_states, n_actions, seed=seed)
    elif cls in (WatkinsQLambdaAgent, fallback_cls):
        agent = cls(n_states, n_actions, seed=seed, lam=snap["lam"],
                    alpha=snap["alpha"], gamma=snap["gamma"],
                    epsilon_start=snap.get("epsilon", 1.0),
                    epsilon_min=snap.get("epsilon_min", 0.05),
                    epsilon_decay=snap.get("epsilon_decay", 0.99))
    else:
        agent = cls(n_states, n_actions, seed=seed, alpha=snap["alpha"],
                    gamma=snap["gamma"], epsilon_start=snap.get("epsilon", 1.0),
                    epsilon_min=snap.get("epsilon_min", 0.05),
                    epsilon_decay=snap.get("epsilon_decay", 0.99))
    agent.restore(snap)
    return agent
