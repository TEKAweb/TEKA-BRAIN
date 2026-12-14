"""عامل‌های RL جدولی TEK01.2.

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
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseAgent(ABC):
    """رابط مشترک همه عامل‌ها؛ RNG مستقل برای بازتولیدپذیری."""

    def __init__(self, n_states: int, n_actions: int, seed: int = 0) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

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


class RandomAgent(BaseAgent):
    """خط پایه: انتخاب یکنواخت تصادفی؛ هیچ یادگیری‌ای رخ نمی‌دهد."""

    def act(self, state: int, greedy: bool = False) -> int:
        return int(self.rng.integers(0, self.n_actions))

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        return None

class QLearningAgent(BaseAgent):
    """Q-learning جدولی با سیاست epsilon-greedy واپاشی‌دار.

    به‌روزرسانی:  Q(s,a) += alpha * [r + gamma*max_a' Q(s',a') - Q(s,a)]
    """

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 alpha: float = 0.2, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.99) -> None:
        super().__init__(n_states, n_actions, seed)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon = epsilon_start
        self.epsilon_min, self.epsilon_decay = epsilon_min, epsilon_decay
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q = self.Q[state]
        best = float(np.max(q))
        # تای‌بریک تصادفی بین اکشن‌های برتر (پیوستگی سیاست)
        ties = np.flatnonzero(np.isclose(q, best))
        return int(self.rng.choice(ties))

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        target = r if done else r + self.gamma * float(np.max(self.Q[s2]))
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def end_episode(self) -> None:
        """واپاشی اکتشاف در پایان هر اپیزود آموزشی."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class WatkinsQLambdaAgent(QLearningAgent):
    """Watkins Q(lambda): Q-learning با اثرهای واجدیت و قطع‌سازی در اکشن غیرحریصانه.

    credit assignment طولانی: پاداش تأخیری به زنجیره‌ای از (s,a)های اخیر
    با وزن واپاشی gamma*lam اختصاص می‌یابد - قرینه جدولیِ برچسب‌گذاری سیناپسی.
    """

    def __init__(self, n_states: int, n_actions: int, seed: int = 0, lam: float = 0.8, **kw) -> None:
        super().__init__(n_states, n_actions, seed, **kw)
        self.lam = lam
        self.e = np.zeros((n_states, n_actions), dtype=np.float64)

    def start_episode(self) -> None:
        self.e.fill(0.0)

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        """قطع‌سازی واتکینز: اگر اکشن واقعی بعدی غیرحریصانه باشد، همه اثرها صفر می‌شوند."""
        greedy_next = done or (a2 is not None and a2 == int(np.argmax(self.Q[s2])))
        max_q2 = 0.0 if done else float(np.max(self.Q[s2]))

        delta = r + self.gamma * max_q2 - self.Q[s, a]
        self.e[s, a] += 1.0
        self.Q += self.alpha * delta * self.e

        if greedy_next:
            self.e *= self.gamma * self.lam
        else:
            self.e.fill(0.0)   # قطع واتکینز: مسیر غیرحریصانه اعتبار را از دست می‌دهد
