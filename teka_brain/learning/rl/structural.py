"""بازنمایی‌های ساختاری برای انتقال دانش - TEK01.4.1 فاز ۳.

پرسش علمی (ادامهٔ یافتهٔ منفی E11): سیاست جدولی روی محیطِ واقعاً ناآشنا
تعمیم صفر-شات ندارد (دقیقاً صفر). این ماژول دو بازنمایی «ساختارمحور» می‌سازد
تا در آزمایش E12 در برابر انتقال جدولی مقایسه شود:

۱) FeatureQLearningAgent - Q خطی روی ویژگی‌های محیط‌نسب (نه شاخص مطلق حالت):
   جهت هدف (چهار مؤلفهٔ علامت‌دار) + دیوارهای همسایه (چهار جهت)
   => چیدمان‌های shifted/mirror/goalflip «همان توزیع ویژگی» دارند
۲) SimilarityRetrievalAgent - بازیابی شباهت‌محور از نمونه‌های (ویژگی، اکشن، پاداش)

هشدار صادقانهٔ روش‌شناختی: این‌ها «سرعت‌بخشِ بازآموزی» و «تعمیمِ ساختاری»
هستند، نه شواهد هوش واقعی. نتایج صفر-شات/کم‌شات/تنظیم‌مجدد در E12 جدا
گزارش می‌شوند و هر برخورد با صفرِ تعمیم، صادقانه ثبت می‌شود.

عقلانیت طراحی ویژگی: همهٔ ویژگی‌ها از مشاهدهٔ مجاز استخراج می‌شوند
(موقعیت هدف بخشی از مشخصهٔ وظیفه است؛ دیوارهای همسایه از وضعیت فعلی
دیده می‌شوند). هیچ ویژگی «حالتِ پنهان» استفاده نمی‌شود.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from teka_brain.learning.rl.agents import BaseAgent, AgentError, _Q_CLIP
from teka_brain.learning.rl.gridworld import ACTION_DELTAS, GridWorld


class FeatureExtractor:
    """استخراج ویژگی محیط‌نسب - تعریف‌شده از مشخصات مشاهده‌پذیر محیط.

    نسل دوم (درسِ E12 تکرار ۱): ویژگی‌های ۸-بعدی برای چیدمان‌های هم‌ساخت
    (mirror/goalflip) کافی بود اما روی shifted با «میش‌کاشت» (aliasing) مواجه شد:
    دو وضعیت با ویژگی یکسان اما اکشن بهینهٔ متفاوت. افزودن دیوار در فاصلهٔ دو،
    سطل فاصلهٔ چبیشف و نشانهٔ هدف، میش‌کاشت را کاهش می‌دهد.
    """

    NAMES = ("goal_dr_pos", "goal_dr_neg", "goal_dc_pos", "goal_dc_neg",
             "wall_up", "wall_down", "wall_left", "wall_right",
             "wall2_up", "wall2_down", "wall2_left", "wall2_right",
             "dist_bucket", "is_goal")
    DIM = len(NAMES)

    def __init__(self, env: GridWorld) -> None:
        self.rows, self.cols = env.rows, env.cols
        self.goal = env.goal
        self.walls = frozenset(env.walls)

    def _blocked(self, r: int, c: int) -> float:
        return 1.0 if (not (0 <= r < self.rows and 0 <= c < self.cols)
                       or (r, c) in self.walls) else 0.0

    def __call__(self, state: int) -> np.ndarray:
        r, c = divmod(state, self.cols)
        gr, gc = self.goal
        dr, dc = gr - r, gc - c
        dist = max(abs(dr), abs(dc))
        # ترتیب اکشن‌ها در ACTION_DELTAS: up, down, left, right
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        w1 = [self._blocked(r + d[0], c + d[1]) for d in deltas]
        w2 = [self._blocked(r + 2 * d[0], c + 2 * d[1]) for d in deltas]
        return np.array([1.0 if dr > 0 else 0.0, 1.0 if dr < 0 else 0.0,
                         1.0 if dc > 0 else 0.0, 1.0 if dc < 0 else 0.0,
                         w1[0], w1[1], w1[2], w1[3],
                         w2[0], w2[1], w2[2], w2[3],
                         dist / 8.0,
                         1.0 if (r, c) == self.goal else 0.0], dtype=np.float64)


class FeatureQLearningAgent(BaseAgent):
    """Q خطی روی ویژگی‌ها: Q(s,a) = w_a · φ(s) با TD-learning.

    پایداری عددی (درسِ دیباگ): TD خطی با bootstrap می‌تواند واگرا شود
    (وزن‌ها تا ~۱e15 رفتند)؛ همان قرارداد گیرهٔ بازهٔ نسخهٔ جدولی
    (_Q_CLIP) روی خروجی Q و وزن‌ها اعمال می‌شود.

    وزن‌ها محیط‌مستقل‌اند؛ انتقال به محیطِ تازه = بارگذاری وزن‌ها و
    اتصال استخراج‌گرِ محیط تازه (بدون هیچ شاخص مطلق حالت).
    """

    name = "feature_q_learning"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 alpha: float = 0.02, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.99) -> None:
        super().__init__(n_states, n_actions, seed)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon = epsilon_start
        self.epsilon_min, self.epsilon_decay = epsilon_min, epsilon_decay
        self.W = np.zeros((n_actions, FeatureExtractor.DIM), dtype=np.float64)
        self.phi: Optional[Callable[[int], np.ndarray]] = None

    def bind_extractor(self, phi: Callable[[int], np.ndarray]) -> None:
        """اتصال استخراج‌گر ویژگی محیط فعلی (برای انتقال، محیط تازه متصل می‌شود)."""
        self.phi = phi

    def _features(self, state: int) -> np.ndarray:
        if self.phi is None:
            raise AgentError("استخراج‌گر ویژگی متصل نشده است")
        return self.phi(state)

    def q_values(self, state: int) -> np.ndarray:
        f = self._features(state)
        return np.clip(self.W @ f, -_Q_CLIP, _Q_CLIP)

    def greedy_action(self, state: int) -> int:
        return int(np.argmax(self.q_values(state)))

    def act(self, state: int, greedy: bool = False,
            exclude: Optional[Any] = None) -> int:
        """TEK01.6 فاز ۱.۲: قرارداد یکنواخت ماسک اکشن (هرگز اکشن ممنوعِ خاموش)."""
        if not (0 <= state < self.n_states):
            raise AgentError(f"حالت خارج از بازه: {state}")
        allowed = self._mask_allowed(exclude)
        banned = len(allowed) < self.n_actions
        if greedy:
            if banned:
                q = self.q_values(state)
                best_a, best_v = None, None
                for a in allowed:
                    v = float(q[a])
                    if best_v is None or v > best_v:
                        best_a, best_v = a, v
                return int(best_a)
            return self.greedy_action(state)
        if self.rng.random() < self.epsilon:
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        q = self.q_values(state)
        if banned:
            best = float(max(q[a] for a in allowed))
            ties = [a for a in allowed if np.isclose(q[a], best)]
        else:
            ties = np.flatnonzero(np.isclose(q, q.max()))
        return int(self.rng.choice(ties))

    def learn(self, s: int, a: int, r: float, s2: int, done: bool,
              a2: Optional[int] = None) -> None:
        self._validate_transition(s, a, r, s2, done, a2)
        f = self._features(s)
        target = float(r) if done else float(r) + self.gamma * float(np.max(self.q_values(s2)))
        self.W[a] += self.alpha * (target - float(self.W[a] @ f)) * f
        # گیرهٔ وزن‌ها - همان قرارداد پایداری نسخهٔ جدولی
        np.clip(self.W, -_Q_CLIP, _Q_CLIP, out=self.W)

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def snapshot(self) -> Dict:
        return {"class": type(self).__name__, "name": self.name,
                "W": self.W.tolist(), "epsilon": self.epsilon,
                "alpha": self.alpha, "gamma": self.gamma}

    def restore(self, snap: Dict) -> None:
        cls = snap.get("class")
        if cls not in (type(self).__name__,):
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")
        W = np.asarray(snap["W"], dtype=np.float64)
        if W.shape != self.W.shape:
            raise AgentError("ناسازگاری ابعاد وزن‌ها")
        self.W = W
        self.epsilon = float(snap.get("epsilon", self.epsilon))


class SimilarityRetrievalAgent(BaseAgent):
    """بازیابی شباهت‌محور: نمونه‌های (φ(s)، اکشن، مجموع پاداش) با k-NN.

    انتقال = حمل نمونه‌ها به محیط تازه. هیچ مدل‌سازی پنهانی نیست:
    تصمیم از نزدیک‌ترین تجربه‌های دیده‌شده می‌آید یا از اکتشاف.
    """

    name = "similarity_retrieval"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 k: int = 5, capacity: int = 600,
                 epsilon_start: float = 1.0, epsilon_min: float = 0.1,
                 epsilon_decay: float = 0.995) -> None:
        super().__init__(n_states, n_actions, seed)
        if k < 1 or capacity < 1:
            raise AgentError("k و capacity باید >= 1 باشند")
        self.k = k
        self.capacity = capacity
        self.epsilon = epsilon_start
        self.epsilon_min, self.epsilon_decay = epsilon_min, epsilon_decay
        self._protos: List[Tuple[np.ndarray, int, float, int]] = []  # φ، a، Σr، n
        self.phi: Optional[Callable[[int], np.ndarray]] = None

    def bind_extractor(self, phi: Callable[[int], np.ndarray]) -> None:
        self.phi = phi

    def _features(self, state: int) -> np.ndarray:
        if self.phi is None:
            raise AgentError("استخراج‌گر ویژگی متصل نشده است")
        return self.phi(state)

    def _best_from_neighbors(self, f: np.ndarray) -> Optional[int]:
        if not self._protos:
            return None
        # برداری: یک ماتریس فاصله به‌جای حلقهٔ پایتون (هزینهٔ O(P·D) با numpy)
        P = np.asarray([p for (p, _a, _rs, _n) in self._protos])      # (P, D)
        actions = np.asarray([a for (_p, a, _rs, _n) in self._protos])
        rewards = np.asarray([rs / n for (_p, _a, rs, n) in self._protos])
        d2 = np.sum((P - f) ** 2, axis=1)
        order = np.argsort(d2, kind="stable")[:self.k]
        agg: Dict[int, List[float]] = {}
        for idx in order:
            agg.setdefault(int(actions[idx]), []).append(float(rewards[idx]))
        means = {a: sum(v) / len(v) for a, v in agg.items()}
        best = max(means.values())
        ties = [a for a, m in means.items() if m >= best - 1e-12]
        return int(self.rng.choice(ties))

    def act(self, state: int, greedy: bool = False,
            exclude: Optional[Any] = None) -> int:
        """TEK01.6 فاز ۱.۲: قرارداد یکنواخت ماسک اکشن (هرگز اکشن ممنوعِ خاموش)."""
        if not (0 <= state < self.n_states):
            raise AgentError(f"حالت خارج از بازه: {state}")
        allowed = self._mask_allowed(exclude)
        banned = len(allowed) < self.n_actions
        f = self._features(state)
        if not greedy and self.rng.random() < self.epsilon:
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        sug = self._best_from_neighbors(f)
        if sug is None:
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        if banned and int(sug) not in allowed:
            return int(allowed[self.rng.integers(0, len(allowed))])
        return sug

    def learn(self, s: int, a: int, r: float, s2: int, done: bool,
              a2: Optional[int] = None) -> None:
        self._validate_transition(s, a, r, s2, done, a2)
        f = self._features(s)
        for i, (p, pa, rs, n) in enumerate(self._protos):
            if pa == a and float(np.sum((p - f) ** 2)) < 1e-9:
                self._protos[i] = (p, pa, rs + float(r), n + 1)
                return
        if len(self._protos) >= self.capacity:
            self._protos.pop(0)          # FIFO - سقف حافظه صریح
        self._protos.append((f, int(a), float(r), 1))

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def snapshot(self) -> Dict:
        return {"class": type(self).__name__, "name": self.name,
                "k": self.k, "epsilon": self.epsilon,
                "protos": [[p.tolist(), a, rs, n] for (p, a, rs, n) in self._protos]}

    def restore(self, snap: Dict) -> None:
        cls = snap.get("class")
        if cls != type(self).__name__:
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")
        protos = snap.get("protos", [])
        self._protos = [(np.asarray(p, dtype=np.float64), int(a), float(rs), int(n))
                        for p, a, rs, n in protos]
        self.epsilon = float(snap.get("epsilon", self.epsilon))

    def stats(self) -> Dict:
        return {"prototypes": len(self._protos),
                "capacity": self.capacity, "k": self.k}
