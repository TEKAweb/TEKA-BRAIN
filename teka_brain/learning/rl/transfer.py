"""عامل‌های انتقال مبتنی بر حافظه - TEK01.4 فاز ۴.

چهار بازوی آزمایش E10 (مقایسهٔ کنترل‌شده):
A) از صفر           : QLearningAgent تازه
B) انتقال بی‌حافظه   : Q پیش‌آموزش‌دیده مستقیم
C) انتقال اپیزودیک   : Q پیش‌آموزش‌دیده + راهنمای اکتشاف از حافظهٔ اپیزودیکِ محیط پایه
D) انتقال معنایی+رویه‌ای: Q از مهارت نسخه‌داری بارگذاری می‌شود + پیشینهٔ دیواری معنایی
   با «راستی‌آزمایی محلی» (مشاهدهٔ واقعی بر پیش‌بینی مقدم می‌شود)

اصول:
- هم‌ارزی بودجه: هر چهار بازو دقیقاً همان تعداد اپیزود را در محیط انتقال آموزش می‌بینند.
- جداسازی train/eval: ارزیابی با runner.evaluate (محیط ارزیابی مستقل از seed مشتق‌شده).
- حافظهٔ اپیزودیک فقط «بازیابی» می‌شود؛ تجربه‌های محیط انتقال به حافظهٔ پایه آلوده نمی‌کند.
- پیشینهٔ معنایی قابل نقض است: اگر مشاهدهٔ واقعی خلاف واقعیت پیش‌گفته باشد،
  آن پیش‌بینی دیگر اکتشاف را هدایت نمی‌کند (دفاع در برابر دانش کهنهٔ غلط).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from teka_brain.learning.rl.agents import QLearningAgent, AgentError
from teka_brain.learning.rl.gridworld import ACTION_DELTAS


class EpisodicGuidedAgent(QLearningAgent):
    """Q-learning با راهنمای اکتشاف از حافظهٔ اپیزودیک محیط پایه.

    فقط در شاخهٔ اکتشاف اثر دارد: با احتمال memory_guidance، به‌جای اکشن
    یکنواختِ تصادفی، بهترین اکشنِ تاریخی همان وضعیت در محیط پایه انتخاب
    می‌شود (بر پایهٔ مجموع پاداش تجربه‌های ثبت‌شده). سیاست حریصانه دست‌نخورده است.
    """

    name = "q_episodic_transfer"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 memory_records: Optional[List[Tuple[int, int, float]]] = None,
                 memory_guidance: float = 0.5, **kw) -> None:
        super().__init__(n_states, n_actions, seed, **kw)
        if not (0.0 <= memory_guidance <= 1.0):
            raise AgentError("memory_guidance باید در [0,1] باشد")
        self.memory_guidance = memory_guidance
        # state => {action => مجموع پاداش تجربه}
        self._episodic: Dict[int, Dict[int, float]] = {}
        for (s, a, r) in (memory_records or []):
            if not (0 <= s < n_states and 0 <= a < n_actions):
                raise AgentError(f"رکورد حافظهٔ اپیزودیک خارج از بازه: ({s},{a},{r})")
            self._episodic.setdefault(s, {}).setdefault(a, 0.0)
            self._episodic[s][a] += float(r)

    def suggest_action(self, state: int) -> Optional[int]:
        """بهترین اکشن تاریخی این وضعیت از حافظهٔ پایه (None = هیچ شاهدی)."""
        recs = self._episodic.get(state)
        if not recs:
            return None
        return max(recs.items(), key=lambda kv: kv[1])[0]

    def restore(self, snap: Dict[str, Any]) -> None:
        # پذیرش اسنپ‌شات QLearningAgent (پیش‌آموزش‌شده در محیط پایه)؛
        # حافظهٔ اپیزودیک جدا از جدول Q نگه داشته می‌شود - همان معناشناسی
        # restore در SemanticProceduralAgent.
        cls = snap.get("class")
        if cls not in (type(self).__name__, "QLearningAgent"):
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")
        snap = dict(snap)
        snap["class"] = type(self).__name__
        super().restore(snap)

    def act(self, state: int, greedy: bool = False,
            exclude: Optional[Any] = None) -> int:
        """TEK01.6 فاز ۱.۲: قرارداد یکنواخت ماسک اکشن (هرگز اکشن ممنوعِ خاموش)."""
        if not (0 <= state < self.n_states):
            raise AgentError(f"حالت خارج از بازه: {state}")
        allowed = self._mask_allowed(exclude)
        banned = len(allowed) < self.n_actions
        if greedy:
            if banned:
                q = self.Q[state]
                best_a, best_v = None, None
                for a in allowed:
                    v = float(q[a])
                    if best_v is None or v > best_v:
                        best_a, best_v = a, v
                return int(best_a)
            return self.greedy_action(state)
        if self.rng.random() < self.epsilon:
            # اکتشاف: با احتمال memory_guidance از حافظهٔ اپیزودیک راهنمایی بگیر
            if self.rng.random() < self.memory_guidance:
                sug = self.suggest_action(state)
                if sug is not None and (not banned or int(sug) in allowed):
                    return int(sug)
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        q = self.Q[state]
        if banned:
            best = float(max(q[a] for a in allowed))
            ties = [a for a in allowed if np.isclose(q[a], best)]
        else:
            best = float(np.max(q))
            ties = np.flatnonzero(np.isclose(q, best))
        return int(self.rng.choice(ties))


class SemanticWallPrior:
    """پیشینهٔ دیواری معنایی با راستی‌آزمایی محلی.

    پیش‌بینی اولیه از حقیقت محیط پایه می‌آید («cell r,c دیوار است»). عامل در
    محیط انتقال با مشاهدهٔ مستقیم راستی‌آزمایی می‌کند:
    - برخورد واقعی (s2==s) => شاهدِ «دیوار»
    - عبور واقعی => شاهدِ «آزاد» - حتی اگر پیش‌بینی دیوار گفته بود (تناقض)
    پس از نخستین تناقضِ عبور، آن پیش‌بینی دیگر ماسک نمی‌شود (دانش کهنه عقب می‌نشیند).
    """

    def __init__(self, n_states: int, n_actions: int = 4, prior_strength: float = 0.9,
                 contradiction_tolerance: int = 1) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        if not (0.0 <= prior_strength <= 1.0):
            raise AgentError("prior_strength باید در [0,1] باشد")
        if contradiction_tolerance < 0:
            raise AgentError("contradiction_tolerance باید >= 0 باشد")
        self.prior_strength = prior_strength
        self.tolerance = contradiction_tolerance
        # (state, action) => {"predicted": "wall"/"free", "contradictions": int,
        #                     "confirmations": int, "verified": "wall"/"free"/None}
        self.entries: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def seed_from_walls(self, walls: set, rows: int, cols: int) -> int:
        """پرکردن پیش‌بینی‌ها از دیوارهای محیط پایه (تعداد پیش‌بینی دیوار برمی‌گردد)."""
        count = 0
        for s in range(self.n_states):
            r, c = divmod(s, cols)
            for a, (dr, dc) in ACTION_DELTAS.items():
                nr, nc = r + dr, c + dc
                inside = 0 <= nr < rows and 0 <= nc < cols
                is_wall = (not inside) or ((nr, nc) in walls)
                key = (s, a)
                self.entries[key] = {
                    "predicted": "wall" if is_wall else "free",
                    "contradictions": 0, "confirmations": 0, "verified": None,
                }
                if is_wall:
                    count += 1
        return count

    def observe(self, state: int, action: int, moved: bool) -> None:
        """راستی‌آزمایی با مشاهدهٔ واقعی محیط."""
        key = (state, action)
        e = self.entries.get(key)
        if e is None:
            return
        observed = "free" if moved else "wall"
        if e["predicted"] == observed:
            e["confirmations"] += 1
        else:
            e["contradictions"] += 1
            if observed == "free" and e["contradictions"] > self.tolerance:
                e["verified"] = "free"      # پیش‌بینی غلط؛ مشاهده حرف آخر را می‌زند
            elif observed == "wall" and e["contradictions"] > self.tolerance:
                e["verified"] = "wall"
        if e["verified"] is None and e["confirmations"] >= 3:
            e["verified"] = e["predicted"]

    def masked(self, state: int, action: int) -> bool:
        """آیا این (وضعیت، اکشن) باید در اکتشاف پرهیز شود؟"""
        e = self.entries.get((state, action))
        if e is None:
            return False
        if e["verified"] == "free":
            return False                    # مشاهده بر پیش‌بینی مقدم است
        if e["verified"] == "wall":
            return True
        return e["predicted"] == "wall" and e["contradictions"] <= self.tolerance

    def stats(self) -> Dict[str, Any]:
        total = len(self.entries)
        wall_pred = sum(1 for e in self.entries.values() if e["predicted"] == "wall")
        contradicted = sum(1 for e in self.entries.values() if e["contradictions"] > self.tolerance)
        return {"entries": total, "wall_predictions": wall_pred,
                "contradicted_predictions": contradicted,
                "contradiction_rate": contradicted / wall_pred if wall_pred else 0.0}


class SemanticProceduralAgent(QLearningAgent):
    """Q-learning با پیشینهٔ دیواری معناییِ راستی‌آزمایی‌شونده در اکتشاف.

    Q از مهارت نسخه‌داریِ حافظهٔ رویه‌ای بارگذاری می‌شود (خارج از این کلاس، در آزمایش).
    سیاست حریصانه دست‌نخورده است؛ فقط شاخهٔ اکتشاف از پیشینه الهام می‌گیرد.
    """

    name = "q_semantic_procedural_transfer"

    def __init__(self, n_states: int, n_actions: int, seed: int = 0,
                 prior: Optional[SemanticWallPrior] = None, **kw) -> None:
        super().__init__(n_states, n_actions, seed, **kw)
        self.prior = prior or SemanticWallPrior(n_states, n_actions)

    def act(self, state: int, greedy: bool = False,
            exclude: Optional[Any] = None) -> int:
        """TEK01.6 فاز ۱.۲: قرارداد یکنواخت ماسک اکشن (هرگز اکشن ممنوعِ خاموش)."""
        if not (0 <= state < self.n_states):
            raise AgentError(f"حالت خارج از بازه: {state}")
        allowed = self._mask_allowed(exclude)
        banned = len(allowed) < self.n_actions
        if greedy:
            if banned:
                q = self.Q[state]
                best_a, best_v = None, None
                for a in allowed:
                    v = float(q[a])
                    if best_v is None or v > best_v:
                        best_a, best_v = a, v
                return int(best_a)
            return self.greedy_action(state)
        if self.rng.random() < self.epsilon:
            # اکتشاف: با احتمال prior_strength از میان اکشن‌های غیرماسک‌شده
            if self.rng.random() < self.prior.prior_strength:
                pref = [a for a in allowed
                        if not self.prior.masked(state, a)]
                if pref:
                    return int(self.rng.choice(pref))
            if banned:
                return int(allowed[self.rng.integers(0, len(allowed))])
            return int(self.rng.integers(0, self.n_actions))
        q = self.Q[state]
        if banned:
            best = float(max(q[a] for a in allowed))
            ties = [a for a in allowed if np.isclose(q[a], best)]
        else:
            best = float(np.max(q))
            ties = np.flatnonzero(np.isclose(q, best))
        return int(self.rng.choice(ties))

    def learn(self, s: int, a: int, r: float, s2: int, done: bool, a2: int | None = None) -> None:
        # راستی‌آزمایی پیشینه با مشاهدهٔ واقعی (قبل از به‌روزرسانی Q)
        self.prior.observe(s, a, moved=(s2 != s))
        super().learn(s, a, r, s2, done, a2)

    def restore(self, snap: Dict[str, Any]) -> None:
        # پذیرش اسنپ‌شات QLearningAgent (مثلاً از حافظهٔ رویه‌ای): معناشناسی learn
        # یکسان است و پیشینهٔ معنایی جدا از جدول Q نگه داشته می‌شود.
        cls = snap.get("class")
        if cls not in (type(self).__name__, "QLearningAgent"):
            raise AgentError(f"ناسازگاری نوع عامل: انتظار {type(self).__name__}، دریافت {cls}")
        snap = dict(snap)
        snap["class"] = type(self).__name__
        super().restore(snap)
