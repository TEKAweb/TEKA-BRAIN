"""حافظهٔ اپیزودیک (Episodic Memory) - لایهٔ دامنه‌ای روی MemoryStore.

هر تجربهٔ اپیزودیک یک «انتقال» (s, a, r, s') با کلید ساخت‌یافتهٔ حالت است.
این لایه:
- کلید حالت ساخت‌یافته می‌سازد (برای بازیابی با نشانهٔ ناقص و تداعی)
- منشأ و اعتبار هر تجربه را ثبت می‌کند (الزام منشأ دانش - فاز ۵.A)
- وضعیت زمانی را نگه می‌دارد (گذشته/اکنون/انتظار - فاز ۵.C)
- بازیابی با نشانه‌های ناقص را از طریق امتیازدهی چندمیدانی ممکن می‌کند

تفاوت با TEK01.2: تجربه‌ها دیگر فقط رشتهٔ خام نیستند؛ کلید حالت و فرادادهٔ
سنجش‌پذیر دارند تا تثبیت، تداعی و فراموشی سازگار روی آن‌ها کار کنند.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.memory.store import Experience, MemoryStore


class EpisodicMemory:
    """رابط حافظهٔ اپیزودیک - ثبت، بازیابی، نشانه‌گذاری و آمار."""

    def __init__(self, store: MemoryStore, tag: str = "episodic") -> None:
        self.store = store
        self.tag = tag
        self.rejected = 0  # تجربه‌های نامعتبری که وارد حافظه نشدند

    # ---------- کلید ساخت‌یافته ----------
    @staticmethod
    def state_key(state: int, context: str = "") -> str:
        """کلید یکتا و قابل تطبیق برای حالت (پایهٔ نشانه‌های ناقص)."""
        return f"{context}|s{state}"

    @staticmethod
    def record_transition(state: int, action: int, reward: float, next_state: int,
                          done: bool, *, context: str = "", origin: str = "internal",
                          source: str = "local", validation_status: str = "verified",
                          importance: float = 0.5, confidence: float = 0.5,
                          episode_id: str = "", temporal_state: str = "past") -> Experience:
        """ساخت Experience از یک انتقال؛ اعتبارسنجی سخت‌گیرانه (فاز ۲.۴).

        تجربهٔ نامعتبر هیچ‌گاه وارد حافظه نمی‌شود - ValueError با پیام روشن.
        """
        for name, val in (("state", state), ("next_state", next_state)):
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"مقدار {name} نامعتبر است: {val!r}")
        if not isinstance(action, int) or action < 0:
            raise ValueError(f"اکشن نامعتبر: {action!r}")
        if not isinstance(reward, (int, float)) or reward != reward or abs(reward) > 1e9:
            raise ValueError(f"پاداش نامعتبر: {reward!r}")
        payload = {
            "type": "transition", "context": context, "episode_id": episode_id,
            "state": int(state), "action": int(action), "reward": float(reward),
            "next_state": int(next_state), "done": bool(done),
        }
        return Experience(
            tag="episodic" if not context else f"episodic:{context}",
            payload=__import__("json").dumps(payload, ensure_ascii=False),
            state_key=EpisodicMemory.state_key(int(state), context),
            action=int(action), reward=float(reward),
            next_state=EpisodicMemory.state_key(int(next_state), context),
            done=int(bool(done)), origin=origin, source=source,
            validation_status=validation_status, importance=float(importance),
            confidence=float(confidence), temporal_state=temporal_state,
            kind="transition",
        )

    # ---------- ثبت و بازیابی ----------
    def add(self, exp: Experience) -> Tuple[str, bool]:
        exp_id, dup = self.store.store_experience(exp)
        self.store.record_event("episodic", "store", data={"id": exp_id, "dup": dup})
        return exp_id, dup

    def add_transition(self, state: int, action: int, reward: float, next_state: int,
                       done: bool, **kw) -> Tuple[str, bool]:
        exp = self.record_transition(state, action, reward, next_state, done, **kw)
        return self.add(exp)

    def by_context(self, context: str, limit: int = 100) -> List[Experience]:
        return self.store.query_experiences(tag=f"episodic:{context}", limit=limit)

    def by_state(self, state: int, context: str = "", limit: int = 50) -> List[Experience]:
        return self.store.query_experiences(state_key=self.state_key(state, context), limit=limit)

    def by_time_range(self, since: float, until: float, limit: int = 100) -> List[Experience]:
        return self.store.query_experiences(tag=f"episodic:{'*'}" if False else None,
                                            since=since, until=until, limit=limit)

    def recent(self, limit: int = 20) -> List[Experience]:
        return self.store.query_experiences(kind="transition", limit=limit)

    def mark_retrieved(self, exp_ids: List[str]) -> None:
        """ثبت استفادهٔ واقعی - ورودی مستقیم «فایدهٔ تاریخی» در فراموشی سازگار."""
        self.store.touch(exp_ids)

    # ---------- بازیابی با نشانهٔ ناقص (فاز ۶ - آزمایش E3) ----------
    def partial_cue_search(self, *, state: Optional[int] = None, action: Optional[int] = None,
                           reward_sign: Optional[int] = None, done: Optional[bool] = None,
                           next_state: Optional[int] = None,
                           context: str = "", limit: int = 10) -> List[Tuple[Experience, float]]:
        """جست‌وجو با نشانهٔ ناقص: امتیازدهی چندمیدانی روی تجربه‌های کاندید.

        هر میدانِ مشخص‌شده در نشانه، یک واحد امتیاز می‌گیرد؛ نتیجه بر اساس
        نسبت میدان‌های منطبق مرتب می‌شود. این «recall با نشانهٔ ناقص» است،
        برخلاف recall دقیق tag-محور TEK01.2.
        """
        cue_fields = sum(v is not None for v in (state, action, reward_sign, done, next_state))
        if cue_fields == 0:
            return []
        pool = self.store.query_experiences(kind="transition", limit=5000,
                                            tag=(f"episodic:{context}" if context else None))
        scored: List[Tuple[Experience, float]] = []
        for exp in pool:
            import json as _json
            try:
                pl = _json.loads(exp.payload)
            except Exception:
                continue
            score, matched = 0.0, 0
            if state is not None:
                matched += 1
                if pl.get("state") == int(state):
                    score += 1.0
            if action is not None:
                matched += 1
                if pl.get("action") == int(action):
                    score += 1.0
            if reward_sign is not None:
                matched += 1
                r = pl.get("reward", 0.0)
                if (r > 0) == (reward_sign > 0) and (r == 0) == (reward_sign == 0):
                    score += 1.0
            if done is not None:
                matched += 1
                if bool(pl.get("done")) == bool(done):
                    score += 1.0
            if next_state is not None:
                matched += 1
                if pl.get("next_state") == int(next_state):
                    score += 1.0
            if matched:
                scored.append((exp, score / matched))
        scored.sort(key=lambda t: (-t[1], -t[0].created_at))
        if scored:
            self.mark_retrieved([e.id for e, _ in scored[:limit]])
        return scored[:limit]

    # ---------- آمار ----------
    def stats(self) -> Dict[str, Any]:
        all_exps = self.store.query_experiences(kind="transition", limit=100000,
                                                include_archived=True)
        return {
            "total": len(all_exps),
            "archived": sum(1 for e in all_exps if e.archived),
            "verified": sum(1 for e in all_exps if e.validation_status == "verified"),
            "unverified": sum(1 for e in all_exps if e.validation_status == "unverified"),
            "rejected_inputs": self.rejected,
        }
