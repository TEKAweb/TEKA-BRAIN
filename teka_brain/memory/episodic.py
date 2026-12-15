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

import json
import time
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.memory.activation import ActivationConfig, ActivationModel
from teka_brain.memory.store import Experience, MemoryStore


class EpisodicMemory:
    """رابط حافظهٔ اپیزودیک - ثبت، بازیابی، نشانه‌گذاری و آمار.

    TEK01.6 Phase 3.1 adds an ACT-R-inspired intelligent retrieval path
    (``retrieve``) on top of the legacy exact/partial-cue queries. The
    legacy methods are preserved unchanged (backward compatibility).
    """

    def __init__(self, store: MemoryStore, tag: str = "episodic",
                 activation: Optional[ActivationModel] = None,
                 activation_cfg: Optional[ActivationConfig] = None) -> None:
        self.store = store
        self.tag = tag
        self.rejected = 0  # تجربه‌های نامعتبری که وارد حافظه نشدند
        self.activation = activation or ActivationModel(cfg=activation_cfg)
        self.last_retrieval_breakdown: List[Dict[str, Any]] = []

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

    def recent(self, limit: int = 20) -> List[Experience]:
        return self.store.query_experiences(kind="transition", limit=limit)

    def mark_retrieved(self, exp_ids: List[str]) -> None:
        """ثبت استفادهٔ واقعی - ورودی مستقیم «فایدهٔ تاریخی» در فراموشی سازگار."""
        self.store.touch(exp_ids)

    # ---------- TEK01.6 Phase 3.1: بازیابی هوشمند با فعال‌سازی ACT-R ----------
    @staticmethod
    def context_of(exp: Experience) -> str:
        """استخراج زمینه از tag تجربه (قالب رسمی: ``episodic:<context>``)."""
        if exp.tag.startswith("episodic:"):
            return exp.tag[len("episodic:"):]
        return ""

    def record_retrieval_outcome(self, exp_ids: List[str], *, success: bool,
                                 context: str = "", kind: str = "episodic"
                                 ) -> int:
        """Retrieval-success tracking (Phase 3.1).

        A returned item that actually proved useful is recorded with
        ``success=True`` (via ``touch``: it counts as a presentation for
        the ACT-R base level). A returned item that proved *useless* is
        recorded with ``success=False`` — failed retrievals do **not**
        count as presentations, do not bump ``access_count``, and
        additionally feed retrieval-aware forgetting and metacognition.
        Exactly one history row is written per outcome (``touch`` already
        persists the row for successful retrievals). Returns the number
        of records written.
        """
        if success:
            self.mark_retrieved(list(exp_ids))
            return len(exp_ids)
        n = 0
        now = time.time()
        for eid in exp_ids:
            self.store.record_access(eid, ts=now, success=False,
                                     context=context, kind=kind)
            n += 1
        return n

    def retrieval_confidence(self, exp: Experience,
                             success_ratio_hint: Optional[float] = None
                             ) -> float:
        """Evidence-count-aware confidence of one retrieved memory.

        Layer 1 — validation base (trust boundary, identical semantics to
        Phase 1.1): verified=1.0, unverified=0.5, contradicted=0.0.
        Layer 2 — evidence factor: Laplace-smoothed successful-retrieval
        ratio ``(s + 1) / (s + 1 + k_evid)`` over the bounded access
        history (k_evid=2: two independent successful uses reach a 0.6
        factor). Unknown confidence is never inflated: an item that was
        never retrieved starts at 1/3 of its validation base.
        """
        status = exp.validation_status
        base = {"verified": 1.0, "unverified": 0.5, "contradicted": 0.0}.get(
            status, 0.5)
        stats = self.store.access_stats(exp.id)
        s = stats["n_success"] if success_ratio_hint is None else \
            max(0.0, min(1.0, float(success_ratio_hint))) * stats["n"]
        k_evid = 2.0
        factor = (s + 1.0) / (s + 1.0 + k_evid)
        return max(0.0, min(1.0, base * factor))

    def _candidate_pool(self, *, state: Optional[int], context: str,
                        cap: int) -> List[Experience]:
        """Bounded, SQL-prefiltered candidate pool (efficiency contract).

        The union of three bounded probes — exact state key, exact context
        tag, and the most recent transitions — is de-duplicated and capped.
        No full-table scan happens unless the store is smaller than cap.
        """
        seen: Dict[str, Experience] = {}
        probes = []
        if state is not None:
            probes.append(("state_key",
                           self.store.query_experiences(
                               state_key=self.state_key(state, context),
                               kind="transition", limit=cap // 2)))
        if context:
            probes.append(("tag",
                           self.store.query_experiences(
                               tag=f"episodic:{context}", kind="transition",
                               limit=cap // 2)))
        probes.append(("recent",
                       self.store.query_experiences(
                           kind="transition", limit=cap // 4)))
        for _, rows in probes:
            for e in rows:
                if e.id not in seen:
                    seen[e.id] = e
                if len(seen) >= cap:
                    break
            if len(seen) >= cap:
                break
        return list(seen.values())

    def retrieve(self, *, state: Optional[int] = None,
                 action: Optional[int] = None,
                 next_state: Optional[int] = None,
                 reward_sign: Optional[int] = None,
                 done: Optional[bool] = None,
                 context: str = "", k: int = 5,
                 now: Optional[float] = None,
                 record: bool = True,
                 candidate_cap: int = 512
                 ) -> List[Tuple[Experience, float, Dict[str, Any]]]:
        """Intelligent partial-cue retrieval with ACT-R activation.

        Scoring per candidate (all terms nats, see ``activation.py``):
            A_i = B_i + S_i + P_i - M_i + O_i (+ noise, off by default)
        Candidates below the retrieval threshold ``tau`` are dropped.
        Results: [(experience, activation, breakdown)] sorted by
        activation desc (deterministic tie-break: created_at desc, id).

        ``now`` can be injected for fully deterministic benchmarks;
        ``record=True`` marks the returned items as successful retrievals
        (bounded history, feeds forgetting + future base levels).
        """
        cue_fields = sum(v is not None for v in
                         (state, action, reward_sign, done, next_state))
        if cue_fields == 0:
            return []
        t_now = float(now) if now is not None else time.time()
        pool = self._candidate_pool(state=state, context=context,
                                    cap=max(candidate_cap, 64))
        model = self.activation
        scored: List[Tuple[float, float, str, Experience, Dict[str, Any]]] = []
        for exp in pool:
            try:
                pl = json.loads(exp.payload)
            except Exception:
                continue
            matched, total_fields = 0, 0
            if state is not None:
                total_fields += 1
                matched += 1 if pl.get("state") == int(state) else 0
            if action is not None:
                total_fields += 1
                matched += 1 if pl.get("action") == int(action) else 0
            if reward_sign is not None:
                total_fields += 1
                r = pl.get("reward", 0.0)
                ok = ((r > 0) == (reward_sign > 0)
                      and (r == 0) == (reward_sign == 0))
                matched += 1 if ok else 0
            if done is not None:
                total_fields += 1
                matched += 1 if bool(pl.get("done")) == bool(done) else 0
            if next_state is not None:
                total_fields += 1
                matched += 1 if pl.get("next_state") == int(next_state) else 0
            if total_fields == 0:
                continue
            match_ratio = matched / total_fields
            mem_ctx = self.context_of(exp)
            hist = self.store.access_history(exp.id)
            access_times = [ts for ts, ok in hist if ok]
            n = max(1, int(exp.occurrences))
            br = model.score(
                n=n, created_at=exp.created_at, now=t_now,
                access_times=access_times or None,
                cue_context=context, mem_context=mem_ctx,
                match_ratio=match_ratio,
                reward=pl.get("reward"))
            if not model.is_above_threshold(br["activation"]):
                continue
            scored.append((br["activation"], exp.created_at, exp.id, exp, br))
        # Deterministic tie-break (documented): "recency" = newer first
        # (default), or pure id order for ablation arms that must remove
        # every trace of recency influence.
        if getattr(model.cfg, "tiebreak", "recency") == "recency":
            scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        else:
            scored.sort(key=lambda t: (-t[0], t[2]))
        top = scored[:max(0, int(k))]
        out = [(e, a, br) for a, _c, _i, e, br in top]
        self.last_retrieval_breakdown = [
            dict(br, exp_id=e.id) for e, _a, br in out]
        if record and out:
            self.record_retrieval_outcome([e.id for e, _a, _b in out],
                                          success=True, context=context)
        return out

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
