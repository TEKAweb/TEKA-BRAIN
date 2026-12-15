"""موتور حافظهٔ تداعی (Associative Memory Engine) - گراف سبک بدون GPU.

ساختار: گراف جهت‌دار وزن‌دار در SQLite (جدول association)؛ گره‌ها
تجربه‌ها/مفاهیم‌اند و یال‌ها تداعی با وزن [0,1] و پشتیبانی (support).

مکانیسم‌ها (هر یک اندازه‌پذیر):
- هم‌رخدادی: تجربه‌های هم‌زمینه در پنجرهٔ زمانی، یال می‌سازند (تقویت هبیایی)
- شباهت ساختاری: کلید حالت‌های همسایه/مشابه یال «similar» می‌گیرند
- رابطهٔ محرک-پاسخ: زوج (حالت، اکشن→نتیجه) با kind='stimulus-response'
- فعال‌سازی گسترشیابی: نشانهٔ ناقص => گره‌های بذر => انتشار فعال‌سازی
  روی یال‌ها با واپاشی هر گام (بازیابی با نشانهٔ ناقص - فاز ۶ E3)
- الگویابی: زوج‌ها/دنباله‌هایی با support بالای آستانه
- واپاشی: وزن‌های کهنه کم می‌شوند؛ مهار رشد گراف با سقف درجه
- گزارش ضعیف‌ها: یال‌های زیر آستانه = تداعی غیرقابل‌اعتماد

هیچ وکتور-دیتابیسی و هیچ GPU در کار نیست؛ فقط SQL سبک + دیکشنری در حافظه.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.config import AssociationsConfig
from teka_brain.memory.store import Experience, MemoryStore


class AssociationEngine:
    """گراف تداعی با فعال‌سازی گسترشیابی و الگویابی سبک."""

    def __init__(self, store: MemoryStore, cfg: Optional[AssociationsConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or AssociationsConfig()
        self._adj_cache: Dict[str, Dict[str, float]] = {}

    # ---------- ساخت یال ----------
    def associate_co_occurrence(self, exp_ids: List[str]) -> int:
        """هم‌رخدادی در پنجره: هر جفت در پنجرهٔ زمانی، یک یال تقویت‌شده."""
        w = len(exp_ids)
        edges = 0
        for i in range(w):
            for j in range(i + 1, min(i + 1 + self.cfg.co_occurrence_window, w)):
                if exp_ids[i] != exp_ids[j]:
                    self.store.bump_association(exp_ids[i], exp_ids[j], "co-occurrence",
                                                self.cfg.eta, support_delta=1)
                    edges += 1
        self._invalidate(exp_ids)
        return edges

    def associate_similarity(self, id_a: str, id_b: str, similarity: float) -> None:
        """یال شباهت؛ وزن متناسب با شباهت ساختاری [0,1]."""
        if similarity <= 0:
            return
        self.store.bump_association(id_a, id_b, "similar", self.cfg.eta * similarity)
        self._invalidate([id_a, id_b])

    def associate_stimulus_response(self, stimulus: str, response_id: str) -> None:
        """یادگیری رابطهٔ محرک-پاسخ: کلید ساخت‌یافته => تجربهٔ نتیجه."""
        self.store.bump_association(f"stim:{stimulus}", response_id,
                                    "stimulus-response", self.cfg.eta)
        self._invalidate([f"stim:{stimulus}"])

    # ---------- تقویت و تضعیف ----------
    def strengthen(self, src: str, dst: str, kind: str = "co-occurrence",
                   amount: Optional[float] = None) -> None:
        """تقویت هبیایی: w <- w + eta*(1-w) (اشباع در ۱، هرگز فراتر نمی‌رود)."""
        delta = self.cfg.eta if amount is None else amount
        # فرم هبیایی: گام به سقف متناسب با فاصله از سقف
        cur = 0.0
        for a in self.store.get_associations_from(src):
            if a["dst_id"] == dst and a["kind"] == kind:
                cur = a["weight"]
                break
        hebbian = delta * (1.0 - cur)
        self.store.bump_association(src, dst, kind, hebbian)
        self._invalidate([src, dst])

    def weaken(self, src: str, dst: str, kind: str = "co-occurrence") -> None:
        """تضعیف صریح (مثلاً تداعی‌ای که به نتیجهٔ اشتباه رسید)."""
        self.store.bump_association(src, dst, kind, -self.cfg.eta)
        self._invalidate([src, dst])

    def decay_cycle(self) -> int:
        """یک چرخهٔ نگهداشت: همهٔ یال‌ها واپاشی می‌شوند؛ ضعیف‌ها گزارش می‌شوند."""
        n = self.store.decay_all_associations(self.cfg.decay_rate)
        self._adj_cache.clear()
        return n

    def weak_associations(self, limit: int = 100) -> List[Dict[str, Any]]:
        """تداعی‌های ضعیف/غیرقابل‌اعتماد: زیر min_weight یا پشتیبانی تک‌موردی."""
        all_assocs = self.store.get_all_associations(limit=100000)
        weak = [a for a in all_assocs
                if a["weight"] < self.cfg.min_weight or a["support"] < 2]
        weak.sort(key=lambda a: a["weight"])
        return weak[:limit]

    def prune(self) -> int:
        n = self.store.prune_weak_associations(self.cfg.prune_weight)
        self._adj_cache.clear()
        return n

    def enforce_max_degree(self) -> int:
        """مهار رشد گراف: یال‌های ضعیف‌تر هر گرهٔ پر-درجه حذف نرم می‌شوند."""
        removed = 0
        by_node: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in self.store.get_all_associations(limit=1000000):
            by_node[a["src_id"]].append(a)
        for node, edges in by_node.items():
            if len(edges) > self.cfg.max_degree:
                edges.sort(key=lambda a: a["weight"])
                for a in edges[:len(edges) - self.cfg.max_degree]:
                    self.store.delete_association(a["src_id"], a["dst_id"], a["kind"])
                    removed += 1
        self._adj_cache.clear()
        return removed

    # ---------- بازیابی با فعال‌سازی گسترشیابی ----------
    def _neighbors(self, node: str) -> Dict[str, float]:
        if node not in self._adj_cache:
            adj: Dict[str, float] = {}
            for a in self.store.get_associations_from(node):
                adj[a["dst_id"]] = max(adj.get(a["dst_id"], 0.0), a["weight"])
            # یال‌های معکوس هم فعال‌سازی می‌رسانند (گراف مؤثر بی‌جهت برای بازیابی)
            cur = self.store.conn.execute(
                "SELECT src_id, weight FROM association WHERE dst_id=? AND weight>0",
                (node,)).fetchall()
            for r in cur:
                adj[r["src_id"]] = max(adj.get(r["src_id"], 0.0), r["weight"])
            self._adj_cache[node] = adj
        return self._adj_cache[node]

    def _invalidate(self, nodes: List[str]) -> None:
        for n in nodes:
            self._adj_cache.pop(n, None)

    def activate(self, cue: List[Tuple[str, float]], spread: int = 2,
                 k: int = 10, fan_out_decay: Optional[float] = None) -> List[Tuple[str, float]]:
        """فعال‌سازی گسترشیابی از بذرهای نشانه.

        cue: فهرست (شناسهٔ گره، وزن نشانه). خروجی: k گرهٔ برتر با انرژی.
        پیچیدگی: O(spread × درجه) - سبک و بدون GPU.
        """
        if fan_out_decay is None:
            fan_out_decay = 0.5
        energy: Dict[str, float] = {}
        frontier: Dict[str, float] = {}
        for node, w in cue:
            if w > 0:
                energy[node] = max(energy.get(node, 0.0), w)
                frontier[node] = w
        for _ in range(max(0, spread)):
            nxt: Dict[str, float] = {}
            for node, e in frontier.items():
                for nb, w in self._neighbors(node).items():
                    delivered = e * w * fan_out_decay
                    if delivered > 1e-6 and delivered > energy.get(nb, 0.0):
                        energy[nb] = delivered
                        nxt[nb] = delivered
            frontier = nxt
        ranked = sorted(energy.items(), key=lambda t: -t[1])
        seeds = {n for n, _ in cue}
        return [(n, e) for n, e in ranked if n not in seeds][:k]

    def retrieve_with_cue(self, exp_ids_seed: List[str], seed_weights: Optional[List[float]] = None,
                          spread: int = 2, k: int = 10) -> List[Tuple[str, float]]:
        """بازیابی تجربه‌های مرتبط با نشانهٔ ناقص (فهرست شناسه‌های قابل‌اتکا)."""
        if seed_weights is None:
            seed_weights = [1.0] * len(exp_ids_seed)
        cue = list(zip(exp_ids_seed, seed_weights))
        return self.activate(cue, spread=spread, k=k)

    def retrieve_from_state_key(self, state_key: str, spread: int = 2, k: int = 10) -> List[Tuple[str, float]]:
        """بازیابی از کلید حالت: گرهٔ بذر = تجربه‌های آن حالت."""
        rows = self.store.query_experiences(state_key=state_key, limit=20)
        cue = [(e.id, 1.0 - 0.05 * i) for i, e in enumerate(rows)]
        return self.activate(cue, spread=spread, k=k)

    def retrieve_for_state(self, state: int, context: str = "",
                           spread: int = 2, k: int = 10) -> List[Tuple[str, float]]:
        """بازیابی با کلید ساخت‌یافتهٔ درست (ترمیم TEK01.5.1-A2).

        ریشهٔ بی‌اثری (ممیزی فاز ۰): ``retrieve_from_state_key(str(state))``
        کلید خام ``"5"`` را می‌پرسید در حالی‌که تجربه‌ها با
        ``"<context>|s5"`` ذخیره شده‌اند — cue همیشه تهی بود. این متد کلید را
        با همان فرمت ``EpisodicMemory.state_key`` می‌سازد تا گراف موجود
        (که TD-17 آن را پر کرده) واقعاً بازیابی شود.
        """
        key = f"{context}|s{int(state)}"
        rows = self.store.query_experiences(state_key=key, limit=20)
        cue = [(e.id, 1.0 - 0.05 * i) for i, e in enumerate(rows)]
        return self.activate(cue, spread=spread, k=k)

    # ---------- الگویابی ----------
    def frequent_pairs(self, min_support: int = 3, limit: int = 50) -> List[Dict[str, Any]]:
        """الگوهای هم‌رخدادی مکرر: یال‌هایی با support >= آستانه."""
        all_a = self.store.get_all_associations(limit=1000000)
        pat = [a for a in all_a if a["support"] >= int(min_support)]
        pat.sort(key=lambda a: (-a["support"], -a["weight"]))
        return pat[:limit]

    def recurring_sequences(self, symbol_streams: List[List[str]], n: int = 2,
                            min_support: int = 3) -> List[Tuple[Tuple[str, ...], int]]:
        """دنباله‌های تکرارشونده (n-گرم) روی جریان نمادها (فاز ۳.۶ - مشترک با patterns).

        ورودی: چند جریان (مثلاً اکشن‌های هر اپیزود)؛ خروجی: n-گرم‌های پرتکرار.
        """
        counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        for stream in symbol_streams:
            for i in range(len(stream) - n + 1):
                counts[tuple(stream[i:i + n])] += 1
        out = [(seq, c) for seq, c in counts.items() if c >= min_support]
        out.sort(key=lambda t: -t[1])
        return out

    # ---------- آمار ----------
    def stats(self) -> Dict[str, Any]:
        all_a = self.store.get_all_associations(limit=1000000)
        kinds: Dict[str, int] = defaultdict(int)
        for a in all_a:
            kinds[a["kind"]] += 1
        return {
            "edges": len(all_a),
            "by_kind": dict(kinds),
            "weak": len(self.weak_associations(limit=100000)),
            "mean_weight": (sum(a["weight"] for a in all_a) / len(all_a)) if all_a else 0.0,
        }
