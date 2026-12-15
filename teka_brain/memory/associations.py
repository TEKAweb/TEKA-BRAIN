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
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.config import AssociationsConfig
from teka_brain.memory.store import Experience, MemoryStore


@dataclass
class OutcomePrior:
    """TEK01.6 Phase 3.2 — evidence-aware associative prior result.

    Provenance-preserving estimator over recency-decayed positive AND
    negative outcome evidence. ``ess`` is the effective sample size
    (sum of decayed evidence weights); ``confidence`` is the beta
    lower bound used everywhere else in TEKA (one coherent estimator).
    """

    action: int
    p_success: float
    ess: float
    confidence: float
    provenance: List[str] = field(default_factory=list)
    per_action: Dict[str, Dict[str, float]] = field(default_factory=dict)
    gate: str = "ok"                      # ok | insufficient_evidence

    def to_dict(self) -> Dict[str, Any]:
        return {"action": int(self.action),
                "p_success": round(self.p_success, 4),
                "ess": round(self.ess, 4),
                "confidence": round(self.confidence, 4),
                "provenance": list(self.provenance[:8]),
                "per_action": {k: {kk: round(vv, 4) for kk, vv in v.items()}
                               for k, v in self.per_action.items()},
                "gate": self.gate}


def _beta_lower_bound_w(successes_w: float, trials_w: float,
                        prior_a: float, prior_b: float) -> float:
    """Beta lower bound on weighted evidence (continuous generalization
    of Consolidator._beta_lower_bound: successes/trials may be fractional
    recency-decayed weights). Same conservative penalty shape."""
    a = prior_a + max(0.0, successes_w)
    b = prior_b + max(0.0, trials_w - successes_w)
    n = a + b
    mean = a / n
    var = a * b / (n * n * (n + 1.0))
    return max(0.0, min(1.0, mean - math.sqrt(var)))


class AssociationEngine:
    """گراف تداعی با فعال‌سازی گسترشیابی و الگویابی سبک.

    TEK01.6 Phase 3.2 adds: evidence-aware outcome prior with effective
    sample size and provenance; context-aware spreading activation;
    reliability/contradiction discounts; association retrieval history;
    bounded graph maintenance (decay+prune+degree+edge budget).
    """

    def __init__(self, store: MemoryStore, cfg: Optional[AssociationsConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or AssociationsConfig()
        self._adj_cache: Dict[str, Dict[str, float]] = {}
        self._ctx_cache: Dict[str, str] = {}
        self._contradicted_cache: Optional[set] = None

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

    def _node_context(self, node: str) -> str:
        """Resolve the context of a graph node (experience id or stim:*).

        Bounded: results are cached per node id; unknown nodes resolve to
        '' (wildcard — no penalty, matching the activation model).
        """
        if node in self._ctx_cache:
            return self._ctx_cache[node]
        ctx = ""
        if node.startswith("stim:"):
            # stimulus nodes encode "<state_key>:a<action>" — no context tag
            ctx = ""
        else:
            exp = self.store.get_experience(node)
            if exp is not None and exp.tag.startswith("episodic:"):
                ctx = exp.tag[len("episodic:"):]
        self._ctx_cache[node] = ctx
        return ctx

    def _contradicted_nodes(self) -> set:
        """Nodes whose (state, action) outcome evidence is contradictory.

        A node is contradictory when the experiences sharing its
        (context, state, action) show a meaningful minority outcome
        (minority share >= cfg.conflict_margin) — same margin semantics
        as the Consolidator. Result is cached until graph/experience
        writes invalidate it.
        """
        if self._contradicted_cache is not None:
            return self._contradicted_cache
        rows = self.store.conn.execute(
            "SELECT tag, state_key, action, reward, COUNT(*) AS n "
            "FROM experience WHERE kind='transition' AND archived=0 "
            "AND state_key IS NOT NULL GROUP BY tag, state_key, action, "
            "CASE WHEN reward>0 THEN 1 WHEN reward<0 THEN -1 ELSE 0 END"
        ).fetchall()
        # counts[(tag, state_key, action)] = [n_pos, n_neg, n_zero]
        counts: Dict[Tuple[str, Optional[str], Optional[int]], List[int]] = \
            defaultdict(lambda: [0, 0, 0])
        for r in rows:
            idx = 1 if (r["reward"] or 0.0) < 0 else (0 if (r["reward"] or 0.0) > 0 else 2)
            counts[(r["tag"], r["state_key"], r["action"])][idx] += r["n"]
        bad: set = set()
        margin = self.cfg.conflict_margin
        for (tag, sk, _a), (n_pos, n_neg, _n0) in counts.items():
            total = n_pos + n_neg + _n0
            if total == 0 or sk is None:
                continue
            minority = min(n_pos, n_neg)
            if total and minority and (minority / max(1, n_pos + n_neg)) >= margin \
                    and n_pos > 0 and n_neg > 0:
                # flag all member experiences of this (tag, state_key)
                for r2 in self.store.conn.execute(
                        "SELECT id FROM experience WHERE tag=? AND state_key=? "
                        "AND kind='transition' AND archived=0", (tag, sk)).fetchall():
                    bad.add(r2["id"])
        self._contradicted_cache = bad
        return bad

    def _invalidate(self, nodes: List[str]) -> None:
        for n in nodes:
            self._adj_cache.pop(n, None)
            self._ctx_cache.pop(n, None)
        self._contradicted_cache = None

    def activate(self, cue: List[Tuple[str, float]], spread: int = 2,
                 k: int = 10, fan_out_decay: Optional[float] = None,
                 *, cue_context: str = "",
                 context_aware: bool = True
                 ) -> List[Tuple[str, float]]:
        """فعال‌سازی گسترشیابی از بذرهای نشانه.

        cue: فهرست (شناسهٔ گره، وزن نشانه). خروجی: k گرهٔ برتر با انرژی.
        پیچیدگی: O(spread × درجه) - سبک و بدون GPU.

        Phase 3.2 delivery discounts (all multiplicative, bounded [0,1]):
        - edge reliability: unreliable edges (weight < min_weight or
          support < 2) deliver cfg.unreliable_discount of their weight;
        - contradiction: nodes flagged contradictory deliver
          cfg.unreliable_discount (their evidence disagrees with itself);
        - context compatibility (context_aware=True, cue_context!=''):
          cross-context delivery is scaled by cfg.ctx_transfer — the
          same factor family as the episodic activation model.
        """
        if fan_out_decay is None:
            fan_out_decay = 0.5
        cfg = self.cfg
        bad = self._contradicted_nodes() if context_aware else set()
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
                    if context_aware:
                        edge = self._edge_weight(node, nb)
                        if edge is not None and (
                                edge < cfg.min_weight or
                                self._edge_support(node, nb) < 2):
                            delivered *= cfg.unreliable_discount
                        if nb in bad or node in bad:
                            delivered *= cfg.unreliable_discount
                        if cue_context:
                            nb_ctx = self._node_context(nb)
                            if (cue_context and nb_ctx
                                    and cue_context != nb_ctx):
                                delivered *= cfg.ctx_transfer
                    if delivered > 1e-6 and delivered > energy.get(nb, 0.0):
                        energy[nb] = delivered
                        nxt[nb] = delivered
            frontier = nxt
        ranked = sorted(energy.items(), key=lambda t: -t[1])
        seeds = {n for n, _ in cue}
        return [(n, e) for n, e in ranked if n not in seeds][:k]

    def _edge_weight(self, src: str, dst: str) -> Optional[float]:
        for a in self.store.get_associations_from(src):
            if a["dst_id"] == dst:
                return float(a["weight"])
        return None

    def _edge_support(self, src: str, dst: str) -> int:
        for a in self.store.get_associations_from(src):
            if a["dst_id"] == dst:
                return int(a["support"])
        return 0

    def record_retrieval(self, node_ids: List[str], *, context: str = ""
                         ) -> int:
        """Association retrieval history (Phase 3.2 requirement).

        Bounded per-node rows in ``memory_access`` (kind='association').
        Feeds retrieval-aware forgetting and the metacognition digest.
        """
        n = 0
        now = time.time()
        for nid in node_ids:
            self.store.record_access(nid, ts=now, success=True,
                                     context=context, kind="association")
            n += 1
        return n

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

    # ---------- TEK01.6 Phase 3.2: evidence-aware outcome prior ----------
    def outcome_prior(self, state: int, context: str = "", *,
                      now: Optional[float] = None, k: int = 16
                      ) -> Optional[OutcomePrior]:
        """Evidence-aware associative prior for one state (Phase 3.2).

        Replaces the legacy "positive-reward-only" weighting with a
        provenance-preserving estimator over BOTH positive and negative
        outcomes, collected from two bounded evidence pools:

        - seed pool: direct experiences of this exact state (weight 1.0);
        - spreading pool (chained recall, legacy contract): experiences
          linked through the association graph (what happened at
          connected states), weighted by their delivered activation
          energy clamped to [0.1, 1.0] — distant links inform but can
          never dominate direct experience.

        - evidence weight: w_i = (1 + Δt_i)^(-d) with Δt_i = t - t_i
          (bounded shifted power law, same decay family d as the ACT-R
          base level: 1.0 for an observation at t, 0.5 at Δt=3, 0.03 at
          Δt=1000). The +1 shift bounds each observation's weight in
          (0,1] so ESS stays interpretable as a recency-weighted
          observation count and is not unit-fragile,
          multiplied by the Phase-1.1 trust tier of the experience
          (verified=1.0, unverified=cfg.unverified_trust,
          contradicted=0.0 — contradicted evidence can never guide);
        - per action: positive vs negative outcome weight sums;
        - effective sample size: Kish's n_eff = (\u03a3w)^2 / \u03a3(w\u00b2) \u2014 the
          standard ESS of weighted samples; unit-independent (n equal
          observations always give ESS=n regardless of age), while
          recency-skewed evidence honestly reduces ESS;
        - p_success(a) = (pos_a + a0) / (pos_a + neg_a + a0 + b0)
          (beta posterior mean with the shared TEKA prior; evidence
          influence decays relative to the prior as memories age \u2014
          the intended recency behavior);
        - confidence: beta lower bound (continuous, weighted);
        - gate: an action qualifies only if ITS OWN Kish ESS >=
          cfg.min_ess (cold-start safety: no prior until real evidence
          exists; a single dominating observation is insufficient).

        Provenance: contributing experience ids are returned and recorded
        in the bounded association retrieval history.
        """
        cfg = self.cfg
        t_now = float(now) if now is not None else time.time()
        key = f"{context}|s{int(state)}"
        seeds = self.store.query_experiences(state_key=key, kind="transition",
                                             limit=max(k, 8))
        if not seeds:
            return None
        per_action: Dict[int, Dict[str, float]] = defaultdict(
            lambda: {"pos": 0.0, "neg": 0.0, "provenance": 0.0,
                     "w_sum": 0.0, "w_sq": 0.0})
        provenance: List[str] = []
        a0, b0 = cfg.beta_prior

        def _add_evidence(e: Experience, energy_mult: float) -> None:
            if e.action is None:
                return
            trust = {"verified": 1.0}.get(e.validation_status,
                                          cfg.unverified_trust)
            if e.validation_status == "contradicted":
                return                        # مرز اعتماد فاز ۱.۱
            r = float(e.reward) if e.reward is not None else 0.0
            # Outcome classification (documented, environment-agnostic):
            # outcome evidence = RESOLVED outcomes only. A terminal step
            # (done=True) resolves: reward>0 -> success, reward<=0 ->
            # failure. Non-terminal transitions (e.g., GridWorld step
            # costs of -0.04) carry NO outcome information and are
            # excluded — otherwise every living-cost step would be
            # counted as a failure (measured misclassification, Phase 3).
            done = bool(e.done) if e.done is not None else False
            if not done:
                return                        # unresolved: no outcome info
            w = (1.0 + max(0.0, t_now - e.created_at)) ** (-cfg.outcome_decay)
            w *= trust * energy_mult
            # Dedup semantics: identical transitions merge into one row
            # with occurrences=n — that is n independent observations of
            # the same outcome, i.e. weight n*w with squared mass n*w^2
            # (this keeps Kish ESS = n for n identical observations).
            n_i = max(1, int(e.occurrences))
            bucket = per_action[int(e.action)]
            bucket["w_sum"] += n_i * w
            bucket["w_sq"] += n_i * w * w
            if r > 0:
                bucket["pos"] += n_i * w
            else:
                bucket["neg"] += n_i * w
            bucket["provenance"] += n_i
            provenance.append(e.id)
        # Seed evidence: direct experience of this exact state.
        for e in seeds:
            _add_evidence(e, 1.0)
        # Spreading evidence (chained recall, legacy-contract preserved):
        # experiences linked through the association graph (what happened
        # at connected states) also carry outcome evidence, weighted by
        # their bounded delivered activation energy in [0.1, 1.0] so
        # distant links inform but cannot dominate direct experience.
        try:
            spread_hits = self.activate([(e.id, 1.0) for e in seeds],
                                        spread=2, k=12,
                                        cue_context=context)
        except Exception:  # noqa: BLE001 - گراف ناموجود: فقط شواهد مستقیم
            spread_hits = []
        seen_ids = {e.id for e in seeds}
        for node, energy in spread_hits:
            if node in seen_ids:
                continue
            e = self.store.get_experience(node)
            if e is None:
                continue
            seen_ids.add(node)
            _add_evidence(e, max(0.1, min(1.0, float(energy))))
        if not per_action:
            return None
        stats: Dict[str, Dict[str, float]] = {}
        best_a, best_p = None, -1.0
        best_ess = 0.0
        for a in sorted(per_action.keys()):
            pos, neg = per_action[a]["pos"], per_action[a]["neg"]
            wsum, wsum2 = per_action[a]["w_sum"], per_action[a]["w_sq"]
            # Kish effective sample size (unit-independent):
            ess = (wsum * wsum / wsum2) if wsum2 > 0 else 0.0
            p = (pos + a0) / (pos + neg + a0 + b0)
            stats[str(a)] = {"pos_w": pos, "neg_w": neg, "ess": ess,
                             "p_success": p}
            # Selection rule (documented): an action qualifies only with
            # its OWN effective sample size >= min_ess; among qualified
            # actions the highest posterior mean wins; ties break to the
            # lower action index (deterministic).
            if ess >= cfg.min_ess and p > best_p:
                best_a, best_p, best_ess = a, p, ess
        if best_a is None:
            return None                       # cold-start gate
        # Recommendation rule (documented): the prior recommends an action
        # only when its posterior exceeds the beta prior's neutral point
        # (p=0.5 = "no evidence of better than chance"). Evidence that an
        # action mostly fails is NOT a recommendation — it must surface
        # through the explicit failure-fact path (Phase 1.1), never as a
        # positive prior.
        if best_p < 0.5:
            return None
        conf = _beta_lower_bound_w(stats[str(best_a)]["pos_w"],
                                   best_ess, a0, b0)
        pr = OutcomePrior(action=int(best_a), p_success=float(best_p),
                          ess=float(best_ess), confidence=float(conf),
                          provenance=provenance[:8], per_action=stats,
                          gate="ok")
        self.record_retrieval(pr.provenance, context=context)
        return pr

    # ---------- نگهداشت ساخت‌یافتهٔ گراف ----------
    def enforce_edge_budget(self) -> int:
        """Bounded graph growth: above cfg.edge_budget, weakest edges
        (weight * log(1+support)) are removed first (soft delete)."""
        all_a = self.store.get_all_associations(limit=1000000)
        excess = len(all_a) - int(self.cfg.edge_budget)
        if excess <= 0:
            return 0
        all_a.sort(key=lambda a: a["weight"] * math.log1p(max(0, a["support"])))
        removed = 0
        for a in all_a[:excess]:
            if self.store.delete_association(a["src_id"], a["dst_id"],
                                             a["kind"]):
                removed += 1
        self._adj_cache.clear()
        return removed

    def maintenance_cycle(self, *, decay: bool = True, prune: bool = True,
                          degree: bool = True, budget: bool = True
                          ) -> Dict[str, int]:
        """One bounded maintenance cycle (decay → prune → degree → budget)."""
        report = {"decayed": 0, "pruned": 0, "degree_removed": 0,
                  "budget_removed": 0}
        if decay:
            report["decayed"] = self.decay_cycle()
        if prune:
            report["pruned"] = self.prune()
        if degree:
            report["degree_removed"] = self.enforce_max_degree()
        if budget:
            report["budget_removed"] = self.enforce_edge_budget()
        self.store.record_event("associations", "maintenance_cycle",
                                data=report)
        return report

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
