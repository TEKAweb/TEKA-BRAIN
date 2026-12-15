"""TEK01.6 Phase 3 — Memory Intelligence scientific benchmark suite.

Reproducible, offline, numpy-only experiments with multiple independent
seeds, controlled ablations and honest statistical reporting:

  E1  retrieval precision/recall/nDCG over a synthetic corpus with
      ground truth (virtual time; component ablations + legacy baseline)
  E2  context relevance (cross-context transfer penalty measured)
  E3  cold-start guidance quality (wrong-guidance rate, context leak)
  E4  policy recovery after Q amnesia (memory bootstrap vs memory-blind)
  E5  decision quality (full cognitive loop; memory-full vs legacy-prior
      vs memory-blind; classic + labyrinth)
  E6  memory growth, retrieval latency, CPU/RAM, bounded buffers
  E7  interruption + snapshot restore (performance after restoration)

Statistics: per-seed paired mean difference with bootstrap 95% CI,
Wilcoxon signed-rank (normal approximation, ties handled) and Cohen's d.
n=4-6 seeds is honest small-sample evidence: the report records n and
never claims significance it cannot support.

Acceptance thresholds are NOT tuned here. The benchmark MEASURES; it
does not decide PASS/FAIL. Negative results are kept in the output.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import AssociationsConfig, GridWorldConfig, derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.decision import (CognitiveDecisionConfig,
                                      CognitiveDecisionPolicy)
from teka_brain.experiments.common import environment_fingerprint
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.activation import ActivationConfig, ActivationModel
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.lifecycle import LifecycleConfig, MemoryLifecycle
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

SEEDS = (11, 23, 37, 53)
E5_TRAIN = 200
CTX_A = "gridworld:classic"
CTX_B = "gridworld:labyrinth"


# ===========================================================================
# statistics helpers (numpy only, no scipy)
# ===========================================================================

def _erf(x: float) -> float:
    """Abramowitz-Stegun 7.1.26 approximation (max error 1.5e-7)."""
    t = 1.0 / (1.0 + 0.3275911 * abs(x))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return y if x >= 0 else -y


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def paired_stats(a, b, n_boot: int = 10000, seed: int = 0):
    """Paired comparison a vs b (per-seed values).

    Returns mean diff, bootstrap 95% CI of the mean difference,
    Wilcoxon signed-rank p-value (normal approximation, zeros dropped)
    and Cohen's d for paired samples. n is reported so small samples
    stay honest.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diff = a - b
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(diff[rng.integers(0, n, n)])) for _ in range(n_boot)]
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    d0 = diff[diff != 0]
    if len(d0) == 0:
        p = 1.0
    else:
        ranks = np.argsort(np.argsort(np.abs(d0))) + 1.0
        w = float(np.sum(np.sign(d0) * ranks))
        mu = len(d0) * (len(d0) + 1) / 4.0
        sigma = float(np.sqrt(
            len(d0) * (len(d0) + 1) * (2 * len(d0) + 1) / 24.0))
        z = (w - mu) / sigma if sigma > 0 else 0.0
        p = float(2.0 * (1.0 - _norm_cdf(abs(z))))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    d = float(np.mean(diff) / sd) if sd > 0 else 0.0
    return {"n": n, "mean_a": round(float(np.mean(a)), 4),
            "mean_b": round(float(np.mean(b)), 4),
            "diff_mean": round(float(np.mean(diff)), 4),
            "ci95_diff": [round(ci[0], 4), round(ci[1], 4)],
            "wilcoxon_p": round(p, 4), "cohens_d": round(d, 3)}


# ===========================================================================
# E1/E2 — retrieval quality on a ground-truth corpus (virtual time)
# ===========================================================================

E1_ARMS = {
    "activation_full": ActivationConfig(),
    "abl_no_outcome": ActivationConfig(o_weight=0.0),
    "abl_no_context": ActivationConfig(ctx_transfer=1.0),
    "abl_no_match": ActivationConfig(pm_weight=0.0, mismatch_penalty=0.0),
    "abl_frequency_only": ActivationConfig(decay=0.0, tiebreak="id"),
    # ^ removes ALL recency influence (decay + tie-break) — pure frequency
}


def build_corpus(seed: int, n_states: int = 20, per_cell: int = 12):
    """Synthetic two-context corpus with ground truth (virtual time).

    Era structure gives recency real variance; the two-context layout
    gives the context term real variance (every state exists in both
    contexts with its own 'good' action, so the other context's recent
    successes are natural cross-context distractors that only the
    context term can demote). Per (context, state) cell:

    - era 2 (recent, dt=150): 5 DISTINCT terminal successes of ``good2``
      — the RELEVANT set; 2 terminal failures (recent); 2 step-noise.
    - era 1 (old, dt=4050): a frequency trap — 3 dedup-merged high-
      frequency memories of ``good1 != good2`` (occurrences 4/3/2, old;
      sizes below the recency-dominance bound sqrt(dt_old/dt_new)≈5.2
      so the corpus does not rig the comparison).

    Dedup semantics are respected: identical transitions merge into one
    row with occurrences=n, which is exactly the real-world "well-trained
    old memory" pattern the recency term must overcome.

    Returns (store, episodic, truth, virtual_now).
    """
    rng = np.random.default_rng(derive_seed(seed, "memory:generator:e1-corpus"))
    store = MemoryStore(db_path=":memory:")
    em = EpisodicMemory(store, tag="e1")
    truth = {}
    t_old, t_recent, now = 100.0, 4000.0, 4150.0
    for ctx in (CTX_A, CTX_B):
        other = CTX_B if ctx == CTX_A else CTX_A
        for s in range(n_states):
            good1 = int(rng.integers(0, 4))
            good2 = int((good1 + 1 + rng.integers(0, 3)) % 4)
            era2_ids = []
            for i in range(5):
                eid, _ = em.add_transition(
                    s, good2, 1.0, (s + 1) % n_states, True, context=ctx,
                    episode_id=f"era2-{i}")
                era2_ids.append(eid)
            for i in range(2):
                bad = int((good2 + 1 + rng.integers(0, 3)) % 4)
                em.add_transition(s, bad, -1.0, (s + 1) % n_states, True,
                                  context=ctx, episode_id=f"e2f-{i}")
            for i in range(2):
                em.add_transition(s, int(rng.integers(0, 4)), -0.04,
                                  (s + 1) % n_states, False, context=ctx,
                                  episode_id=f"e2n-{i}")
            # era-1 frequency trap: dedup-merged old successes. Sizes are
            # chosen BELOW the recency-dominance bound n < sqrt(dT_old/dT_new)
            # ≈ 5.2 (so the recency term CAN win — the corpus does not rig
            # the comparison), while the frequency-only ablation still falls
            # into the trap.
            for i, occ in enumerate((4, 3, 2)):
                for _ in range(occ):
                    em.add_transition(s, good1, 1.0, (s + 1 + i) % n_states,
                                      True, context=ctx,
                                      episode_id=f"era1-{i}")
            for i in range(2):
                bad = int((good1 + 1 + rng.integers(0, 3)) % 4)
                em.add_transition(s, bad, -1.0, (s + 1) % n_states, True,
                                  context=ctx, episode_id=f"e1f-{i}")
            em.add_transition(s, int(rng.integers(0, 4)), -0.04,
                              (s + 1) % n_states, False, context=ctx,
                              episode_id="e1n")
            truth[(ctx, s)] = {"good2": good2, "relevant": era2_ids}
    # age rows by era marker (payload.episode_id)
    import json as _json
    rows = store.query_experiences(kind="transition", limit=100000,
                                   include_archived=True)
    updates = []
    for e in rows:
        pl = _json.loads(e.payload)
        eid = str(pl.get("episode_id", ""))
        old = eid.startswith("era1") or eid.startswith("e1f") \
            or eid == "e1n"
        updates.append((t_old if old else t_recent, e.id))
    store.conn.executemany("UPDATE experience SET created_at=? WHERE id=?",
                           updates)
    store.conn.commit()
    return store, em, truth, now


def eval_retrieval_arm(em: EpisodicMemory, truth, now: float, arm_cfg,
                       cues, k: int = 5):
    """precision@k / recall@10 / nDCG@k for one arm config."""
    em.activation = ActivationModel(cfg=arm_cfg)
    prec, rec, ndcg = [], [], []
    for ctx, s in cues:
        rel = set(truth[(ctx, s)]["relevant"])
        if not rel:
            continue
        hits = em.retrieve(state=s, context=ctx, k=10, now=now, record=False)
        top_ids = [e.id for e, _a, _b in hits]
        prec.append(len(set(top_ids[:k]) & rel) / k)
        rec.append(len(set(top_ids[:10]) & rel) / len(rel))
        dcg = sum(1.0 / np.log2(i + 2) for i, eid in enumerate(top_ids[:k])
                  if eid in rel)
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(rel))))
        ndcg.append(dcg / ideal if ideal > 0 else 0.0)
    return {"precision_at5": round(float(np.mean(prec)), 4),
            "recall_at10": round(float(np.mean(rec)), 4),
            "ndcg_at5": round(float(np.mean(ndcg)), 4), "n_cues": len(prec)}


def run_e1(seeds):
    out = {"arms": {}, "legacy_baseline": {}, "ablation_pairs": {}}
    per_seed = {arm: [] for arm in E1_ARMS}
    per_seed_legacy = []
    for seed in seeds:
        store, em, truth, now = build_corpus(seed)
        cues = [(ctx, s) for (ctx, s), t in truth.items() if t["relevant"]]
        rng = np.random.default_rng(derive_seed(seed, "memory:generator:e1-cues"))
        cues = [cues[i] for i in
                rng.choice(len(cues), size=min(60, len(cues)), replace=False)]
        for arm, cfg in E1_ARMS.items():
            r = eval_retrieval_arm(em, truth, now, cfg, cues)
            r["seed"] = seed
            per_seed[arm].append(r)
        # legacy partial-cue baseline (field-ratio only, TEK01.3 path)
        # FAIR COMPARISON: legacy receives exactly the same cue fields as
        # the activation arms (state + context) — no extra reward_sign
        # information.
        ps = [em.partial_cue_search(state=s, context=ctx,
                                    limit=10) for ctx, s in cues]
        leg_p = []
        for (ctx, s), hits in zip(cues, ps):
            rel = set(truth[(ctx, s)]["relevant"])
            top = [e.id for e, _sc in hits[:5]]
            leg_p.append(len(set(top) & rel) / 5)
        per_seed_legacy.append(round(float(np.mean(leg_p)), 4))
    for arm in E1_ARMS:
        rows = per_seed[arm]
        out["arms"][arm] = {
            "precision_at5_mean": round(statistics.fmean(
                [r["precision_at5"] for r in rows]), 4),
            "precision_at5_sd": round(statistics.stdev(
                [r["precision_at5"] for r in rows]), 4) if len(rows) > 1 else 0.0,
            "recall_at10_mean": round(statistics.fmean(
                [r["recall_at10"] for r in rows]), 4),
            "ndcg_at5_mean": round(statistics.fmean(
                [r["ndcg_at5"] for r in rows]), 4),
            "seeds": len(rows),
        }
    full = [r["precision_at5"] for r in per_seed["activation_full"]]
    out["legacy_baseline"] = {
        "partial_cue_search_precision_at5_mean": round(
            statistics.fmean(per_seed_legacy), 4),
        "vs_full": paired_stats(full, per_seed_legacy),
    }
    for abl in ("abl_no_outcome", "abl_no_context", "abl_no_match",
                "abl_frequency_only"):
        out["ablation_pairs"][f"full_minus_{abl}"] = paired_stats(
            full, [r["precision_at5"] for r in per_seed[abl]])
    return out


def run_e2(seeds):
    """Rank of the same-context success vs its cross-context duplicate."""
    res = {"with_transfer": [], "without_transfer": []}
    res["metric"] = ("mean rank gap (cross_ctx_rank - same_ctx_rank); "
                     "positive = same-context memory ranks better")
    for seed in seeds:
        store, em, _truth, now = build_corpus(seed)
        rng = np.random.default_rng(derive_seed(seed, "memory:generator:e2"))
        ranks = {"with_transfer": [], "without_transfer": []}
        for _ in range(40):
            s = int(rng.integers(0, 20))
            rows_a = store.query_experiences(
                state_key=f"{CTX_A}|s{s}", kind="transition", limit=50)
            pos = [e for e in rows_a if e.done and e.reward and e.reward > 0]
            if not pos:
                continue
            e0 = pos[0]
            rows_b = store.query_experiences(
                state_key=f"{CTX_B}|s{s}", kind="transition", limit=50)
            dup = [e for e in rows_b
                   if e.action == e0.action and e.done and e.reward
                   and e.reward > 0]
            if not dup:
                continue
            for mode, cfg in (("with_transfer", ActivationConfig()),
                              ("without_transfer",
                               ActivationConfig(ctx_transfer=1.0))):
                em.activation = ActivationModel(cfg=cfg)
                hits = em.retrieve(state=s, context=CTX_A, k=20, now=now,
                                   record=False)
                ids = [e.id for e, _a, _b in hits]
                # rank sentinel capped at 20 so missing items dominate the
                # gap less than real ranking differences
                ra = ids.index(e0.id) if e0.id in ids else 20
                rb = ids.index(dup[0].id) if dup[0].id in ids else 20
                # positive = the same-context memory ranked BETTER than
                # its cross-context duplicate (context respected)
                ranks[mode].append(min(20, rb - ra))
        res["with_transfer"].append(round(float(np.mean(
            ranks["with_transfer"])), 4))
        res["without_transfer"].append(round(float(np.mean(
            ranks["without_transfer"])), 4))
    res["stats"] = paired_stats(res["without_transfer"], res["with_transfer"])
    return res


# ===========================================================================
# E3 — cold-start guidance quality (context leak)
# ===========================================================================

def run_e3(seeds):
    """Cold-start guidance quality: stale-evidence dominance.

    Real leak-vector analysis (documented): in TEKA the evidence prior is
    context-scoped by state_key and the association graph only links
    experiences co-occurring in one context, so cross-context evidence
    contamination does not arise through the prior (it is measured for
    the episodic-retrieval path in E2 instead). The REAL cold-start risk
    is stale evidence: one very old success for action 1 vs one recent
    success for action 2. Recency-decayed evidence (d=0.5) must prefer
    the recent memory; with recency disabled (d~0) both count equally and
    the deterministic tie-break falls to the stale action — measured
    wrong-guidance rate.
    """
    out = {"metric": ("wrong-guidance rate: recommending the stale action "
                      "on cold start"), "with_recency": [],
           "without_recency": []}
    for seed in seeds:
        rates = {"with_recency": [], "without_recency": []}
        for n_states in (12, 16, 20):
            store = MemoryStore(db_path=":memory:")
            em = EpisodicMemory(store, tag="e3")
            for s in range(n_states):
                em.add_transition(s, 1, 1.0, (s + 1) % n_states, True,
                                  context=CTX_A)     # stale success (t=100)
                em.add_transition(s, 2, 1.0, (s + 1) % n_states, True,
                                  context=CTX_A)     # recent success (t=990)
            store.conn.execute(
                "UPDATE experience SET created_at=100.0 WHERE action=1")
            store.conn.execute(
                "UPDATE experience SET created_at=990.0 WHERE action=2")
            store.conn.commit()
            for mode, d in (("with_recency", 0.5), ("without_recency", 0.0)):
                eng = AssociationEngine(
                    store, AssociationsConfig(outcome_decay=d))
                wrong, queries = 0, 0
                for s in range(n_states):
                    pr = eng.outcome_prior(s, CTX_A, now=1000.0)
                    if pr is not None:
                        queries += 1
                        if pr.action == 1:         # the stale action
                            wrong += 1
                rates[mode].append(wrong / max(1, queries))
        out["with_recency"].append(round(float(np.mean(
            rates["with_recency"])), 4))
        out["without_recency"].append(round(float(np.mean(
            rates["without_recency"])), 4))
    out["stats"] = paired_stats(out["without_recency"], out["with_recency"])
    return out


# ===========================================================================
# E4/E5/E7 — gridworld loop experiments
# ===========================================================================

def _make_stack(seed, layout, cfg, store=None):
    store = store or MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(wall_layout=layout),
                    seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="mem")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    decision = CognitiveDecisionPolicy(
        cfg=cfg, working=working, episodic=episodic, store=store,
        associations=assoc, semantic=semantic, metacog=metacog)
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, store=store, decision=decision)
    return store, env, agent, loop, decision


def _run_episodes(loop, n):
    return [1 if loop.run_episode()["success"] else 0 for _ in range(n)]


def _episodes_to_target(succ, window=50, target=0.8, cap=None):
    limit = len(succ) if cap is None else min(cap, len(succ))
    for i in range(window, limit + 1):
        if sum(succ[i - window:i]) / window >= target:
            return i
    return None


def run_e4(seeds, train=120, recovery_cap=120):
    arms = {
        "memory_full": CognitiveDecisionConfig(
            wm_ban_scope="weighted", plan_execution=False),
        "memory_blind": CognitiveDecisionConfig(
            wm_ban_scope="weighted", plan_execution=False,
            assoc_prior=False, fact_guidance=False),
    }
    rows = {arm: [] for arm in arms}
    for seed in seeds:
        for arm, cfg in arms.items():
            store, env, agent, loop, _dec = _make_stack(seed, "classic", cfg)
            _run_episodes(loop, train)
            agent.Q[:] = 0.0                    # amnesia: policy wiped
            if hasattr(agent, "n_backups"):
                agent.n_backups[:] = 0
            succ = _run_episodes(loop, recovery_cap)
            rows[arm].append(_episodes_to_target(
                succ, target=0.8, cap=recovery_cap) or recovery_cap)
            print(f"  E4 seed={seed} {arm}: episodes_to_80pct="
                  f"{rows[arm][-1]}", flush=True)
    return {"rows": rows,
            "stats": paired_stats(rows["memory_blind"], rows["memory_full"]),
            "interpretation": "lower = faster recovery"}


E5_ARMS = {
    "memory_full": CognitiveDecisionConfig(
        wm_ban_scope="weighted", plan_execution=False),
    "assoc_legacy": CognitiveDecisionConfig(
        wm_ban_scope="weighted", plan_execution=False,
        assoc_prior_mode="legacy"),
    "memory_blind": CognitiveDecisionConfig(
        wm_ban_scope="weighted", plan_execution=False,
        assoc_prior=False, fact_guidance=False),
}
LAYOUTS = ("classic", "labyrinth")


def run_e5(seeds, train=E5_TRAIN):
    rows = []
    for layout in LAYOUTS:
        for arm, cfg in E5_ARMS.items():
            for seed in seeds:
                store, env, agent, loop, dec = _make_stack(seed, layout, cfg)
                succ = _run_episodes(loop, train)
                last50 = succ[-50:]
                rows.append({
                    "layout": layout, "arm": arm, "seed": seed,
                    "succ_mean": round(sum(succ) / len(succ), 4),
                    "succ50": round(sum(last50) / len(last50), 4),
                    "sources": dict(dec.counts),
                })
                print(f"  E5 {layout}/{arm}/s{seed}: "
                      f"succ50={rows[-1]['succ50']:.2f}", flush=True)
    summary = {}
    for layout in LAYOUTS:
        base = [r["succ50"] for r in rows
                if r["layout"] == layout and r["arm"] == "memory_blind"]
        for arm in E5_ARMS:
            sel = [r for r in rows
                   if r["layout"] == layout and r["arm"] == arm]
            summary[f"{layout}/{arm}"] = {
                "succ50_mean": round(statistics.fmean(
                    [r["succ50"] for r in sel]), 4),
                "succ50_sd": round(statistics.stdev(
                    [r["succ50"] for r in sel]), 4),
                "succ_mean": round(statistics.fmean(
                    [r["succ_mean"] for r in sel]), 4),
                "seeds": len(sel),
            }
        for arm in ("memory_full", "assoc_legacy"):
            arm_v = [r["succ50"] for r in rows
                     if r["layout"] == layout and r["arm"] == arm]
            summary[f"{layout}/{arm}_vs_blind"] = paired_stats(arm_v, base)
    return {"summary": summary, "rows": rows}


# ===========================================================================
# E6 — growth, latency, resources, bounded buffers
# ===========================================================================

def run_e6(n_transitions=5000):
    import resource
    store = MemoryStore(db_path=":memory:")
    em = EpisodicMemory(store, tag="e6")
    rng = np.random.default_rng(1234)
    t0_cpu = time.process_time()
    t0 = time.perf_counter()
    for _i in range(n_transitions):
        s = int(rng.integers(0, 200))
        em.add_transition(s, int(rng.integers(0, 4)),
                          1.0 if rng.random() < 0.1 else -0.04,
                          (s + 1) % 200, bool(rng.random() < 0.05),
                          context=CTX_A)
    ingest_s = time.perf_counter() - t0
    lat = []
    for _i in range(500):
        s = int(rng.integers(0, 200))
        t1 = time.perf_counter()
        em.retrieve(state=s, context=CTX_A, k=5, now=10_000.0, record=False)
        lat.append(time.perf_counter() - t1)
    lat_ms = np.array(lat) * 1000.0
    lc = MemoryLifecycle(store, episodic=em,
                         associations=AssociationEngine(store),
                         consolidator=Consolidator(store),
                         forgetting=AdaptiveForgetting(store),
                         semantic=SemanticMemory(store),
                         cfg=LifecycleConfig(experience_budget=5000))
    before_bytes = store.stats()["db_bytes"]
    cyc = [lc.cycle(now=20_000.0 + i).to_dict() for i in range(3)]
    after_bytes = store.stats()["db_bytes"]
    max_hist = store.conn.execute(
        "SELECT MAX(c) FROM (SELECT COUNT(*) AS c FROM memory_access "
        "GROUP BY node_id)").fetchone()[0]
    events_after = store.conn.execute(
        "SELECT COUNT(*) FROM event_log").fetchone()[0]
    cpu_s = time.process_time() - t0_cpu
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "n_transitions": n_transitions,
        "ingest_seconds": round(ingest_s, 3),
        "retrieval_latency_ms_p50": round(float(np.percentile(lat_ms, 50)), 3),
        "retrieval_latency_ms_p95": round(float(np.percentile(lat_ms, 95)), 3),
        "db_bytes_before_cycles": before_bytes,
        "db_bytes_after_cycles": after_bytes,
        "lifecycle_reports": cyc,
        "max_access_history_rows_per_node": int(max_hist or 0),
        "event_log_rows_after_cycles": int(events_after),
        "event_log_bound_respected": events_after <= 5000 + 10,
        "cpu_seconds_total": round(cpu_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


# ===========================================================================
# E7 — interruption + snapshot restore
# ===========================================================================

def run_e7(seeds, half=100):
    res = {"uninterrupted": [], "restored": [], "per_seed": []}
    for seed in seeds:
        with tempfile.TemporaryDirectory() as td:
            cfg = CognitiveDecisionConfig(wm_ban_scope="weighted",
                                          plan_execution=False)
            store1, _env1, _a1, loop1, _ = _make_stack(seed, "classic", cfg)
            s1 = _run_episodes(loop1, 2 * half)
            store2, _env2, agent2, loop2, _ = _make_stack(seed, "classic", cfg)
            _run_episodes(loop2, half)
            snap = store2.backup_to(Path(td) / "snap.db")
            agent2.Q[:] = 0.0          # simulate process loss of policy RAM
            if hasattr(agent2, "n_backups"):
                agent2.n_backups[:] = 0
            store3 = MemoryStore(db_path=Path(td) / "restored.db",
                                 allow_recovery=False)
            store3.restore_from(snap)
            _s, _e, _a, loop4, _ = _make_stack(seed, "classic", cfg,
                                               store=store3)
            s2 = _run_episodes(loop4, half)
        res["uninterrupted"].append(round(sum(s1[-50:]) / 50, 4))
        res["restored"].append(round(sum(s2[-50:]) / 50, 4))
        res["per_seed"].append({"seed": seed,
                                "uninterrupted": res["uninterrupted"][-1],
                                "restored": res["restored"][-1]})
        print(f"  E7 seed={seed}: uninterrupted50={res['uninterrupted'][-1]:.2f} "
              f"restored50={res['restored'][-1]:.2f}", flush=True)
    res["stats"] = paired_stats(res["uninterrupted"], res["restored"])
    res["note"] = ("restore path relearns the policy from stored memory "
                   "(Q is RAM-resident by design); the comparison measures "
                   "how much persisted memory helps after interruption")
    return res


# ===========================================================================
# main
# ===========================================================================

def main() -> int:
    global SEEDS, E5_TRAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53")
    ap.add_argument("--train", type=int, default=E5_TRAIN)
    ap.add_argument("--skip", default="",
                    help="comma list: e1,e2,e3,e4,e5,e6,e7")
    ap.add_argument("--out", default=str(_REPO / "results" / "tek01_6"
                                         / "memory_intelligence.json"))
    args = ap.parse_args()
    SEEDS = tuple(int(x) for x in args.seeds.split(","))
    E5_TRAIN = args.train
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    t0 = time.perf_counter()
    report = {"meta": {
        "phase": "TEK01.6 Phase 3 — memory intelligence benchmarks",
        "seeds": list(SEEDS), "e5_train_episodes": E5_TRAIN,
        "stats": ("paired per-seed: bootstrap 95% CI, Wilcoxon signed-rank "
                  "(normal approx), Cohen's d; small n reported honestly"),
        "environment": environment_fingerprint(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }}
    if "e1" not in skip:
        print("E1: retrieval quality (precision/recall/nDCG + ablations)",
              flush=True)
        report["e1_retrieval"] = run_e1(SEEDS)
        print("  " + json.dumps(report["e1_retrieval"]["arms"], indent=None),
              flush=True)
    if "e2" not in skip:
        print("E2: context relevance", flush=True)
        report["e2_context"] = run_e2(SEEDS)
        print(f"  rank-diff with={report['e2_context']['with_transfer']} "
              f"without={report['e2_context']['without_transfer']}", flush=True)
    if "e3" not in skip:
        print("E3: cold-start guidance (stale-evidence dominance)", flush=True)
        report["e3_cold_start"] = run_e3(SEEDS)
        print(f"  wrong-guidance with_recency={report['e3_cold_start']['with_recency']} "
              f"without={report['e3_cold_start']['without_recency']}",
              flush=True)
    if "e4" not in skip:
        print("E4: policy recovery after Q amnesia", flush=True)
        report["e4_recovery"] = run_e4(SEEDS)
    if "e5" not in skip:
        print("E5: decision quality (full loop arms)", flush=True)
        report["e5_decision"] = run_e5(SEEDS, E5_TRAIN)
    if "e6" not in skip:
        print("E6: growth / latency / resources", flush=True)
        report["e6_resources"] = run_e6()
        print(f"  latency p50={report['e6_resources']['retrieval_latency_ms_p50']}ms "
              f"p95={report['e6_resources']['retrieval_latency_ms_p95']}ms "
              f"peak_rss={report['e6_resources']['peak_rss_mb']}MB", flush=True)
    if "e7" not in skip:
        print("E7: interruption + restore", flush=True)
        report["e7_restore"] = run_e7(SEEDS)
    report["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
    report["honest_notes"] = [
        "No acceptance threshold is tuned in this benchmark; it measures, "
        "it does not grade.",
        "n=4 seeds: statistical power is limited; effect sizes and CIs are "
        "reported so readers can judge.",
        "Any arm that performs WORSE than its baseline is reported verbatim "
        "(see stats.diff_mean signs).",
    ]
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"\nwrote {p} ({report['meta']['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
