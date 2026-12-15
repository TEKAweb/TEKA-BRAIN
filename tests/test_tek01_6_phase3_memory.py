"""TEK01.6 Phase 3 — Memory Intelligence test suite.

Every implemented mechanism gets a causal-behavior test (the TEK01.5
audit lesson: a component with no measured traffic is not a component).
Sections mirror the implementation: activation model (3.1), episodic
retrieval + retrieval-success tracking (3.1), associative evidence
prior + spreading discounts + bounded graph (3.2), semantic knowledge
lifecycle (3.3), memory lifecycle orchestrator (3.4), and integration
with the decision policy / arbitration / loop / metacognition (3.5).

Trust invariants from Phase 1.1 are re-tested WITH Phase 3 active:
unverified external knowledge can never control actions through any
memory path.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import AssociationsConfig, derive_seed
from teka_brain.core.arbitration import ArbitrationEngine
from teka_brain.core.cognitive_loop_v2 import CycleContext, IntegratedCognitiveLoop
from teka_brain.core.decision import (CognitiveDecisionConfig,
                                      CognitiveDecisionPolicy)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.activation import (ActivationConfig, ActivationModel,
                                          base_level_from_history,
                                          base_level_optimized, context_factor)
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.lifecycle import MemoryLifecycle, LifecycleConfig
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

CTX = "gridworld:classic"
NOW = 10_000.0


def fresh_store() -> MemoryStore:
    return MemoryStore(db_path=":memory:")


def make_episodic(store: MemoryStore, **kw) -> EpisodicMemory:
    return EpisodicMemory(store, tag="t", **kw)


# ===========================================================================
# 3.1a — Activation model (ACT-R-inspired, independently implemented)
# ===========================================================================

def test_base_level_exact_matches_reference_value():
    # B(t=10) = ln(10^-0.5 + 5^-0.5) — hand-computed reference
    b = base_level_from_history([0.0, 5.0], now=10.0, d=0.5, k=8)
    ref = math.log(10.0 ** -0.5 + 5.0 ** -0.5)
    assert abs(b - ref) < 1e-9


def test_base_level_optimized_matches_reference_value():
    # alpha + ln(n) - d*ln(T): n=4, age=16, d=0.5, alpha=0 -> 0.0
    assert abs(base_level_optimized(4, 16.0, 0.5, 0.0)) < 1e-9


def test_recency_wins_between_equal_frequency_memories():
    m = ActivationModel()
    old = m.score(n=2, created_at=0.0, now=NOW, access_times=[1.0, 2.0],
                  match_ratio=1.0)
    new = m.score(n=2, created_at=0.0, now=NOW, access_times=[NOW - 2, NOW - 1],
                  match_ratio=1.0)
    assert new["activation"] > old["activation"]


def test_frequency_wins_between_same_age_memories():
    m = ActivationModel()
    one = m.score(n=1, created_at=NOW - 10, now=NOW, match_ratio=1.0)
    many = m.score(n=6, created_at=NOW - 10, now=NOW, match_ratio=1.0)
    assert many["activation"] > one["activation"]


def test_retrieval_threshold_drops_weak_candidates():
    m = ActivationModel(ActivationConfig(tau=10.0))   # impossible threshold
    br = m.score(n=1, created_at=0.0, now=NOW, match_ratio=0.2)
    assert not m.is_above_threshold(br["activation"])
    m2 = ActivationModel(ActivationConfig(tau=-50.0))
    assert m2.is_above_threshold(br["activation"])


def test_partial_match_bonus_and_mismatch_penalty_are_opposing_terms():
    m = ActivationModel(ActivationConfig(pm_weight=2.0, mismatch_penalty=1.0))
    p_full, m_full = m.partial_match_terms(1.0)
    p_none, m_none = m.partial_match_terms(0.0)
    assert p_full == 2.0 and m_full == 0.0
    assert p_none == 0.0 and m_none == 1.0
    # additive structure: full match nets +2, complete mismatch nets -1
    assert abs((p_full - m_full) - 2.0) < 1e-12
    assert abs((p_none - m_none) - (-1.0)) < 1e-12


def test_context_factor_semantics():
    assert context_factor("a", "a") == 1.0
    assert context_factor("", "a") == 1.0          # wildcard
    assert context_factor("a", "") == 1.0          # wildcard
    assert context_factor("a", "b") == 0.5         # measured transfer


def test_noise_off_by_default_is_deterministic():
    m = ActivationModel()
    a1 = m.score(n=1, created_at=0.0, now=NOW, match_ratio=1.0)
    a2 = m.score(n=1, created_at=0.0, now=NOW, match_ratio=1.0)
    assert a1["activation"] == a2["activation"] == a1["activation"]
    assert a1["noise"] == 0.0


def test_activation_config_validates_bad_decay():
    with pytest.raises(ValueError):
        ActivationModel(ActivationConfig(decay=5.0))
    with pytest.raises(ValueError):
        ActivationModel(ActivationConfig(history_k=0))


# ===========================================================================
# 3.1b — Episodic intelligent retrieval + retrieval-success tracking
# ===========================================================================

def test_retrieve_ranks_recent_rewarding_memory_first():
    store = fresh_store()
    em = make_episodic(store)
    # two OLD successes + one RECENT success + one OLD failure
    em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    em.add_transition(5, 3, 0.4, 6, True, context=CTX)
    em.add_transition(5, 4, -0.5, 6, True, context=CTX)
    store.conn.execute("UPDATE experience SET created_at=100.0")
    em.add_transition(5, 2, 0.4, 6, True, context=CTX)   # recent success
    store.conn.commit()
    hits = em.retrieve(state=5, context=CTX, k=4, now=NOW, record=False)
    assert hits, "retrieval must return candidates"
    top = hits[0][0]
    assert top.action == 2 and top.reward > 0, \
        "the recent rewarding memory must outrank older ones"
    # breakdown is explainable
    assert {"base_level", "context", "partial_match", "mismatch",
            "outcome", "activation"} <= set(hits[0][2].keys())


def test_retrieve_frequency_beats_single_occurrence_at_same_age():
    store = fresh_store()
    em = make_episodic(store)
    for _ in range(3):
        em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    em.add_transition(5, 2, 0.4, 6, True, context=CTX)
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 50.0,))
    store.conn.commit()
    hits = em.retrieve(state=5, context=CTX, k=4, now=NOW, record=False)
    assert hits[0][0].action == 1          # dedup merged n=3 -> frequency boost


def test_retrieve_orders_cross_context_below_same_context():
    store = fresh_store()
    em = make_episodic(store)
    em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    em.add_transition(5, 1, 0.4, 6, True, context="gridworld:labyrinth")
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 5.0,))
    store.conn.commit()
    hits = em.retrieve(state=5, context=CTX, k=5, now=NOW, record=False)
    acts = [h[2]["context"] for h in hits]
    # same-context item must rank above the cross-context one (equal fields)
    import math as _m
    assert acts[0] == 0.0 and acts[1] == pytest.approx(_m.log(0.5))


def test_retrieve_threshold_filters_junk():
    store = fresh_store()
    em = make_episodic(store, activation_cfg=ActivationConfig(tau=5.0))
    em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    store.conn.execute("UPDATE experience SET created_at=1.0")
    store.conn.commit()
    hits = em.retrieve(state=5, context=CTX, k=5, now=NOW, record=False)
    assert hits == []                      # everything below threshold


def test_empty_cue_returns_empty_not_error():
    store = fresh_store()
    em = make_episodic(store)
    assert em.retrieve(context=CTX) == []


def test_retrieval_success_tracking_persists_across_backup_restore(tmp_path):
    store = fresh_store()
    em = make_episodic(store)
    eid, _ = em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    em.record_retrieval_outcome([eid], success=True)
    em.record_retrieval_outcome([eid], success=False)
    snap = store.backup_to(tmp_path / "snap.db")
    store2 = MemoryStore(db_path=tmp_path / "restored.db", allow_recovery=False)
    store2.restore_from(snap)
    hist = store2.access_history(eid)
    assert len(hist) == 2
    assert sorted(s for _t, s in hist) == [0, 1]     # one success, one failure


def test_failed_retrieval_is_not_a_presentation():
    store = fresh_store()
    em = make_episodic(store)
    eid, _ = em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    before = store.get_experience(eid).access_count
    em.record_retrieval_outcome([eid], success=False)
    e = store.get_experience(eid)
    assert e.access_count == before          # no access_count bump
    assert store.access_stats(eid)["n_success"] == 0
    assert store.access_stats(eid)["n"] == 1


def test_evidence_count_confidence_layers_and_never_inflated():
    store = fresh_store()
    em = make_episodic(store)
    e1, _ = em.add_transition(5, 1, 0.4, 6, True, context=CTX,
                              validation_status="verified")
    e2, _ = em.add_transition(5, 2, 0.4, 6, True, context=CTX,
                              validation_status="unverified")
    e3, _ = em.add_transition(5, 3, 0.4, 6, True, context=CTX,
                              validation_status="contradicted")
    c1, c2, c3 = (em.retrieval_confidence(x) for x in
                  (store.get_experience(e1), store.get_experience(e2),
                   store.get_experience(e3)))
    assert c3 == 0.0                       # contradicted: zero confidence
    assert c1 > c2                         # verified above unverified
    # never-retrieved verified memory starts at 1/3 of its base (0.333)
    assert abs(c1 - 1.0 / 3.0) < 1e-9
    # two successful retrievals -> 0.6 factor
    em.record_retrieval_outcome([e1], success=True)
    em.record_retrieval_outcome([e1], success=True)
    assert abs(em.retrieval_confidence(store.get_experience(e1)) - 0.6) < 1e-9


def test_access_history_bounded_to_keep_last():
    store = fresh_store()
    eid = store.store_experience(
        __import__("teka_brain.memory.episodic", fromlist=["EpisodicMemory"])
        .EpisodicMemory.record_transition(1, 1, 0.4, 2, True, context=CTX))[0]
    for i in range(12):
        store.record_access(eid, ts=NOW + i, success=True)
    assert len(store.access_history(eid)) == 8     # bounded k=8


def test_candidate_pool_is_bounded():
    store = fresh_store()
    em = make_episodic(store)
    for i in range(300):
        em.add_transition(i, i % 4, 0.4, (i + 1) % 300, True, context=CTX)
    pool = em._candidate_pool(state=5, context=CTX, cap=64)
    assert len(pool) <= 64


# ===========================================================================
# 3.2 — Evidence-aware associative prior + spreading + bounded graph
# ===========================================================================

def _seed_prior_evidence(store, em):
    """3 resolved successes for action 1, 1 success+1 resolved failure for
    action 2, single success for action 3 — all terminal, recent."""
    for _ in range(3):
        em.add_transition(5, 1, 1.0, 6, True, context=CTX)
    em.add_transition(5, 2, 1.0, 6, True, context=CTX)
    em.add_transition(5, 2, -1.0, 6, True, context=CTX)  # resolved failure
    em.add_transition(5, 3, 1.0, 6, True, context=CTX)
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 10.0,))
    store.conn.commit()


def test_outcome_prior_cold_start_returns_none():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    assert eng.outcome_prior(42, CTX, now=NOW) is None


def test_outcome_prior_uses_positive_and_negative_outcomes():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    _seed_prior_evidence(store, em)
    pr = eng.outcome_prior(5, CTX, now=NOW)
    assert pr is not None
    assert pr.action == 1                  # 3/3 successes beat 1/2 and 1/1
    d = pr.to_dict()
    assert d["per_action"]["2"]["neg_w"] > 0        # negative evidence counted
    assert d["per_action"]["1"]["p_success"] > d["per_action"]["2"]["p_success"]


def test_outcome_prior_ess_gate_blocks_insufficient_evidence():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store, AssociationsConfig(min_ess=50.0))
    em.add_transition(5, 1, 1.0, 6, True, context=CTX)
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 1.0,))
    store.conn.commit()
    assert eng.outcome_prior(5, CTX, now=NOW) is None   # gate blocks


def test_outcome_prior_provenance_recorded_with_retrieval_history():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    _seed_prior_evidence(store, em)
    pr = eng.outcome_prior(5, CTX, now=NOW)
    assert pr.provenance, "provenance must list contributing experiences"
    hist = store.conn.execute(
        "SELECT COUNT(*) FROM memory_access WHERE kind='association'"
    ).fetchone()[0]
    assert hist >= 1                       # retrieval history tracked


def test_non_terminal_step_cost_is_not_a_failure():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    # gridworld-style: -0.04 non-terminal steps (no outcome info) +
    # one resolved failure for action 2. Action 1 has only unresolved
    # steps; action 2 has resolved FAILURE evidence.
    em.add_transition(5, 1, -0.04, 6, False, context=CTX)
    em.add_transition(5, 1, -0.04, 6, False, context=CTX)
    em.add_transition(5, 2, -1.0, 6, True, context=CTX)   # resolved failure
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 1.0,))
    store.conn.commit()
    pr = eng.outcome_prior(5, CTX, now=NOW)
    # A resolved failure is not a recommendation: the prior must NOT
    # guide (failure knowledge belongs to the explicit Phase-1.1 path).
    assert pr is None


def test_contradicted_experience_never_guides_prior():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    em.add_transition(5, 1, 1.0, 6, True, context=CTX)
    em.add_transition(5, 1, -1.0, 6, True, context=CTX,
                      validation_status="contradicted")
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 1.0,))
    store.conn.commit()
    pr = eng.outcome_prior(5, CTX, now=NOW)
    assert pr is not None
    assert pr.to_dict()["per_action"]["1"]["neg_w"] == 0.0  # excluded entirely


def test_weak_edge_delivery_is_discounted_vs_reliable_edge():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    ea, _ = em.add_transition(1, 1, 0.0, 2, False, context=CTX)
    eb, _ = em.add_transition(2, 1, 0.0, 3, False, context=CTX)
    ec, _ = em.add_transition(3, 1, 0.0, 4, False, context=CTX)
    # reliable edge (support will grow), weak edge (single support)
    eng.associate_stimulus_response("x", eb)
    store.bump_association(ea, eb, "co-occurrence", 0.8, support_delta=3)
    store.bump_association(ea, ec, "co-occurrence", 0.8, support_delta=1)
    eng._invalidate([ea])
    hits = eng.activate([(ea, 1.0)], spread=1, k=5, cue_context=CTX)
    energies = dict(hits)
    assert energies[eb] > energies[ec]     # reliable edge delivers more


def test_cross_context_spreading_delivery_discounted():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store)
    ea, _ = em.add_transition(1, 1, 0.0, 2, False, context=CTX)
    eb, _ = em.add_transition(2, 1, 0.0, 3, False, context="gridworld:labyrinth")
    store.bump_association(ea, eb, "co-occurrence", 0.8, support_delta=3)
    eng._invalidate([ea])
    same = eng.activate([(ea, 1.0)], spread=1, k=5, cue_context=CTX,
                        context_aware=False)
    cross = eng.activate([(ea, 1.0)], spread=1, k=5, cue_context=CTX,
                         context_aware=True)
    assert cross[0][1] < same[0][1]        # context discount applied


def test_edge_budget_enforced_by_maintenance():
    store = fresh_store()
    em = make_episodic(store)
    eng = AssociationEngine(store, AssociationsConfig(edge_budget=10))
    ids = []
    for i in range(15):
        eid, _ = em.add_transition(i, 1, 0.0, (i + 1) % 15, False, context=CTX)
        ids.append(eid)
    for i in range(len(ids) - 1):
        store.bump_association(ids[i], ids[i + 1], "co-occurrence", 0.5,
                               support_delta=1)
    removed = eng.enforce_edge_budget()
    assert removed > 0
    assert len(store.get_all_associations(limit=1000)) <= 10


def test_maintenance_cycle_reports_all_stages():
    store = fresh_store()
    eng = AssociationEngine(store)
    rep = eng.maintenance_cycle()
    assert {"decayed", "pruned", "degree_removed", "budget_removed"} == \
        set(rep.keys())


# ===========================================================================
# 3.3 — Semantic knowledge lifecycle
# ===========================================================================

def test_promotion_requires_confidence_floor():
    store = fresh_store()
    sem = SemanticMemory(store)
    fid, _ = sem.assert_fact("state:1", "action:1@ctx:c", "outcome:reward",
                             0.55, ["e1"], origin="internal")
    with pytest.raises(ValueError):
        sem.promote_to_verified(fid, "below floor")   # 0.55 < 0.60


def test_external_origin_never_promotable_invariant():
    store = fresh_store()
    sem = SemanticMemory(store)
    fid, _ = sem.assert_fact("x", "p", "o", 0.95, [], origin="external:llm@v1")
    with pytest.raises(ValueError):
        sem.promote_to_verified(fid, "external ban")
    # ...even with artificially high confidence and any rationale


def test_promotion_is_explicit_and_auditable():
    store = fresh_store()
    sem = SemanticMemory(store)
    fid, _ = sem.assert_fact("state:1", "action:1@ctx:c", "outcome:reward",
                             0.8, ["e1"], origin="internal")
    assert sem.promote_to_verified(fid, "confirmed on held-out episodes")
    f = store.get_fact(fid)
    assert f["validation_status"] == "verified"
    assert f["history"][-1]["action"] == "promoted_verified"
    assert "held-out" in f["history"][-1]["rationale"]


def test_record_evidence_updates_count_history_and_confidence():
    store = fresh_store()
    sem = SemanticMemory(store)
    fid, _ = sem.assert_fact("s", "p", "o", 0.5, ["e1"], origin="internal")
    upd = sem.record_evidence(fid, ["e2", "e3"], confidence=0.9)
    assert upd["evidence_count"] == 3
    assert len(upd["evidence"]) == 3
    assert upd["history"][-1]["action"] == "evidence_update"
    assert upd["confidence"] > 0.5         # evidence moved confidence up
    assert not sem.contradiction_resolution_proposal("s", "p")  # single claim


def test_resolution_proposal_is_report_only():
    store = fresh_store()
    sem = SemanticMemory(store)
    fa, _ = sem.assert_fact("s", "p", "o1", 0.4, ["a"], origin="internal")
    fb, _ = sem.assert_fact("s", "p", "o2", 0.9, ["b"], origin="internal")
    prop = sem.contradiction_resolution_proposal("s", "p")
    assert prop["winner_id"] == fb
    active = sem.query(subject="s")
    assert len(active) == 2                # proposal did NOT mutate anything
    # explicit resolution supersedes the loser with history
    assert sem.resolve_contradiction(fb, "evidence-weighted resolution")
    active2 = sem.query(subject="s")
    assert len(active2) == 1 and active2[0]["id"] == fb
    loser = store.get_fact(fa)
    assert loser["superseded_by"] == fb


def test_trusted_vs_hypothesis_retrieval_is_context_sensitive():
    store = fresh_store()
    sem = SemanticMemory(store)
    sem.assert_fact("state:5", "action:1@ctx:" + CTX, "outcome:reward", 0.9,
                    ["e"], origin="internal", validation_status="verified")
    sem.assert_fact("state:5", "action:2@ctx:" + CTX, "outcome:reward", 0.9,
                    ["e"], origin="internal")            # unverified
    sem.assert_fact("state:5", "action:3@ctx:" + CTX, "outcome:reward", 0.9,
                    ["e"], origin="internal", validation_status="contradicted")
    sem.assert_fact("state:5", "action:1@ctx:gridworld:other", "outcome:reward",
                    0.9, ["e"], origin="internal", validation_status="verified")
    trusted = sem.trusted_actions_for_state(5, CTX)
    hyps = sem.hypotheses_for_state(5)
    assert [t["action"] for t in trusted] == [1]    # only same-ctx verified
    assert [h["predicate"] for h in hyps] and "action:2@" in hyps[0]["predicate"]
    assert all("action:3" not in h["predicate"] for h in hyps)  # contradicted out


def test_lifecycle_state_precedence_and_quality():
    store = fresh_store()
    sem = SemanticMemory(store)
    f1, _ = sem.assert_fact("s", "p", "o1", 0.9, ["a"], origin="internal")
    f2, _ = sem.assert_fact("s", "p", "o2", 0.9, ["b"], origin="internal")
    sem.resolve_contradiction(f2, "r")
    q = sem.knowledge_quality()
    assert q["states"]["superseded"] == 1
    assert q["states"]["verified"] + q["states"]["unverified"] >= 1
    assert q["total"] == 2


# ===========================================================================
# 3.4 — Memory lifecycle orchestrator
# ===========================================================================

def _lifecycle(store) -> MemoryLifecycle:
    em = EpisodicMemory(store, tag="t")
    return MemoryLifecycle(
        store, episodic=em, associations=AssociationEngine(store),
        consolidator=Consolidator(store), forgetting=AdaptiveForgetting(store),
        semantic=SemanticMemory(store),
        cfg=LifecycleConfig(experience_budget=10, dedup_apply=True))


def test_incremental_consolidation_converges_to_full_pass():
    store_a, store_b = fresh_store(), fresh_store()
    em_a, em_b = EpisodicMemory(store_a, tag="t"), EpisodicMemory(store_b, tag="t")
    for _ in range(6):
        em_a.add_transition(5, 1, 1.0, 6, True, context=CTX)
        em_b.add_transition(5, 1, 1.0, 6, True, context=CTX)
        em_a.add_transition(5, 2, 1.0, 6, True, context=CTX)
        em_b.add_transition(5, 2, 1.0, 6, True, context=CTX)
    full = Consolidator(store_b).consolidate_once()
    lc = _lifecycle(store_a)
    r1 = lc.cycle(now=NOW)          # full pass + watermark
    r2 = lc.cycle(now=NOW + 50)     # incremental pass
    assert r1.consolidation_mode == "full"
    assert r2.consolidation_mode == "incremental"
    facts_a = {(f["subject"], f["predicate"], f["object"])
               for f in SemanticMemory(store_a).query()}
    facts_b = {(f["subject"], f["predicate"], f["object"])
               for f in SemanticMemory(store_b).query()}
    assert facts_a == facts_b       # incremental converges to full pass


def test_forgetting_never_deletes_useful_old_memory():
    store = fresh_store()
    em = EpisodicMemory(store, tag="t")
    # OLD but heavily retrieved and fact-backed memory
    old_id, _ = em.add_transition(1, 1, 1.0, 2, True, context=CTX,
                                  importance=0.9)
    store.conn.execute("UPDATE experience SET created_at=100.0, last_access=200.0"
                       " WHERE id=?", (old_id,))
    store.conn.commit()
    Consolidator(store).consolidate_once()      # makes old_id back a fact
    # NEW unused low-value memory
    new_id, _ = em.add_transition(9, 3, 0.0, 8, False, context=CTX,
                                  importance=0.1)
    for _ in range(8):
        em.record_retrieval_outcome([old_id], success=True)
    f = AdaptiveForgetting(store)
    f.forget_to_budget(1, now=NOW + 100 * 86400.0)   # 100 days later
    states = {store.get_experience(old_id).archived,
              store.get_experience(new_id).archived}
    # useful old memory stays active (0); unused new one can be archived (1)
    assert store.get_experience(old_id).archived == 0
    assert store.get_experience(new_id).archived == 1


def test_failed_retrievals_reduce_retention_vs_successful():
    store = fresh_store()
    em = EpisodicMemory(store, tag="t")
    good, _ = em.add_transition(1, 1, 1.0, 2, True, context=CTX, importance=0.5)
    bad, _ = em.add_transition(2, 2, 0.0, 3, False, context=CTX, importance=0.5)
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 10,))
    store.conn.commit()
    for _ in range(4):
        em.record_retrieval_outcome([good], success=True)
    for _ in range(4):
        em.record_retrieval_outcome([bad], success=False)
    f = AdaptiveForgetting(store)
    s_good = f.retention_score(store.get_experience(good), now=NOW)
    s_bad = f.retention_score(store.get_experience(bad), now=NOW)
    assert s_good > s_bad


def test_telemetry_bounds_enforced():
    store = fresh_store()
    lc = _lifecycle(store)
    for i in range(40):
        store.record_event("ch", "ev", data={"i": i})
    store.trim_event_log(keep_recent=10)
    assert store.conn.execute("SELECT COUNT(*) FROM event_log").fetchone()[0] == 10
    for i in range(30):
        store.log_decision("ctx", [], [], "s", 0.5, "e", "a")
    store.trim_decision_log(keep_recent=5)
    assert store.conn.execute(
        "SELECT COUNT(*) FROM decision_log").fetchone()[0] == 5


def test_dedup_merges_soft_archive_not_delete():
    store = fresh_store()
    em = EpisodicMemory(store, tag="t")
    # same semantic tuple, different payloads (episode ids) -> two rows
    em.add_transition(5, 1, 0.4, 6, True, context=CTX, episode_id="ep1")
    em.add_transition(5, 1, 0.4, 6, True, context=CTX, episode_id="ep2")
    rep = store.dedup_transitions(dry_run=True)
    assert rep["duplicate_groups"] == 1
    store.dedup_transitions(dry_run=False)
    rows = store.query_experiences(kind="transition", include_archived=True)
    active = [r for r in rows if not r.archived]
    assert len(active) == 1 and active[0].occurrences == 2   # merged, not lost
    assert len(rows) == 2                                    # archived copy kept


def test_snapshot_roundtrip_keeps_phase3_tables(tmp_path):
    store = MemoryStore(db_path=tmp_path / "live.db", allow_recovery=False)
    em = EpisodicMemory(store, tag="t")
    eid, _ = em.add_transition(5, 1, 0.4, 6, True, context=CTX)
    em.record_retrieval_outcome([eid], success=True)
    store.set_lifecycle_state("wm", "123.0")
    lc = _lifecycle(store)
    rep = lc.snapshot_and_verify(tmp_path / "snap.db")
    assert rep["integrity"] == "ok" and rep["tables_verified"] == 10
    store.restore_from(tmp_path / "snap.db")
    assert store._schema_version() == 4
    assert len(store.access_history(eid)) == 1
    assert store.get_lifecycle_state("wm") == "123.0"


# ===========================================================================
# 3.5 — Integration (decision policy, arbitration, loop, metacognition)
# ===========================================================================

def make_parts(seed: int = 5):
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="t")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = __import__("teka_brain.memory.routine_registry",
                     fromlist=["RoutineRegistry"]).RoutineRegistry(store)
    return store, env, agent, working, episodic, assoc, semantic, metacog, reg


def make_decision(parts, cfg=None):
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    return CognitiveDecisionPolicy(
        cfg=cfg, working=working, episodic=episodic, store=store,
        associations=assoc, semantic=semantic, metacog=metacog, registry=reg)


def _cold_ctx(env, agent, state):
    c = CycleContext(env=env, agent=agent, state=state, episode_idx=0,
                     step_idx=0, context_name=CTX)
    c.plan = None
    return c


def test_evidence_mode_prior_traces_provenance_and_ess():
    parts = make_parts(seed=21)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, fact_guidance=False))
    s_target = env._to_idx((0, 1))
    # terminal success evidence linked through the association graph
    e1, _ = episodic.add_transition(s_target, 1, -0.04, s_target + env.cols,
                                    False, context=CTX)
    e2, _ = episodic.add_transition(s_target + env.cols, 1, 1.0,
                                    s_target + env.cols, True, context=CTX)
    assoc.associate_co_occurrence([e1, e2])
    c = _cold_ctx(env, agent, s_target)
    a, tr = dec.decide(c)
    assert tr.source == "assoc_prior"
    assert tr.details.get("mode") == "evidence"
    assert tr.details.get("ess", 0) >= 1.0
    assert tr.details.get("provenance"), "provenance must be in the trace"
    assert "p_success" in tr.details


def test_legacy_assoc_mode_preserved_for_ablation():
    parts = make_parts(seed=21)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, fact_guidance=False,
        assoc_prior_mode="legacy"))
    s_target = env._to_idx((0, 1))
    e1, _ = episodic.add_transition(s_target, 1, -0.04, s_target + env.cols,
                                    False, context=CTX)
    e2, _ = episodic.add_transition(s_target + env.cols, 1, 1.0,
                                    s_target + env.cols, True, context=CTX)
    assoc.associate_co_occurrence([e1, e2])
    c = _cold_ctx(env, agent, s_target)
    a, tr = dec.decide(c)
    assert tr.source == "assoc_prior"
    assert tr.details.get("mode") == "legacy"


def test_memory_cannot_override_warm_policy():
    parts = make_parts(seed=21)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    agent.epsilon = 0.0            # freeze exploration: deterministic greedy
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, fact_guidance=False))
    s_target = env._to_idx((0, 1))
    e1, _ = episodic.add_transition(s_target, 1, 1.0, s_target, True,
                                    context=CTX)
    e2, _ = episodic.add_transition(s_target, 2, 1.0, s_target, True,
                                    context=CTX)
    assoc.associate_co_occurrence([e1, e2])
    agent.Q[s_target] = [0.1, 0.9, 0.0, 0.0]        # warm policy row
    c = _cold_ctx(env, agent, s_target)
    a, tr = dec.decide(c)
    assert tr.source == "policy_fallback"            # memory did not hijack
    assert a == 1                                    # Q greedy action taken


def test_episodic_candidate_reaches_arbitration_on_cold_q():
    parts = make_parts(seed=7)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    engine = ArbitrationEngine(legal_action_fn=lambda a: True, n_actions=4)
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, fact_guidance=False))
    dec.arbitration = engine
    s_target = env._to_idx((0, 1))
    # episodic memories WITHOUT resolved outcomes (all non-terminal) so the
    # evidence prior stays silent and the episodic path reaches arbitration
    for _ in range(3):
        episodic.add_transition(s_target, 1, 0.4, s_target + env.cols, False,
                                context=CTX)
    store.conn.execute("UPDATE experience SET created_at=?", (NOW - 1.0,))
    store.conn.commit()
    c = _cold_ctx(env, agent, s_target)
    a, tr = dec.decide(c)
    assert dec.last_arbitration_trace is not None, "arbitration must have run"
    selected = dec.last_arbitration_trace.get("selected") or {}
    assert selected.get("source") == "episodic", \
        "the episodic memory candidate must be selected by arbitration"
    assert a == selected.get("action")


def test_unverified_external_fact_never_controls_with_memory_active():
    """Phase 1.1 invariant re-tested WITH Phase 3 memory paths active."""
    parts = make_parts(seed=11)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False))
    s_target = env._to_idx((0, 1))
    # external UNVERIFIED fact claims action 3 is rewarding (adversarial)
    semantic.assert_fact(f"state:{s_target}", "action:3@ctx:" + CTX,
                         "outcome:reward", 0.99, [], origin="external:llm@v1")
    # genuine internal memory claims action 1
    episodic.add_transition(s_target, 1, 1.0, s_target + env.cols, True,
                            context=CTX)
    c = _cold_ctx(env, agent, s_target)
    a, tr = dec.decide(c)
    assert a != 3, "external unverified fact must never select the action"
    hyps = dec._hypothesis_summary(dec._split_facts(dec._state_facts(c))[1])
    assert hyps.get("n_hypotheses", 0) >= 1   # visible as hypothesis only


def test_loop_lifecycle_hook_runs_and_feeds_metacognition():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts)
    lc = MemoryLifecycle(store, episodic=episodic,
                         associations=assoc, consolidator=Consolidator(store),
                         forgetting=AdaptiveForgetting(store),
                         semantic=semantic,
                         cfg=LifecycleConfig(experience_budget=5000))
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   associations=assoc, semantic=semantic,
                                   store=store, decision=dec,
                                   lifecycle=lc, lifecycle_every=2)
    loop.run_episode()
    assert metacog.memory_quality_digest() is None      # not yet (every 2)
    loop.run_episode()
    q = metacog.memory_quality_digest()
    assert q is not None and "store" in q and "semantic" in q
    assert loop.last_lifecycle_report is not None
    assert loop.last_lifecycle_report["consolidation"]["mode"] in ("full",
                                                                   "incremental")


def test_legacy_loop_contract_untouched_without_lifecycle():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   associations=assoc, semantic=semantic,
                                   store=store)
    out = loop.run_episode()
    assert loop.lifecycle is None
    assert "return" in out and "success" in out
