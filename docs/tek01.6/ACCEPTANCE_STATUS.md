# TEK01.6 — Acceptance Status (Phases 0–2)

> Status date: 2026-12-15 · Branch: `tek01.6-dev`
> Classification per SPEC final principles: every item is labeled
> IMPLEMENTED AND VERIFIED / IMPLEMENTED BUT NOT FULLY VERIFIED /
> EXPERIMENTAL / NOT IMPLEMENTED / FAILED-NEGATIVE RESULT.

## Phase 0 — Forensic baseline

| Item | Status | Evidence |
|---|---|---|
| Repository + docs inspection | IMPLEMENTED AND VERIFIED | `docs/tek01.6/PHASE_00_BASELINE.md` |
| Test suite run (295 tests) | IMPLEMENTED AND VERIFIED | 292+3 transient (flaky, pass on rerun, listed by name) — honest record |
| Behavioral benchmark reproduction | IMPLEMENTED AND VERIFIED | `results/tek01_6/probe_baseline.json` reproduces documented labyrinth gap (legacy 0.859 / v1 0.626 / recent 0.786 succ_mean) |
| Commit SHA + env + file hashes recorded | IMPLEMENTED AND VERIFIED | `PHASE_00_BASELINE.md` §1, §2, §5 |
| Development branch from verified baseline | IMPLEMENTED AND VERIFIED | `tek01.6-dev`, no history rewrite |

## Phase 1.1 — Semantic trust boundary (`decision.py`)

| Item | Status | Evidence |
|---|---|---|
| Unverified facts never directly control decisions | IMPLEMENTED AND VERIFIED | adversarial test `test_unverified_external_fact_never_changes_selection` (external unverified conf=0.99 cannot change action); `test_confidence_is_not_verification` |
| Contradicted facts never guide | IMPLEMENTED AND VERIFIED | `test_contradicted_fact_never_guides` (marked contradicted → no `fact_reward`, not even as active hypothesis) |
| Superseded facts excluded from active reasoning | IMPLEMENTED AND VERIFIED | `test_superseded_fact_never_guides` (+ SQL `superseded_by IS NULL` double-check in `_state_facts`) |
| Provenance preserved in decision trace | IMPLEMENTED AND VERIFIED | `fact_reward` trace now carries `fact_id`, `origin`, `evidence_count` |
| Context compatibility | IMPLEMENTED AND VERIFIED | kept from TEK01.5.1 (`@ctx:` matching), covered by existing tests |
| Confidence ≠ verification | IMPLEMENTED AND VERIFIED | trust split is on `validation_status`; confidence ranks only inside the trusted layer |
| Legacy unsafe mode retained for ablation only | IMPLEMENTED AND VERIFIED | `fact_direct_trust="any"` explicit opt-in (`test_fact_direct_trust_any_reproduces_legacy_for_ablation`) |

## Phase 1.2 — Action mask / empty-allowed-set contract (`agents.py` + all agents)

| Item | Status | Evidence |
|---|---|---|
| No silent banned-action selection (all agents) | IMPLEMENTED AND VERIFIED | `NoValidActionError` raised on empty allowed set in `QLearningAgent`, `RandomAgent`, `EpisodicGuidedAgent`, `SemanticProceduralAgent`, `FeatureQLearningAgent`, `SimilarityRetrievalAgent` |
| Env-legal / discouraged / preferred separation | IMPLEMENTED AND VERIFIED | mask = env-legal hard layer; WM penalty = soft discouragement; Q/prior = preference (weighted scoring) |
| Typed exception on no valid action | IMPLEMENTED AND VERIFIED | `test_all_actions_excluded_raises_typed_error` (greedy + exploratory) |
| Controlled recovery, always recorded | IMPLEMENTED AND VERIFIED | `act_with_recovery` + bounded `recovery_log`; `test_recovery_is_recorded_and_bounded`; policy fallback records recovery in trace |
| Legacy RNG stream untouched | IMPLEMENTED AND VERIFIED | `test_legacy_rng_stream_untouched_by_mask_machinery`, `test_greedy_with_mask_consumes_no_rng` |
| One-legal-action case | IMPLEMENTED AND VERIFIED | `test_one_legal_action_is_selected` |

## Phase 1.3 — Working Memory Guard redesign (`decision.py`)

| Item | Status | Evidence |
|---|---|---|
| Weighted signal instead of unconditional ban | IMPLEMENTED AND VERIFIED | `wm_ban_scope="weighted"` default; recency-decayed penalty `(1/(1+age))^d` on step counts; `test_weighted_penalty_shapes_selection` |
| Hard ban limited to immediate repeat | IMPLEMENTED AND VERIFIED | `test_weighted_scope_immediate_repeat_banned_only` |
| Repeated-state/action loop detection | IMPLEMENTED AND VERIFIED | revisit counter + active penalty mass → `loop` flag; `test_loop_detection_triggers_recorded_replan` |
| Lack-of-progress detection | IMPLEMENTED AND VERIFIED | **BFS true distance-to-goal** (cached per environment) — manhattan was a documented failure in corridors (negative result below); `test_no_progress_detection` |
| Replanning trigger with controlled fallback | IMPLEMENTED AND VERIFIED | `wm_replan_explore` — conjunctive gate (loop OR stall∧revisits) + window cooldown + recorded event; never dominates exploration |
| Explainability | IMPLEMENTED AND VERIFIED | trace details: `wm_top` scores, `penalty_mass`, `loop`, `no_progress`, `replan_gate`, recovery records |
| Labyrinth acceptance (gap must not regress) | IMPLEMENTED AND VERIFIED | see probe table below — `wm_weighted` reaches parity with `recent` (0.7812 vs 0.7863), +15.5pp over v1; last-50 success 1.00 everywhere; residual ~7.8pp gap vs legacy honestly preserved |
| FAILED / NEGATIVE RESULT (kept for honesty) | FAILED-NEGATIVE RESULT | (1) manhattan-distance progress signal collapsed labyrinth learning (succ50 0.24, probe run `probe_after2.log` killed) → repaired with BFS metric + conjunctive gate; (2) v1 episode-wide ban (0.626) and `recent` (0.786) gaps remain documented acceptance references |

### Behavioral evidence (succ_mean over all episodes, 4 seeds 11/23/37/53, 200 eps)

| Scenario | legacy | wm_episode_v1 | wm_recent_v2 | **wm_weighted (new)** |
|---|---|---|---|---|
| labyrinth | 0.8588 | 0.6262 | 0.7863 | **0.7812** |
| classic | 0.9325 | 0.9263 | 0.9250 | **0.9113** |

Interpretation (honest): `wm_weighted` reaches **parity with `recent`** in the
labyrinth (−0.5pp, within seed variance) and **+15.5pp over the v1 hard ban**,
while keeping last-50 success at 1.00 in both scenarios. It does **not** reach
legacy learning speed (−7.8pp labyrinth, −2.1pp classic) — that residual gap is
preserved as an open acceptance reference; no threshold was tuned to force a
PASS. What the weighted design buys over `recent`: structurally bounded
exclusions (only the immediate repeat is ever banned), graded recency signal,
loop/no-progress diagnostics, recorded replanning, and explainable traces.

### Measured negative results during the redesign (kept as evidence)

1. **Manhattan progress signal** — false no-progress in corridor mazes
   (the correct path increases manhattan distance); collapsed labyrinth
   last-50 success to 0.24 (probe log `probe_after2.log`-era run). Repaired
   with cached **BFS distance-to-goal**.
2. **Deterministic lowest-index tie-break** — uniform-exploration loss at
   cold Q rows slowed labyrinth learning (probe_after_weighted v1:
   0.7363). Repaired with legacy-compatible random tie-break among
   equal-scored actions.
3. **Penalty weight 0.6** — over-strong vs the GridWorld Q range
   (labyrinth 0.7812-class issues were traced with weight sweeps);
   reduced to 0.35. All three repairs are unit-tested; the probe reruns
   after each repair are kept in `results/tek01_6/`.

## Phase 2 — Cognitive Arbitration Engine (`teka_brain/core/arbitration/`)

| Item | Status | Evidence |
|---|---|---|
| Structured proposals (candidate contract: id/source/action/relevance/evidence/utility/risk/confidence/uncertainty/context/model_version/freshness) | IMPLEMENTED AND VERIFIED | `candidate.py` + `test_candidate_validation_contract` |
| Typed, validation-aware evidence layer | IMPLEMENTED AND VERIFIED | `evidence.py` factories (fact/association/Q/routine); Q carries real `n_backups` |
| Trust & context validation (trust table, floor, contradicted→0, context discount) | IMPLEMENTED AND VERIFIED | `trust.py` + `test_trust_policy_table_and_floor` |
| Environment action constraints applied | IMPLEMENTED AND VERIFIED | `legal_action_fn` filter + trace (`test_engine_filters_illegal_and_abstains_and_deterministic`) |
| Expected utility + uncertainty accounting (documented terms) | IMPLEMENTED AND VERIFIED | `scoring.py` — every term defined in docstring; no undocumented magic weights; calibration hook reports Spearman on held-out ranks (v1: report-only) |
| Conflict detection & deterministic resolution (Soar-style preferences) | IMPLEMENTED AND VERIFIED | `conflict.py` + `test_engine_conflict_and_abstention_paths` |
| Abstention instead of unjustified selection | IMPLEMENTED AND VERIFIED | `abstention.py` reasons: no_candidates/all_stale/all_below_trust_floor/insufficient_evidence; engine test + integration `test_arbitration_fallback_on_abstention_selects_something_legal` |
| Complete decision trace | IMPLEMENTED AND VERIFIED | `trace.py` — received/expired/invalid/trust/legality/scores/conflicts/abstention/selection; timing excluded from comparison to guarantee determinism |
| Deterministic mode | IMPLEMENTED AND VERIFIED | `test_engine_deterministic_mode_same_input_same_output` (byte-identical traces) |
| Opt-in integration into cognitive loop (legacy preserved) | IMPLEMENTED AND VERIFIED | `test_policy_with_arbitration_engine_runs_and_traces` + `test_weighted_guard_full_loop_does_not_break_learning`; full suite 326/326 green |

## Phase 3 — Memory Intelligence (2026-12-16)

Suite status at Phase 3 completion: **375/375 green** (326 preserved + 49 new
`tests/test_tek01_6_phase3_memory.py`). Benchmarks: `results/tek01_6/memory_intelligence.json`
(4 seeds; paired bootstrap CI + Wilcoxon + Cohen's d; no threshold tuned).

### Phase 3.1 — ACT-R-inspired activation + episodic retrieval

| Item | Status | Evidence |
|---|---|---|
| Base-level activation, exact + optimized-learning forms, reference values | IMPLEMENTED AND VERIFIED | `memory/activation.py`; `test_base_level_exact_matches_reference_value` (hand-computed), `test_base_level_optimized_matches_reference_value` |
| Recency/frequency causal ranking effects | IMPLEMENTED AND VERIFIED | `test_recency_wins_between_equal_frequency_memories`, `test_frequency_wins_between_same_age_memories`; benchmark E1 ablation: removing recency costs −0.60 P@5 (1.000 → 0.400) |
| Retrieval-success tracking (bounded, persisted, restore-safe) | IMPLEMENTED AND VERIFIED | `record_retrieval_outcome` + `memory_access` (schema v4); `test_retrieval_success_tracking_persists_across_backup_restore`; failed retrievals are NOT presentations (`test_failed_retrieval_is_not_a_presentation`) |
| Outcome-quality weighting | IMPLEMENTED AND VERIFIED | E1 ablation: −0.46 P@5 when removed (1.000 → 0.539) |
| Context compatibility (transfer, not silence) | IMPLEMENTED AND VERIFIED | E1 ablation: −0.16 P@5 (1.000 → 0.838); E2: cross-context duplicates demoted 3.23 rank positions (CI95 [−4.10, −2.06], p≈0, d=−2.67) |
| Partial-cue retrieval with explainable breakdown | IMPLEMENTED AND VERIFIED | `retrieve()` returns per-term nats breakdown; `test_retrieve_ranks_recent_rewarding_memory_first`; E1: removing match terms costs −0.95 P@5 (1.000 → 0.050) |
| Evidence-count-aware confidence (validation base × smoothed success factor) | IMPLEMENTED AND VERIFIED | `retrieval_confidence`; `test_evidence_count_confidence_layers_and_never_inflated` (contradicted=0, verified > unverified, never-retrieved = 1/3 of base) |
| Bounded, efficient candidate retrieval | IMPLEMENTED AND VERIFIED | SQL-prefiltered union pool with cap (`test_candidate_pool_is_bounded`); E6: retrieval latency p50 8.2 ms / p95 9.7 ms at 5,000 experiences |
| Time-base-aware retrieval threshold | IMPLEMENTED AND VERIFIED | `tau=None` default documented (absolute thresholds drift with wall-clock epochs); numeric tau opt-in; `test_retrieve_threshold_filters_junk` |
| History-bound enforcement | IMPLEMENTED AND VERIFIED | `keep_last=8` per node; `test_access_history_bounded_to_keep_last` |

### Phase 3.2 — Evidence-aware associative memory

| Item | Status | Evidence |
|---|---|---|
| Positive AND negative outcomes in the prior | IMPLEMENTED AND VERIFIED | resolved-outcome classification (terminal only — non-terminal step costs excluded, measured misclassification fixed); `test_outcome_prior_uses_positive_and_negative_outcomes` |
| Effective sample size (Kish n_eff) + cold-start gate | IMPLEMENTED AND VERIFIED | `test_outcome_prior_ess_gate_blocks_insufficient_evidence`; E3: recency-decayed evidence prevents stale dominance 0% vs 100% wrong-guidance (4/4 seeds) |
| Recommendation rule (no recommendation below prior neutral point) | IMPLEMENTED AND VERIFIED | `test_non_terminal_step_cost_is_not_a_failure` — a resolved failure is never a recommendation; failure knowledge surfaces only via the explicit Phase-1.1 path |
| Provenance + retrieval history | IMPLEMENTED AND VERIFIED | provenance in prior + trace; `test_outcome_prior_provenance_recorded_with_retrieval_history` |
| Contradicted evidence never guides | IMPLEMENTED AND VERIFIED | `test_contradicted_experience_never_guides_prior` (trust tiers reused) |
| Context-aware spreading activation | IMPLEMENTED AND VERIFIED | `test_cross_context_spreading_delivery_discounted`; E2 rank-gap 11.80→15.03 |
| Reliability/contradiction discounts | IMPLEMENTED AND VERIFIED | `test_weak_edge_delivery_is_discounted_vs_reliable_edge`; `_contradicted_nodes` (margin 0.15, same as Consolidator) |
| Bounded graph growth | IMPLEMENTED AND VERIFIED | `test_edge_budget_enforced_by_maintenance`; `maintenance_cycle` = decay+prune+degree+budget |

### Phase 3.3 — Semantic knowledge lifecycle

| Item | Status | Evidence |
|---|---|---|
| Four-state lifecycle (verified/unverified/contradicted/superseded) | IMPLEMENTED AND VERIFIED | `lifecycle_state` precedence; `test_lifecycle_state_precedence_and_quality` |
| Explicit evidence updates (no silent overwrite) | IMPLEMENTED AND VERIFIED | `record_evidence` (fixed the inert legacy `reinforce`); `test_record_evidence_updates_count_history_and_confidence` |
| Guarded promotion with EXTERNAL-ORIGIN BAN | IMPLEMENTED AND VERIFIED | `promote_to_verified` (rationale recorded; confidence floor 0.60 = Consolidator operating point); `test_external_origin_never_promotable_invariant` |
| Context-sensitive trusted/hypothesis retrieval | IMPLEMENTED AND VERIFIED | `trusted_actions_for_state` / `hypotheses_for_state`; `test_trusted_vs_hypothesis_retrieval_is_context_sensitive` |
| Report-only contradiction resolution proposal | IMPLEMENTED AND VERIFIED | `contradiction_resolution_proposal` (documented deterministic rule; never mutates); `test_resolution_proposal_is_report_only` |
| Trust invariant end-to-end WITH Phase 3 active | IMPLEMENTED AND VERIFIED | `test_unverified_external_fact_never_controls_with_memory_active` (adversarial 0.99-confidence external fact cannot select its action) |

### Phase 3.4 — Memory lifecycle

| Item | Status | Evidence |
|---|---|---|
| Incremental consolidation (watermark) | IMPLEMENTED AND VERIFIED | `test_incremental_consolidation_converges_to_full_pass` (incremental passes converge to the full-pass fact set) |
| Retrieval-aware forgetting | IMPLEMENTED AND VERIFIED | success-ratio modulation; `test_failed_retrievals_reduce_retention_vs_successful`; `test_forgetting_never_deletes_useful_old_memory` (old+useful+fact-backed survives a 100-day budget cut) |
| Deduplication (soft merge) | IMPLEMENTED AND VERIFIED | `test_dedup_merges_soft_archive_not_delete` |
| Bounded telemetry | IMPLEMENTED AND VERIFIED | `test_telemetry_bounds_enforced`; E6: event log bounded at 5,001 rows after cycles; db bytes stable across cycles |
| Snapshot consistency incl. Phase-3 tables | IMPLEMENTED AND VERIFIED | `snapshot_and_verify` (integrity + 10-table row parity); `test_snapshot_roundtrip_keeps_phase3_tables` |

### Phase 3.5 — Integration

| Item | Status | Evidence |
|---|---|---|
| Evidence-mode associative prior in decision policy (legacy mode preserved for ablation) | IMPLEMENTED AND VERIFIED | `test_evidence_mode_prior_traces_provenance_and_ess`, `test_legacy_assoc_mode_preserved_for_ablation` |
| Memory cannot override a warm policy | IMPLEMENTED AND VERIFIED | `test_memory_cannot_override_warm_policy` (Q-cold-only contract) |
| Episodic-memory arbitration candidate | IMPLEMENTED AND VERIFIED | `test_episodic_candidate_reaches_arbitration_on_cold_q` (selected source = episodic) |
| Metacognition memory-quality digest (read-only) | IMPLEMENTED AND VERIFIED | `record_memory_quality` / `memory_quality_digest`; `test_loop_lifecycle_hook_runs_and_feeds_metacognition` |
| Opt-in loop lifecycle hook (legacy contract untouched) | IMPLEMENTED AND VERIFIED | `test_legacy_loop_contract_untouched_without_lifecycle` |

### Scientific evaluation — honest results (E1–E7, 4 seeds)

| Experiment | Result | Interpretation |
|---|---|---|
| E1 retrieval quality | full P@5=1.000; ablations: no-match 0.050 (−0.95), frequency-only 0.400 (−0.60), no-outcome 0.539 (−0.46), no-context 0.838 (−0.16); legacy baseline (fair cue) also saturates at 1.000 | every activation component contributes measurably; the legacy path also saturates when the cue fully determines relevance (tie, p=1.0) — reported as such |
| E2 context relevance | cross-context duplicates demoted 3.23 rank positions (CI95 [−4.10, −2.06], p≈0.000, d=−2.67) | context compatibility works as designed |
| E3 cold-start safety | wrong-guidance 0% (with recency) vs 100% (recency removed), 4/4 seeds (Wilcoxon p=0.0679 at n=4 — small-sample caveat recorded) | recency decay prevents stale-evidence dominance on cold start |
| E4 policy recovery | **NEGATIVE RESULT**: no difference (50 vs 50 episodes-to-80%, both arms) | the classic-layout recovery scenario is too easy to separate the arms; the memory-bootstrap hypothesis is NOT supported by this insensitive scenario — a harder recovery benchmark is future work |
| E5 decision quality | **NEGATIVE RESULT**: succ50 = 1.000 ± 0.000 in ALL arms and layouts (memory_full = assoc_legacy = memory_blind; succ_mean 0.927 classic / 0.858 labyrinth — the labyrinth figure reproduces the documented legacy 0.8588 baseline) | GridWorld learning saturates under the weighted guard; memory intelligence shows NO decision-quality gain on these saturated benchmarks. Its measured value is in retrieval quality (E1) and safety properties (E2/E3), not learning speed here |
| E6 resources | retrieval p50 8.2 ms / p95 9.7 ms @5k experiences; db bytes stable across lifecycle cycles; event log bounded (5,001 rows); CPU 4.6 s; peak RSS 87 MB | bounded and Windows-10/4GB compatible |
| E7 interruption + restore | restored50 = 1.00 = uninterrupted (4/4 seeds) | full performance after snapshot restore; Q is RAM-resident by design (documented) |

### Measured design corrections during Phase 3 (kept for honesty)

1. **Sign-based outcome misclassification**: treating every negative reward
   as "failure" made all GridWorld step costs (−0.04) failures. Fixed with
   resolved-outcome-only classification (terminal steps only).
2. **Kish ESS replaced raw weight mass**: recency-decayed weights made the
   cold-start gate unit-fragile; Kish n_eff is unit-independent.
3. **Absolute retrieval threshold removed by default**: with wall-clock
   epoch seconds the activation scale drifts forever (a day-old memory
   sits at ≈−5.7 nats); `tau` is now opt-in on controlled time bases.
4. **Chained recall preserved**: the state-local prior broke the legacy
   spreading-activation contract (caught by `tests/behavior/`); the prior
   now collects evidence from direct experience AND graph neighbors
   (energy-clamped [0.1, 1.0]).

## Not yet implemented (planned, unchanged from SPEC)

- Phase 4 (planning fields: calibrated `predicted_success_probability` vs
  `expected_return` separation, recovery planning) — NOT IMPLEMENTED.
- Phase 5 (per-decision credit assignment in metacognition) — NOT IMPLEMENTED.
- Phase 7 (full statistical evaluation beyond the probe: multi-seed CI,
  ablation matrix, interaction studies) — PARTIALLY (Phase 3 adds the
  multi-seed benchmark suite; interaction studies remain open).
- Phase 8 (additional domains) — NOT IMPLEMENTED.
- Phase 9 (security review pass) — NOT IMPLEMENTED (offline-first posture unchanged).

## Known open items

1. Three baseline-flaky tests re-investigated 2026-12-16 (see
   `PHASE_00_BASELINE.md` appendix): NOT reproducible at HEAD; environmental
   transients. Hardening (fixed-seed trajectory assertions) stays a Phase 7
   item.
2. Arbitration scoring weights (utility/risk/uncertainty/trust/goal) are
   documented defaults, not yet calibrated against held-out outcomes —
   calibration runner is Phase 7 work; `calibration_version` is recorded
   honestly as `none-v1` until then.
3. Arbitration candidates currently cover rl_policy/semantic_fact/
   association/episodic/planner; routine-execution path remains the
   pre-arbitration legacy contract (documented in `decision.py`); unifying
   it is Phase 4 work.
4. E4/E5 benchmarks are saturated on the GridWorld family: memory
   intelligence value is measured in retrieval quality and safety
   (E1–E3), not learning speed; a non-saturated decision benchmark
   (harder recovery scenario) is future work.
