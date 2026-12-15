# TEK01.6 Phase 3 — Memory Intelligence: Implementation Report

> Status date: 2026-12-16 · Branch: `tek01.6-dev` · Suite: **375/375 green**
> (326 preserved + 49 new) · Benchmark artifact:
> `results/tek01_6/memory_intelligence.json` (4 seeds, ≈48 min full run).

## 1. Files changed / added

**New modules**

| File | Purpose |
|---|---|
| `teka_brain/memory/activation.py` | ACT-R-inspired activation model: base level (exact `ln Σ(Δt)^−d` + optimized-learning `α + ln n − d·ln T`), context factor, partial-match bonus, mismatch penalty, outcome quality, optional seeded noise (off by default), time-base-aware retrieval threshold, latency index. All terms in nats on one additive scale; every coefficient documented and ablatable. |
| `teka_brain/memory/lifecycle.py` | Memory lifecycle orchestrator: incremental consolidation via persisted watermark, association maintenance cycle, retrieval-aware forgetting to budget, soft dedup, bounded telemetry trims, quality report, `snapshot_and_verify`. |
| `benchmarks/memory_intelligence/run.py` | Reproducible benchmark suite E1–E7 with component ablations and paired statistics (numpy-only: bootstrap CI, Wilcoxon signed-rank normal approx, Cohen's d). |
| `tests/test_tek01_6_phase3_memory.py` | 49 tests covering every implemented mechanism (reference values, causal ranking effects, trust invariants, lifecycle invariants, integration contracts). |
| `docs/figures/diagram_tek016_architecture_en.png`, `docs/figures/diagram_tek016_memory_en.png` | English architecture diagrams for the README. |
| `scripts/render_tek016_diagrams.py` (sandbox copy) / diagram renderer | Diagram generation source. |

**Modified modules**

| File | Change |
|---|---|
| `teka_brain/memory/store.py` | Schema v4 (additive): `memory_access` (bounded retrieval history) + `lifecycle_state` tables; migration chain v2→v3→v4 and fresh-DB path extended; new methods `record_access`, `access_history`, `access_stats`, `set/get_lifecycle_state`, `trim_event_log`, `trim_decision_log`, `dedup_transitions`; `touch` also records bounded access history; export/stats include new tables. No existing column or row touched; backup/restore compatible. |
| `teka_brain/memory/episodic.py` | `retrieve()` (activation-scored intelligent retrieval with explainable breakdown, bounded SQL-prefiltered pool, context discount, outcome weighting, optional threshold), `record_retrieval_outcome`, `retrieval_confidence`, `context_of`, `_candidate_pool`. Legacy methods preserved unchanged. |
| `teka_brain/memory/associations.py` | `OutcomePrior` + `outcome_prior()` (positive+negative resolved outcomes, Kish ESS gate, beta lower bound, provenance, spreading pool with energy clamp), context-aware `activate()` (reliability/contradiction/context discounts), `record_retrieval`, `_node_context`, `_contradicted_nodes`, `enforce_edge_budget`, `maintenance_cycle`. |
| `teka_brain/memory/semantic.py` | `SemanticConfig`, `record_evidence` (explicit evidence updates; legacy `reinforce` mapped to it), `promote_to_verified` (external-origin ban), `lifecycle_state`, `trusted_actions_for_state`, `hypotheses_for_state`, `contradiction_resolution_proposal` (report-only), `knowledge_quality`. |
| `teka_brain/memory/forgetting.py` | Retrieval-aware usefulness (success-ratio modulation), deterministic `now` injection. |
| `teka_brain/memory/metacog_v2.py` | Read-only memory-quality digest (`record_memory_quality` / `memory_quality_digest`, included in `extended_report`). |
| `teka_brain/config.py` | `AssociationsConfig` extended: `outcome_decay=0.5`, `beta_prior=(2,2)`, `min_ess=1.0`, `unverified_trust=0.5`, `ctx_transfer=0.5`, `unreliable_discount=0.5`, `conflict_margin=0.15`, `edge_budget=20000`. |
| `teka_brain/core/decision.py` | `assoc_prior_mode` ("evidence" default, "legacy" for ablation); `_assoc_prior` evidence path with ESS/provenance in the trace; episodic-memory arbitration candidate (Q-cold only); `evidence_from_episodic` wiring. |
| `teka_brain/core/arbitration/{candidate,evidence,__init__}.py` | `episodic` source + evidence kind + factory `evidence_from_episodic`; SOURCE_PRIORITY extended (deterministic). |
| `teka_brain/core/cognitive_loop_v2.py` | Opt-in `lifecycle` / `lifecycle_every` hook (default None = legacy behavior); feeds memory-quality digest to metacognition. |
| `teka_brain/__init__.py`, `pyproject.toml` | Version reconciliation: `0.6.0.dev0` / `TEK01.6-dev` (maintenance). |
| `.github/workflows/ci.yml` | Workflow naming + branch filters for `tek01.6-dev` (maintenance). |
| `docs/tek01.6/SPEC.md`, `docs/tek01.6/ACCEPTANCE_STATUS.md`, `docs/tek01.6/PHASE_00_BASELINE.md`, `CHANGELOG.md`, `README.md` | Status/evidence/reporting updates. |
| `results/tek01_6/memory_intelligence.json` | Full benchmark results artifact. |

## 2. Architectural changes

1. **Memory became an evidence engine, not a decision maker.** All memory
   subsystems surface structured evidence (typed `Evidence` records with real
   validation status) and proposals through the arbitration engine; the
   decision policy consumes memory only on Q-cold rows ("memory bootstraps,
   never competes"). The warm-policy contract is tested.
2. **Activation as a shared model.** One `ActivationModel` (additive nats
   scale) scores episodic retrieval; association spreading uses the same
   decay family and context-transfer factor, so all memory signals are
   commensurable and jointly ablatable.
3. **Knowledge lifecycle at the memory layer.** The trust boundary is now
   enforced in `SemanticMemory` itself (external-origin promotion ban),
   not only at decision time — defence in depth.
4. **Bounded everything.** Retrieval history (8 rows/node), association
   edges (budget), telemetry (5k/2k rows), candidate pools (cap), working
   buffers — long-run growth is bounded and measured.
5. **Schema v4 is additive only** — migrations v2→v3→v4 preserved,
   backup/restore verified over all 10 tables.

## 3. Algorithms implemented

- ACT-R base-level activation, exact and optimized-learning forms
  (Anderson & Schooler 1991; Anderson & Lebiere 1998 — equations only, no
  code copied, licenses respected).
- Partial matching with mismatch penalty and retrieval threshold
  (threshold made time-base-aware — off by default; see corrections).
- Evidence-weighted beta posterior with Kish effective sample size and
  beta lower-bound confidence (same estimator family as the Consolidator).
- Context-aware spreading activation with reliability and contradiction
  discounts; energy-clamped chained-recall evidence pool.
- Watermark-based incremental consolidation with convergence guarantee
  (tested equal to full-pass output).
- Retrieval-aware forgetting: 5-factor retention score with success-ratio
  modulation; protection rails (importance floor, semantic-fact backing).
- Paired statistics: bootstrap CI, Wilcoxon signed-rank (normal
  approximation, Abramowitz-Stegun erf), Cohen's d — numpy only.

## 4. Test results

- Full suite: **375 passed** (`python -m pytest tests/ -q`, 44.6 s locally).
- New: 49 tests in `tests/test_tek01_6_phase3_memory.py` — activation
  reference values; recency/frequency/outcome/context causal effects;
  retrieval-success persistence across backup/restore; evidence-count
  confidence layers; prior gates (cold start, ESS, neutral point,
  contradicted exclusion, non-terminal exclusion); spreading discounts;
  edge budget; lifecycle states; promotion guards (external ban);
  report-only resolution; context-sensitive trusted/hypothesis split;
  incremental-vs-full consolidation convergence; forgetting protections;
  telemetry bounds; dedup; snapshot roundtrip; integration contracts
  (evidence-mode trace, legacy mode preserved, warm-policy protection,
  episodic arbitration candidate, trust invariant with memory active,
  lifecycle hook, legacy loop untouched).

## 5. Benchmark comparisons (summary — details in ACCEPTANCE_STATUS.md)

| Exp | Result |
|---|---|
| E1 | full P@5 1.000; ablations: −match 0.050, −recency 0.400, −outcome 0.539, −context 0.838; legacy baseline ties at 1.000 (fair cue, p=1.0) |
| E2 | cross-context demotion 3.23 ranks (CI95 [−4.10, −2.06], d=−2.67) |
| E3 | wrong-guidance 0% vs 100% (recency on/off), 4/4 seeds (p=0.068 at n=4) |
| E4 | NEGATIVE: no arm difference (scenario too easy) |
| E5 | NEGATIVE: all arms 1.000 ± 0.000 succ50; labyrinth succ_mean 0.858 reproduces documented 0.8588 |
| E6 | p50 8.2 ms / p95 9.7 ms retrieval; bounded telemetry; 87 MB RSS |
| E7 | restore = uninterrupted (1.00, 4/4) |

## 6. Ablation results

E1 component ablations (precision@5, ground-truth corpus, 4 seeds):
partial-match terms are the dominant contributor (−0.95 when removed),
then recency (−0.60), outcome quality (−0.46), context discount (−0.16).
E3 isolates recency in the decision path (stale-evidence dominance 0% vs
100%). E5 confirms the memory arms do not differ from the memory-blind
arm on saturated decision benchmarks — an honest boundary of the current
GridWorld evaluation.

## 7. Remaining limitations

1. E4/E5 scenarios are saturated; a harder non-saturated decision/recovery
   benchmark is future work (memory value there is unproven, not claimed).
2. The absolute retrieval threshold (`tau`) is off by default; enabling it
   requires a controlled time base.
3. Association retrieval history and prior provenance are bounded
   summaries (8-row history) — sufficient for activation/forgetting, not a
   full audit trail of every access.
4. Benchmark statistics use n=4 seeds; effect sizes and CIs are reported,
   but statistical power is limited (Wilcoxon p=0.068 on a 4/4-consistent
   effect).
5. Arbitration scoring weights remain `none-v1` (uncalibrated) — Phase 7.
6. GridWorld-only evaluation; no cross-domain generalization claims.

## 8. Commits (tek01.6-dev, in order)

```
118f588 ci: workflow naming + branch filters for tek01.6-dev (maintenance)
7ef58fc chore(version): reconcile package metadata (0.6.0.dev0 / TEK01.6-dev)
d509502 docs(spec): status reflects verified Phases 0-2 (maintenance)
5061d7b feat(TEK01.6 P3.1): memory intelligence foundations (schema v4, activation, episodic retrieval)
d1f0832 feat(TEK01.6 P3.2+P3.3): evidence-aware prior + semantic knowledge lifecycle
24a2b48 feat(TEK01.6 P3.4+P3.5): lifecycle orchestrator + integration
ca135e2 feat(TEK01.6 P3): Phase 3 test suite (49 tests) + tau time-base fix
a1a74e4 bench(TEK01.6 P3.6): benchmark suite E1-E7 + results JSON
32ded05 docs(TEK01.6): flaky-test re-investigation appendix
db07462 docs(TEK01.6): Phase 3 acceptance status
d42a4da docs(TEK01.6): SPEC status Phase 3; CHANGELOG entry
(final docs/README/report commit — see git log)
```

## 9. Next recommended phase

**Phase 4 — Planning and Decision Quality** (per SPEC): separate
`predicted_success_probability` (calibrated on held-out outcomes) from
`expected_return`, add recovery planning and explicit abstention when no
candidate has sufficient evidence, and unify the routine-execution path
with arbitration. Recommended companion work: a non-saturated decision
benchmark (harder recovery / partial observability) so Phase 4 effects are
measurable — directly addressing the E4/E5 saturation documented here.
