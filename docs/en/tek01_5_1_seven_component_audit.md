# TEK01.5.1 — Seven-Component Evidence Audit (English summary)

Date: 2026-12-15 · Branch `tek01.5.1-dev` (from verified `tek01.5-dev` head
`a71f874`) · Full Persian audit: `docs/tek01.5.1/SEVEN_COMPONENT_AUDIT.md`

## Method

No prior diagnosis was accepted without re-verification. We re-read the code
of every stage and ran a live probe (`benchmarks/behavior/probe_inertness.py`)
against the exact TEK01.5 ablation configuration (60 episodes, seed 11).

## Findings (all measured, none assumed)

| # | Component | Runtime behavior | Root cause of inertness |
|---|---|---|---|
| 1 | Working memory | 5 items produced per step | `ctx.wm_items` has **zero** decision consumers (static grep: writer + CLI report only) |
| 2 | Associations | **0 retrieved per step** despite 5,063 edges | retrieval asked key `"5"`; experiences are stored as `"gridworld:classic\|s5"` (key mismatch → empty cue) — and no consumer existed anyway |
| 3 | Semantic knowledge | **0 facts per step** | consolidation writes subject `state:<s>`; the stage queried subject `gridworld:classic` (subject mismatch) — and no consumer existed |
| 4 | Routines | abstained 5,954/5,954 steps | selector context mismatch: `usage_contexts={"gridworld": 6}` vs actual context `"gridworld:classic"` → ctx_fit=0 → score 0.064 < 0.1 threshold; plus the loop never calls `record_outcome`, so validated confidence can never grow operationally |
| 5 | Planning | chose policy 5,161 / explore 793 / routine 0 | ActStage executes only the `routine` strategy; policy/explore plans are decorative (it re-samples `agent.act` either way) |
| 6 | Metacognition | 60 episode-end predictions recorded | `record_strategy_outcome` never invoked by the loop; calibration/strategy stats never steer any decision |
| 7 | Consolidation | 2 facts created in 60 episodes | output reaches behavior only through the (broken) knowledge pathway; per-episode full-table scan is the dominant runtime cost |

Two independent cause classes were established:

- **Class A — data-path bugs** (real bugs, fixed): A2 association key, A3
  knowledge subject, A4a selector context namespace.
- **Class B — missing decision consumers** (architecture gap, filled in
  Phase 1 by the opt-in cognitive decision layer).

Fixing A alone is insufficient (correct output, nobody reads it); fixing B
alone is insufficient (a consumer reading empty data). Phase 1 fixes both
together, in an opt-in mode so the TEK01.5 reproducibility contract
(278 tests, E1–E16 artifacts) stays intact.
