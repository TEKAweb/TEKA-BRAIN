# TEK01.5.1 — Component Experiments & Acceptance (English summary)

Raw data: `results/tek01_5_1/*.json` (8 seeds × 10-12 arms × 3-5 scenarios) ·
Full Persian report: `docs/tek01.5.1/COMPONENT_EXPERIMENTS.md`,
`INTERACTIONS.md`, `ACCEPTANCE_STATUS.md`.

## Design

Per-component arms (each mechanism toggled independently), equal information
and budgets across arms (same env/agent seeds, same seeded routine, same
episode counts), multi-seed paired deltas, exact sign-flip permutation tests
(2^8) and paired Cohen's d — dependency-free. Scenarios: `classic` (standard
workload + shift recovery), `restore` (interruption: policy wiped, memory
kept), `labyrinth` (bump-dense serpentine maze, validated: all 57 free cells
reachable, optimal path 32).

## Key measured results

| Component | Verdict | Evidence |
|---|---|---|
| Associations (assoc_prior) | **EFFECTIVE** (scenario-scoped) | removing it in `restore`: −7.5pp recovery success (p=0.016, d=−1.32), +7 episodes to 90% (p=0.031) |
| Routines | **EFFECTIVE** | removing them: +3.5 steps/episode (p=0.008), −0.20 shift recovery (p=0.062); in-loop confidence fed by real outcomes (0.464→0.741) |
| Working memory (wm_guard) | **PARTIAL** | bumps −26% (p=0.008) on classic; v1 episode-wide bans were harmful in the dense maze (0.647 vs 0.769); `recent`-scope redesign halves the harm (0.730) and beats legacy on classic (0.935); residual gap documented |
| Planning (plan_execution) | **PARTIAL** | bumps −1.15 (p=0.008); explore strategy now real; evidence gate safe (neutral) |
| Semantic knowledge (fact_guidance) | **EXPERIMENTAL** | real traffic exists (context-scoped); no significant independent effect at these budgets |
| Metacognition (meta_steering) | **EXPERIMENTAL** | in-loop strategy stats recorded; adjustment runs; no significant independent effect yet |
| Consolidation | **PARTIAL** (operational) | checkpoint scheduling 10× cheaper with identical facts and final eval (14.9s→1.5s, succ 1.000); incremental 4.3× faster but misses pre-watermark patterns (1.33/2.00 — documented, not claimed equivalent) |

## Honest notes

- On the saturated `classic` workload, success remains ≈0.92 for every arm —
  no success-improvement claim is made; effects are on operational metrics
  (bumps p=0.008, episode length p=0.008, shift recovery p=0.062).
- The factorial isolated a real harm (wm_guard v1 in dense mazes) that the
  single-component analysis had misattributed; both analyses are preserved
  with full numbers, and the redesign was driven by that evidence
  (`wm_ban_scope="recent"`).
- Forgetting threshold sweep exposed a cliff (nothing archived ≤0.4, all
  archived ≥0.5) — the continuous policy is effectively binary in this
  workload.
- Long-term (1,200 episodes, cognitive mode): success stable at 1.00,
  real interruption/restore with `integrity_check=ok` and zero behavioral
  drop, retrieval 0.917 constant, Brier 0.15→0.03, two independent runs
  **bitwise identical**.
- Full suite: **295 tests green**; legacy determinism verified IDENTICAL vs
  HEAD for rerun experiments; boundary and secret-scan checks clean.
