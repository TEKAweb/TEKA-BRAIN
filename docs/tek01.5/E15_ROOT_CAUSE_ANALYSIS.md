# TEK01.5 — Phase 4: E15 Adaptive Learning — Root Cause Analysis

Date: 2026-12-15 · Baseline `9905c9b` · Benchmark source
`benchmarks/adaptive_learning/run.py`; raw results
`results/tek01_5/adaptive_learning_benchmark.json` (2 scenarios × 5 arms × 8 seeds,
real GridWorld, real RoutineExecutor, real registry — no simulated outcome streams).

## 1. What the reported numbers actually were

The claim circulating from TEK01.4.1 ("Adaptive: 0.11, Static: 1.00") refers to
`bad_exposure_phase2` — the fraction of phase-2 trials in which the *broken* routine
was executed. Reading it as "adaptive performance degraded" inverts its meaning:
lower exposure is better. The same archived verdict also reports
`static_success 0.42` vs `adaptive_success 0.635` — adaptive was *better* on both
recorded metrics.

However, source inspection (Phase 1 §2.2) found two design problems in the original
E15:

1. The static arm's exposure is **hard-coded** (`tek01_4_1_adaptive/run.py:70`,
   `bad2 += 1` for every phase-2 trial) — it is a premise, not a measurement.
2. `success_phase2` divides by `PHASE1_TRIALS + PHASE2_TRIALS` — the field named
   "phase-2 success" actually averages over both phases.
3. Outcomes are simulated coin flips (`rng.rand() < rate`) and the post-collapse
   fallback is modeled as a fixed 50% success rate — no environment, no agent.

The baseline file is preserved unchanged; all conclusions below come from the new
real-environment benchmark.

## 2. Benchmark design (real mechanism, no hard-coding)

- Phase 1 (60 episodes, `classic`): the routine `down,down,down,right,right` is
  force-validated each episode (selector bootstrap), outcomes = *routine completed
  with no fallback AND the episode reached the goal* — a real, computed quantity.
- Phase 2 (80 episodes): the wall layout genuinely changes:
  - `shifted` — walls move (+1,+1); the routine's preconditions **still pass**
    (the routine remains functional; only the world around it changed);
  - `goalflip` — same walls, goal at the opposite corner; the routine completes but
    marches away from the goal (truly misleading).
- Arms: `static` (no updates after phase 1), `adaptive` (existing collapse rule),
  `conservative` (stricter collapse: ≥16 outcomes, recent-8 ≤ 0.2),
  `confidence_gated` (selector score gate 0.5), `rollback` (adaptive + rollback to
  the best historical snapshot, max 3 revalidations, then permanent abstention).
- Agents/environments/seeds identical across arms (seed set [11,23,37,53,71,89,107,131],
  `derive_seed` streams).

## 3. Results (mean over 8 seeds; exact values in the JSON)

### shifted scenario

| Arm | exposure | success | recovery ep | first collapse | calibration error |
| --- | --- | --- | --- | --- | --- |
| static | **1.000** | **0.947** | 13.75 | — (never collapses) | 0.297 |
| adaptive | 0.062 | 0.928 | 15.25 | ep 64 | 0.376 |
| conservative | 0.087 | **0.947** | 13.75 | ep 66 | 0.260 |
| confidence_gated | 0.062 | 0.928 | 15.25 | ep 64 | 0.376 |
| rollback | 0.062 | 0.928 | 15.25 | ep 64 | 0.376 |

- C1 (adaptive arms limit exposure vs static): **TRUE** — exposure 1.000 → 0.062–0.087,
  produced by the real collapse mechanism (collapse at phase-2 episode ≈ 4–6), not by
  construction.
- C2 (adaptive success ≥ static): **FALSE** — static 0.947 vs adaptive 0.928. In this
  scenario the routine still completes cleanly, so the collapse discards a
  **still-useful** routine; static is marginally *better*. Honest negative result.
- `conservative` matches static's success while still limiting exposure (0.087) —
  the best trade-off in this scenario.
- Rollback did **not** increase exposure (see §4).

### goalflip scenario (hard shift)

| Arm | exposure | success | recovery | calibration error |
| --- | --- | --- | --- | --- |
| static | 1.000 | 0.008 | none within 80 eps | 0.642 |
| adaptive | 0.078 | 0.008 | none | 0.578 |
| conservative | 0.092 | 0.009 | none | 0.570 |
| confidence_gated | 0.078 | 0.008 | none | 0.578 |
| rollback | 0.078 | 0.008 | none | 0.578 |

- C1: TRUE. C2: TRUE but vacuous (all arms ≈ 0.01 — the task is beyond the 80-episode
  adaptation budget for every arm). **No management strategy rescues adaptation here**;
  the honest conclusion is that routine management cannot compensate for a policy
  that must be relearned.

## 4. Behavioral findings about the existing components

1. **Collapse is real and fast** (phase-2 episode ≈ 4–6 after ≥10 outcomes with
   early-window ≥0.6, recent-5 ≤0.15). The default rule treats "episode failed while
   routine completed" as routine failure — in `shifted` this misclassifies a
   functional routine.
2. **Rollback in the current registry resets evidence instead of restoring skill.**
   All history snapshots carry `version=1` (no re-registration happened), so
   `rollback(to_version=1)` restores the *first* outcome snapshot (occ≈1) — the
   selector then lacks evidence and abstains permanently. Rollback behaved as an
   evidence reset, not graceful recovery (measured: exactly 1 rollback attempt per
   seed, exposure equal to adaptive). Improvement direction: snapshot selection by
   outcome quality, not by version tag (documented, not changed — baseline
   preservation).
3. **Confidence gating adds nothing over collapse** in these scenarios: with the
   phase-1 confidence ≈ 0.6 and slow-moving Wilson-LB statistics, the 0.5 gate never
   binds before collapse fires.
4. **Calibration is asymmetric**: predicted confidence (~0.6) *underestimates* real
   success in `shifted` (error 0.30–0.38) and *massively overestimates* it in
   `goalflip` for the static arm (0.642). Static's frozen confidence is the most
   miscalibrated — quantitative support for feeding real outcomes back.
5. **Static's harm is real but modest here**: executing the stale routine costs a few
   wasted steps (bump totals ≈ 0 because preconditions fail cheaply); the agent's own
   policy does the recovery either way.

## 5. Answers to the spec's questions (evidence-based)

- *Why did adaptive performance degrade?* It did not — the reported "0.11 vs 1.00"
  is bad-exposure (lower is better). Under a real environment, adaptive management
  limits stale-routine exposure by an order of magnitude.
- *Does the controller overreact to noise?* In `shifted`, yes: it collapses a routine
  whose preconditions still pass, because outcome failures during re-adaptation are
  attributed to the routine (0.928 vs 0.947 success).
- *Is confidence calibrated?* Directionally yes, but slowly; frozen (static)
  confidence is worst (0.64 error under hard shift).
- *Catastrophic forgetting / oscillation?* None observed in the agent (recovery in
  14–15 episodes in `shifted`); oscillation was bounded (1 rollback event per seed).
- *Is the training distribution appropriate?* The original E15's fixed 10%/50%
  outcome simulation flattered adaptive management; with real dynamics its success
  advantage disappears (`shifted`).
- *Is the static baseline advantaged?* In `shifted`, inadvertently yes — the scenario
  does not actually break the routine, so "do nothing" is optimal. The scenario is a
  fair test of *misleading* routines only in `goalflip`, where no arm succeeds.

## 6. Verdict

- Adaptive routine management **does** limit harmful exposure (C1 TRUE in both
  scenarios, real mechanism).
- Adaptive management **does not** improve phase-2 success over static when the
  routine still completes (`shifted`: 0.928 vs 0.947) — honest negative result; the
  original E15 claim of a success advantage (0.635 vs 0.42) is an artifact of its
  simulated fallback model.
- Recommendation adopted in TEK01.5: keep collapse as a safety valve, prefer the
  conservative rule when routine completion (not episode outcome) defines breakage,
  and treat rollback as evidence-reset until its snapshot semantics are improved.
  No library behavior was changed by this benchmark.
