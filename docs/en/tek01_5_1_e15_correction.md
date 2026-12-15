# TEK01.5.1 — E15 Correction (English summary)

Raw data: `results/tek01_5_1/e15_corrected.json` · 8 seeds × 3 scenarios × 6
arms · Full Persian report: `docs/tek01.5.1/E15_CORRECTION.md`

## The correction

Routine-outcome semantics moved from episode level to execution level:

| Execution event | Legacy semantics | Corrected semantics |
|---|---|---|
| completed + episode success | success | success (delivered) |
| precondition broken | failure | **failure** (only collapse feed) |
| completed + episode failed | **failure** (misclassification) | **neutral** — no outcome; traceable event |

## Measured results (8-seed means)

- **shifted** (precondition genuinely breaks at step 5): corrected arms still
  collapse (collapse=1.0 per seed, exposure 1.00→0.06) — protection preserved;
  `rollback_corrected` ends `active` via rollback + explicit 5-outcome
  re-validation budget (all transitions traced in `events`).
- **goalflip** (routine executes perfectly, goal moved): legacy destroyed the
  perfectly-executing routine (completed=1.00, broken=0.00 yet final=invalid,
  exposure 0.06). Corrected arms keep it active (exposure 1.00) with 30
  traceable neutral events per run. Episode success unchanged (0.79 vs 0.80) —
  the correction claims no success gain, only de-misclassification.
- **goalflip_return** (goal restored in phase 3): corrected arms re-expose the
  surviving routine immediately (phase-3 exposure 1.00 vs legacy 0.00); honest
  cost: recovery-to-window 17.4 vs legacy 15.9 episodes (≈1.5 episodes) —
  preservation preserves execution competence, while Q relearning dominates
  the success-recovery metric. Reported as measured.

## Acceptance

C1 de-misclassification PASS · C2 real-collapse preserved PASS · C3 immediate
re-exposure after goal return PASS · C4 cost documented (~1.5 episodes) ·
C5 rollback/re-validation traceability PASS.
