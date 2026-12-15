# TEK01.5.1 — Research Summary (English)

Full Persian summary: `docs/tek01.5.1/RESEARCH_SUMMARY.md` · Branch
`tek01.5.1-dev` · Guiding principle: components must demonstrably change what
the system learns, remembers, retrieves, plans and decides — or be honestly
labelled experimental.

## Q1. Why were seven components behaviorally inert?

Two independent cause classes, established by live probing (not by accepting
the prior diagnosis): **Class A** — three real data-path bugs (association
retrieval key, knowledge subject mismatch, routine selector context
namespace); **Class B** — no decision consumer at all (stage outputs never
reached ActStage; explore strategy was decorative; metacognition only wrote).

## Q2. Can components become causally load-bearing without artificial effects?

Yes — via an opt-in cognitive decision layer where every mechanism consumes
only real data from its own subsystem (no synthetic rewards; equal budgets
across arms). Legacy behavior is pinned: 295 tests green, rerun experiments
IDENTICAL vs HEAD, legacy trajectory unit-pinned.

## Q3. Which components actually change behavior?

- **Associations — yes, decisively**: in the interruption/restore scenario,
  removing the memory bootstrap costs −7.5pp recovery success (p=0.016,
  d=−1.32) and +7 episodes to 90% (p=0.031).
- **Routines — yes**: removing a validated routine costs +3.5 steps/episode
  (p=0.008); confidence now grows from real in-loop outcomes (0.464→0.741).
- **Working memory — with scope**: bumps −26% (p=0.008); the factorial
  exposed a real harm of episode-wide bans in dense mazes, and the
  `recent`-scope redesign halves it while beating legacy on classic.
- **Planning — partial**: fewer bumps (p=0.008); explore is now real.
- **Semantic knowledge & metacognition — experimental**: real traffic, no
  significant independent effect yet; redesign paths documented.
- **Consolidation — operational**: checkpoint scheduling 10× cheaper with
  identical knowledge and eval success; incremental 4.3× faster with a
  measured pattern-coverage loss (honestly documented).

## Q4. Does the E15 correction work?

Yes: genuinely-broken routines still collapse (shifted); cleanly-executing
routines are no longer destroyed when episodes fail for other reasons
(goalflip exposure 1.00 vs legacy 0.06, with 30 traceable neutral events);
after the goal returns, the surviving routine re-engages immediately; the
cost of preservation is measured (~1.5 episodes slower Q-relearning);
rollback now carries an explicit re-validation budget with full tracing.

## Q5. Is the cognitive mode stable long-term?

1,200 episodes: success stable 1.00; real interruption/restore with
`integrity_check=ok` and zero behavioral drop; retrieval 0.917 constant;
Brier improving 0.15→0.03; RSS ≈80 MB; two independent runs bitwise
identical (the TEK01.5 same-runtime contract extends to cognitive mode).

## Negative results kept visible

Saturated classic success (no improvement claim); wm_guard v1 harm in dense
mazes (misdiagnosed initially, corrected by the factorial — both analyses
preserved); the plan evidence gate was safe but not the labyrinth cure;
forgetting thresholds act as a cliff (0.4→0.5); incremental consolidation is
not output-equivalent; metacognition/semantic effects not significant at
these budgets.
