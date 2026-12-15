# TEK01.5 — Research Summary

Date: 2026-12-15 · Branch `tek01.5-dev` (from `9905c9b`) · Guiding principle:
*more reliable, more generalizable, more reproducible, genuinely useful — not
merely larger.*

## 1. Questions TEK01.5 asked, and the evidence-based answers

**Q1. Are the reported baseline numbers real?**
Yes — with precise semantics. 269 tests pass (twice, independent checkouts); all 16
experiments PASS in isolated subprocesses; the E12 sensitivity numbers (0.875→0.375
mirror, C3 0.792→0.625) exist verbatim in the archived artifacts; the "42 MB / 2.8 s"
resource claim re-measured at 42.0 MB / 2.82 s. Two prior claims needed correction:
E15's "adaptive 0.11 vs static 1.00" is bad-exposure (lower is better), and its
static arm was hard-coded — the TEK01.5 real-env benchmark supersedes it.

**Q2. Why did E12 differ across runtimes?**
Not hash seeds, not threading, not NumPy SIMD flags — **OpenBLAS `DYNAMIC_ARCH`
CPU-kernel dispatch** changes `dgemv` summation order; training amplifies last-bit
differences through tie-breaking into discrete outcome flips. Established by a
12-configuration matrix with weight checksums (first divergence at the 25-episode
checkpoint in 8/8 seeds under forced foreign kernels; `SKYLAKEX` ≡ default).
Same-runtime runs are bit-identical.

**Q3. Is adaptive routine management actually better?**
It reduces harmful exposure an order of magnitude through a real mechanism
(1.00 → 0.06–0.09), but it does **not** improve success when the routine still
completes (shifted: 0.928 vs static 0.947 — honest negative), it cannot rescue a
policy that must be relearned (goalflip: all arms ≈0.01), and the registry's
rollback currently resets evidence rather than restoring skill. The original E15
success advantage was an artifact of its simulated fallback model.

**Q4. Is the architecture stable long-term?**
Yes for the tested envelope: 1,200 episodes, success 1.00 stable, RSS plateaus
(65 MB), DB growth sublinear (dedup), retrieval 20/20 throughout, Brier
0.127→0.001, interruption + backup/restore + integrity checks all clean, and all
five knowledge states (missing / conflicting / low-confidence / outdated /
unverified-external) correctly distinguished.

**Q5. Does the core generalize?**
Only narrowly, and honestly measured: zero-shot transfer survives exactly where
pretrained representations remain valid; masking goal-direction features collapses
zero-shot to 0.00 everywhere (bounding what E12's 0.875 actually means); few-shot
(15 eps) rescues the novel combination; from-scratch (150 eps) solves all six
held-out variants; the random baseline is non-trivial (0.15–0.48).

**Q6. Which components actually matter?**
The ablation's uncomfortable answer: on this workload the action policy is the RL
agent; seven cognitive components are behaviorally inert (they shape memory state,
observability and epistemics — not actions). Per-episode full-scan consolidation is
the main runtime cost. Making components behaviorally effective is the clear next
research direction — and it must be demonstrated by experiments, not asserted.

## 2. Engineering deltas (all evidence-driven, baseline verdicts preserved)

Confirmed & fixed: v2 loop end-of-episode re-run (extra real env step per episode);
association pathway permanently empty inside the loop; Windows RAM unit bug;
working-memory wall-clock decay (injectable clock); STREAMS registry drift;
restore_from dropping pragmas; verifier missing `*_ms` volatile pruning; four
experiments' cross-run DB state leak (per-run temp dirs); stale audit script and
six zero-caller dead functions removed. New guards: secret scanner, architecture
boundary checker, CI workflow (py3.11/3.12), reproducibility tests, full
environment fingerprints in every new artifact.

## 3. What failed / remains open

Open items and negative results are listed verbatim in `LIMITATIONS.md` §2–3
(behaviorally inert components; collapse-vs-static trade-off; rollback semantics;
forgetting never firing at 0.15; unbounded metacognition lists; v1/v2 loop
duplication; Windows hardware validation pending).

## 4. Recommended next research directions

1. **Behavioral closure of the cognitive loop**: let retrieved knowledge,
   associations and routine confidence actually modulate action selection, with
   the ablation benchmark as the acceptance test (the delta must become non-zero
   for the right reasons).
2. **Collapse-rule semantics**: distinguish "routine precondition-broken" from
   "episode failed while routine completed" (the shifted-scenario misclassification).
3. **Rollback redesign**: quality-based snapshot selection + explicit
   re-validation budget.
4. **Forgetting that engages**: retention thresholds calibrated to the dedup-
   bounded growth curve; measure retrieval-coverage vs memory-size trade-offs.
5. **Bigger worlds**: 11×11+ layouts and multi-goal tasks to test whether
   feature-based transfer scales with feature-dimension growth (the dim-8 negative
   result suggests caution).
6. **Multi-host reproducibility**: CI matrix with pinned `OPENBLAS_CORETYPE` to
   convert the tolerance policy into a bitwise contract on identical kernels.
