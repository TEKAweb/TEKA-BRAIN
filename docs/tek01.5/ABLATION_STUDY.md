# TEK01.5 — Phase 7: Component Ablation Study

Date: 2026-12-15 · Source `benchmarks/ablation/run.py` · Raw results
`results/tek01_5/ablation.json` · 9 loop-level ablations × 4 seeds (200 training
episodes on `classic` + 50 recovery episodes on `shifted`) + an RL-level replay
pair (120 episodes × 4 seeds, with vs without prioritized replay).

## 1. Design

One component disabled at a time via the loop's public contracts (`replace_stage`
or constructor `None`s); everything else identical (same env seeds, agent seed,
budgets). Measurements: train success rate, episodes-to-90% (10-episode window),
shift-recovery success, loop errors, wall time, experiences stored.

## 2. Results (means over 4 seeds)

| Ablation | success | ep90 (median) | shift recovery | errors | wall (s) | experiences |
| --- | --- | --- | --- | --- | --- | --- |
| full (reference) | 0.94 | 30 | 0.82 | 0 | 18.2 | 7,779 |
| no_working_memory | 0.94 | 30 | 0.82 | 0 | 15.0 | 7,779 |
| no_associations | 0.94 | 30 | 0.82 | 0 | 16.9 | 7,779 |
| no_semantic | 0.94 | 30 | 0.82 | 0 | 14.7 | 7,779 |
| no_routines | 0.94 | 30 | 0.82 | 0 | 14.6 | 7,779 |
| no_planner | 0.94 | 30 | 0.82 | 0 | 14.1 | 7,779 |
| no_metacognition | 0.94 | 30 | 0.82 | 0 | 15.1 | 7,779 |
| no_consolidation | 0.94 | 30 | 0.82 | 0 | **4.0** | 7,779 |
| no_experience_store | 0.94 | 30 | 0.82 | 0 | **3.1** | **1,638** |
| replay off (RL pair) | 1.00 | — | — | — | — | — |
| replay on (RL pair) | 1.00 | — | — | — | — | — |

## 3. The uncomfortable finding (reported as required, not hidden)

**On this standard workload, seven cognitive components are behaviorally inert:**
working-memory retrieval, associations, semantic knowledge retrieval, routines,
planning, metacognition and consolidation change *none* of the behavioral metrics
(success, sample efficiency, recovery are identical to 4 decimals across arms).
The action policy is driven entirely by the Q-learning agent; the cognitive
scaffolding shapes memory content, observability and epistemic bookkeeping —
valuable, but currently not behaviorally load-bearing.

Two components do have measurable operational effect:

1. **Experience storage** (StoreStage): removing it cuts stored rows 7,779 →
   1,638 (the remainder comes from other writers) and wall time 15 → 3 s. Its
   removal does **not** change behavior — learning happens in
   `LearnEvaluateStage` independently — so episodic storage here is memory-keeping,
   not learning fuel.
2. **Consolidation** (when run per-episode in-loop): the dominant runtime cost
   (≈11–16 s per 200 episodes; full-table scans each episode). The long-term
   benchmark's checkpoint-based pattern is the recommended usage.

## 4. Interpretation

- This is a **workload-relative** result: components were designed to influence
  behavior through routines (execution paths) and knowledge (retrieval context);
  on `classic` with a confident Q-agent, the selector rarely selects routines and
  the planner always prefers the policy candidate — so the cognitive paths exist
  but carry no traffic. The generalization benchmark shows the loop *can* act
  (0.93–1.00 operational success), driven again by the restored Q.
- Honest conclusion: the architecture's current value is **state management,
  safety (external boundary), observability and epistemics**, not behavioral
  improvement on this benchmark. Claims of cognitive components "improving
  performance" are not supported at this stage and none is made.
- Removal/simplification of components is **not** justified by this study alone:
  they are the substrate the next research phase (behavioral closure) needs.

## 5. Replay pair (RL level)

With vs without prioritized replay at 120 episodes: 1.00 vs 1.00 final eval
success on `classic` — a null result at this budget (E5's own positive evidence
was measured on the harder random environment with a different protocol). Both
results stand as recorded; no cherry-picking.
