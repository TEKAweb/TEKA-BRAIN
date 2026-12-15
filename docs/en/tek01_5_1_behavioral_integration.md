# TEK01.5.1 — Behavioral Integration Design (English summary)

Full Persian design: `docs/tek01.5.1/BEHAVIORAL_INTEGRATION.md`

## Principle

No artificial effect was introduced to make ablation deltas non-zero. Each
mechanism consumes only real data from its own subsystem, through its
documented pathway.

## Class A data-path fixes (always on; legacy-transparent)

- **A2** `AssociationEngine.retrieve_for_state(state, context)` — builds the
  key in the same format `EpisodicMemory.state_key` writes
  (`"<context>|sN"`).
- **A3** `SemanticMemory.facts_for_state(state)` + `KnowledgeStage` merges
  state-subject facts (cap 5 preserved).
- **A4a** in-loop routine outcome recording uses the loop's real context
  name; benchmarks seed routines under the real context.

## Class B — opt-in cognitive decision layer

`IntegratedCognitiveLoop(..., decision=CognitiveDecisionPolicy(...))`.
`decision=None` ⇒ byte-identical legacy behavior.

| Toggle | Mechanism | Real-data pathway |
|---|---|---|
| `wm_guard` | in-episode bump repetition ban | real bump (no movement) → WM (salience 0.9) → exclusion set → `QLearningAgent.act(..., exclude=...)` (identical RNG stream when unused) |
| `plan_execution` | plan strategies gain real semantics | policy plan steps executed with per-step precondition; explore = genuine uniform sampling; blocked/invalid ⇒ in-step safe fallback |
| `plan_min_evidence` | plan evidence gate (Phase-2 redesign) | plan steps execute only when `expected_success >= gate`; below gate ⇒ agent policy (exploration preserved). 0.0 = measured v1 behavior |
| `assoc_prior` | memory bootstrap | fires only on **cold Q rows** (no information); weighted by spreading activation energy × positive reward; marks retrieved experiences (feeds forgetting usefulness) |
| `fact_guidance` | consolidated-knowledge guidance | context-scoped `state:<s>` facts; reward-guidance on cold policy; high-confidence failure facts avoided even over planned steps; foreign-context facts never applied |
| `meta_steering` | metacognitive command | real per-strategy success rates (recorded in-loop) adjust policy/explore candidate expectations with shrinkage: `adj = expected + 0.2×(rate−0.5)`, n≥5; routine confidence untouched |

## E15 semantics at the architecture level

`after_episode` (both `CognitiveDecisionPolicy` and
`AdaptiveRoutineManager`): delivered (completed ∧ no precondition break ∧
episode success) ⇒ success; precondition break ⇒ failure (the only collapse
feed); completed-but-episode-failed ⇒ neutral, traceable event, no penalty.

## Why opt-in

All TEK01.5 experiments (E1–E16) and artifacts were produced under legacy
behavior. Making the cognitive mode default would break longitudinal
comparability. Default stays legacy; the cognitive mode carries its own
benchmark suite (`benchmarks/behavior/`) and an honest acceptance table
(`ACCEPTANCE_STATUS.md`).

## Documented design iteration

The first `assoc_prior` design gated on a small Q-gap (≤0.01) and fired
10,132 times in 60 episodes, hijacking exploration (2/30 success vs legacy
29/30). The corrected contract gates on a **cold Q row** (zero information).
The iteration is preserved in git history with its reason — no number hidden.
