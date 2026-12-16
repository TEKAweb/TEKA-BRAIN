# TEK01.7 — Planning Model (Phase 2–3 documentation)

Status: implemented · Branch: `tek01.7-dev` · Modules: `teka_brain/planning/goals.py`, `teka_brain/planning/engine.py`

## 1. Goal representation (Phase 2 contract)

Every goal carries: unique id, description, desired state, priority ∈ [0,1],
deadline (optional), resource constraints (non-negative), preconditions,
dependencies, completion criteria, provenance, timestamps, and version.

**State machine** (all other transitions are rejected with `InvalidTransitionError`):

```
proposed → active → blocked → active … → completed | failed
   ↕                    ↘
cancelled ←──────────────→ failed → proposed (retry) | cancelled
```

- Activation requires **all dependencies completed** (checked, not assumed).
- Cycles are rejected at insertion and the rejected edge is **rolled back**.
- Nesting depth is bounded (`max_depth=6` default); `depth_of` raises beyond it.
- Ambiguity must be declared explicitly (`explicitly_ambiguous` + notes); hiding it is impossible.
- Serialization is canonical (sorted keys, `canonical_json()`), byte-identical across runs — used for regression hashing.

## 2. Planning engine (Phase 3 contract)

- **Decomposition** is rule-based only. Rules are explicit objects with a name, a condition, a subgoal generator, and a justification; the applied rules and their version are recorded in goal provenance (`decomposition.rules`, `rule_version`). No learned/opaque decomposition exists.
- **Candidate generation** produces ≥ 2 alternatives per goal (minimal, resource-aware, optionally routine) each carrying: ordered actions with dependencies, per-action resources, expected-outcome metadata (`success_probability=None` until evidence exists — this is contractual), uncertainty metadata (kind, basis, reduction path), total resources, makespan estimate, provenance.
- **Validation** checks six constraint classes — resource, precondition, action-dependency (DAG), temporal (deadline), safety (external effects require authorization), execution limits — and returns every rejection with an explicit, human-readable reason.
- **Revision** is a pure function: it returns a *new* candidate, leaves the original untouched, and links back via `revised_from`.

## 3. What is honestly NOT here

- No autonomous re-planning during execution (no executor exists in this codebase).
- No search-based planners (STRIPS solvers, HTN search); decomposition is deliberately rule-based for inspectability.
- No unbounded recursion anywhere; every aggregate has an explicit cap (depth 6, actions 64, subgoals 128).
