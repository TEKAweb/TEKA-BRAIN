# TEK01.7 Phase 4 — Architecture: Planning & Decision Quality

Version: 1.0 · Status: implemented as specified · Branch: `tek01.7-dev`

## 1. Research grounding (what was consulted)

- Classical AI planning: STRIPS-style preconditions/effects, partial-order ideas reduced to explicit dependency DAGs (no unbounded search).
- Hierarchical task networks: goal decomposition only via **explicit rules** with recorded provenance (no learned opaque decomposition).
- Expected utility theory: utility = weighted sum over configured criteria; probability and utility are kept separate end-to-end.
- Bayesian estimation: documented Beta/binomial prior for binary outcomes; empirical frequency for repeated observations; no invented priors.
- Forecasting literature: proper scoring rules (Brier, log loss), reliability diagrams, ECE with **documented fixed binning**; epistemic vs aleatory uncertainty distinction.
- Metacognition: calibrated confidence requires tracked prediction–outcome pairs; abstention is a first-class outcome, not a failure.

## 2. Hard boundary: planning ≠ execution

The TEK01.7 planning stack **contains no execution path**. Selecting a plan
produces a `DecisionRecord` with the exact wording
*"Best candidate under the current policy and available evidence"* and an
explicit `requires_external_invocation: true` field. Nothing in
`teka_brain.planning` calls actuaries, agents, LLMs, the gridworld, or any
effectuator. Execution is out of scope by design.

## 3. Module map (A–J)

| ID | Concern | Module | Notes |
| --- | --- | --- | --- |
| A | Goal representation | `teka_brain/planning/goals.py` | State machine `proposed→active→blocked→completed/failed/cancelled`, deadlines, resources, preconditions, dependencies, bounded nesting (max depth 6), cycle rejection, stable canonical serialization |
| B | Planning engine | `teka_brain/planning/engine.py` | Rule-based decomposition, candidate generation, constraint validation with explicit rejection reasons, plan revision |
| C | Candidate generation | part of B | Every candidate carries actions, dependencies, resources, expected outcome metadata, uncertainty metadata |
| D | Outcome prediction | `teka_brain/planning/prediction.py` | Strictly separates success probability / expected utility / expected cost / risk / uncertainty / evidence quality; `uncalibrated` until calibration evidence exists; refuses fabricated precision |
| E | Decision evaluation | `teka_brain/planning/decision.py` | Configurable policy over 9 criteria; 8-part explanation; uncertainty-aware ranking (never "pick max score" blindly) |
| F | Action selection | part of E | Emits recommendation + `requires_external_invocation`; abstention possible |
| G | Outcome observation | `teka_brain/planning/observation.py` | Prediction→observation→verification lifecycle, duplicate protection, delayed/missing outcome handling |
| H | Prediction calibration | `teka_brain/planning/calibration.py` | Versioned calibration states, Brier, log loss, ECE (fixed 10-bin), reliability bins, minimum-sample gates |
| I | Memory integration | `teka_brain/planning/memory_bridge.py` | TEK01.6 public APIs only; relevance≠causality labels; staleness/contradiction guards; ablation switch |
| J | Metacognitive reporting | `teka_brain/planning/metacog.py` | Evidence sufficiency, feasibility, uncertain assumptions, missing information, clarification requests, abstention |

## 4. Non-negotiables honored

1. Model-agnostic core, no mandatory external LLM/cloud/GPU (pure stdlib + numpy already in repo).
2. Backward compatible: legacy `core/goals.py`, `core/planning.py`, arbitration and memory surfaces untouched.
3. No fabricated success probabilities: insufficient evidence ⇒ `probability=None`, `calibration_status="uncalibrated"`, numeric abstention recorded.
4. Uncalibrated scores never masquerade as probabilities; predictions carry method, evidence refs, sample size, version, calibration status, timestamp.
5. Provenance preserved on goals, plans, predictions, decisions, observations, calibration updates.
6. Every subsystem independently testable; every capability ablation-measurable (benchmarks E1–E10, ablations A–E).
7. TEK01.6 Memory Intelligence intact: full suite must stay green; memory ablation E5 quantifies its contribution.
8. Limitations are recorded, not papered over (see PLANNING_MODEL.md §Limitations).

## 5. Data flow

```
goal (A) ──decompose──▶ subgoals (A)
   │                        │
   └──▶ candidates (B/C) ──validate──▶ valid candidates
              │                            │
              └── memory evidence (I) ─▶ predictions (D)
                                             │
                              policy evaluation (E) ─▶ DecisionRecord + explanation
                                             │                       │
                                        abstention?            external invocation (outside repo)
                                             │
                              observation (G) ─▶ verification
                                             │
                              calibration (H) ─▶ versioned calibration states
                                             │
                              metacognitive report (J)
```

## 6. Explicitly out of scope (recorded honestly)

- Autonomous re-planning during execution (no executor exists); plan *revision* is a pure function available to callers.
- Any communication engine integration (reserved boundary only).
- Learned/neural planning; all decomposition and scoring rules are explicit, inspectable, and versioned.
