# TEK01.6 — TEKA BRAIN: Cognitive Architecture Reinforcement & Research Integration

> **Status: IN PROGRESS — Phases 0–3 implemented and verified on `tek01.6-dev`.**
> Spec committed on 2026-12-15 from the verified TEK01.5.1 baseline (`main`) as the
> roadmap for the next generation. Implementation proceeds on the dedicated
> `tek01.6-dev` branch, phase by phase, with focused commits, controlled experiments
> and honest reporting.
>
> - **Phase 0 (forensic baseline)** — IMPLEMENTED AND VERIFIED
>   (`docs/tek01.6/PHASE_00_BASELINE.md`).
> - **Phase 1 (trust boundary, action-mask contract, weighted WM guard)** —
>   IMPLEMENTED AND VERIFIED.
> - **Phase 2 (cognitive arbitration engine)** — IMPLEMENTED AND VERIFIED.
> - **Phase 3 (memory intelligence)** — IMPLEMENTED AND VERIFIED (with honest
>   negative results on saturated decision benchmarks —
>   `docs/tek01.6/ACCEPTANCE_STATUS.md` §Phase 3).
> - Phases 4–10 — NOT IMPLEMENTED (planned, unchanged below).
>
> Per-phase evidence and honest negative results live in
> `docs/tek01.6/ACCEPTANCE_STATUS.md`. Existing baselines (TEK01.2 → TEK01.5.1),
> their tests and their release tags remain untouched.

## Mission

Conduct a deep architectural and source-level transformation of TEKA BRAIN.

The objective is to build a more coherent, reliable, adaptive, evidence-driven
cognitive architecture.

This is not a feature-counting exercise.

The project must learn from established cognitive architectures, including:

- Soar
- ACT-R
- OpenCog AtomSpace
- Nengo

Study their actual public implementations, algorithms, architecture, and documented
limitations.

Do not blindly copy source code. Extract suitable architectural patterns, independently
implement them, and preserve license compliance.

The existing TEKA BRAIN architecture remains the foundation.

---

# PHASE 0 — FORENSIC BASELINE

Before implementation:

1. Inspect the complete repository.
2. Read all TEK01.5 and TEK01.5.1 documentation.
3. Inspect the source code of every cognitive subsystem.
4. Run the existing test suite.
5. Reproduce the current behavioral benchmarks.
6. Preserve the original baseline.
7. Record exact commit SHA, environment, dependency versions, and result hashes.

Do not claim tests pass if execution timed out or was incomplete.

Create a dedicated development branch from the verified TEK01.5.1 baseline.

Never rewrite existing Git history or modify previous release tags.

---

# PHASE 1 — CRITICAL CORRECTNESS AND TRUST REPAIRS

Investigate and fix the following verified source-level issues.

## 1. Semantic Trust Boundary

File: `teka_brain/core/decision.py`

The current `_state_facts` path does not filter facts by validation status.

A reproducible probe demonstrated that an external unverified fact can influence
action selection as `fact_reward`.

Required changes:

- Unverified facts must never directly control decisions.
- Contradicted facts must never directly guide actions.
- Superseded facts must be excluded from active reasoning.
- Evidence provenance must be preserved.
- Context compatibility must be checked.
- Confidence must not be confused with verification.
- Add adversarial tests for external unverified facts.

Required acceptance: no unverified, contradicted, or superseded fact can directly
change the selected action.

## 2. Action Mask and Empty-Allowed-Set Failure

File: `teka_brain/learning/rl/agents.py`

The current `QLearningAgent.act` may select an excluded action when every action is
excluded.

Implement explicit action validity handling. Separate:

- Environment-legal actions.
- Temporarily discouraged actions.
- Preferred actions.

If no valid action exists:

- Return an explicit no-valid-action state or raise a typed exception.
- Do not silently choose a prohibited action.
- Allow a controlled recovery mechanism.
- Record the relaxation or recovery decision.

Apply the contract consistently to all agent implementations.

Add tests for: all actions excluded; one legal action; no legal actions; random
agent; Q-learning agent; greedy and exploratory modes.

## 3. Working Memory Guard

The default episode-wide hard-ban behavior caused major performance degradation in
dense labyrinth environments.

Redesign the mechanism:

- Use legal-action masks.
- Make recent failure a weighted signal rather than an unconditional prohibition.
- Detect repeated-state/action loops.
- Detect lack of progress.
- Trigger replanning when necessary.
- Use a controlled fallback.
- Preserve explainability.

Do not claim the `recent` implementation is universally safe. Its existing labyrinth
gap must remain an acceptance test.

---

# PHASE 2 — COGNITIVE ARBITRATION ENGINE

Introduce a central module: `teka_brain/core/arbitration/`

Suggested components: `candidate.py`, `evidence.py`, `trust.py`, `scoring.py`,
`conflict.py`, `abstention.py`, `arbitration.py`, `trace.py`.

Every cognitive subsystem must produce structured proposals rather than directly
taking control of action selection.

A candidate must contain: candidate ID; source subsystem; proposed action or plan;
goal relevance; supporting evidence IDs; evidence count; estimated utility; estimated
risk; confidence; uncertainty; context; model version; expiration/freshness
information.

The arbitration engine must:

1. Collect proposals.
2. Validate trust and context.
3. Apply environment action constraints.
4. Estimate expected utility.
5. Account for uncertainty.
6. Detect conflicts.
7. Select a justified candidate or abstain.
8. Record a complete decision trace.

Keep the policy deterministic when deterministic mode is enabled.

Do not use arbitrary hard-coded weights as evidence of intelligence. Every scoring
term must have a defined interpretation and a benchmark.

---

# PHASE 3 — MEMORY INTELLIGENCE

Study ACT-R declarative memory and OpenCog AtomSpace.

## 3.1 Episodic and associative retrieval

Improve retrieval using: context compatibility; recency; frequency; retrieval
success; outcome quality; association strength; contradiction penalties; uncertainty.

Investigate an ACT-R-inspired activation model: base-level activation from recency
and frequency, combined with spreading activation from current context and a
partial-match score.

Keep the implementation lightweight and explainable. Do not import an entire
cognitive framework unless a benchmark justifies it.

## 3.2 Associative memory

The current action prior uses positive reward evidence without adequately
incorporating negative evidence. Replace it with an evidence-aware estimator.

Maintain: success count; failure count; context; effective sample size; confidence
interval; recency; retrieval history.

Require sufficient evidence before allowing an associative prior to override an
uninformed policy. Test both cold-start and policy-recovery scenarios.

## 3.3 Semantic knowledge

Introduce strict trust-aware knowledge retrieval. Knowledge records must preserve:
origin; validation state; evidence; context; timestamp; contradiction state;
supersession history.

Implement explicit conflict handling. Unverified knowledge may generate hypotheses,
but cannot silently become a trusted decision rule.

## 3.4 Memory lifecycle

Implement bounded working and telemetry buffers. Investigate: incremental
consolidation; retention policies; retrieval-aware forgetting; memory quality;
deduplication; snapshot consistency; long-term memory growth.

Forgetting must be evidence-driven, not arbitrary deletion.

---

# PHASE 4 — PLANNING AND DECISION QUALITY

Study Soar's operator proposal, comparison, selection, application, and impasse
handling. Implement an appropriate lightweight adaptation.

Separate: candidate generation; candidate evaluation; plan execution; execution
monitoring; replanning.

Correct the current distinction between expected return and probability of success.
Do not treat a transformed reward score as a calibrated probability. Introduce
separate fields: `predicted_success_probability`, `expected_return`,
`estimated_cost`, `risk`, `evidence_count`, `uncertainty`, `calibration_version`.

Probability estimates must be calibrated using held-out empirical data.

Add: goal decomposition; alternative plans; progress measurement; loop detection;
failure diagnosis; recovery planning; explicit abstention when no candidate has
sufficient evidence.

The planner must not assume that the greedy Q-policy is always the best available
plan.

---

# PHASE 5 — METACOGNITION AND CREDIT ASSIGNMENT

Correct attribution of strategy outcomes. The current implementation can assign the
same episode result to every strategy used during that episode.

Investigate more appropriate methods: per-decision outcome tracking; delayed credit
assignment; contextual strategy evaluation; uncertainty-aware strategy selection;
calibration monitoring; drift detection.

A strategy must not receive credit simply because it appeared somewhere in a
successful episode.

Use bounded telemetry and efficient long-term summaries.

Metacognition must be able to: detect poor strategy performance; recognize
insufficient evidence; recommend replanning; reduce confidence when calibration
degrades; abstain when the available knowledge is insufficient.

It must not override safety constraints or trust boundaries.

---

# PHASE 6 — LEARNING FROM OTHER COGNITIVE ARCHITECTURES

Create `docs/tek01.6/research_comparison.md`.

### Soar

Extract useful principles from: operator proposal and selection; working memory;
preference handling; impasses and subgoals; procedural learning.

### ACT-R

Investigate: declarative retrieval; base-level activation; spreading activation;
partial matching; retrieval thresholds; memory latency.

### OpenCog

Investigate: AtomSpace graph and hypergraph representations; typed relationships;
attention allocation; knowledge representation and inference.

### Nengo

Investigate: modular neural models; learning-rule separation; replaceable network
components; simulation and observability.

For every adopted mechanism, document: original architecture; relevant source files;
algorithmic idea; why it fits TEKA; what should not be copied; implementation plan;
license considerations; expected measurable benefit.

Do not copy entire projects or introduce large dependencies without evidence.

---

# PHASE 7 — SCIENTIFIC EVALUATION

Create controlled experiments for every major architectural change.

Required evaluation dimensions: success rate; recovery time; collision or
invalid-action rate; planning quality; retrieval precision and recall; calibration;
memory growth; runtime; peak RAM; stability after interruption; cross-context
transfer; negative transfer; abstention quality.

Use: multiple independent seeds; paired comparisons where appropriate; confidence
intervals; effect sizes; appropriate statistical tests; held-out environments;
ablation studies; interaction studies.

Avoid relying on a single saturated success metric. Retain every negative result.
Do not modify acceptance thresholds merely to obtain PASS.

---

# PHASE 8 — GENERALIZATION

GridWorld is not sufficient to demonstrate broad cognitive capability. Introduce
additional lightweight test domains. Examples: multi-goal navigation; partially
observable tasks; changing environments; delayed-reward tasks; resource allocation;
multi-step symbolic reasoning; novel combinations of previously learned skills.

Keep the same cognitive interfaces across domains. Separate domain-specific
environment logic from the cognitive core.

---

# PHASE 9 — SECURITY AND RELIABILITY

Preserve the offline-first architecture. Maintain: explicit permission boundaries;
untrusted external outputs; validated memory writes; audit trails; safe backups;
recovery after interruption; bounded memory use; dependency security; reproducible
experiments.

No external AI connector may be activated without explicit authorization.

---

# PHASE 10 — IMPLEMENTATION AND GITHUB

All code must remain in the official repository.

Use the authenticated Git identity: Name `Mohammad Sadeghi`, Email
`298368160+mhmdsdqi87-cloud@users.noreply.github.com`.

Never request or expose credentials in chat. Use focused commits with meaningful
messages. Do not force-push. Do not modify previous release tags. Do not merge or
publish a release without explicit authorization.

Fix stale project metadata: the uploaded snapshot reports TEK01.5.1 in CHANGELOG.md
but retains older package and release identifiers in `pyproject.toml` and
`teka_brain/__init__.py`. Synchronize versions only after verifying the intended
release policy.

---

# FINAL ACCEPTANCE PRINCIPLES

TEKA BRAIN must demonstrate:

1. Trusted knowledge cannot be bypassed.
2. Invalid actions cannot silently be selected.
3. Memory retrieval contributes measurable value.
4. Planning improves decisions in suitable tasks.
5. Metacognition correctly evaluates strategies.
6. The system recognizes uncertainty and can abstain.
7. Components work together without harmful interactions.
8. Performance remains viable on limited hardware.
9. All claims are independently reproducible.

For every feature, classify: IMPLEMENTED AND VERIFIED · IMPLEMENTED BUT NOT FULLY
VERIFIED · EXPERIMENTAL · NOT IMPLEMENTED · FAILED / NEGATIVE RESULT.

Do not claim AGI, consciousness, or genuine emotions.

The final objective: build a coherent cognitive system in which perception, memory,
learning, reasoning, planning, action, and self-evaluation work together through
explicit, testable mechanisms.

A smaller architecture with proven causal interactions is better than a larger
architecture full of disconnected modules.
