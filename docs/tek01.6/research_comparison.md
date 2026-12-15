# TEK01.6 — Research Comparison: Lessons from Established Cognitive Architectures

> Status: **RESEARCH INTEGRATED (Phases 0–2 implemented on `tek01.6-dev`).**
> Baseline: TEK01.5.1 (`main`, commit `7204361`). This document is the required
> Phase 6 deliverable of `docs/tek01.6/SPEC.md`. It records, for every mechanism
> TEKA adopted, the original architecture, the algorithmic idea, why it fits
> TEKA, what was deliberately **not** copied, the license situation, and the
> expected measurable benefit. Zero source code was copied from any of the
> studied projects; every adoption is an independent re-implementation of an
> architectural pattern, scoped down to TEKA's existing interfaces.

Studied architectures (public implementations and documentation):

- **Soar** — operator proposal / preference semantics / impasse handling
  (soar.eecs.umich.edu manual; Laird 2022 introduction, arXiv:2205.03854).
- **ACT-R** — declarative memory activation, base-level learning, retrieval
  threshold, latency (act-r.psy.cmu.edu papers and tutorials).
- **OpenCog AtomSpace** — typed (hyper)graph knowledge records, TruthValues,
  ECAN attention allocation (github.com/opencog/atomspace; Wikipedia overview).
- **Nengo** — Neural Engineering Framework, modular ensembles, replaceable
  backends, probes/observability (nengo.ai; Bekolay et al. 2014, PMC3880998).

---

## 1. Soar → TEKA Cognitive Arbitration Engine (Phase 2, implemented)

| Field | Content |
|---|---|
| Original architecture | Soar: production rules **propose operators** in working memory; a central **decision procedure** selects one via explicit **preference semantics**; insufficient knowledge produces an **impasse**, which automatically creates a **subgoal** instead of a silent default action. |
| Relevant source concept | Soar decision cycle + preference semantics (Soar manual ch. 2, "Preference Semantics"; impasse-driven subgoaling). |
| Algorithmic idea adopted | (a) Subsystems **propose**, they do not decide. (b) Preferences are explicit, inspectable records (including negative preferences). (c) When knowledge cannot justify a selection, the system **abstains/impasses** rather than guessing. |
| TEKA implementation (independent) | `teka_brain/core/arbitration/`: `candidate.py` (structured proposal = "operator"), `conflict.py` (preference-style `avoid_actions` conflicts with deterministic resolution), `abstention.py` (typed impasse with reason + recommended fallback), `arbitration.py` (central decision pipeline), `trace.py` (full decision record). Wired opt-in into `CognitiveDecisionPolicy._safe_fallback` (`decision.py`): rl_policy / semantic_fact / association / planner produce candidates with real evidence. |
| Why it fits TEKA | TEK01.5's audit showed subsystem outputs were never consumed; TEK01.5.1 fixed that with direct mechanisms, but each mechanism still "grabbed" the action. Soar's proposal→arbitration pattern gives every subsystem a uniform voice without any of them owning the decision — exactly the coherence TEK01.6 demands. |
| What was NOT copied | Rule compilation (chunking), RETE-style production matching, the 8-cycle/decision-cycle timing model, Soar's working-memory wmes and RL-of-rules. These are heavy machinery TEKA does not need at its current scale; copying them would add complexity without a benchmark to justify it. |
| License | Soar is BSD-licensed. **Zero code copied** — pattern only. |
| Expected measurable benefit | Decision traces become uniform (`arbitration` source with per-candidate scores); abstention replaces unjustified guesses; legality violations become structurally impossible (candidates filtered by `legal_action_fn`). Verified by `tests/test_tek01_6_phase1_2.py` (determinism, conflict, abstention, integration). |

## 2. ACT-R → Weighted recency signals & evidence-based uncertainty (Phases 1.3 + 2, implemented)

| Field | Content |
|---|---|
| Original architecture | ACT-R declarative memory: chunk activation `A = B + Σ W·S + P·…`; **base-level learning equation** `B_i = ln Σ t_j^(-d)` (recency+frequency of use); **retrieval threshold** τ (below it, retrieval fails); latency `T = F·e^(-A)`; activation adds noise → uncertainty grows with fewer rehearsals. |
| Relevant source concept | Base-level learning + retrieval threshold + subsymbolic uncertainty (ACT-R 6 tutorial; Anderson & Lebiere). |
| Algorithmic ideas adopted (scaled down, honestly) | (a) A **decayed recency kernel** `(1/(1+age))^d` over *step counts* (deterministic surrogate of `t^(-d)`) weights recent failures in the working-memory guard — a signal, not a ban. (b) **Threshold semantics**: below a floor, "retrieval" (candidate selection) fails gracefully → abstention. (c) **Uncertainty from practice count**: `u = 1/sqrt(1+n)` with real update counts (`n_backups` added to `QLearningAgent`/`WatkinsQLambdaAgent`), mirroring ACT-R's practice-dependence of retrieval reliability. |
| TEKA implementation | `decision.py` `_wm_signal()` (penalty kernel + loop/no-progress detection), `_safe_fallback()` weighted scoring `score(a) = q(a) − w·penalty(a)`; `arbitration/scoring.py` uncertainty term; `agents.py` `n_backups` (real measurement, serialized additively, backward compatible). |
| Why it fits TEKA | The failed episode-wide hard ban (documented labyrinth collapse 0.62–0.65 vs 0.86 legacy) was an all-or-nothing rule. ACT-R's graded activation is the principled replacement: recent evidence matters more, old evidence fades, and nothing is ever absolutely forbidden except the immediate repeat. |
| What was NOT copied | Full activation equation with spreading activation sources and partial-mismatch penalties (Phase 3 scope — must first show measurable retrieval benefit on TEKA benchmarks); latency model (no perceptual-time semantics in TEKA); noise terms (breaks determinism requirement). |
| License | ACT-R research code is LGPL-style; **zero code copied** — equations from open publications, re-derived in TEKA's own parameterization. |
| Expected measurable benefit | Labyrinth `succ_mean` for the `wm_weighted` arm must close the gap toward legacy (acceptance: ≥ `wm_recent_v2`, target ≈ legacy) while keeping classic parity — measured in `results/tek01_6/probe_after_weighted.json` against `probe_baseline.json`. |

## 3. OpenCog AtomSpace → Typed evidence with validation state (Phase 2 evidence layer, implemented)

| Field | Content |
|---|---|
| Original architecture | AtomSpace: in-RAM metagraph of typed **Atoms** carrying **TruthValues** (probabilistic, separate from definition) and **AttentionValues**; ECAN allocates attention economically to control combinatorial explosion. |
| Relevant source concept | "Typed knowledge records with explicit truth/attention values" (atomspace README; OpenCog overview). |
| Algorithmic idea adopted | Every piece of evidence referenced by a decision carries a **type** (`kind`), a **validation state** (`verified/unverified/contradicted`), an **origin** (`internal/external`), a **context**, and a **creation step** — i.e., truth is metadata on evidence, not a boolean inside the consumer. This is exactly the layer TEKA's Phase 1.1 trust boundary needed at arbitration level. |
| TEKA implementation | `arbitration/evidence.py` (`Evidence` + factories from facts/associations/Q-values/routines), `arbitration/trust.py` (`TrustPolicy` table mapping `(origin, validation_status, context-match) → weight`; contradicted → 0.0; context mismatch → discount). |
| Why it fits TEKA | TEKA already stored provenance in `semantic_fact`; the missing piece was making the *consumer* respect it everywhere. The AtomSpace pattern (truth as attached metadata) made the trust table expressible as data, not scattered ifs. |
| What was NOT copied | The hypergraph/metagraph store, Atomese query/execution language, graph rewriting, ECAN (economic attention) — TEKA's SQLite-backed memory is deliberately simpler; ECAN's economics have no measured need at TEKA's scale and would add a second control loop to validate. |
| License | **AtomSpace is AGPL-3.0** — a strong-copyleft license. Consequently: zero code copying, zero dependency import. Only the architectural pattern (metadata-typed evidence) is re-implemented independently. |
| Expected measurable benefit | Unverified/contradicted/superseded knowledge cannot steer arbitration candidates (adversarial tests in `test_tek01_6_phase1_2.py`); provenance visible in decision traces. |

## 4. Nengo → Observability & swappable-component discipline (cross-cutting, reinforced)

| Field | Content |
|---|---|
| Original architecture | Nengo: networks built from **Ensembles/Nodes/Connections**; learning rules are separate, composable objects; any component is inspectable via **Probes**; the same model runs on swappable backends (Reference, NengoDL, NengoLoihi). |
| Relevant source concept | "Model = declarative composition; observability built-in; backend = replaceable implementation." |
| Algorithmic idea adopted | Uniform component contracts + full observability as a first-class feature. TEKA already had replaceable stages (`replace_stage`) and stage stats; TEK01.6 completes the discipline by making the *decision itself* fully probe-able: `ArbitrationTrace` records received proposals, trust evaluations, legality filters, scores, conflicts, abstention — replayable and deterministic (`to_dict` excludes wall-clock so identical inputs produce identical traces). |
| Why it fits TEKA | The trust-repair acceptance criterion ("prove no unverified fact can change the action") is only demonstrable if every decision is recorded deterministically. Nengo's probe discipline is the design precedent. |
| What was NOT copied | Neural simulation machinery (NEF, neuron models, solver caches) — out of TEKA's abstraction level entirely. |
| License | Nengo family licenses are permissive/BSD-style variants (verify the current LICENSE before any hypothetical code reuse; TEKA took zero code). |
| Expected measurable benefit | Reproducibility: `test_engine_deterministic_mode_same_input_same_output` proves byte-identical traces for identical inputs; stage-level timings unchanged contract. |

---

## 5. Cross-cutting decisions (what we deliberately did NOT take)

| Tempting mechanism | Source | Why rejected (for now) |
|---|---|---|
| ECAN economic attention | OpenCog | Second control loop; no benchmark justifying it at TEKA's scale; hard to validate honestly. |
| Chunking / rule compilation | Soar | Requires production-system substrate TEKA does not have; benefit unproven for table-based RL core. |
| Spreading activation retrieval | ACT-R | Scheduled for Phase 3 with a controlled retrieval precision/recall benchmark; adopting it blind now would be feature counting. |
| Hypergraph knowledge store | OpenCog | TEKA's relational schema already enforces provenance/contradiction invariants; a graph DB would break reproducibility contracts. |
| Neural ensemble encodings | Nengo | Different abstraction level; conflicts with the lightweight, CPU-only mandate. |

## 6. License compliance summary

- Soar: BSD → pattern reuse only, no code, no attribution obligation; still credited here.
- ACT-R: open research publications; equations re-implemented; no code copied.
- OpenCog AtomSpace: **AGPL-3.0 → zero code, zero imports**; ideas only.
- Nengo: permissive family → zero code; observability pattern referenced.
- All TEKA additions are MIT-licensed original code within the TEKA BRAIN repository.

## 7. Verification hooks (evidence, not claims)

Every adoption above lands with tests or probes that can fail:

1. `tests/test_tek01_6_phase1_2.py` — 31 tests covering trust boundary adversarials, mask contract, weighted guard, arbitration determinism/conflict/abstention/integration.
2. `benchmarks/behavior/tek01_6_probe.py` — before/after arms (`legacy`, `wm_episode_v1`, `wm_recent_v2`, `wm_weighted`), results under `results/tek01_6/`.
3. Baseline hashes recorded in `docs/tek01.6/PHASE_00_BASELINE.md`.

Phases 3–8 of the SPEC (memory intelligence, planning quality, metacognition credit assignment, generalization domains) remain **PLANNED** and will follow the same research→implement→benchmark discipline.
