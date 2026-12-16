<p align="center">
  <img src="media/brand/teka_banner_1080x360.jpg" alt="TEKA BRAIN — cinematic brand banner" width="100%"/>
</p>

<h1 align="center">TEKA&nbsp;BRAIN</h1>

<h3 align="center">The Rise of a New Intelligence — an offline-first experimental cognitive architecture</h3>

<p align="center">
  <b>Perceive · Remember · Retrieve · Arbitrate · Act · Evaluate · Consolidate</b><br/>
  <sub>TEKA — MADE FOR TECHNOLOGY · INNOVATE. BUILD. LEAD.</sub>
</p>

<p align="center">
  <a href="#quick-start"><img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white"></a>
  <img alt="Tests" src="https://img.shields.io/badge/tests-432%20passing-2EA043">
  <img alt="Runtime" src="https://img.shields.io/badge/runtime%20deps-NumPy%20only-F7B32B">
  <img alt="Network" src="https://img.shields.io/badge/network-I%2FO%20free-8250DF">
  <img alt="Target" src="https://img.shields.io/badge/hardware-4%20GB%20%2F%20Windows%2010-0D6EFD">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-C62052"></a>
  <img alt="Status" src="https://img.shields.io/badge/generation-TEK01.7--dev%20%7C%20Phase%204-FF8C42">
</p>

---

> **TEKA BRAIN (generation TEK01)** is a lightweight, **offline-first** cognitive
> architecture inspired by biological brain principles. It is an **experimental research
> system**, not a product: every capability on this page is reported together with the
> test or benchmark that verifies it, and **negative results are documented, not
> hidden**. The project makes **no** claims of AGI, consciousness, genuine emotions, or
> human-level reasoning.
>
> This is the international (English) front page — the Persian version lives in
> [README.fa.md](README.fa.md).

---

## 🎬 The cinematic trailer

<p align="center">
  <img src="media/brand/teka_trailer_rise.mp4" alt="TEKA BRAIN — THE RISE OF A NEW INTELLIGENCE (cinematic brand trailer)" width="640"/>
</p>

<p align="center">
  <i>“TEKA — THE RISE OF A NEW INTELLIGENCE.” — the official brand trailer (MP4 above).</i>
</p>

<p align="center">
  <a href="media/brand/teka_teaser_v2.mp4">
    <img src="media/brand/teka_teaser_v2.gif" alt="TEKA BRAIN — 10-second premium cinematic teaser (click for the full MP4)" width="600"/>
  </a>
</p>

<p align="center">
  <i>10-second premium teaser — click the frame for the full MP4 ·
  first brand trailer: <a href="media/brand/teka_teaser_v1.mp4">teaser v1</a></i>
</p>

## What TEKA BRAIN is

A Q-learning / Watkins Q(λ) core learns in a 9×9 GridWorld family. Around it, a complete
cognitive stack runs as one auditable machine:

- a **14-stage integrated cognitive loop** (perceive → context → working memory →
  associations → routine selection → knowledge → planning → act → execute → observe →
  store → learn/evaluate → consolidate → metacognition) with fully replaceable stages;
- **four memory systems** (episodic, semantic, procedural, associative) on a versioned
  SQLite store with migrations, corruption quarantine, bounded retrieval history,
  backup/restore and snapshot verification;
- a **central arbitration engine** — subsystems propose structured candidates with typed
  evidence; the engine scores trust, utility, risk and uncertainty, resolves conflicts,
  and can explicitly **abstain** (patterns studied from Soar, ACT-R, OpenCog and Nengo —
  zero code copied, licenses respected);
- **memory intelligence** (TEK01.6 Phase 3): ACT-R-inspired activation, evidence-aware
  associative priors, an auditable knowledge lifecycle and a bounded memory lifecycle —
  detailed below;
- **planning & decision quality** (TEK01.7 Phase 4): an explicit goal state machine, a
  rule-based planning engine with six constraint classes, anti-fabrication outcome
  prediction, a configurable 9-criterion decision policy with mandatory 8-part
  explanations, and a full observation→calibration lifecycle — detailed below;
- a **routine registry** — discovery → validated versioned records → confidence-gated
  selection → controlled execution → adaptive collapse/rollback;
- a lightweight **planner** (subgoals, alternatives, evidence comparison);
- extended **metacognition** with calibration-aware abstention;
- an **offline-first external-AI boundary** (authorization tokens, validation gates,
  provenance, quarantine — real connectors intentionally not implemented).

<p align="center">
  <img src="docs/figures/diagram_tek016_architecture_en.png" alt="TEKA BRAIN cognitive architecture (TEK01.6)" width="860"/>
</p>

<p align="center">
  <sub>Every arrow above is a tested data path — the TEK01.5 audit proved that
  unconnected components are worthless, so nothing here is decorative.</sub>
</p>

Details: [docs/tek01.6/research_comparison.md](docs/tek01.6/research_comparison.md) ·
[docs/tek01.5/ARCHITECTURE.md](docs/tek01.5/ARCHITECTURE.md).

## 🧠 Memory Intelligence — TEK01.6 Phase 3

Phase 3 rebuilt the memory layer into an **evidence-aware, context-sensitive, bounded**
system. Nothing was added for feature count; every mechanism below has a measured
behavioral effect and a test.

<p align="center">
  <img src="docs/figures/diagram_tek016_memory_en.png" alt="TEKA BRAIN memory intelligence data flow (TEK01.6 Phase 3)" width="860"/>
</p>

**1 · ACT-R-inspired activation.** Every episodic memory carries an activation score

```
A = B + S + P − M + O          (all terms in nats — one coherent log scale)
B = ln Σ (Δt_j)^−d             base level: recency + frequency (exact form)
                              or  α + ln n − d·ln T (persistence-friendly form)
```

adapted to TEKA's own SQLite storage (presentations = creation + successful retrievals,
bounded to the 8 most recent per memory). Retrieved items return a **per-term
breakdown**, so every ranking decision is explainable.

**2 · Retrieval-success tracking.** A memory that proved useful counts as a
presentation (feeding future base levels); a memory that proved useless does **not** —
and feeds retrieval-aware forgetting instead. The history is bounded (8 rows per node,
schema v4) and survives backup/restore.

**3 · Evidence-aware associative prior.** The old prior counted only positive rewards
(a documented blind spot). The new estimator weighs **positive and negative resolved
outcomes** with recency decay, computes a unit-independent **Kish effective sample
size**, and refuses to recommend anything below the evidence gate or the beta prior's
neutral point — a resolved failure is never a recommendation. Provenance (the exact
contributing experiences) travels into the decision trace.

**4 · Auditable knowledge lifecycle.** Semantic knowledge lives in four explicit states
— `verified · unverified · contradicted · superseded`. Evidence updates are explicit
records; promotion to verified is a rationale-recorded act that is **forbidden for
external-origin knowledge**; contradiction resolution is explicit, with a report-only
proposal for metacognition. The Phase 1.1 trust boundary is now enforced at the memory
layer *and* the decision layer.

**5 · Bounded memory lifecycle.** One maintenance cycle coordinates incremental
consolidation (watermark-based — verified to converge to the full-pass result),
retrieval-aware forgetting (old-but-useful memories are protected — tested against a
100-day budget cut), soft deduplication, bounded telemetry, and snapshot verification
(integrity + row-count parity over all 10 tables).

### Measured results (4 seeds · reproducible · no threshold tuned)

| Experiment | Result |
| --- | --- |
| **E1 retrieval quality** | full model precision@5 = **1.000** on a ground-truth corpus. Component ablations: removing partial-match → 0.050, removing recency → 0.400, removing outcome weighting → 0.539, removing context discount → 0.838 — **every term earns its place** |
| **E2 context relevance** | cross-context duplicates demoted **3.23 rank positions** (CI95 [−4.10, −2.06], p≈0.000, Cohen's d = −2.67) |
| **E3 cold-start safety** | stale-evidence wrong-guidance **0% with recency vs 100% without** (4/4 seeds) |
| **E4 policy recovery** | **negative result, reported honestly**: no arm difference on the classic-recovery scenario (it is too easy to separate them) |
| **E5 decision quality** | **negative result, reported honestly**: success 1.000 ± 0.000 in *all* arms — memory adds no learning speed on saturated GridWorld benchmarks; its measured value is retrieval quality and safety (E1–E3). The labyrinth `succ_mean` 0.858 reproduces the documented legacy 0.8588 baseline exactly |
| **E6 resources** | retrieval latency p50 **8.2 ms** / p95 **9.7 ms** at 5,000 experiences; database bytes stable across lifecycle cycles; event log bounded; peak RSS **87 MB** |
| **E7 interruption + restore** | full performance (1.00) after snapshot restore on 4/4 seeds |

Raw artifact: [`results/tek01_6/memory_intelligence.json`](results/tek01_6/memory_intelligence.json) —
paired per-seed statistics (bootstrap 95% CI, Wilcoxon signed-rank, Cohen's d), full
environment fingerprint. Acceptance details including the measured design corrections
made during the phase: [docs/tek01.6/ACCEPTANCE_STATUS.md](docs/tek01.6/ACCEPTANCE_STATUS.md).

## 🎯 Planning & Decision Quality — TEK01.7 Phase 4

Phase 4 added a complete planning stack (`teka_brain/planning/`) built **on top of** the
memory-intelligence layer through its public APIs only. One architectural rule governs
everything: **planning is never execution** — the package contains no execution path;
selecting a plan produces a recommendation that requires explicit external invocation.

**1 · Explicit goals.** Every goal is a first-class record with a six-state machine
(`proposed → active → blocked → completed / failed / cancelled`), deadlines, resource
constraints, preconditions, dependencies and provenance. Dependency cycles are rejected
at insertion (the rejected edge is rolled back), nesting depth is bounded, and ambiguity
must be declared explicitly — hiding it is impossible.

**2 · Rule-based planning.** Decomposition runs through named, versioned rules recorded
in goal provenance. The engine generates ≥ 2 candidate plans per goal with actions,
dependencies, resources, expected-outcome metadata and uncertainty metadata, then
validates six constraint classes — **resource · precondition · dependency · temporal ·
safety · execution** — and every rejection comes with an explicit, human-readable reason.

**3 · Predictions that refuse to lie.** The anti-fabrication granularity policy is the
heart of the phase:

| Evidence (verified observations) | What the system reports |
| --- | --- |
| n = 0 | **no number at all** — an explicit abstention, not a hidden estimate |
| n < 5 | interval only (95% Wilson) — no point estimate |
| n < 30 | point estimate on a documented **0.10 grid** — finer precision would be fabricated |
| n ≥ 30 | 4-decimal estimate + interval — still labelled `uncalibrated` until 30 verified prediction–outcome pairs exist |

Success probability, expected utility, expected cost, risk, epistemic vs aleatory
uncertainty and evidence quality stay **separate end-to-end** — nothing is collapsed into
one misleading "confidence" number.

**4 · Decisions you can audit.** A configurable nine-criterion policy (goal relevance,
utility, cost, resources, risk, uncertainty, constraint compliance, evidence reliability,
reversibility) scores every candidate with a documented basis string. Constraint-invalid
candidates are excluded *before* ranking regardless of raw score. Every decision carries a
mandatory **8-part explanation** (selected, alternatives, evidence per candidate, criteria,
rejection reasons, uncertainties, missing information, policy version) and the contractual
phrase *“Best candidate under the current policy and available evidence.”* Abstention is a
valid outcome, not a failure.

**5 · Observed outcomes feed calibration.** A deterministic ledger protects against
duplicate observations; delayed and missing outcomes are recorded as such and never
assumed successful. Calibration is **versioned for audit**: Brier, log loss and ECE with
documented fixed 10-bin binning; `calibrated` status requires ≥ 30 verified pairs, and the
tracker literally refuses to claim improvement below documented minimums.

### Measured results — benchmarks E1–E10 (pre-registered · deterministic seeds · all PASS)

| Benchmark | What it proves |
| --- | --- |
| E1 decomposition | rule-based subgoal decomposition, exact ordered match, provenance recorded |
| E2 dependencies | cycles rejected + edge rolled back; premature activation blocked; release on completion |
| E3 constraints | over-budget plans rejected with explicit reasons; valid plans pass |
| E4 prediction | n<5 withholds point estimates; 95% Wilson interval covers held-out frequency (train n=40 / eval n=60) |
| E5 memory | memory supplies 40 real observations; ablation switch zeroes it; single histories never become patterns |
| E6 calibration | proper scoring rules on held-out data (Brier 0.259→0.226 train→held-out); status gated by min-samples |
| E7 revision | pure-function revision; original plan byte-identical; provenance linked |
| E8 robustness | invalid candidate never selected under any policy tried |
| E9 abstention | zero evidence ⇒ honest abstention with the contractual phrase and structured clarification requests |
| E10 performance | full generation + validation **0.035 ms**; 1,000-sample calibration **2.99 ms** |

### Ablations A–E (same fixed dataset, honest reading)

| Variant | Prediction available | Calibration status | Best weighted score |
| --- | --- | --- | --- |
| A — TEK01.6 baseline | — (no planning stack existed) | — | — |
| B — planning, no memory | none | no-prediction | 0.565 |
| C — planning + memory | numeric (frequency) | uncalibrated | 0.8399 |
| D — + calibration | numeric | calibrated | 0.8579 |
| E — full Phase 4 | numeric | calibrated | 0.8579 |

**Honest notes:** memory changes the *information available* to predictions (that is its
measured role here); held-out ECE ≈ **0.148 means predictions are not yet well calibrated —
reported, not hidden**; all E1–E10 data is synthetic and deterministic; no autonomous
re-planning is claimed or implemented.

Raw artifact: [`results/tek01_7/benchmarks.json`](results/tek01_7/benchmarks.json) ·
Full documentation: [docs/tek01.7/](docs/tek01.7/) — BASELINE · ARCHITECTURE ·
PLANNING_MODEL · DECISION_QUALITY · CALIBRATION · BENCHMARKS · ACCEPTANCE_STATUS ·
PHASE_4_REPORT.

## ⚙️ TEK01.6 — architecture reinforcement (in progress on `tek01.6-dev`)

TEK01.6 is a deep, source-level transformation toward a *coherent, trustworthy, adaptive,
evidence-driven* architecture. Phases 0–3 are implemented and verified; nothing is
claimed beyond its evidence.

**Phase 0 — forensic baseline** (honest record): 295 tests, behavioral probes reproduce
the published labyrinth gap, file hashes + environment recorded. The three baseline-flaky
tests were re-investigated (2026-12-16): not reproducible at HEAD — environmental
transients, documented in the [baseline appendix](docs/tek01.6/PHASE_00_BASELINE.md).

**Phase 1.1 — semantic trust boundary.** An adversarial probe had proven an
external-unverified fact could steer action selection. Now: only `verified` knowledge can
directly control decisions; `unverified` remains a visible hypothesis; `contradicted` and
`superseded` are excluded; provenance travels into the decision trace; confidence is never
confused with verification.

**Phase 1.2 — action-mask contract.** When every action is excluded, agents raised the
problem silently by picking a banned action. Now a typed `NoValidActionError` is raised;
recovery exists only through an explicit, always-recorded `act_with_recovery` path — uniformly
across all six agent implementations; the legacy RNG stream is bit-identical.

**Phase 1.3 — weighted working-memory guard.** The episode-wide hard ban (a documented
negative result: 0.626 vs 0.859 legacy success rate in the labyrinth) was redesigned as a
recency-decayed *penalty signal* plus loop/no-progress detection (true BFS distance-to-goal),
a controlled recorded replan, and full explainability:

| labyrinth — learning-speed success rate | legacy | v1 hard ban | recent | **weighted (new)** |
| --- | --- | --- | --- | --- |
| `succ_mean` (4 seeds × 200 episodes) | 0.8588 | 0.6262 | 0.7863 | **0.7812** (parity with recent, +15.5pp vs v1) |
| success in last 50 episodes | 1.00 | 1.00 | 1.00 | 1.00 |

Raw artifacts: `results/tek01_6/probe_baseline.json` (before) vs
`results/tek01_6/probe_after_weighted.json` (after). Measured negative results stay in the
trace: a manhattan-based progress signal, a deterministic lowest-index tie-break, and an
over-strong penalty weight (0.6) each degraded the labyrinth before being repaired — all
documented in the acceptance file. The remaining ~7.8pp labyrinth delta vs legacy is kept
as an open, honestly-reported gap (no threshold was tuned to force a PASS).

**Phase 2 — cognitive arbitration engine** (`teka_brain/core/arbitration/`): structured
candidates with typed evidence, a trust table (verified 1.0 → external-unverified 0.10 →
contradicted 0.0), documented scoring terms, Soar-style conflict resolution, typed
abstention, and byte-identical traces under determinism.

**Phase 3 — memory intelligence**: see the section above — 49 new tests, a 7-experiment
reproducible benchmark suite, and two honest negative results kept on record.

## What is verified in TEK01.5.1 (all numbers from reproducible runs)

TEK01.5.1 made the seven components that TEK01.5's ablation had found "behaviorally inert"
carry real, measurable decision traffic — without artificial effects, and with the legacy
contract pinned:

| Area | Verified status |
| --- | --- |
| Evidence audit | live probe re-established every inertness root cause: 3 real data-path bugs (association key, knowledge subject, routine selector context) + zero decision consumers for stage outputs |
| Causal integration | opt-in cognitive decision layer (`teka_brain/core/decision.py`) with per-mechanism toggles; every mechanism consumes only its own subsystem's real data |
| Component effects | associations: removing the memory bootstrap costs −7.5pp recovery success (p=0.016, d=−1.32) and +7 episodes to 90% (p=0.031) in the interruption scenario; routines: +3.5 steps/episode when removed (p=0.008); working-memory guard: −26% real bumps (p=0.008) |
| E15 correction | routine outcomes moved to execution level: delivered=success, precondition-break=failure, completed-but-episode-failed=neutral (traceable); cleanly-executing routines no longer destroyed (goalflip exposure 1.00 vs legacy 0.06); genuinely-broken ones still collapse; rollback carries an explicit re-validation budget |
| Forgetting/consolidation | threshold sweep exposes a cliff (nothing archived ≤0.4, all ≥0.5); checkpoint consolidation 10× cheaper with identical facts and eval success |
| Long-term (cognitive mode) | 1,200 episodes: success stable 1.00; real interruption/restore (`integrity_check=ok`, zero behavioral drop); retrieval 0.917 constant; Brier 0.15→0.03; two independent runs **bitwise identical** |
| Resources | cold import ≈14 ms; cognitive-mode long run peaks ≈80 MB RSS — inside the 4 GB / Windows-10 target |
| Reproducibility | the TEK01.5 same-runtime bitwise contract extends to the cognitive decision mode; cross-runtime OpenBLAS policy unchanged |

## What was verified in TEK01.5 (base layer)

| Area | Verified status |
| --- | --- |
| Regression suite | **278 tests pass** (269 baseline preserved + 9 new TEK01.5 tests), twice from independent checkouts |
| Experiments E1–E16 | all 16 registry experiments re-run in isolated subprocesses; all PASS; field-level fresh-vs-HEAD determinism diff recorded |
| Cognitive loop | 14-stage loop with per-stage timing/errors; **end-of-episode defect found and fixed** (no more extra `env.step` per episode) |
| Routine system | registry (versioned, provenance, Wilson-LB confidence), controlled execution with safe fallback, adaptive collapse — verified; E15's claimed success advantage shown to be a simulation artifact |
| Memory | episodic/semantic/procedural/associative on SQLite with migrations, corruption quarantine, backup/restore — recovery tests pass |
| External AI boundary | no network-capable imports anywhere; external output always `unverified`, never consolidated into trusted knowledge (measured) |
| Long-term stability | 1,200-episode session: success stable at 1.00, RSS plateaus (65 MB), DB growth sublinear (dedup), retrieval 20/20, Brier 0.127→0.001, interruption + backup/restore recovery clean |
| Generalization | zero-shot transfer only where pretrained representations remain valid; masking goal-direction features collapses it to 0.00; from-scratch (150 eps) solves all 6 held-out variants; random baseline is non-trivial (0.15–0.48) |
| Ablation | honest finding: on the current workload the action policy is driven by the RL agent — 7 cognitive components were behaviorally inert (fixed in TEK01.5.1) |
| Reproducibility | same-runtime runs are bit-identical; the E12 cross-runtime sensitivity root-caused to **OpenBLAS `DYNAMIC_ARCH` CPU-kernel dispatch** — hash seeds and threading excluded by experiment |

## Quick start

```bash
pip install -e ".[dev]"                      # NumPy + pytest only
python -m pytest tests/ -q                   # 432 tests
python -m teka_brain.cli status              # CLI (17 read-mostly subcommands)
python -m teka_brain.experiments.registry    # experiment registry (E1–E16)
python -m teka_brain.experiments.tek01_7_benchmarks   # TEK01.7 planning benchmarks E1–E10 + ablations (≈2 s)
python scripts/verify_results.py --no-run    # artifact validation vs git HEAD
python benchmarks/behavior/tek01_6_probe.py  # TEK01.6 before/after guard probe
python benchmarks/memory_intelligence/run.py --skip e4,e5,e7   # fast memory benchmark (≈1 min)
python benchmarks/memory_intelligence/run.py                   # full suite (≈48 min, 4 seeds)
```

Offline by construction: the package performs no network I/O (grep-audited); the
external-adapter layer defaults to disabled and its refusal path is tested.

## Experiments

- **E1–E4** memory (stability, association, partial-cue, consolidation) · **E5**
  prioritized replay · **E6** adaptive forgetting · **E7** offline core vs hybrid +
  external-knowledge gate · **E8** routine discovery · **E9** active-list Q(λ)
  bit-exact equivalence · **E10** transfer · **E11** 7-component cognitive
  evaluation · **E12** structural transfer · **E13** routine-free vs routine-enabled ·
  **E14** frequency vs confidence selection with a deceptive-routine trap · **E15**
  static vs adaptive management under distribution shift · **E16** memory-assisted
  planning · plus resource workloads and TEK01.2 first-learning.
- TEK01.5–TEK01.5.1: `benchmarks/reproducibility` (E12 forensics + 12-config runtime
  matrix), `benchmarks/adaptive_learning`, `benchmarks/long_term`,
  `benchmarks/generalization`, `benchmarks/ablation`, component/interaction batteries.
- TEK01.6: `benchmarks/behavior/tek01_6_probe.py` (weighted-guard evidence) and
  `benchmarks/memory_intelligence/run.py` (Phase 3: retrieval quality with component
  ablations, context relevance, cold-start safety, recovery, decision quality,
  resources, interruption/restore).
- TEK01.7: `teka_brain.experiments.tek01_7_benchmarks` (Phase 4: goal decomposition,
  dependency reasoning, resource-constrained planning, prediction under uncertainty,
  memory contribution, held-out calibration, plan revision, decision robustness,
  abstention quality, performance — plus ablations A–E).
- Every result JSON carries pre-registered criteria, raw measurements, a PASS/FAIL
  verdict, resources, and a full environment fingerprint (NumPy/BLAS/CPU/hash-seed).

## Generations — the research roadmap

| Generation | Focus | Status |
| --- | --- | --- |
| TEK01.2 | first learning & memory foundations (E1–E4) | released (`v0.2.0-tek01.2`) |
| TEK01.3 | memory expansion: prioritized replay, adaptive forgetting, hybrid boundary, repairs B1–B7 | released (`tek01.3-release`) |
| TEK01.4 | routines, active-list Q(λ), transfer, 7-component evaluation (E8–E11) | released (`tek01.4-release`) |
| TEK01.4.1 | reliability: planning, extended metacognition, CLI observability (E13–E16) | released |
| TEK01.5 | deep audit: reproducibility forensics (E12 root cause), generalization, honest ablation | released |
| TEK01.5.1 | cognitive component behaviorization — seven inert components given measurable decision traffic | released |
| TEK01.6 | architecture reinforcement — trust boundary, action-mask contract, weighted WM guard, central arbitration engine, **memory intelligence**; lessons from Soar, ACT-R, OpenCog, Nengo | Phases 0–3 implemented & verified · [docs/tek01.6/](docs/tek01.6/) |
| TEK01.7 | planning & decision quality — explicit goals, rule-based planning with constraint validation, anti-fabrication prediction, auditable decisions, observation→calibration lifecycle, metacognitive abstention | **Phase 4 implemented & verified** · [docs/tek01.7/](docs/tek01.7/) |

## Honest limitations (selected — full list in docs/tek01.5/LIMITATIONS.md)

- Narrow benchmarks (9×9 GridWorld family); transfer findings do not generalize
  beyond this family and no general-intelligence claim is made.
- E4/E5 decision benchmarks are **saturated**: memory intelligence is measured in
  retrieval quality and safety (E1–E3), not learning speed, on these scenarios.
- Cross-runtime numeric portability requires `OPENBLAS_CORETYPE` pinning or the
  documented tolerance policy (per-seed zero-shot steps of 1/30).
- The arbitration scoring weights are documented defaults, not yet calibrated on
  held-out outcomes (`calibration_version: none-v1` recorded honestly).
- Three baseline-flaky tests were investigated (2026-12-16): not reproducible at
  HEAD; hardening remains a Phase 7 item.
- The Windows RAM-measurement unit bug was found and fixed; Windows remains
  untested on real hardware.

## Documentation

- **TEK01.7: `docs/tek01.7/`** — BASELINE (verified repository audit), ARCHITECTURE
  (A–J module map + planning/execution separation), PLANNING_MODEL, DECISION_QUALITY,
  CALIBRATION, BENCHMARKS (pre-registered E1–E10 + ablations), ACCEPTANCE_STATUS
  (17 criteria), PHASE_4_REPORT.
- **TEK01.6: `docs/tek01.6/`** — SPEC (the committed roadmap), Phase 0 baseline
  report (+ flaky-test re-investigation appendix), acceptance status (per-mechanism
  evidence and honest negatives), and the research comparison
  (Soar / ACT-R / OpenCog / Nengo — what we took, what we refused, why).
- TEK01.5.1: `docs/tek01.5.1/` — seven-component evidence audit, behavioral
  integration design, component experiments, interaction factorial + redesigns,
  E15 correction, forgetting/consolidation benchmarks, long-term validation,
  acceptance status, research summary; English summaries in
  `docs/en/tek01_5_1_*.md`; raw artifacts in `results/tek01_5_1/`.
- TEK01.5: `docs/tek01.5/` — Phase 0 baseline audit, code audit, capability
  matrix, technical debt, baseline reproduction, E12 root cause, E15 root cause,
  long-term stability, generalization report, ablation study, architecture,
  experiments, reproducibility, limitations, research summary, changelog.
- Persian project docs: `docs/*.md` (24 files) and [README.fa.md](README.fa.md);
  English release/audit docs: `docs/en/`.
- CI: `.github/workflows/ci.yml` — secret scan, architecture boundary check, full
  test suite (Python 3.11/3.12), artifact validation; branch filters cover
  `main`, `tek01.5-dev`, `tek01.6-dev`.

## Rules this project follows

Preserve baselines (never rewrite tracked result artifacts); never fabricate
capabilities or results; treat every prior report as a claim until independently
verified; document failures visibly; no secrets in the repository (scanned before
every push); never rewrite Git history or release tags.

## Join the TEKA army

<p align="center">
  <img src="media/brand/teka_recruit_poster.png" alt="JOIN THE TEKA ARMY — retro sci-fi recruitment poster" width="420"/>
</p>

The poster above is our style — the work is open science. TEKA BRAIN is MIT-licensed
and welcomes **developers, AI researchers, system architects, and designers**: start
with [CONTRIBUTING.md](CONTRIBUTING.md), run the 432-test suite, keep every claim
reproducible, and document your negative results.

> **TOGETHER WE ARE STRONGER.**

<div align="center">

**TEKA — MADE FOR TECHNOLOGY** · *INNOVATE. BUILD. LEAD.*

**Hashtags:** #CognitiveArchitecture #ArtificialIntelligence #MemoryIntelligence #PlanningAndDecisionQuality #ReinforcementLearning #QLearning #Metacognition #Calibration #ACTR #Soar #OpenCog #Nengo #SpreadingActivation #ArbitrationEngine #OfflineFirst #Reproducibility #Python #OpenResearch

<sub>MIT License — see [LICENSE](LICENSE) · Persian front page: [README.fa.md](README.fa.md)</sub>

</div>
