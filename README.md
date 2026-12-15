<p align="center">
  <img src="media/brand/teka_banner_1080x360.jpg" alt="TEKA BRAIN — cinematic brand banner" width="100%"/>
</p>

<h1 align="center">⚡ TEKA&nbsp;BRAIN ⚡</h1>

<h3 align="center">The Rise of a New Intelligence — an offline-first experimental cognitive architecture</h3>

<p align="center">
  <b>Learn · Adapt · Reason · Arbitrate · Evaluate · Improve</b><br/>
  <sub>TEKA — MADE FOR TECHNOLOGY · INNOVATE. BUILD. LEAD.</sub>
</p>

<p align="center">
  <a href="#quick-start"><img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white"></a>
  <img alt="Tests" src="https://img.shields.io/badge/tests-326%20passing-2EA043">
  <img alt="Runtime" src="https://img.shields.io/badge/runtime%20deps-NumPy%20only-F7B32B">
  <img alt="Network" src="https://img.shields.io/badge/network-I%2FO%20free-8250DF">
  <img alt="Target" src="https://img.shields.io/badge/hardware-4%20GB%20%2F%20Windows%2010-0D6EFD">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-C62052"></a>
  <img alt="Status" src="https://img.shields.io/badge/generation-TEK01.6--dev-FF8C42">
</p>

---

> **TEKA BRAIN (generation TEK01)** is a lightweight, **offline-first** cognitive architecture
> inspired by biological brain principles. It is an **experimental research system**, not a
> product: every capability in this README is reported together with the experiment or test
> that verifies it, and negative results are documented rather than hidden. The project makes
> **no** claims of AGI, consciousness, genuine emotions, or human-level reasoning.
>
> This is the international (English) front page per project policy — the Persian version
> lives in [README.fa.md](README.fa.md), and the release-history documentation stays bilingual.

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

A Q-learning / Watkins Q(λ) core learns in a 9×9 GridWorld family. Around it:

- a **14-stage integrated cognitive loop** (perceive → context → working memory → associations →
  routine selection → knowledge → planning → act → execute → observe → store → learn/evaluate →
  consolidate → metacognition) with replaceable stages;
- **four memory systems** (episodic, semantic, procedural, associative) on a versioned SQLite
  store with migrations, corruption quarantine, backup/restore;
- a **central arbitration engine** — subsystems propose structured candidates, the engine
  scores trust, utility, risk and uncertainty, resolves conflicts and can explicitly abstain
  (TEK01.6, lessons drawn from Soar / ACT-R / OpenCog / Nengo);
- a **routine registry** — discovery → validated versioned records → confidence-gated selection →
  controlled execution → adaptive collapse/rollback;
- a lightweight **planner** (subgoals, alternatives, evidence comparison);
- extended **metacognition** with calibration-aware abstention;
- an **offline-first external-AI boundary** (authorization tokens, validation gates, provenance,
  quarantine — real connectors intentionally not implemented).

<p align="center">
  <img src="docs/figures/diagram_architecture.png" alt="TEKA BRAIN architecture diagram" width="600"/>
</p>

<p align="center">
  <img src="docs/figures/diagram_learning_loop.png" alt="TEKA BRAIN learning loop diagram" width="600"/>
</p>

Details: [docs/tek01.6/research_comparison.md](docs/tek01.6/research_comparison.md) ·
[docs/tek01.5/ARCHITECTURE.md](docs/tek01.5/ARCHITECTURE.md).

## ⚙️ TEK01.6 — architecture reinforcement (in progress on `tek01.6-dev`)

TEK01.6 is a deep, source-level transformation toward a *coherent, trustworthy, adaptive,
evidence-driven* architecture. Phases 0–2 are implemented and verified; nothing is claimed
beyond its evidence.

**Phase 0 — forensic baseline** (honest record): 295 tests (3 seed-flaky, documented),
behavioral probes reproduce the published labyrinth gap, file hashes + environment recorded —
[PHASE_00_BASELINE.md](docs/tek01.6/PHASE_00_BASELINE.md).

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
abstention, and byte-identical traces under determinism. Patterns learned from
**Soar** (proposal/preference/impasse), **ACT-R** (recency decay, evidence-count uncertainty),
**OpenCog** (validation-state metadata), **Nengo** (probe-able decisions) — zero code copied,
licenses respected — [research_comparison.md](docs/tek01.6/research_comparison.md).

## What is verified in TEK01.5.1 (all numbers from reproducible runs)

TEK01.5.1 made the seven components that TEK01.5's ablation had found "behaviorally inert"
carry real, measurable decision traffic — without artificial effects, and with the legacy
contract pinned:

| Area | Verified status |
| --- | --- |
| Regression suite | **295 tests pass** (278 TEK01.5 preserved + 17 new behavior-mechanism tests); legacy determinism verified IDENTICAL vs HEAD by the artifact verifier |
| Evidence audit | live probe re-established every inertness root cause: 3 real data-path bugs (association key, knowledge subject, routine selector context) + zero decision consumers for stage outputs |
| Causal integration | opt-in cognitive decision layer (`teka_brain/core/decision.py`) with per-mechanism toggles; every mechanism consumes only its own subsystem's real data |
| Component effects | associations: removing the memory bootstrap costs −7.5pp recovery success (p=0.016, d=−1.32) and +7 episodes to 90% (p=0.031) in the interruption scenario; routines: +3.5 steps/episode when removed (p=0.008); working-memory guard: −26% real bumps (p=0.008) |
| Honest negatives | wm_guard v1 episode-wide bans harmed dense mazes (0.647 vs 0.769) — factorial isolated it, `recent`-scope redesign halves the harm (0.730); plan evidence gate safe but not a maze cure; metacognition/semantic effects not significant yet (EXPERIMENTAL) |
| E15 correction | routine outcomes moved to execution level: delivered=success, precondition-break=failure, completed-but-episode-failed=neutral(traceable); cleanly-executing routines no longer destroyed (goalflip exposure 1.00 vs legacy 0.06); genuinely-broken ones still collapse; rollback carries an explicit re-validation budget |
| Forgetting/consolidation | threshold sweep exposes a cliff (nothing archived ≤0.4, all ≥0.5); checkpoint consolidation 10× cheaper with identical facts and eval success; incremental 4.3× faster with a measured pattern-coverage loss (documented, not claimed equivalent) |
| Long-term (cognitive mode) | 1,200 episodes: success stable 1.00; real interruption/restore (`integrity_check=ok`, zero behavioral drop); retrieval 0.917 constant; Brier 0.15→0.03; two independent runs **bitwise identical** |
| Resources | cold import ≈14 ms unchanged; full suite 24 s; cognitive-mode long run peaks ≈80 MB RSS — inside the 4 GB / Windows-10 target |
| Reproducibility | the TEK01.5 same-runtime bitwise contract extends to the cognitive decision mode; cross-runtime OpenBLAS policy unchanged |

## What was verified in TEK01.5 (base layer)

| Area | Verified status |
| --- | --- |
| Regression suite | **278 tests pass** (269 baseline preserved + 9 new TEK01.5 tests), twice from independent checkouts |
| Experiments E1–E16 | all 16 registry experiments re-run in isolated subprocesses; all PASS; field-level fresh-vs-HEAD determinism diff recorded |
| Cognitive loop | 14-stage loop with per-stage timing/errors; **end-of-episode defect found and fixed** (no more extra `env.step` per episode) |
| Routine system | registry (versioned, provenance, Wilson-LB confidence), controlled execution with safe fallback, adaptive collapse — verified; E15's claimed success advantage shown to be a simulation artifact |
| Memory | episodic/semantic/procedural/associative on SQLite v3 with migrations, corruption quarantine, backup/restore — recovery tests pass |
| External AI boundary | no network-capable imports anywhere; external output always `unverified`, never consolidated into trusted knowledge (measured) |
| Long-term stability | 1,200-episode session: success stable at 1.00, RSS plateaus (65 MB), DB growth sublinear (dedup), retrieval 20/20, Brier 0.127→0.001, interruption + backup/restore recovery clean |
| Generalization | zero-shot transfer only where pretrained representations remain valid; masking goal-direction features collapses it to 0.00; from-scratch (150 eps) solves all 6 held-out variants; random baseline is non-trivial (0.15–0.48) |
| Ablation | honest finding: on the current workload the action policy is driven by the RL agent — 7 cognitive components are behaviorally inert; consolidation is the main runtime cost when run per-episode |
| Resources | cold import ≈14 ms, CLI status ≈88 ms, full test suite 26 s @ 103 MB peak RSS, repo 19 MB, single runtime dependency (NumPy) — comfortably inside the 4 GB / Windows-10 target |
| Reproducibility | same-runtime runs are bit-identical; the E12 cross-runtime sensitivity (mirror zero-shot 0.875↔0.375) root-caused to **OpenBLAS `DYNAMIC_ARCH` CPU-kernel dispatch** changing `dgemv` float ordering — hash seeds and threading excluded by experiment |

## Quick start

```bash
pip install -e ".[dev]"        # NumPy + pytest only
python -m pytest tests/ -q     # 326 tests
python -m teka_brain.cli status          # CLI (17 read-mostly subcommands)
python -m teka_brain.experiments.registry  # experiment registry (E1–E16)
python scripts/verify_results.py --no-run  # artifact validation vs git HEAD
python benchmarks/behavior/tek01_6_probe.py  # TEK01.6 before/after guard probe
```

Offline by construction: the package performs no network I/O (grep-audited); the
external-adapter layer defaults to disabled and its refusal path is tested.

## Experiments

- **E1–E4** memory (stability, association, partial-cue, consolidation) · **E5**
  prioritized replay · **E6** adaptive forgetting · **E7** offline core vs hybrid +
  external-knowledge gate · **E8** routine discovery · **E9** active-list Q(λ)
  bit-exact equivalence · **E10** transfer · **E11** 7-component cognitive
  evaluation · **E12** structural transfer (zero-shot/few-shot/fine-tune reported
  separately) · **E13** routine-free vs routine-enabled · **E14** frequency vs
  confidence selection with a deceptive-routine trap · **E15** static vs adaptive
  management under distribution shift · **E16** memory-assisted planning · plus
  resource workloads and TEK01.2 first-learning.
- TEK01.5 additions: `benchmarks/reproducibility` (E12 forensics + 12-config
  runtime matrix), `benchmarks/adaptive_learning` (5 real-env arms × 2 scenarios),
  `benchmarks/long_term`, `benchmarks/generalization` (6 held-out variants × 6
  arms), `benchmarks/ablation` (9 ablations + replay pair), resource measurements.
- TEK01.6 additions: `benchmarks/behavior/tek01_6_probe.py` — the weighted-guard
  before/after evidence; arbitration unit coverage in `tests/test_tek01_6_phase1_2.py`.
- Every result JSON carries pre-registered criteria, raw measurements, a PASS/FAIL
  verdict, resources, and a full environment fingerprint
  (NumPy/BLAS/CPU/hash-seed).

## Generations — the research roadmap

| Generation | Focus | Status |
| --- | --- | --- |
| TEK01.2 | first learning & memory foundations (E1–E4) | released (`v0.2.0-tek01.2`) |
| TEK01.3 | memory expansion: prioritized replay, adaptive forgetting, hybrid boundary, repairs B1–B7 | released (`tek01.3-release`) |
| TEK01.4 | routines, active-list Q(λ), transfer, 7-component evaluation (E8–E11) | released (`tek01.4-release`) |
| TEK01.4.1 | reliability: planning, extended metacognition, CLI observability (E13–E16) | released |
| TEK01.5 | deep audit: reproducibility forensics (E12 root cause), generalization, honest ablation | released |
| TEK01.5.1 | cognitive component behaviorization — seven inert components given measurable decision traffic | released |
| TEK01.6 | architecture reinforcement — trust boundary, action-mask contract, weighted WM guard, central arbitration engine; lessons from Soar, ACT-R, OpenCog, Nengo | **in progress — Phases 0–2 implemented & verified** · [docs/tek01.6/](docs/tek01.6/) |

## Honest limitations (selected — full list in docs/tek01.5/LIMITATIONS.md)

- Narrow benchmarks (9×9 GridWorld family); transfer findings do not generalize
  beyond this family and no general-intelligence claim is made.
- Cross-runtime numeric portability requires `OPENBLAS_CORETYPE` pinning or the
  documented tolerance policy (per-seed zero-shot steps of 1/30).
- The arbitration scoring weights are documented defaults, not yet calibrated on
  held-out outcomes (`calibration_version: none-v1` recorded honestly).
- Three seed-flaky tests are documented at baseline and scheduled for Phase 7.
- The Windows RAM-measurement unit bug was found and fixed; Windows remains
  untested on real hardware.

## Documentation

- **TEK01.6: `docs/tek01.6/`** — SPEC (the committed roadmap), Phase 0 baseline
  report, acceptance status, and the research comparison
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
- Persian project docs: `docs/*.md` (24 files) and `README.fa.md`; English
  release/audit docs: `docs/en/`.
- CI: `.github/workflows/ci.yml` — secret scan, architecture boundary check, full
  test suite (Python 3.11/3.12), artifact validation.

## Rules this project follows

Preserve baselines (never rewrite tracked result artifacts); never fabricate
capabilities or results; treat every prior report as a claim until
independently verified; document failures visibly; no secrets in the repository
(scanned before every push).

## Join the TEKA army

<p align="center">
  <img src="media/brand/teka_recruit_poster.png" alt="JOIN THE TEKA ARMY — retro sci-fi recruitment poster" width="420"/>
</p>

The poster above is our style — the work is open science. TEKA BRAIN is MIT-licensed
and welcomes **developers, AI researchers, system architects, and designers**: start
with [CONTRIBUTING.md](CONTRIBUTING.md), run the 326-test suite, keep every claim
reproducible, and document your negative results.

> **TOGETHER WE ARE STRONGER.**

<div align="center">

**TEKA — MADE FOR TECHNOLOGY** · *INNOVATE. BUILD. LEAD.*

**Hashtags:** #CognitiveArchitecture #ArtificialIntelligence #ReinforcementLearning #QLearning #Metacognition #MemorySystems #ArbitrationEngine #Soar #ACTR #OpenCog #Nengo #OfflineFirst #Reproducibility #Python #OpenResearch

<sub>MIT License — see [LICENSE](LICENSE) · Persian front page: [README.fa.md](README.fa.md)</sub>

</div>
