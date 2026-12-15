# TEK01.5 — Experiments Index

All artifacts live under `results/` (tracked); every JSON carries pre-registered
criteria, raw per-seed measurements, a verdict, resources, and (TEK01.5 onward)
a full environment fingerprint. Baseline artifacts (`9905c9b`) are immutable;
TEK01.5 results are new files under `results/tek01_5/`.

## Baseline experiments E1–E16 (reproduced in Phase 2; all PASS)

| ID | Experiment | Verdict (fresh re-run) | Artifact |
| --- | --- | --- | --- |
| TEK01.2 | first learning Q/Q(λ) vs random | PASS (3.7 s) | `results/tek01_2/` |
| E1–E4 | memory: persistence, association, partial cue, consolidation | PASS (4.2 s) | `tek01_3_memory_results.json` |
| E5 | prioritized replay vs none | PASS (22.8 s) | `tek01_3_replay_results.json` |
| E6 | adaptive vs fixed forgetting | PASS (0.4 s) | `tek01_3_forgetting_results.json` |
| E7 | offline core vs hybrid + external gate (leakage=0) | PASS (3.7 s) | `tek01_3_hybrid_results.json` |
| res | resource workload (v1 loop) | PASS, RAM 42.1 MB | `resources.json` |
| E8 | routine discovery vs frequency/random baselines | PASS (0.5 s) | `tek01_4_routines_results.json` |
| E9 | active-list Q(λ) bit-exact equivalence | PASS (48.8 s) | `tek01_4_active_list_results.json` |
| E10 | four-arm transfer, equal budgets | PASS (13.2 s) | `tek01_4_transfer_results.json` |
| E11 | 7-component cognitive evaluation | PASS (12.2 s) | `tek01_4_evaluation_results.json` |
| E12 | structural transfer (6 arms × 8 seeds × 3 layouts) | PASS (≈9 min); mirror feature zero-shot is runtime-sensitive — see E12_ROOT_CAUSE_ANALYSIS | `tek01_4_1_structural_results.json` |
| E13 | routine-free vs routine-enabled (equal budgets) | PASS (37 s) | `tek01_4_1_routine_integration_results.json` |
| E14 | frequency vs confidence selection (deceptive trap) | PASS (1.0 s) | `tek01_4_1_selection_results.json` |
| E15 | static vs adaptive management | PASS (0.5 s) — *simulation-level; superseded by TEK01.5 real-env benchmark* | `tek01_4_1_adaptive_results.json` |
| E16 | memory-assisted planning | PASS (4.8 s) | `tek01_4_1_planning_results.json` |
| res4.1 | integrated workload | PASS, RAM 42.0 MB / CPU 2.82 s | `tek01_4_1_resources_results.json` |

Known deterministic-diff notes (documented, not hidden):
- `tek01_3/resources.json` differs on re-runs when a stale fixed-path DB existed
  (TD-06, fixed — experiments now use per-run temp dirs);
- `tek01_4_1_resources` `stage_stats.*.calls` changed **by design** with the TD-01
  fix (6566 → 5763: end-of-episode re-runs removed); `mean_ms` fields are volatile
  and now pruned by the verifier;
- E12 `structural_feature` mirror values are runtime-sensitive (BLAS dispatch).

## TEK01.5 new benchmarks (`results/tek01_5/`)

| Benchmark | Design | Key result |
| --- | --- | --- |
| `repro_matrix.json` | E12 feature-arm probe × 12 runtime configs × 8 seeds | root cause: OpenBLAS DYNAMIC_ARCH kernel dispatch; hash/threads excluded; same-runtime bitwise |
| `adaptive_learning_benchmark.json` | real GridWorld, 5 arms × 2 scenarios × 8 seeds | exposure 1.00 → 0.06–0.09 (real mechanism); **c2 FALSE on `shifted`** (collapse discards a still-useful routine: 0.928 vs 0.947); rollback = evidence reset; hard-shift scenario fails for all arms |
| `long_term_stability.json` | 1,200 episodes, disk DB, full stack, 12 checkpoints | success 1.00 stable; RSS 49→65 MB plateau; DB sublinear; retrieval 20/20; Brier 0.127→0.001; recovery/integrity clean; all 5 knowledge states discriminated |
| `generalization.json` | 6 held-out variants × 6 arms × 4 seed-pairs | zero-shot only where representations stay valid; feature_partial (goal-direction masked) = 0.00 everywhere; scratch solves all; random baseline 0.15–0.48 |
| `ablation.json` | 9 ablations × 4 seeds + replay pair | 7 components behaviorally inert on this workload; experience-store removal: 8.2k→1.6k rows, wall 15→3 s; per-episode consolidation is the main runtime cost |
| `resources_tek01_5.json` | measured (not estimated) | import 14 ms; CLI 88 ms; suite 26 s @ 103 MB; repo 19 MB; deps: numpy only |

Reproduce any of them: `python benchmarks/<name>/run.py` (parameterized; each run
overwrites its own `results/tek01_5/` artifact deterministically).
