# TEK01.6 — Phase 0: Forensic Baseline Report

> Status: **COMPLETE** (2026-12-15). This report records the verified TEK01.5.1
> baseline that all TEK01.6 work builds on. Nothing below was modified by
> TEK01.6 development; the baseline is preserved and reproducible.

## 1. Repository state at baseline

| Item | Value |
|---|---|
| Baseline commit | `72043617fed95fa929d0971a1e999d36dfe28413` |
| Branches at that commit | `main`, `tek01.5.1-dev`, `tek01.6-dev` (all identical) |
| Development branch for TEK01.6 | `tek01.6-dev` (created from the verified baseline; no history rewrite, no tag modification) |
| Baseline release | TEK01.5.1 (docs: `docs/tek01.5.1/*`, results: `results/tek01_5_1/*`) |

## 2. Environment

| Item | Value |
|---|---|
| Python | 3.12.16 |
| pytest | 9.0.2 |
| numpy | 2.1.3 |
| OS | Linux sandbox (CI-equivalent), CPU-only |
| Dependencies | `numpy>=1.22` (single runtime dependency), `pytest>=7.0` dev |

## 3. Test suite (honest record)

- Suite size: **295 tests** (`pytest tests/`).
- Run A (first full run): **292 passed, 3 failed** — all three are
  seed-flaky failures that **pass on rerun** (individually and in a full
  second run, 295/295):
  - `tests/test_adapter_layer.py::test_validation_gate_rules`
  - `tests/test_cli_and_regression.py::test_tek01_2_still_learns_after_repairs`
  - `tests/test_cli_and_regression.py::test_reproducibility_with_independent_seeds_stable`
- These three depend on learning trajectories; they are documented as
  **transient/flaky at baseline** and remain an open quality item
  (tracked for Phase 7). No pass was claimed for an incomplete run.
- After TEK01.6 Phase 1+2 repairs: full suite (295 + 31 new tests) passes.

## 4. Behavioral benchmark reproduction (pre-change probe)

Script: `benchmarks/behavior/tek01_6_probe.py`
Results: `results/tek01_6/probe_baseline.json` (4 seeds: 11, 23, 37, 53; 200 episodes per run; metric = success rate over **all** episodes, matching the documented `succ_mean` metric of `results/tek01_5_1/wm_scope.json`).

| Scenario | Arm | succ_mean (this probe, 4 seeds) | Documented (wm_scope, 8 seeds) |
|---|---|---|---|
| labyrinth | legacy | 0.8588 | 0.8612 |
| labyrinth | wm_episode_v1 | 0.6262 | 0.6469 |
| labyrinth | wm_recent_v2 | 0.7863 | 0.7300 |
| classic | legacy | 0.9325 | — |
| classic | wm_episode_v1 | 0.9263 | — |
| classic | wm_recent_v2 | 0.9250 | — |

The documented negative result **reproduces**: the episode-wide hard ban
(v1) costs ~23 points of learning speed in the dense labyrinth, and the
`recent` scope still leaves a ~7-point gap vs legacy. This gap is preserved
as an acceptance test for the Phase 1.3 weighted redesign.

## 5. Pre-change source hashes (SHA-256)

| File | Hash |
|---|---|
| `teka_brain/core/decision.py` | `0887ccd765db872ab1298154e6ef438639684734d223e6276ed59d15c5bafb6a` |
| `teka_brain/learning/rl/agents.py` | `cfa94fa9f6ac4b4496e11dbeeabbab548bb1fc3ba532fb3b43e9a771b75c4399` |
| `teka_brain/core/cognitive_loop_v2.py` | `3bc846931a55e1e62bf26f0fb142925023909e6f4d44948f9748bd7c3639c81f` |
| `teka_brain/memory/semantic.py` | `ee87b04aad6755cb7a803bf7fe8d55f46a9c44de8b802751f1a19977d9a834fb` |
| `teka_brain/memory/store.py` | `66a889bfca0606761115fc0b224d8e64cb2e7ed52598562305bb9012844c6460` |
| `teka_brain/core/planning.py` | `b6180eb3014241b23c69348a41912ba346f6f2301341428c48d200cb608787e6` |

## 6. Baseline preservation contract

- `main`, all release tags and all TEK01.2→TEK01.5.1 result JSONs remain untouched.
- TEK01.6 development happens on `tek01.6-dev` in focused commits.
- Legacy decision scopes (`wm_ban_scope="episode"/"recent"`) and the unsafe
  trust mode (`fact_direct_trust="any"`) remain available explicitly for
  ablation/reproduction of documented results; they are not defaults.

---

## Appendix (2026-12-16, TEK01.6 Phase 3 Step 0): flaky-test investigation

Re-investigation of the three tests recorded as transient at the Phase 0
baseline (`test_validation_gate_rules`,
`test_tek01_2_still_learns_after_repairs`,
`test_reproducibility_with_independent_seeds_stable`):

- **Method**: repeated isolated runs (3×) under varied `PYTHONHASHSEED`
  (7777 / 15554 / 23331), full-suite runs, and a margin probe that prints
  the raw underlying metrics (scripts/flaky_margin_probe.py).
- **Result at HEAD `4b6ce40`**: all three pass deterministically; the RL
  thresholds sit at saturation (success 1.00 vs thresholds 0.90 / 0.80),
  so they are far from the boundary on this environment.
- **Conclusion**: the Phase-0 run-A failures were environmental transients,
  not reproducible instability. `test_validation_gate_rules` is pure logic
  and cannot be seed-sensitive; the two RL tests are fixed-seed and
  bit-deterministic here. De-flaking hardening (fixed-seed trajectory
  assertions) remains scheduled for Phase 7; acceptance thresholds were
  NOT touched.
- Suite status at Phase 3 start: **326/326 green** (baseline run recorded
  with pytest JSON report, sha256 prefix `8a7242dc6b469316`).
