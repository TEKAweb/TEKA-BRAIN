# Publication-Day Independent Verification — E1..E16 reproduced from the official repository

**Date:** 2026-12-15
**Source:** fresh clone of `https://github.com/TEKAweb/TEKA-BRAIN` at commit `74678fa`
**Runtime:** Python 3.12.16 / numpy 2.1.3 / 2 cores — different from the runtime that
recorded the baseline results
**Method:** full `pytest tests/` run + execution of all 17 registered experiments from
the clone itself; JSON comparison with documented volatile field classes pruned
(`*_sec`, `speedup*`, `*_bytes`, timestamps, `resources/peak_ram_mb/db_size_kb`).
The baseline was snapshotted from git BEFORE running, so "fresh vs fresh" comparisons
never occur.

## 1. Tests

- `pytest tests/` inside the publish repository: **269/269 PASS** (9.8 s, peak RSS 102.8 MB)

## 2. Experiment reproduction

| Group | Result | Details |
| --- | --- | --- |
| E1..E7 + tek01_2 (TEK01.3) | **11/11 PASS**, all JSONs IDENTICAL | 152.1 s total |
| E8..E11 (TEK01.4) | PASS, IDENTICAL | includes E9 bit-exact equivalence |
| E13..E16 + resources (TEK01.4.1) | **PASS, IDENTICAL** | E13: safe but not faster (honest finding, stable) |
| E12 (six arms) | **PASS verdict stable**; one new honest finding — section 3 | two full independent runs: 589.8 s and 549.5 s |

## 3. New E12 finding — runtime sensitivity of the feature-based arm

Two full independent runs on THIS runtime (two separate processes) were
**bit-for-bit IDENTICAL**. Against the baseline recorded in the previous session,
however, the `structural_feature` arm produced different numbers; the other five
arms remained bit-identical:

| Metric | Recorded (2026-12-14) | Reproduced (2026-12-15) |
| --- | --- | --- |
| `zero_shot_mean.mirror` feature arm | 0.875 | 0.375 |
| `finetune_ep90_median.shifted` feature arm | 105.5 | 121.0 |
| c3 share (finetune not worse than scratch) | 0.792 | 0.625 (still ≥ 0.6) |
| `zero_shot_mean.shifted` feature arm | 0.0 | 0.0 (identical) |
| `zero_shot_mean.shifted` similarity arm | 0.3208 | 0.3208 (bit-exact) |
| Final verdict | PASS | PASS |

**Root-cause analysis:**
- Hash dependence ruled out: pretrain weight checksum identical across three
  processes with `PYTHONHASHSEED=0/1/random` (`25fe6aee…`).
- Code drift ruled out: `git log` shows no content changes to E12-critical files
  after the baseline commit (only mode changes from mechanical snapshots).
- Unseeded RNG ruled out: all streams derive from `derive_seed` (SHA-256).
- Remaining explanation: **runtime differences (numpy/BLAS build or CPU) in
  floating-point behavior, amplified over 250 episodes of vector updates in the
  feature agent**; tabular arms (scalar exact-path updates) are immune. The
  qualitative finding — structural zero-shot generalization on mirror isomorphism
  (0.375) vs absolute zero of tabular arms (0.00) — stands; the 0.875 magnitude,
  however, must not be claimed as bit-stable across environments.

**Record correction:** previously only E14/E15/E16 had been independently re-run;
this was the first independent reproduction of E12, and it surfaced this finding.

**Classification:** POTENTIAL BUG — cross-environment reproducibility of the
feature-based arm. Seed logic is sound; the PASS verdict is robust in both runtimes.

**Actions:** fresh results archived
(`results/tek01_4_1/tek01_4_1_structural_results_runtime2026-12-15.json`);
`scripts/verify_results.py` added (compares against git HEAD with documented
volatile classes). Future work: add cross-environment reproducibility to the test
criteria (e.g., weight quantization or multi-environment runs in CI).
