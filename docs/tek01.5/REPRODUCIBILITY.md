# TEK01.5 — Reproducibility Policy

Date: 2026-12-15 · Evidence: `E12_ROOT_CAUSE_ANALYSIS.md`,
`BASELINE_REPRODUCTION.md`, `results/tek01_5/repro_matrix.json`

## 1. What determinism means here (three levels)

| Level | Guarantee | Verified by |
| --- | --- | --- |
| Same process | bitwise identical | `tests/reproducibility/` (feature pipeline double-run) |
| Same runtime, different process | bitwise identical (12-config matrix: `base_run1` vs `base_run2`, PYTHONHASHSEED 0/1/99, BLAS threads 1/2) | `benchmarks/reproducibility/` |
| Different runtime (CPU kernel / host) | **not bitwise**; governed by the tolerance policy below | archived E12 artifacts (0.875↔0.375) reproduced and root-caused |

## 2. Root cause of the only known cross-runtime instability

OpenBLAS (bundled as `scipy-openblas`, built with `DYNAMIC_ARCH`) selects its
`dgemv` micro-kernel from the CPU at runtime. Different kernels change floating-
point summation order inside `FeatureQLearningAgent.q_values` (`W @ f`); training
amplifies last-bit differences through tie-breaking into discrete 0/1 outcome
flips. Forcing `OPENBLAS_CORETYPE=SKYLAKEX` on this host reproduces the default
bit-for-bit; `Haswell/NEHALEM/ZEN` diverge from the first weight checkpoint.

## 3. Tolerance policy (justified; never tuned to force PASS)

1. Same-runtime comparisons: **bitwise** (no tolerance; enforced by tests and by
   `scripts/verify_results.py` with volatile fields pruned: timings, sizes,
   timestamps, `*_ms`).
2. Cross-runtime comparisons: per-seed zero-shot values are quantized in steps of
   1/30 (30 eval episodes); differences within one step are attributable to the
   kernel-dispatch boundary. Experiment **acceptance criteria are never modified**
   (E12 thresholds stayed 0.30 / 0.6 / 0.6 in both regimes).
3. Bit-portable replication recipe: pin the same `OPENBLAS_CORETYPE` on all hosts
   (or run on one host); the environment fingerprint recorded in every TEK01.5
   artifact (Python, NumPy, BLAS provider, CPU model, `PYTHONHASHSEED`) makes the
   pinning decision checkable.

## 4. Tooling

- `scripts/verify_results.py [names…|--no-run]` — re-runs experiments (or validates
  existing artifacts) and diffs against `git HEAD` blobs with volatile classes
  pruned; exit code reflects both verdicts and determinism.
- `benchmarks/reproducibility/e12_probe.py` — isolated forensics probe with
  incremental weight-matrix checksums (locates the earliest divergence point).
- `benchmarks/reproducibility/run_matrix.py` — the 12-configuration cross-runtime
  matrix driver.
- `scripts/measure_resources_tek01_5.py` — measured (not estimated) resource
  fingerprint: import/CLI/suite timings, child peak RSS, repo footprint.
- CI (`.github/workflows/ci.yml`) runs the full suite on Python 3.11 and 3.12,
  plus the secret scanner, the boundary checker, and artifact validation on every
  push/PR to `tek01.5-dev`/`main`.

## 5. Known reproducibility debts (open, documented)

- Legacy experiment JSONs record only Python + platform (pre-fingerprint); the
  fingerprint fix applies to new artifacts (baseline files stay immutable).
- The original E12 archived run's physical CPU model was never recorded, so
  literal re-execution on that host is impossible; the mechanism is established by
  kernel-forcing experiments on a single host (stated limitation).
- `scripts/measure_resources_tek01_5.py` and the TEK01.5 benchmarks are POSIX
  -oriented (RSS via /proc); the Windows-side measurement bug in
  `experiments/common.py` is fixed, but real Windows validation is pending hardware.
