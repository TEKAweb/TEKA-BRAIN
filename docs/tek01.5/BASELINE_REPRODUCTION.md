# TEK01.5 — Phase 2: Baseline Reproduction

Date: 2026-12-15 · All numbers below come from runs executed for this document on the
audit environment (Phase 0 §5). **The baseline itself (git HEAD artifacts) was not
modified** — fresh runs wrote to the working tree, were diffed against `HEAD`, and
`results/` was restored via `git checkout -- results/`.

## 1. Commands and environment

| Item | Value |
| --- | --- |
| Repository state | `tek01.5-dev` @ `9905c9b` + Phase 0 docs (no source changes at reproduction time) |
| Command (tests) | `python3 -m pytest tests/ -q -p no:cacheprovider` |
| Command (experiments) | per experiment: `python3 -m teka_brain.experiments.<name>.run` in its **own subprocess** (clean per-process RAM/CPU), orchestrated by a group runner; determinism diff by `python3 scripts/verify_results.py --no-run` |
| Python / NumPy / pytest | 3.12.16 / 2.1.3 / 9.0.2 |
| OS / CPU / RAM | Linux-5.10.134-013.15.kangaroo.al8.x86_64, glibc 2.41 · Intel Xeon 2 vCPU · 4 GB |
| Seeds | experiment-internal (`derive_seed` streams), seed set [11, 23, 37, 53, 71, 89, 107, 131] |
| `PYTHONHASHSEED` | unset (per-process random) |

## 2. Regression suite — 269/269 PASS (twice, independent checkouts)

| Run | Working tree | Result | Wall time |
| --- | --- | --- | --- |
| Local tree @ `9905c9b` | clean | **269 passed** (exit 0) | ≈ 10 s |
| Fresh `git clone` of `origin/main` @ `9905c9b` | independent clone | **269 passed** (exit 0) | ≈ 10 s |

## 3. Experiment reproduction (E1–E16 + resource workloads)

Wall = subprocess wall time measured by the Phase 2 runner; RAM/CPU = values written
by each experiment into its own result JSON during that run.

| Experiment | Phase | Exit | Wall | RAM peak (MB) | CPU (s) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| tek01_2_first_learning | 01.2 | 0 | 3.7 s | 92.0 (results.json) | 23.4 | PASS |
| tek01_3_memory (E1–E4) | 01.3 | 0 | 4.2 s | 40.1 | 3.9 | PASS |
| tek01_3_replay (E5) | 01.3 | 0 | 22.8 s | 39.3 | 22.6 | PASS |
| tek01_3_forgetting (E6) | 01.3 | 0 | 0.4 s | 39.1 | 0.1 | PASS |
| tek01_3_hybrid (E7) | 01.3 | 0 | 3.7 s | 39.1 | 3.5* | PASS |
| tek01_3_resources | 01.3 | 0 | 1.9 s | 42.1 | 1.7 | PASS |
| tek01_4_routines (E8) | 01.4 | 0 | 0.5 s | 39.8 | 0.2 | PASS |
| tek01_4_active_list (E9) | 01.4 | 0 | 48.8 s | 42.4 | 48.6 | PASS |
| tek01_4_transfer (E10) | 01.4 | 0 | 13.2 s | 40.0 | 13.0 | PASS |
| tek01_4_evaluation (E11) | 01.4 | 0 | 12.2 s | 48.6 | 12.0 | PASS |
| tek01_4_resources | 01.4 | 0 | 0.7 s | 48.6 (JSON) | — | PASS |
| tek01_4_1_routines (E13) | 01.4.1 | 0 | 37.0 s | 41.3 | 36.7 | PASS |
| tek01_4_1_selection (E14) | 01.4.1 | 0 | 1.0 s | 39.0 | 0.7 | PASS |
| tek01_4_1_adaptive (E15) | 01.4.1 | 0 | 0.5 s | 37.4 | 0.2 | PASS |
| tek01_4_1_planning (E16) | 01.4.1 | 0 | 4.8 s | 41.3 | 4.6 | PASS |
| tek01_4_1_resources | 01.4.1 | 0 | 3.1 s | 42.0 | 2.8 | PASS |
| tek01_4_1_structural (E12) | 01.4.1 | 0 | 547.2 s | 43.5 | 543.5* | PASS |

`*` RAM/CPU values are read from each run's own JSON; where the runner captured a
shared value the experiment-reported value is shown. Claimed "RAM 42.3 MB / CPU
2.81 s" for the 4.1 workload re-measured today at **42.0 MB / 2.82 s — consistent**.

## 4. Determinism diff: fresh runs vs git HEAD (volatile fields pruned)

`scripts/verify_results.py` compares every `results/**/*.json` against the `HEAD`
blobs after pruning timing/size fields. Outcome of the full re-run above:

| File | Status | Field-level analysis (custom deep-diff) |
| --- | --- | --- |
| 31 of 34 JSONs | **IDENTICAL** | byte-stable after volatile pruning → same-runtime determinism holds for all these experiments |
| `tek01_4_1_resources_results.json` | DIFFERS | **11 fields, all `measurements.stage_stats.<stage>.mean_ms`** — per-stage wall timings; volatile by nature but **not pruned** (tool gap: `*_ms` missing from the prune regex → Phase 8 fix). No semantic field differs. |
| `tek01_3/resources.json` | DIFFERS | `consolidation_facts_created 2→0`, `forgotten_archived 6806→0` — **direct evidence of TD-06**: fixed-path `results/tek01_3/workload.db` persists between runs; dedup makes re-inserts no-ops, so consolidation/forgetting find nothing new. Baseline JSON records the first-run numbers; any re-run on a stale DB yields 0/0. |
| `tek01_4_1_structural_results.json` | DIFFERS | **16 fields, all inside the `structural_feature` arm** (zero-shot 1.0↔0.0 flips on 4 seeds, fine-tune flips on 3 seeds, `episodes_to_90` value↔None on 4 seeds). Fresh verdict: `zs_shifted=0.3208`, `fewshot_share=0.958`, `ft_share=0.625`, PASS=True; mirror feature mean **0.375** (vs archived 0.875) — the cross-runtime sensitivity claimed in the spec was **reproduced today on the same container image + same platform string**, so the cause must be subtler than OS/Python (see Phase 3). |

Raw fresh-run JSONs and group summaries are preserved out-of-tree under the audit
workspace (`group_A…D` and `e12_fresh_2026_12_15.json`), not in the repository.

## 5. Immutability statement

- Baseline experiment JSONs in git (`9905c9b`) were never edited.
- Working-tree `results/` was restored after every reproduction pass
  (`git checkout -- results/`); the Phase 2 runner only *appends* nothing to git.
- No experiment source was modified to make it pass; all 16 experiments already pass.
- Two reproduction anomalies (TD-06 state leak; E12 float sensitivity) are inherited
  baseline properties and are handled as investigation items (Phases 3 and 8), not
  hidden.

## 6. Artifact hashes (fresh runs of this session)

SHA-256 of each experiment's fresh JSON is recorded in the group summaries produced
by the Phase 2 runner (out-of-tree audit workspace); e.g. E15 fresh artifact
`274097636daf…`, E12 fresh artifact saved verbatim as
`e12_fresh_2026_12_15.json`. Baseline artifact hashes are recoverable from git
(`git show HEAD:<path> | sha256sum`).
