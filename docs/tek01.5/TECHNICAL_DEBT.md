# TEK01.5 — Technical Debt Register

Date: 2026-12-15 · Baseline `9905c9b` · Each item: evidence → risk → disposition.
"FIX in TEK01.5" items are implemented in Phase 8 with regression tests and must keep
all baseline verdicts unchanged (`verify_results.py` diff must stay IDENTICAL except
where explicitly documented).

## Fix status after Phase 8 (TEK01.5 0.5.0)

**FIXED (with regression tests):** TD-01, TD-03, TD-04, TD-06, TD-08, TD-09,
TD-10, TD-11, TD-12 (dead functions + stale script), TD-17.
**MITIGATED:** TD-02 (fingerprint + tolerance policy + CORETYPE recipe; numeric
core deliberately unchanged to preserve baseline comparability).
**DONE as process:** TD-16 (CI workflow live).
**DOCUMENTED (intentionally unchanged):** TD-05 (baseline immutability; superseded
by benchmarks/adaptive_learning), TD-07, TD-13, TD-14 (ExtendedMetacognition
already subclasses v1 and is accepted by the loop — wiring exists), TD-15.

## Priority 1 (correctness)

| ID | Item | Evidence | Risk | Disposition |
| --- | --- | --- | --- | --- |
| TD-01 | v2 loop re-runs stages 1–12 at episode end (extra `env.step`, extra store/learn, metacognition counts the extra step) | `cognitive_loop_v2.py:447–458`; live probe: `env.steps=201 > cap=200` | corrupts memory/metacognition statistics on every episode end | **FIX** — run only stages 13–14 on end context; regression test asserts `env.steps <= max_steps` and post-episode counts |
| TD-02 | E12 cross-runtime float sensitivity (mirror zero-shot 0.875↔0.375, C3 0.792↔0.625) | archived artifacts `…structural_results.json` vs `…runtime2026-12-15.json`; `structural.py:107` BLAS matvec | experiment verdicts not portable across hosts | **ANALYZE + HARDEN** — Phase 3 root cause, deterministic knobs, tolerance policy, repro tests; fingerprint extension (TD-09) |
| TD-03 | Windows RAM unit bug (`ru_maxrss` bytes vs KB) | `experiments/common.py:30–33` | all RAM numbers 1024× wrong on declared target OS | **FIX** — platform-conditional conversion |
| TD-04 | WorkingMemory decay keyed to wall clock | `working.py:32–38` (live probe) | eviction order varies with machine speed | **FIX** — injectable clock provider (default = current behavior), unit test with fake clock |

## Priority 2 (experiment integrity)

| ID | Item | Evidence | Risk | Disposition |
| --- | --- | --- | --- | --- |
| TD-05 | E15 static arm hard-codes exposure; `success_phase2` denominator includes phase-1 trials | `tek01_4_1_adaptive/run.py:68–72, 86` | verdict rests on simulation, mislabeled metric | **KEEP BASELINE IMMUTABLE**; corrected 5-arm benchmark in Phase 4; both facts documented |
| TD-06 | Experiments E6/E7/resource use fixed persistent DB paths; re-runs merge stale state; `mkdtemp` leak in E1–E4 | `tek01_3_forgetting/run.py:60–70`, `tek01_3_hybrid/run.py:58–74`, `tek01_3_resources/run.py:42`, `tek01_3_memory/run.py:42–45` | cross-run contamination; scratch dirs accumulate in `/tmp` | **FIX** — per-run temp dirs; verdict JSONs verified content-identical after change |
| TD-07 | PRNG heterogeneity (`random.Random` E8; `RandomState` E14/E15) | file:line in CODE_AUDIT §2.10 | style/duplication; all seeded so not a correctness bug | DOCUMENT ONLY (baseline immutability); new benchmarks use `default_rng` + `derive_seed` |

## Priority 3 (consistency, hygiene)

| ID | Item | Evidence | Disposition |
| --- | --- | --- | --- |
| TD-08 | Two divergent `ValidationGate` implementations (20k vs 100k chars, different rules) | `ai/adapter.py:105–124` vs `ai/orchestrator.py:46–75` | **FIX** — shared limits + documented difference |
| TD-09 | Result fingerprints omit NumPy/BLAS/CPU/hash-seed | `experiments/common.py` env block | **FIX** — extend `environment` block (additive keys) |
| TD-10 | `restore_from` drops `wal_mode`/`busy_timeout_ms` constructor options | `store.py:1015` | **FIX** — carry options through |
| TD-11 | STREAMS registry drift (4 non-registered stream names trigger warnings) | `tek01_4_evaluation/run.py:112,131,142,181` | **FIX** — register official stream names |
| TD-12 | Dead code: 9 zero-caller functions, ~25 unused imports, stale `scripts/audit_probes.py` | CODE_AUDIT §2.8 | **FIX** — remove dead fns/imports; retire stale script (docs keep history) |
| TD-13 | `cmd_plan` bypasses `derive_seed` | `cli.py:254` | DOCUMENT (read-only preview; no memory writes) |
| TD-14 | v1 + v2 loops coexist; metacog v2 not wired into v2 loop | CODE_AUDIT §1 | **PARTIAL** — wire ExtendedMetacognition optionally into v2 loop (additive); v1 kept for E-resource experiment (documented) |
| TD-17 | Loop association pathway is a no-op: `associate_co_occurrence([exp_id])` single-element list can never form a pair; `association` table stays empty in-loop | `cognitive_loop_v2.py:309–310`; long-term benchmark shows 0 rows | **FIX** — pair previous+current experience ids; verify E-suite verdicts unchanged |
| TD-15 | Layering violations (direct `store.conn` in associations/forgetting) | `associations.py:126–128`, `forgetting.py:79–82` | DOCUMENT (functional, tested) — refactor deferred |
| TD-16 | No CI | no `.github/` | **FIX** — Phase 10 workflow with repro/offline/boundary guards |

## Debt explicitly accepted (with reasons)

- GridWorld 9×9 scope: all experiments are defined on it; generalization benchmarks
  (Phase 6) extend configs rather than rewrite the environment.
- O(n) explain lookups and 100k-row stat scans: measured costs are milliseconds at
  current data volumes; revisit only if long-term benchmark shows degradation.
- `cohens_d` returning 0.0 for n<2: documented in metrics docstring semantics;
  new benchmarks always report n alongside effect size.
