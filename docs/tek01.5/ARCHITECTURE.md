# TEK01.5 — Architecture

Status: post-Phase-8 (fixes applied). This document describes the system **as it is
in the code**, with the audit-verified caveats, not as it is advertised.

## 1. Layers and boundary rules

```
teka_brain/
  config.py           TEKConfig dataclasses; derive_seed = SHA-256(base,stream);
                      official STREAMS registry (TD-11 fixed: 4 drifted names registered)
  logging_utils.py    named loggers, console + optional file handler
  memory/             SQLite MemoryStore (schema v3; v0→v3, v2→v3 migrations;
                      WAL, busy_timeout, dedup index, backup/restore, corruption
                      quarantine) + episodic / semantic / procedural / associative /
                      consolidation / forgetting / replay / patterns / metacog(+v2) /
                      routines / routine_registry
  learning/rl/        GridWorld(+variants), agents (Random/QLearning/WatkinsQλ/
                      ActiveList), runner (strict train/eval separation),
                      transfer, structural (feature/similarity), metrics
  core/               cognitive_loop (legacy v1, used by one resource experiment),
                      cognitive_loop_v2 (14-stage, replaceable stages),
                      planning, routine_exec, goals, explain, temporal
  ai/                 adapter (ExternalKnowledgeBroker + gates),
                      connectors (authorization tokens, offline refusals),
                      orchestrator (provenance, quarantine)
  cli.py              17 read-mostly subcommands
  experiments/        common (shells, fingerprints, resources) + registry (E1–E16)
```

Enforced import boundaries (CI + `scripts/check_boundaries.py`): memory and
learning never import ai/core/cli; ai never imports core/cli. One documented
exception: `learning.rl.runner → memory.replay` (the replay integration edge).

## 2. The 14-stage loop (post TD-01 fix)

`IntegratedCognitiveLoop.run_episode()` runs stages 1–12 per real environment step;
**stages 13–14 (consolidate, metacognition) run exactly once at episode end and
stages 1–12 never re-run at the end** (the pre-fix behavior re-executed stages 1–12
on the end context, causing one extra real `env.step` per episode — fixed and
guarded by `tests/test_tek01_5_fixes.py`). Every stage returns a `StageResult`
(ok/error/duration); failures are recorded in `loop.errors` and the `event_log`,
never silently dropped. All stages are replaceable via `replace_stage()` — the
mechanism the ablation benchmark uses.

## 3. Memory semantics (audit-verified)

- Episodic: strict transition validation; dedup via `UNIQUE(tag,payload_hash)`
  (this — not forgetting — is what bounds long-run memory growth, measured in
  `benchmarks/long_term`).
- Semantic: provenance-gated (`verified` refused for non-internal origins);
  contradictions kept side-by-side; explicit supersede/resolve with rationale.
- Consolidation: only `verified` experiences (default), conservative Beta
  lower-bound confidence, undo = supersede.
- Associations: co-occurrence pairs — **the loop now feeds real pairs**
  (previous + current experience; TD-17 fix; measured 15,412 edges in the 1,200-
  episode session, previously always 0).
- Working memory: capacity 12, salience×recency eviction, **injectable clock**
  (TD-04 fix; wall-clock decay was a hidden nondeterminism source).

## 4. Routine system

Discovery (n-gram lift + generalization) → registry records (versioned, provenance,
Wilson lower-bound × support confidence — frequency never creates confidence) →
context-aware selection with explicit abstention → controlled execution (per-step
precondition checks, abort + safe fallback, per-step learning) → outcome feeding →
collapse/outdate/contradiction detection → rollback (current semantics: restores a
historical snapshot; with version granularity as shipped this acts as an evidence
reset — documented limitation, see LIMITATIONS).

## 5. External AI boundary (offline-first)

Zero network-capable imports in the package (CI-grepped + tested). The adapter
layer defaults to disabled; enabling it still stores external text only as
`origin=external:*, validation_status=unverified`; consolidation refuses
unverified experiences; the orchestrator quarantines failed external calls and
promotion is manual. Real connectors are intentionally **not implemented**
(`error="not_implemented_in_tek01_4"` stub) and require explicit authorization.

## 6. Determinism model

- All randomness flows through `derive_seed(base, stream)` (SHA-256) or seeded
  `np.random` objects; train/eval streams are separate (eval envs re-derived per
  call).
- Same runtime: **bit-identical** results (tested; 12-config matrix).
- Across runtimes: results can differ through OpenBLAS `DYNAMIC_ARCH` dispatch
  (E12 root cause); policy = fingerprint everything (TD-09), pin
  `OPENBLAS_CORETYPE` for bit-portability, or apply the documented per-seed
  tolerance at the quantized outcome level. Criteria are never tuned to force PASS.
