# TEK01.5 — Capability Matrix

Date: 2026-12-15 · Baseline `9905c9b` · Every row's status derives from the Phase 1
audit (`CODE_AUDIT.md`); "independently verified" always means *executed/inspected
during TEK01.5*, not "claimed in earlier documentation".

Legend: **A** implemented & independently verified · **B** implemented, insufficiently
tested · **C** experimental · **D** partially implemented · **E** not implemented ·
**F** documentation claim without implementation.

| Capability | Class | Verified by | Key limitation (honest) |
| --- | --- | --- | --- |
| Tabular Q-learning / Watkins Q(λ) with traces | A | 269-test suite + E9 equivalence run | 9×9 GridWorld scale only |
| Train/eval separation, independent RNG streams | A | `test_reproducibility.py`, `runner.py:161–162` | — |
| 4-memory systems (working/episodic/semantic/procedural) | A/B | unit suites + live store probes | working-memory decay is wall-clock based (defect logged) |
| Associative retrieval + spreading activation | B | `test_associations.py` | BFS depth fixed; direct conn access in one path |
| Consolidation (evidence-gated, reversible) | A | `test_consolidation_forgetting.py`, undo path `store.py:890–911` | verified-only default: external data never consolidated |
| Adaptive forgetting (soft delete + recover) | A | same suite | protection scan is O(n) substring match |
| Prioritized replay | A | E5 experiment PASS (re-run) | — |
| Sequence/pattern detection | B | `test_replay_patterns_metacog.py` | n-gram only, no hierarchical abstraction |
| Metacognition: calibration, Brier, abstention | A/B | E11 calibration component PASS | v2 extension not wired into loop (C) |
| Routine discovery (lift + generalization) | A | E8 PASS (re-run) | GridWorld action alphabet |
| Routine registry: versioning/provenance/confidence/rollback | A | E13/E14 PASS (re-run), unit suite | confidence needs ≥2 validated outcomes |
| Controlled routine execution + safe fallback | A | E13 PASS, `routine_exec.py:135–142` | preconditions cover bounds/walls only |
| Adaptive routine management | C | E15 (simulation-level) | outcomes are simulated probabilities, not real env (Phase 4 benchmark supersedes) |
| 14-stage integrated cognitive loop | B | E16 + 4.1 resources PASS; **defect: end-of-episode re-run** | fix + regression test scheduled (Phase 8) |
| Planning: decomposition/alternatives/evidence | B | E16 PASS | loop never replans on deviation (monitor code test-only) |
| Explainability of decisions | B | CLI `decisions`/`plan` | linear-scan lookup |
| Goal management with authorization gate | B | unit coverage inside other suites | single computable metric (`progress`) |
| Structural (feature/similarity) transfer | B | E12 PASS in both archived runtimes | zero-shot 0.0 on shifted-similarity arm; float sensitivity (Phase 3) |
| Hybrid orchestration, offline-first | A | E7 PASS (leakage=0 gate), source grep: zero network imports | no real connectors by design |
| External-output → trusted-memory firewall | A | `semantic.py:41–42`, consolidation verified-gate, E7 | quarantine promotion is memory-only, no persistence path |
| Permission gateway for external effects | A | token + grant + capability checks | offline refusal path tested |
| SQLite persistence: schema v3, migrations, backup/restore, corruption recovery | A | `test_memory_store_v2.py` + reliability suite + fresh-clone run | restore drops constructor options (minor) |
| CLI observability (17 subcommands) | A | CLI regression tests | no loop-execution command |
| Resource monitoring | D | fresh re-runs (RAM 37–49 MB across experiments) | POSIX-only; Windows units wrong (fix scheduled) |
| Reproducibility tooling (volatile-pruned diff vs HEAD) | A | `verify_results.py` re-run in Phase 2 | does not fingerprint BLAS/CPU/hash-seed (fixed Phase 8) |
| CI workflow | E | — | Phase 10 delivers |
| Real external model connectors | E | — | intentionally absent; requires explicit authorization |
| Cross-runtime reproducibility guarantees | D | Phase 3 investigation | tolerance policy defined; two-runtime test executed within available runtimes |
| Long-term stability evidence | E (before Phase 5) | — | Phase 5 delivers first time-series evidence |
| Generalization/transfer benchmark with held-out envs | B | E12 (3 layouts, 8 seeds) | new held-out configs added in Phase 6 |

## Explicitly unsupported claims (per project rules)

The repository makes **no** AGI/consciousness/emotion claims, and TEK01.5 adds none.
Structural-transfer zero-shot results are reported as *representation reuse*, never as
general intelligence; relearning speed-ups are never presented as zero-shot
generalization (E12 `honest_note` is preserved verbatim).
