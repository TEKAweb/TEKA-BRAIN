# TEK01.4.1 Release Report — Operational Cognitive Evolution

**Date:** 2026-12-14 · **Branch:** `tek01.4.1-dev` · **Baseline:** tek01.4-release (`94bd3ab`)
**Preservation rule honored:** no working component rewritten; all 197 TEK01.4 tests stayed green.

## 1. What this release adds

TEK01.4 was "a collection of separate mechanisms". TEK01.4.1 integrates them into one
operational cycle: discovered routines now have a **persistent registry**, are selected
**context-aware**, executed under **controlled execution**, and real outcomes feed their
confidence. A lightweight planner reuses that procedural knowledge, and extended
metacognition knows when to **abstain**.

## 2. Architecture (Phases 2–7)

```
 PERCEIVE → IDENTIFY_CONTEXT → WM_RETRIEVE → ASSOCIATIVE_RETRIEVE
 → ROUTINE_SELECT → KNOWLEDGE_RETRIEVE → PLAN → ACT → EXECUTE
 → OBSERVE → STORE → LEARN_EVALUATE | (episode end) CONSOLIDATE → METACOGNITION
```

| Module | Role | Key property |
| --- | --- | --- |
| `memory/routine_registry.py` | persistent versioned routines (schema v3) | confidence = Wilson LB × support from validated outcomes; frequency never grants confidence |
| `core/routine_exec.py` | controlled execution | observable preconditions; failure ⇒ safe fallback to agent policy |
| `memory/metacog_v2.py` | extended metacognition | retrieval/routine failures, strategy effectiveness, calibration-aware abstention |
| `core/planning.py` | lightweight planner | DAG subgoal decomposition + alternatives + evidence comparison + deviation monitoring |
| `core/cognitive_loop_v2.py` | 14-stage cycle | replaceable stages, StageResult contract, per-stage timing, controlled errors |
| `ai/orchestrator.py` | optional hybrid composition | offline by default; quarantine + provenance; external output never writes trusted memory |
| `learning/rl/structural.py` | structural representations | 14-dim environment-relative features + vectorized similarity retrieval |

**DB migration:** SCHEMA_VERSION 2→3 adds the `routine` table; no data loss (tested).

## 3. Experimental results (all numbers from reproducible raw JSON)

### E12 — structural generalization (6 arms × 8 seeds)
| Arm | Zero-shot shifted | mirror | goalflip |
| --- | --- | --- | --- |
| scratch / tabular / episodic / semantic+procedural | 0.00 | 0.00 | 0.00 |
| structural-feature | 0.00 | **0.875** | 0.00 |
| structural-similarity | **0.321** | 0.142 | **0.375** |

- Few-shot: structural ≥ tabular in 96% of pairs · Fine-tune: 79% not-worse-than-scratch
- Documented negative: iteration 1 (8-dim features) zero-shot 0.013 ⇒ FAIL; archived as
  `tek01_4_1_structural_results_iteration1_dim8.json`
- Feature arm shows a fine-tune negative-transfer tendency on shifted (median ep90 105.5 vs 65)

### E13 — routine-enabled vs routine-free (equal 200-episode budget)
- Safe: no seed worse (share 1.0) · but **not faster** (median ep90 = 100/100)
- The value of integration appears in E14/E15/E16, not raw learning speed — honest finding

### E14 — frequency-based vs confidence-based selection (deceptive routine)
- Bad-routine exposure: frequency 0.94 vs confidence 0.04 · execution success 0.76 · **PASS**

### E15 — static vs adaptive routine management (distribution shift)
- Phase-2 broken-routine exposure: static 1.00 vs adaptive 0.11 · success 0.64 vs 0.42 · **PASS**

### E16 — ordinary vs memory-assisted planning
- Final-20-episode return: −0.800 vs −0.661 · share 0.62 · routine-plan share 0.39 · **PASS**

### Resources (composite workload)
- Peak RAM **42.3 MB** (limit 150) · CPU **2.81 s** (limit 60) · **PASS**

## 4. Tests

**269 tests, all green** (197 TEK01.4 regressions + 72 new):
registry/selector/executor (25), structural (11), loop/planning (16),
metacognition/orchestrator (16), reliability/migration/offline (8+CB1 fix).

## 5. Component honesty classification

### IMPLEMENTED AND VERIFIED
routine registry + selection + controlled execution + adaptive management ·
14-stage loop (contracts/timing/errors) · lightweight planner · extended metacognition
with abstention · offline orchestrator with quarantine/provenance · E12..E16 + resources ·
CLI (3 new commands) · v3 migration without data loss

### IMPLEMENTED BUT NOT FULLY VERIFIED
long-horizon stability of the 14-stage loop · cross-seed stability of the feature agent
(documented eval-point instability) · routine transfer to new contexts (few-shot only)

### EXPERIMENTAL
similarity-arm zero-shot transfer (0.32, near criterion) · E16 margin (0.62 share)

### NOT IMPLEMENTED (by design / authorization)
real external connectors (contracts only; never activated without explicit authorization) ·
desktop/mobile UI (out of scope) · GitHub push (no access) · full hierarchical options

## 6. Limitations & negative results (not hidden)

1. Tabular-policy zero-shot generalization remains exactly zero (E11/E12).
2. Feature arm: zero-shot 0 on shifted, negative-transfer tendency on fine-tune;
   only the similarity arm achieved zero-shot generalization.
3. Linear-TD eval-point instability remains (divergence fixed via clipping).
4. Routine integration did not improve raw learning speed (E13).
5. E14 results depend on the documented cold-start exploration design.
6. No GitHub access in the execution environment — publishing requires user authorization.

## 7. GitHub publishing scenario (requires authorization)

```bash
cd tek01
git remote add origin git@github.com:<user>/TEKA-BRAIN.git   # or HTTPS
git push origin main tek01.2-baseline tek01.3-dev tek01.4-dev tek01.4.1-dev
git push origin tek01.3-release tek01.4-release v0.2.0-tek01.2
```
Or `bash scripts/publish_github.sh <remote-url>` (safe script: no force-push, no tag deletion).
