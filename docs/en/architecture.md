# TEKA BRAIN TEK01.3 — Technical Architecture (English Reference)

> Persian is the primary documentation language. This file is the concise English technical reference required by the TEK01.3 release contract.

**Version:** TEK01.3 | **Package:** `teka_brain` 0.3.0 | **Baseline:** TEK01.2 (branch `main`, preserved) | **Development branch:** `tek01.3-dev`

## 1. Design Principles

1. **No unmeasured claims.** Every capability ships with measurable behavior, automated tests, and at least one comparison experiment with multiple independent seeds and pre-registered criteria.
2. **Honest biological mapping.** Subsystems map to known neuroscience principles (Hebbian learning, synaptic tags/eligibility traces, hippocampal-cortical two-system consolidation, working-memory capacity limits) as *computational analogues* — never as claims of biological equivalence, consciousness, or genuine feeling.
3. **Offline-first core.** The cognitive core runs fully offline with numpy + SQLite only. External AI adapters are optional, disabled by default, and architecturally barred from writing policies or verified knowledge.
4. **Provenance everywhere.** Every stored item carries origin, timestamps, evidence links, confidence, and validation status.
5. **Reversibility.** Forgetting archives (recoverable); consolidation is undoable; contradictions are kept, never silently overwritten.

## 2. Module Map

```
teka_brain/
├── config.py               # validated dataclass configs (B7 fix), seed-stream registry
├── logging_utils.py        # console+file logging
├── core/
│   ├── cognitive_loop.py   # OBSERVE→REPRESENT→REMEMBER→PREDICT→ACT→EVALUATE→ADAPT (B5 fix)
│   ├── goals.py            # explicit goals, subgoals, authorization gate
│   ├── temporal.py         # past / present / expected layers
│   └── explain.py          # decision traces (memories, evidence, strategy, expected vs actual)
├── memory/
│   ├── store.py            # SQLite schema v2: migrations, transactions, WAL, corruption
│   │                       #   recovery, backup/restore, JSONL export/import, event log
│   ├── working.py          # capacity-bounded, salience-scored buffer
│   ├── episodic.py         # validated transitions, structured state keys, partial-cue search
│   ├── semantic.py         # facts with confidence/evidence/provenance; contradiction keeping
│   ├── procedural.py       # versioned skills with benchmarks and rollback
│   ├── associations.py     # lightweight weighted graph; spreading activation retrieval
│   ├── consolidation.py    # episodic→semantic with evidence gate, beta lower-bound confidence
│   ├── forgetting.py       # 5-factor adaptive retention scoring, protection, recovery
│   ├── replay.py           # prioritized (|TD|) experience replay, no env interaction
│   ├── patterns.py         # n-grams, Jaccard similarity, online anomalies, leader clustering
│   └── metacog.py          # prediction calibration (Brier), repeated mistakes, knowledge gaps
├── ai/
│   └── adapter.py          # ExternalModelAdapter protocol, ValidationGate, KnowledgeBroker,
│                           #   CapabilityRegistry, LocalHintModel (declared test double)
├── learning/rl/            # tabular GridWorld, Q-learning, Watkins Q(λ); metrics (no scipy)
├── experiments/            # tek01_2 (preserved) + 6 TEK01.3 experiment modules + registry
└── cli.py                  # observability commands (read-only core access)
```

## 3. Data Model (SQLite schema v2)

| Table | Purpose | Key columns |
|---|---|---|
| `schema_meta` | schema version | `key`, `value` |
| `experience` | episodic memory | payload_hash (dedup), state_key, importance, confidence, temporal_state, origin, validation_status, evidence, access_count, occurrences, archived |
| `association` | association graph | src_id, dst_id, kind, weight [0,1], support; UNIQUE(src,dst,kind) |
| `semantic_fact` | semantic knowledge | subject/predicate/object, confidence, evidence, origin, validation_status, history, superseded_by |
| `skill` | procedural memory | name, version, benchmark, dependencies, active |
| `event_log` | structured audit trail | ts, channel, level, event_type, data(JSON) |
| `consolidation_log` | consolidation history | action, fact_ids, detail; undo marks facts superseded |
| `goal` | goal management | status, priority, progress, criteria, authorization |
| `decision_log` | explainability | context, memories, evidence, strategy, confidence, expected, actual |

Migration v1→v2 adds columns to existing TEK01.2 `experience` tables (hash backfill in Python), creates auxiliary tables, and never drops data.

## 4. Core Mechanisms

**Watkins Q(λ) repair (B1/B2):** single greedy definition `argmax` with lowest-index tie-break, used by both action selection (greedy mode consumes no RNG) and trace cutting. Numerical guards validate transitions and clip Q.

**Association retrieval:** seed nodes from cue matches; energy spreads over edges for `spread` steps, delivered energy = `energy × weight × fan_out_decay`; top-k returned. Complexity O(spread × degree).

**Consolidation confidence:** Beta posterior lower bound with (2,2) prior: `LB = (a+s)/(a+b+n) − sqrt(ab/((a+b+n)²(a+b+n+1)))`. Facts below `min_confidence` are not created; contradictory outcome distributions (minority ≥ margin) produce competing claims marked `contradicted` — never merged silently.

**Adaptive forgetting score:** `w·(recency, usefulness, importance, confidence, graph-relevance)`; protection thresholds for high-importance items and items backing semantic facts; default forget is soft (archive) and recoverable.

**External AI gate:** adapter responses pass structural validation → stored as `origin="external:<model>@<version>"`, `validation_status="unverified"`; consolidation with `require_verified=True` (default) can never promote them; AST-enforced import boundary (`teka_brain.ai` must not import `teka_brain.learning`).

## 5. Experiments (all multi-seed, pre-registered criteria, auto PASS/FAIL)

| ID | Comparison | Result | Verdict |
|---|---|---|---|
| E1 | no persistent memory vs warm-start | relearning ratio 0.22 (5/5 seeds) | PASS |
| E2 | tag retrieval vs association engine | assoc. precision@5 above threshold, all seeds | PASS |
| E3 | single-index vs partial-cue retrieval | top-1: 0.25 → 1.00 | PASS |
| E4 | no consolidation vs consolidation | precision/recall 1.00/1.00, contradiction 1.00, leakage 0 | PASS |
| E5 | no replay vs prioritized replay | AUC +0.033, p=8.9e-04, median ratio 0.82 (12 seeds) | PASS |
| E6 | fixed vs adaptive forgetting | important retention 1.00 vs 0.00 | PASS |
| E7 | internal-only vs hybrid | offline determinism 100%, external leakage 0 | PASS |

Resources (standard 200-episode cognitive-loop workload): peak RAM 42.6 MB (< 150 MB limit), CPU 1.7 s (< 60 s). Raw results: `results/tek01_3/*_results.json`; charts: `results/tek01_3/figures/`.

## 6. Verification Status Classification

- **IMPLEMENTED AND VERIFIED:** GridWorld/agents/runner (incl. B1-B7 repairs), MemoryStore v2 (migration/transaction/dedup/recovery/backup), four memory subsystems, association engine, consolidation (incl. undo), adaptive forgetting, prioritized replay, pattern detectors, metacognition, adapter gate + registry, cognitive loop (7 real stages), goals/temporal/explain, CLI, E1-E7 + resource measurement, 142 automated tests.
- **EXPERIMENTAL:** pattern-based routines (`consolidate_repeated_sequences` — prototype), full-graph scaling beyond `max_degree` heuristics, anomaly detector on real (non-synthetic) signals.
- **IMPLEMENTED BUT NOT FULLY VERIFIED:** CLI in interactive multi-user settings (smoke-tested only), export/import round-trip across schema versions beyond v1→v2.
- **NOT IMPLEMENTED:** real external LLM/vision/audio connectors (deliberate — requires user-approved service decision), neural replacement modules for pattern components (future TEK).
