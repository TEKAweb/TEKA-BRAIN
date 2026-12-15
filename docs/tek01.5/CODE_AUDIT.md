# TEK01.5 — Phase 1: Independent Code Audit

Date: 2026-12-15 · Method: source inspection of every module (79 files / 11,810 LOC),
cross-checked against test files and live probes. Classification codes:

**A** implemented & independently verified · **B** implemented, insufficiently tested ·
**C** experimental · **D** partially implemented · **E** not implemented ·
**F** documentation claim without implementation

**Fix status:** the defects below marked TD-xx were fixed during TEK01.5 Phase 8
with regression tests (`tests/test_tek01_5_fixes.py`); see TECHNICAL_DEBT.md for
the complete fix-status register. The findings text is preserved as audited.

Findings marked **[LIVE-PROBE]** were reproduced by executing code during this audit,
not merely read from source. Line numbers refer to `main` @ `9905c9b`.

---

## 1. Component classification

| Component | Class | Evidence / notes |
| --- | --- | --- |
| 14-stage cognitive loop (`core/cognitive_loop_v2.py`) | **B** | 14 stages instantiated `:417–432`; per-stage timing + error capture `:89–102`; **episode-end defect** §2.1 [LIVE-PROBE] |
| Legacy 7-stage loop (`core/cognitive_loop.py`) | **B** | Monolithic `run_cycle()`, stages only as comments `:112–222`; used by `tek01_3_resources` |
| Working memory (`memory/working.py`) | **B** | Capacity 12 + eviction works; **wall-clock decay** §2.4 [LIVE-PROBE] |
| Episodic memory (`memory/episodic.py`) | **A** | Strict transition validation `:46–52`; partial-cue search `:112–148` |
| Semantic memory (`memory/semantic.py`) | **A** | Provenance + `verified`-refusal gate `:41–42`; contradictions side-by-side `:62–77` |
| Procedural memory (`memory/procedural.py`) | **A** | Versioned skills, rollback keeps history `:41–47` |
| Associative engine (`memory/associations.py`) | **B** | Hebbian graph, spreading activation `:138–164`; layering violation (direct `store.conn` `:126–128`) |
| Consolidation (`memory/consolidation.py`) | **A** | Verified-only gate `:91–93`; conservative Beta lower-bound `:50–61`; undo = supersede (`store.py:890–911`) |
| Adaptive forgetting (`memory/forgetting.py`) | **A** | 5-factor retention `:55–76`; protect-importance + fact-backing `:78–82`; soft delete + recover |
| Prioritized replay (`memory/replay.py`) | **A** | Priority = \|TD\| + recency `:53–59`; seeded sampling; never touches env `:83–108` |
| Pattern detectors (`memory/patterns.py`) | **B** | n-gram/Jaccard/z-score/leader clustering; tests exist but thin |
| Metacognition v1 (`memory/metacog.py`) | **A** | Calibration bins + Brier `:81–101`; statistical confidence `:137–149` |
| Metacognition v2 (`memory/metacog_v2.py`) | **C** | Extends v1 with abstention `:130–164`; **not wired into the v2 loop** (loop accepts v1 type `cognitive_loop_v2.py:404`) — only CLI + one resource experiment use it |
| Routine discovery (`memory/routines.py`) | **A** | Lift filter `:285–309`, subsumption `:312–324`, wildcard generalization `:337–388`, outcome crediting |
| Routine registry (`memory/routine_registry.py`) | **A** | Wilson-LB confidence `:66–73`; outcomes → collapse detection `:240–277`; rollback `:349–375`; abstaining selector `:416–451` |
| Adaptive routine manager (`memory/routine_registry.py:454–476`) | **C** | Works as designed, but only ever exercised against a *simulated* outcome stream (E15 uses hard-coded success probabilities, see §2.5) |
| Planning (`core/planning.py`) | **B** | Candidates + subgoals + evidence comparison `:101–187`; **`monitor_step`/`replan_on_deviation` never called by the loop** (test-only) — the loop computes `plan_deviation` (`cognitive_loop_v2.py:277–284`) but never replans |
| Explainability (`core/explain.py`) | **B** | Decision log write/read `:27–53`; O(n) explain scan `:46–50`; `complete()` dead |
| Goals (`core/goals.py`) | **B** | Authorization gate `:52–54`; criteria-only completion `:94–101`; `stats()` dead |
| Routine executor (`core/routine_exec.py`) | **A** | Precondition checks `:98–106`; abort + fallback `:135–142`; per-step learning |
| RL core (`learning/rl/`: gridworld, agents, runner, environments) | **A** | 9×9 env with BFS optimality; Q/Q(λ) with clipping; strict train/eval separation (`runner.py:161–162`) |
| Active-list Q(λ) (`learning/rl/active_list.py`) | **A** | IEEE-754 zero-add equivalence argument `:10–19`; `assert_numerically_equivalent` tested |
| Structural transfer (`learning/rl/structural.py`) | **B** | 14-dim env-relative features `:40–44`; linear TD; **cross-runtime float sensitivity** (Phase 3) |
| External adapter boundary (`ai/adapter.py`) | **A** | Single choke point `:144–169`; master switch default off (`config.py:227`); external stored as `unverified` |
| Connectors (`ai/connectors.py`) | **A** | Frozen auth tokens, refusal without grant `:85–99`; transfer is an honest `not_implemented_in_tek01_4` stub `:92–99` |
| Orchestrator (`ai/orchestrator.py`) | **A** | Grant re-check `:93–94`; SHA-256 provenance `:97`; quarantine + manual-only promotion `:110–132` |
| SQLite store + migrations (`memory/store.py`) | **A** | v0→v3, v2→v3 migrations `:280–335`; corruption quarantine `:129–140`; backup/restore `:985–1018`; dedup index |
| CLI (`cli.py`) | **A** | 17 read-mostly subcommands; static-isolation test asserts no RL leakage |
| Config / seeding (`config.py`) | **A** | SHA-256 `derive_seed` `:306–323`; strict dataclass validation |
| Resource monitoring (`experiments/common.py:30–37`) | **D** | POSIX-only `resource` module; **Windows unit bug** §2.6 despite Windows-10 being the declared target |
| Real external model connectors | **E** | Intentionally not implemented (stub only) — correct per project constraints |
| CI workflow | **E** | None exists (Phase 10 adds it) |
| AGI / consciousness / emotion claims | **F (none found)** | Repo docs consistently avoid such claims; no fabricated capability statements found in code |

## 2. Confirmed findings

### 2.1 CONFIRMED BUG — v2 loop re-runs stages 1–12 at episode end **[LIVE-PROBE]**
`cognitive_loop_v2.py:447–458`: the guard `if stage.name in ("consolidate","metacognition")
and not episode_end: continue` skips stages 13–14 on normal steps but **re-executes
stages 1–12 on the end context** when `episode_end=True`.
Live probe (fresh process): an episode that ends at the 200-step cap executed
**201 `env.steps`** (one extra real step after termination), stored the extra
transition, and fed the extra step's reward into learning + metacognition.
`run_episode` (`:477`) excludes the extra step from the reported return, which masks
the defect in headline numbers. **Fix scheduled in Phase 8 + regression test.**

### 2.2 CONFIRMED BUG (experiment design) — E15 static arm is pre-programmed
`tek01_4_1_adaptive/run.py:68–72`: the static arm increments `bad2` by construction
(`bad2 += 1` for every phase-2 trial) — "static bad exposure = 1.00" is not an
emergent measurement. Additionally `success_phase2` (`:86`) divides by
`PHASE1_TRIALS + PHASE2_TRIALS`, so the field named "phase 2 success" is actually
overall success across both phases. The verdict direction (adaptive limits exposure)
is still plausible, but the experiment is a **registry simulation with hard-coded
outcomes**, not an RL experiment. Baseline file left immutable; corrected benchmark
in Phase 4 (`benchmarks/adaptive_learning/`).

### 2.3 POTENTIAL BUG — E12 cross-runtime float sensitivity (Phase 3 subject)
`structural.py:107` computes `self.W @ f` (BLAS matvec). Archived artifacts show the
*same* Python/platform string producing mirror zero-shot 0.875 vs 0.375 with per-seed
0/1 flips (7/8 → 3/8 seeds) — a threshold/tie amplification of tiny numeric
differences. Full root-cause analysis in `E12_ROOT_CAUSE_ANALYSIS.md`.

### 2.4 CONFIRMED NONDETERMINISM SOURCE — working-memory wall-clock decay **[LIVE-PROBE]**
`working.py:32–38`: `effective_score` derives decay steps from `time.time()`
(`steps = int(age * 10)`), so eviction order and `snapshot_contents()` (used by stage
3 of the loop, `cognitive_loop_v2.py:148`) can vary with execution speed between runs.
**Fix scheduled in Phase 8** (injectable clock, default preserves current behavior).

### 2.5 CONFIRMED STATE-LEAK RISK — experiments with fixed persistent DB paths
`tek01_3_forgetting/run.py:60–63,70` (`results/tek01_3/e6/*.db`),
`tek01_3_hybrid/run.py:58,65,74` (`results/tek01_3/e7/*.db`),
`tek01_3_resources/run.py:42` (`results/tek01_3/workload.db`): re-runs **merge into
stale databases** (dedup `UNIQUE(tag,payload_hash)` makes inserts no-ops). Also
`tek01_3_memory/run.py:42–45` leaks one `mkdtemp` dir per seed (never cleaned).
Disposition: Phase 8 moves run-state to per-run temp directories (verdict-relevant
JSON content verified unchanged; baseline results untouched).

### 2.6 CONFIRMED BUG (portability) — Windows RAM units
`experiments/common.py:30–33`: `ru_maxrss` is KB on Linux but **bytes on Windows**;
the code divides by 1024 unconditionally, so on the declared target platform
(Windows 10 / 4 GB) every `peak_ram_mb` would be 1024× too large. Fix in Phase 8.

### 2.7 INCONSISTENT INTERFACES — two different `ValidationGate`s
`ai/adapter.py:105–124` (max 20,000 chars + JSON sniff) vs `ai/orchestrator.py:46–75`
(max 100,000 chars + required fields + custom validator). The same external payload
can be rejected by one path and accepted by the other. Disposition: Phase 8 aligns
limits and documents the difference.

### 2.8 Dead code inventory (zero-caller, cross-checked)
`EpisodicMemory.by_context/by_time_range` (incl. `if False` smell at `episodic.py:88`),
`TemporalIndex.timeline`, `Explainer.complete`, `GoalManager.stats`,
`metrics.moving_average`, `metrics.bootstrap_ci`,
`LightweightPlanner.monitor_step/replan_on_deviation` (test-only),
`HybridOrchestrator.promote_quarantined` (test-only). Unused imports in ~25 modules
(list on file from AST scan). Stale `scripts/audit_probes.py` (v1 signature). No
TODO/FIXME/placeholder markers exist anywhere in the package (grep-verified).

### 2.9 Silent-failure inventory (every case quoted at file:line)
- `store.py:129–140` — corrupt DB quarantined + rebuilt silently (recovery flag +
  CLI message only; behavior documented + tested, acceptable).
- `consolidation.py:76–77` — unparseable payload silently excluded from consolidation
  (no counter) — minor.
- `episodic.py:117–120` — unparseable payloads skipped in cue search.
- `cognitive_loop_v2.py:94–98` — **any** stage exception becomes `StageResult(ok=False)`;
  episode continues degraded; `ExecuteStage` failure silently truncates the episode
  (`:473–476`). Needs surface in CLI `events` (events are recorded, but nothing alerts).
- `metacog.py:137–141` — default confidence 0.5 with no history (documented as statistical).
- `metrics.cohens_d` — returns 0.0 for n<2 (`metrics.py:33–34`).

### 2.10 Nondeterminism surface (complete)
- `hash()`: never used on values affecting results (all hashing is SHA-256).
- Python `dict` iteration is insertion-ordered everywhere it affects RNG draws —
  no hash-seed dependence found (verified by Phase 3 PYTHONHASHSEED probe).
- Wall-clock entries into computation: working memory decay (§2.4), forgetting age
  (`forgetting.py:57–61`, relative ages), timestamps in logs (harmless).
- PRNG heterogeneity: stdlib `random.Random` (E8), `np.random.RandomState` (E14/E15)
  vs `default_rng` elsewhere — all seeded, but the project convention drifts.
- BLAS: only float-sensitivity suspect found (E12, §2.3).

### 2.11 Test-coverage gaps
No dedicated tests: `logging_utils.py`, `rl/runner.py`, `experiments/common.py` (1 fn
only), `experiments/registry.py`. Partial: `goals.py`, `explain.py`, `temporal.py`,
`metrics.py` (only `welch_t`). The v2 end-of-episode defect (§2.1) was **not covered**
by any existing test — new regression test added with the Phase 8 fix.

### 2.12 CONFIRMED dead pathway — associations are never populated inside the loop
`cognitive_loop_v2.py:309–310` (`StoreStage._run`) calls
`self.associations.associate_co_occurrence([exp_id])` with a **single-element list**;
a co-occurrence of one item can never form a pair, so the `association` table stays
empty whenever the system runs through the integrated loop (long-term benchmark:
0 rows after 300+ episodes while every other table grows). Stage 4
(`AssociativeStage`) consequently retrieves from a graph nothing in the loop feeds.
**Fix scheduled in Phase 8** (TD-17): pair the previous and current experience ids.

## 3. What was deliberately NOT changed

Working components were not rewritten on suspicion alone. Every change in Phase 8 is
bound to an evidence item above and keeps baseline verdicts unchanged (verified by
`verify_results.py` fresh-vs-HEAD diffs).
