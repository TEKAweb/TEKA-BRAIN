# Deterministic Execution Bug — Root-Cause Investigation & Permanent Repair

**Defect:** `tests/behavior/test_decision_mechanisms.py::test_decision_mode_deterministic_same_seed`
**Status:** REPAIRED (root cause fixed at origin; test unchanged and passing)
**Date:** 2026-12-16
**Scope:** `teka_brain/memory/working.py`, `teka_brain/core/cognitive_loop_v2.py`, one new regression test module.

---

## 1. Defect summary

The test builds two completely independent TEKA-BRAIN stacks with
`make_parts(seed=29)` (fresh `MemoryStore(":memory:")`, fresh `GridWorld`,
fresh `QLearningAgent`, fresh memory subsystems) and requires their
15-episode return sequences to be identical.

Observed failure mode (matches the reported evidence):

- Initial state identical: Q-tables, shapes `(81, 4)`, `epsilon = 1.0`,
  NumPy bit-generator states, environment configuration.
- Episodes 1–9 identical (returns, Q-tables, RNG states).
- First divergence in episode 10: return `-6.2` vs `-8.0`, success
  `True` vs `False`, 82 differing Q-cells, different environment-step
  counts. `-8.0` is the 200-step timeout return (`200 × -0.04`); `-6.2`
  is a successful episode (`155 × -0.04`).
- The test is **flaky**: it passes in a fresh process on a fast machine
  and fails when real execution timing differs (machine speed, load, CI).

## 2. Investigation method

1. Reproduced the harness and executed it repeatedly in-process — passes
   in isolation (6/6), passes the full behavior file, passes a full
   `pytest tests/ -q` run. Failure is therefore timing-dependent, not
   input-dependent.
2. Audited every candidate nondeterminism source over the full episode
   lifecycle (Section 6).
3. Built a decisive instrumented experiment
   (`scripts/investigate_determinism.py`): the default wall clock of
   `WorkingMemory` was replaced by a deterministic per-operation
   `FakeClock` with a **different pace per run** (0.004 s/op vs
   0.011 s/op) — a faithful simulation of two machines running the same
   code at different speeds, while keeping each run internally
   deterministic.

**Result:**

| Condition | Outcome |
|---|---|
| Both runs, identical pace | 2,838 decision records **bit-identical**, all 15 returns equal |
| Run A pace 0.004, Run B pace 0.011 | Returns diverge; Q-tables differ in 279 cells at episode 15 |

First divergent decision (experiment): same `(episode, step, state)` on
both sides — Run A `source=policy_weighted`, `action=1` (penalty present);
Run B `source=policy_fallback`, `action=0` (no penalty signal). The only
input that differs is **which same-episode bump items survived working
memory eviction**.

This confirms the causal chain and isolates the root cause to exactly one
component.

## 3. Root cause (exact code path)

**The decision-path weighted guard consumed working-memory state whose
composition depends on the wall clock.**

1. `teka_brain/memory/working.py — WorkingMemory.__init__`
   (`self._now = now_provider if now_provider is not None else time.time`):
   the default clock is the real wall clock. TD-04 (TEK01.5 audit) made
   the clock injectable but deliberately kept the wall-clock default.
2. `WorkingItem.effective_score(decay, now)` scores items with
   `steps = int(age * 10)` (discrete decay per 0.1 s of **real** time) and
   a continuous recency term `1 / (1 + now - last_touched)`.
3. `WorkingMemory.push()` evicts at capacity (12):
   `victim = min(self._items.values(), key=effective_score)`.
   The integrated loop pushes per step: an `observation` item
   (salience 0.4, `WorkingMemoryStage._run`), an `experience` item
   (salience 0.35/0.7, `StoreStage._run`) and — on wall contacts — a
   `bump` item (salience 0.9, `ObserveStage._run` →
   `CognitiveDecisionPolicy.record_bump`). Capacity is therefore exceeded
   almost every step, and **which items survive depends on real elapsed
   time** (`int(age * 10)` quantization boundaries and sub-millisecond
   recency jitter).
4. `teka_brain/core/decision.py — _episode_bumps()` (line 258) filters
   `working.items()` to same-episode, same-state bumps; `_wm_signal()`
   (line 336) converts them into the weighted penalty
   `penalty(a) += 0.9 × (1/(1+age_steps))^wm_decay`; `_wm_excluded()`
   (line 271) returns the immediate-ban set `{last_bump_action}`.
5. `_safe_fallback()` (line 821) scores
   `score(a) = Q(s,a) − wm_weight × penalty(a)` over allowed actions and
   drives **every** decision in this harness — trace census over 15
   episodes: `policy_fallback` 1559, `policy_weighted` 890,
   `wm_replan_explore` 283; `assoc_prior` 0.

So: wall-clock speed → different bump survival → different
penalty/ban sets → different action → different trajectory, episode
length, Q-updates and return.

## 4. Why the divergence first appears in episode 10

Three effects stack up over episodes:

- **Exploration coverage:** with `epsilon ≈ 1.0` in early episodes the
  agent still revisits states, but the immediate-ban flips only change
  the sampled `allowed` set when the *last* bump of a state differs
  between runs — rare while bump sets are short.
- **Eviction pressure:** long episodes (~200 steps, 2–3 WM pushes per
  step) put WM under continuous eviction; whether a *guard-relevant*
  same-episode bump survives an eviction is decided by real-time
  quantization (`int(age * 10)`) and float recency jitter. The
  probability of a guard-visible flip accumulates with every eviction
  decision.
- **Penalty sensitivity:** as `epsilon` decays (0.98ᵉ ≈ 0.83 at episode
  10), the greedy weighted branch starts consuming
  `penalty(a)` directly; small penalty differences now change the argmax
  rather than only the exploration sample space.

Episode 10 is therefore not special in the code — it is where the
accumulated real-time jitter first crossed a decision threshold on the
reporting machine. On faster/slower machines the first divergent episode
shifts (the paced experiment diverges as early as episode 0–2; that is
exactly the same mechanism at a larger pace gap).

## 5. Repair (root cause, minimal, documented pattern)

The repository already established the injectable-clock contract (TD-04,
`working.py`: "آزمون‌ها و حلقهٔ یکپارچه می‌توانند ساعت قطعی تزریق کنند").
The defect is that **the integrated loop never exercised that contract**.
The repair completes the designed mechanism:

### `teka_brain/memory/working.py`

- New `LogicalStepClock` — a deterministic logical clock: time advances
  only via `advance()` (one tick = one cognitive step, default tick
  0.1 = exactly the granularity of the documented discrete decay
  `int(age * 10)`). Item age becomes "cognitive steps since creation" —
  semantically the intended meaning of the decay model, and fully
  speed-independent.
- `WorkingMemory` gains the public flag `uses_default_clock` and the
  method `set_now_provider()` (explicit installation flips the flag).

### `teka_brain/core/cognitive_loop_v2.py`

- `IntegratedCognitiveLoop.__init__`: if the provided `WorkingMemory`
  still uses the **default** clock (`uses_default_clock`), the loop
  installs its own `LogicalStepClock`. An **explicitly provided** clock
  is respected and never overridden (opt-out preserved; standalone
  `WorkingMemory` users keep the documented wall-clock default).
- `run_step_cycle()` advances the logical clock exactly once per
  non-terminal step cycle (episode-end cycles run only stages 13–14 and
  do not tick), so all WM operations inside one cognitive step observe
  the same timestamp.

**Semantics preserved:** weighted mode, penalty formula
(`(1/(1+age))^wm_decay` on *step* differences — already deterministic),
immediate ban, loop/no-progress detection, epsilon-greedy exploration,
replan cooldown, RNG streams, and all cognitive memory mechanisms are
unchanged. Only the *time base of WM salience/eviction* moved from the
wall clock to logical step time. Legacy mode (`decision=None`) never
consumes WM contents for behavior, so legacy trajectories are untouched
(pinned by `test_legacy_pin_unchanged_with_logical_clock`).

## 6. Sources audited and cleared

| Candidate source | Verdict |
|---|---|
| Working-memory eviction/ordering clock (**fixed**) | **Root cause** — proved by paced experiment |
| `uuid.uuid4()` item/experience/evidence IDs | Cleared — never used in ordering; `items()` sorts by score, bumps use deterministic `bump:{ep}:{step}` ids |
| Global NumPy/Python RNG | Cleared — no global RNG use in `teka_brain` runtime; all randomness via seeded `agent.rng` / `env.rng` |
| Set/dict iteration feeding decisions | Cleared — every tie-break is explicit (`sorted(...)` + `max(sorted(keys))`, deterministic lowest-index in `greedy_action`, seeded rng in ties) |
| SQLite query ordering (`query_experiences`, `_state_facts`, `outcome_prior`) | Cleared — explicit `ORDER BY created_at DESC` / `ts DESC, id DESC` / `confidence DESC`; identical insertion sequences ⇒ identical rows |
| Metacognition (`after_episode`, strategy outcomes) | Cleared — iterates `sorted(self._episode_strategies)` |
| Shared mutable state between independent stacks | Cleared — each stack builds fresh objects; regression test asserts object identity separation |
| `AssociationEngine.outcome_prior` recency `(1+Δt)^-d` with real `Δt` (wall clock) | **Latent, out of this path** — fires only on cold-Q rows; census in this harness: 0 firings. Documented as follow-up: making it deterministic requires aligning store `created_at` with a logical clock (larger change; not required for this defect) |
| `planning.decided_at=time.time()`, stage `duration_ms` | Cleared — provenance/telemetry only, never read back into decisions |

## 7. Changed files

| File | Change |
|---|---|
| `teka_brain/memory/working.py` | Add `LogicalStepClock`; add `uses_default_clock` flag + `set_now_provider()` |
| `teka_brain/core/cognitive_loop_v2.py` | Inject logical clock into default-clock WM; advance once per step cycle |
| `tests/behavior/test_decision_determinism_regression.py` | New — 8 focused regression tests (Section 8) |
| `CHANGELOG.md` | 0.7.0.phase4-r1 entry |

## 8. Regression coverage (mapped to required verifications)

1. Same seed + independent instances ⇒ identical return sequences —
   `test_same_seed_identical_returns_and_equivalent_q`
2. Same seed ⇒ identical action trajectories —
   `test_same_seed_identical_action_trajectories` (full
   `(episode, step, state, source, action)` trace equality, >100 decisions)
3. Same seed ⇒ equivalent Q-table updates —
   `np.array_equal` in `test_same_seed_identical_returns_and_equivalent_q`
4. Different seeds still explore differently —
   `test_different_seed_different_trajectory`
5. Weighted WM penalties remain active and functional —
   `test_weighted_wm_penalty_active_and_functional` (penalty mass > 0,
   immediate ban, step-based decay, `policy_weighted` source)
6. Existing legacy behavior valid — `test_legacy_pin_unchanged_with_logical_clock`
   (exact legacy return pin) + unchanged original suite

Plus repair-specific pins: `test_loop_installs_logical_clock_for_default_wm`
(one tick per cognitive step, `n_steps × 0.1` exactly),
`test_loop_respects_explicit_now_provider` (opt-out honored),
`test_independent_instances_share_no_mutable_state`.

## 9. Verification results (actually executed)

| Command | Result |
|---|---|
| `python -m pytest tests/behavior/test_decision_mechanisms.py -q` | 14 passed |
| `python -m pytest tests/behavior/test_decision_determinism_regression.py -q` | 8 passed |
| `python -m pytest tests/ -q` (full suite) | **exit 0 — 440 passed** (432 previous + 8 new) |
| determinism test + regression file, 3 fresh processes | 9/9 passed × 3 |
| `python scripts/secret_scan.py` | clean (348 files) |
| `python scripts/check_boundaries.py` | OK (101 files) |
| `python scripts/verify_results.py --no-run --expected-diff ...` | DETERMINISTIC: YES, RUNS: PASS |
| ruff / mypy | not configured in this project (CI parity = secret scan + boundaries + artifact validation, all green) |

## 10. Acceptance

- Original deterministic test passes **unchanged** (assertion text and
  harness untouched).
- Complete existing test suite passes (440/440, exit 0).
- Weighted decision mode, exploration, and cognitive memory functionality
  remain intact (mechanism-level regression test + full suite).
- Reproducibility under identical seeds is now independent of execution
  speed, honoring the repository's own TD-04 injectable-clock contract.
