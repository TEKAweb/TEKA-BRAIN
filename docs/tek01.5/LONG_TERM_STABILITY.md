# TEK01.5 — Phase 5: Long-Term Cognitive Stability

Date: 2026-12-15 · Source `benchmarks/long_term/run.py` · Raw results
`results/tek01_5/long_term_stability.json` · 1,200 continuous episodes of the
14-stage integrated loop on a disk-backed SQLite store with the full stack
(episodic + semantic + associations + routine registry/executor + planner +
extended metacognition), consolidation + adaptive forgetting at every checkpoint.
Environment fingerprint (NumPy 2.1.3 / scipy-openblas / CPU / hash-seed) is
recorded inside the artifact (TD-09 fix applied).

This canonical run was performed **after** the Phase-8 fixes (TD-01, TD-17).
The pre-fix baseline run (archived in the audit workspace) additionally
quantified the two defects: an extra real `env.step` per episode (201 > 200 cap)
and an empty association table (0 rows in 1,200 episodes).

## 1. Headline results (post-fix canonical run)

| Property | Result over 1,200 episodes (12 checkpoints) |
| --- | --- |
| Task success | 0.87 (first 100 eps) → **1.00** from checkpoint 2 onward; no regression through ep 1200 |
| Process RSS | 49 MB → 65 MB, **plateauing** — no leak explosion |
| DB size | 5.8 MB → 17.2 MB (≈3× for 12× episodes) — **sublinear** |
| Experience rows | 4,593 → ~14,0k, **growth bends after ~13.6k rows** (+~130 per 100 eps at the end): the dedup index (`UNIQUE(tag,payload_hash)`) absorbs repeated transitions once the policy converges |
| Association edges | **0 (pre-fix) → 5,870 by cp1 → 15,412 by cp10** — the TD-17 fix makes the loop's co-occurrence pathway functional; growth also flattens as unique (state,action) pairs saturate |
| Retrieval quality | fixed 20-probe set: **20/20 at every checkpoint** — no retrieval degradation; importance-protected probes are never archived |
| Planning stability | chosen strategy = `policy` at all checkpoints; no oscillation |
| Metacognition | Brier **0.127 → 0.001** (improves with experience) |
| Routine confidence | plateaus ≈0.31 (Wilson-LB × support over a mixed outcome stream); planner consistently prefers the policy candidate — no confidence drift into unsafe selection |
| Contradictions | 0 spontaneous contradictions across the session |
| Consolidation | facts created at cp1, then 0 (dedup: nothing genuinely new) — no fabricated growth |
| Adaptive forgetting (threshold 0.15) | **0 archives the whole session** — honest negative: in this workload, importance-weighted retention + dedup bound memory; the forgetting pass never fires. Documented, not hidden. |

## 2. Interruption & recovery (checkpoint 6, episode 600)

| Check | Result |
| --- | --- |
| `backup_to` rows == live rows | **true** |
| Process "restart" (close → reopen) rows == pre-close rows | **true** |
| `PRAGMA integrity_check` after reopen | **ok** |
| `restore_from(backup)` into fresh DB — rows equal | **true** |
| Session continued seamlessly after reopen | **true** |

## 3. Knowledge-state discrimination (end-of-session probes — all five states)

| State | Probe | System's behavior (measured) |
| --- | --- | --- |
| Missing | lookup `nonexistent_topic` | returns empty — no fabrication |
| Conflicting | two rival facts (`blue` vs `red`) | both returned side-by-side; contradiction group detected (never silently resolved) |
| Low-confidence | fact with confidence 0.15 | stored and returned with its measured low confidence |
| Outdated | superseded fact | lookup returns the winner active; old claim carries `superseded_by` — history preserved |
| Unverified external | broker path (offline adapter, enabled explicitly for the probe) | accepted with `origin=external:*`, `validation_status=unverified`; consolidation reports it under `skipped_unverified` — external data never enters verified knowledge |

## 4. Interpretation and honest limits

- **Stability confirmed** for the tested duration and workload: no degradation, no
  divergence, bounded memory, intact recovery, correct epistemic bookkeeping.
- **Scale limits**: 1,200 episodes ≈ 29k events / 14k experiences / 17 MB DB.
  Longer horizons and multi-layout sessions are future work; the tooling is
  parameterized (`--episodes`, `--checkpoint-every`).
- **Workload limits**: single layout, single seed family, no adversarial
  contradiction injection during the session (mechanisms exercised directly by
  the probes instead).
- The pre-fix vs post-fix comparison is archived: the loop's end-of-episode defect
  (TD-01) inflated stored transitions and stage-call counts before the fix, and the
  association table stayed empty before the TD-17 fix. Both deltas are documented
  in `CODE_AUDIT.md` §2 and visible in the fresh-vs-HEAD diff of
  `tek01_4_1_resources` (calls 6566 → 5763).
