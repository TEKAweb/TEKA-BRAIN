# TEK01.5 — Limitations, Known Weaknesses, and Unsupported Claims

Date: 2026-12-15 · Nothing on this page is speculative: every item traces to an
audit finding or a measured benchmark (see CODE_AUDIT.md and docs in this folder).

## 1. Scope limits (what this system is NOT)

- All learning/transfer claims live on a **9×9 GridWorld family** with ≤81 states.
  Nothing here evidences capability beyond this family.
- **No AGI, consciousness, genuine emotion, or human-level reasoning** claims are
  made anywhere; zero-shot results are representation reuse; relearning speed-ups
  are never reported as generalization.
- The external AI layer is an **offline boundary only**: no real connectors exist
  (stub), and none may be activated without explicit authorization.

## 2. Verified weaknesses (current, quantified)

| Weakness | Evidence | Status |
| --- | --- | --- |
| 7 cognitive components are behaviorally inert on the standard workload (WM retrieval, associations, semantic knowledge, routines, planner, metacognition, consolidation do not change action selection) | `benchmarks/ablation` — identical success/ep90/recovery across arms | OPEN (making them behaviorally effective is future research) |
| Adaptive collapse can discard a still-functional routine after a layout change | `benchmarks/adaptive_learning` shifted scenario: adaptive 0.928 vs static 0.947 success | OPEN (conservative rule matches static while limiting exposure) |
| Routine rollback resets validation evidence instead of restoring skill | registry history snapshots all carry `version=1`; measured 1 rollback → permanent abstention | OPEN (snapshot selection redesign planned) |
| Confidence-gated selection adds nothing over collapse in tested scenarios | identical trajectories in both adaptive arms | OPEN |
| Per-episode full-scan consolidation dominates runtime when enabled in-loop | ablation: full ≈15–20 s vs no-consolidation ≈4 s per 200 episodes | OPEN (checkpoint-based consolidation is the recommended pattern, as used by the long-term benchmark) |
| E12 cross-runtime numeric sensitivity | mirror zero-shot 0.875↔0.375; root cause = OpenBLAS DYNAMIC_ARCH | MITIGATED (fingerprint + tolerance policy + CORETYPE pinning recipe) |
| Forgetting never fires at threshold 0.15 in the standard workload | long-term benchmark: 0 archives in 1,200 episodes | OPEN (memory stays bounded via dedup instead) |
| Metacognition prediction lists grow unboundedly (1,200 rows in session) | long-term benchmark | OPEN (bounded siblings exist; risk small at current scales) |
| `restore_from` semantics drop constructor options (pre-fix) | fixed in TEK01.5 (TD-10); real Windows validation still pending | FIXED, hardware validation OPEN |
| Windows RAM units bug (1024× on win32) | fixed in TEK01.5 (TD-03) | FIXED, hardware validation OPEN |
| Legacy result JSONs lack NumPy/BLAS/CPU/hash fingerprint | fixed for new artifacts (TD-09); baseline files intentionally immutable | FIXED for new artifacts |
| v1 7-stage loop coexists with v2 (used by one resource experiment) | audit §1 | OPEN (documented, not consolidated — baseline preservation) |
| Original E15 experiment: hard-coded static exposure + mislabeled success metric | audit §2.2 | DOCUMENTED; superseded by real-env benchmark; baseline file immutable |

## 3. Negative results (kept visible by design)

- Tabular zero-shot generalization is exactly zero on genuinely unfamiliar
  geometries (E11's negative finding; reproduced in Phase 6 on two_rooms/slalom).
- Goal-direction features are necessary for the feature agent's zero-shot transfer
  (masking → 0.00 everywhere, Phase 6).
- Adaptive routine management does **not** improve success over static management
  when the routine still completes (Phase 4, `shifted`).
- No management strategy recovers within 80 episodes under the hard `goalflip`
  shift (Phase 4) — routine management cannot compensate for a policy that must be
  relearned.
- E12 iteration-1 (dim-8 feature set) failed its zero-shot criterion (PASS=false)
  and is preserved as an archived negative result.
- Structural-transfer zero-shot on `shifted` for the similarity arm (0.3208) —
  reported honestly even though the feature arm's mirror number draws more attention.

## 4. Planned capabilities (explicitly NOT implemented)

- Real external model connectors (requires explicit user authorization; stub only).
- Behavioral influence of cognitive components on action selection.
- Routine rollback with quality-based snapshot selection.
- Cross-layout skill scaling beyond 9×9 (11×11 incompatible-by-construction for
  tabular transfer; feature agent untested there in this release).
- Multi-host bit-identical numeric replication without `OPENBLAS_CORETYPE` pinning.
