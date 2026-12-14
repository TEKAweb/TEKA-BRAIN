# TEK01.2 Technical Audit — Executive Summary (English)

Full Persian report: `doc/audit/TEK01_3_audit_fa.md`. Every finding was reproduced with `scripts/audit_probes.py` before being classified as confirmed; claims from earlier reports were re-verified directly against source (17/17 tests green; TEK01.2 results.json confirmed: q_learning return +0.400000, success 1.0, d=8.60).

## Confirmed bugs (all repaired in TEK01.3, each locked by a regression test)

- **B1** Watkins Q(λ) cut condition used `argmax` while greedy action selection used random tie-breaking among ties → inconsistent cutting on exact Q ties. Fixed: single `greedy_action()` contract (lowest-index argmax) used by both.
- **B2** Greedy action selection consumed agent RNG → intermediate evaluations shifted the training exploration stream. Fixed: greedy path is RNG-free; test proves two different eval schedules yield identical Q tables.
- **B3** Corrupted SQLite file crashed the store. Fixed: quarantine to `*.corrupt-<ts>` + rebuild, or controlled `MemoryStoreError` when recovery disabled.
- **B4** Duplicate experiences allowed. Fixed: content hash + unique index + occurrence counting.
- **B5** Cognitive loop placeholders (prediction_error=None, adapted=True hardcoded). Fixed: all seven stages real, with input validation, memory writes, structured events.
- **B6** `welch_t` annotated `-> float` but returned a tuple. Fixed.
- **B7** No config validation; `from_dict` raised raw KeyError. Fixed: range checks with clear errors, tolerant missing sections, TEK01.2 config compatibility.

## Potential bugs / risks (documented, addressed where applicable)

P1 dead-code wall loop (layout intentionally NOT changed — preserves published results); P2/P3 eval RNG mutation of caller env (fixed — evaluate builds its own env); P4 no WAL (fixed); P5 per-row delete inefficiency (batch ops added); P6 brittle step-count test (replaced by return-ratio criterion).

## Scientific weaknesses → remediations

S1 single-seed headline → all TEK01.3 experiments multi-seed (5-12). S2 paired eval design kept but documented as intentional design with stated limitation. S3 no CIs → Wilson + bootstrap added. S4 raw "first all-success" metric → threshold-ratio + AUC metrics. S5 unproven generalization → E5 re-validated with 12 seeds and Welch p=8.9e-04.

## Architectural gaps closed

Anemic single-table store → schema v2 with 9 tables + migrations + transactions + backup; no agent serialization → snapshot/restore added (prerequisite for E1); no event trail → structured event_log (audit requirement Phase 9); no external-AI contract → adapter layer with validation gate and capability registry; no CLI → 14 read-only commands.
