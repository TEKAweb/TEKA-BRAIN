# TEK01.7 — Calibration (Phase 7 documentation)

Status: implemented · Modules: `teka_brain/planning/prediction.py`, `calibration.py`, `observation.py`

## 1. Prediction integrity before calibration

- `OutcomePrediction` carries: goal, plan, method, evidence (counts + source refs + window), sample size, version, **calibration status** (starts `uncalibrated`), interval, granularity note, timestamp.
- **Anti-fabrication granularity**: n=0 ⇒ no number at all; n<5 ⇒ interval only; n<30 ⇒ point estimate on a documented 0.10 grid ("finer precision would be fabricated"); n≥30 ⇒ 4-decimal precision. The same thresholds drive `evidence_quality ∈ {none, sparse, moderate, strong}`.
- Quantities stay separate: success probability ≠ expected utility ≠ expected cost ≠ risk ≠ epistemic uncertainty ≠ aleatory uncertainty ≠ evidence quality. Nothing is collapsed into a single "confidence" number.
- Uncertainty kinds: `epistemic_uncertainty` (shrinks with n, documented formula) vs `aleatory_uncertainty` (Bernoulli variance of observations) — reported separately.
- Bayesian update uses a **documented prior** only: default Beta(1,1) uniform, explicitly labeled weak; `from_documented_prior` requires a source reference.

## 2. Observation lifecycle (G)

`ObservationLedger` implements prediction → observation → verification:

- **Duplicate protection**: deterministic observation ids (SHA-256 of plan/goal/verdict/step/payload); duplicates raise `ObservationError` and are logged, never double-counted.
- **Delayed outcomes** are registered explicitly (`delayed`, with expected window) — never assumed successful.
- **Missing outcomes** are recorded as `missing` with a reason.
- Only `verified` binary outcomes (`success`/`failure`) are eligible for calibration.

## 3. Calibration tracker (H)

- **Proper scoring rules**: Brier = mean((p−y)²); log loss with ε-clip; **ECE with documented fixed 10-bin equal-width binning**; reliability diagram data (per-bin count, mean predicted, observed frequency).
- **Versioned history**: every `ingest` produces a new `CalibrationState` linked to `previous_version_id`; all prior states remain inspectable for audit.
- **Double-entry protection**: prediction ids already ingested are skipped (belt-and-braces with the ledger).
- **Minimum-sample gates**: `calibrated` status requires n ≥ 30; improvement claims require both snapshots ≥ 30 — below that the tracker literally outputs "No improvement claim: sample size below the documented minimum".
- Invalid/non-numeric/unobserved entries never enter the computation.

## 4. Status transitions

`uncalibrated` is the permanent default until 30 verified prediction–outcome
pairs exist. `interpret()` on any uncalibrated prediction prints
*"treat as an unvalidated score, NOT a probability"* — enforced by tests.
