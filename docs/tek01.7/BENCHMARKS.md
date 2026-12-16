# TEK01.7 — Benchmarks E1–E10 & Ablations (Phase 9–10)

Status: executed 2026-12-16 · Runner: `teka_brain/experiments/tek01_7_benchmarks.py`
Raw data: `results/tek01_7/benchmarks.json` (committed) · Seeds: deterministic LCG, no RNG libraries

**Protocol integrity**: every metric in this file was defined *before*
execution (pre-registered in the runner source). Train/eval separation is
implemented in E4 and E6. Negative results are reported as such.

## Results summary — all 10 PASS

| ID | Hypothesis (pre-registered) | Result | Key numbers |
| --- | --- | --- | --- |
| E1 | Rule-based decomposition yields explicit ordered subgoals with recorded rule provenance | PASS | exact match on `build→test→deploy`; rules=`[sequence-split]` |
| E2 | Cycles & premature activation rejected; release on completion | PASS | cycle edge rolled back; blocked→released correctly |
| E3 | Budget violations rejected with explicit reasons | PASS | over-budget plan rejected, reason recorded |
| E4 | n<5 ⇒ no point estimate; 95% Wilson interval covers held-out frequency | PASS | train n=40 (freq 0.700); held-out 60 obs → covered |
| E5 | Memory supplies real evidence; ablation switch zeroes it; single history never a pattern | PASS | 40 counted with memory / 0 without / pattern-grade 0 for single history |
| E6 | Proper scoring rules on held-out data; status gated by min-samples | PASS | train n=60 Brier 0.2594 ECE 0.1363; held-out n=40 Brier 0.2260 ECE 0.1480 |
| E7 | Revision is pure; original plan immutable; provenance link | PASS | original byte-identical; `revised_from` recorded |
| E8 | Invalid candidate never selected regardless of raw score | PASS | invalid plan excluded under all policies tried |
| E9 | Zero evidence ⇒ honest abstention with contractual phrase | PASS | sufficiency=`insufficient`; phrase present; clarification requests structured |
| E10 | Candidate generation+validation < 10 ms; 1000-sample calibration < 100 ms | PASS | 0.035 ms and 2.99 ms respectively |

## Ablations (Phase 10)

Same fixed dataset (40 verified outcomes, success process p=0.7, seed 42), same goal, same engine:

| Variant | Prediction | Calibration status | Best weighted score |
| --- | --- | --- | --- |
| A — TEK01.6 baseline | none (no planning stack existed) | — | — |
| B — planning, no memory | none (no evidence source) | no-prediction | 0.565 |
| C — planning + memory | numeric, frequency-based | uncalibrated | 0.8399 |
| D — + calibration lifecycle | numeric | calibrated | 0.8579 |
| E — full Phase 4 | numeric | calibrated | 0.8579 |

**Honest reading**: memory integration changes the *information available*
(no numeric prediction without it), not because of clever heuristics — the
bridge simply exposes 40 real observations the predictor needs. The
calibration gate adds a small scoring effect in this synthetic setting;
**no claim is made that calibration improves outcomes here** — E6's held-out
ECE (0.148) shows predictions are *not yet well calibrated*, and the tracker
explicitly refused any improvement claim with this sample size. That is the
documented, honest state.

## Limitations recorded

1. All benchmarks run on synthetic deterministic processes; E5/E6 memory effects must be re-validated on real deployment data.
2. E6 ECE ≈ 0.15 means calibration quality is still weak — reported, not hidden.
3. Benchmark E10 measures this sandbox only; absolute latencies are machine-dependent (relative ordering is the claim).
