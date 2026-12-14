# TEK01.4 Release Report — TEKA BRAIN 0.4.0

**Advanced Learning, Routine Discovery & Transfer Intelligence**

Base: verified TEK01.3 release (immutable tag `tek01.3-release`) · Development branch:
`tek01.4-dev` · Persian full report: `doc/TEK01_4_release_fa.pdf`

## 1. Executive summary

TEK01.4 continues from the independently re-verified TEK01.3 release (142 tests, all
seven experiments E1–E7 reproduced PASS before any change) and adds four capabilities
plus connector contracts — without rewriting any working component:

| Experiment | Question | Key result | Verdict |
|---|---|---|---|
| E8 — Routine discovery | Multi-step patterns found better than baselines? | F1 = 0.99; precision 1.00 vs frequency 0.18 and random 0.00; collapse + temporal detection 100% | PASS (9/10 seeds) |
| E9 — Active-list Q(λ) | Numerically equivalent and faster? | Bit-exact equivalence everywhere; speedup ×1.68 truncation-heavy, ×0.87 dense-trace (slower), ×1.38 full training | PASS |
| E10 — Transfer learning | Is base-env knowledge reused in a related env? | Median episodes-to-90%: scratch 75 vs transfer 30/35/50; wall-bump reduction 81%; negative transfer 0 | PASS (8/8 seeds) |
| E11 — Cognitive evaluation | Seven cognitive metrics | Adaptation ×0.66, error recovery 8/8, retention 1.00, Brier 0.021, contradiction detection 1.00; zero-shot generalization failed | PASS (8/8 seeds) |
| Resources | Fits 4 GB constraint? | Peak RAM 38.4 MB, CPU 0.43 s | PASS |

## 2. New capabilities

### 2.1 Routine pattern learning (`teka_brain/memory/routines.py`)
Sequence discovery with a three-filter pipeline (minimum support → lift over
independence, computed per window length with a position-unigram model → subsumption
pruning), outcome crediting with Wilson lower-bound confidence, wildcard
generalization (Hamming ≤ 1 merge with support-comparability and a one-wildcard cap),
regular-gap temporal pattern detection, context recording, and drift-aware status
tracking (early-vs-recent window: chronically failing preludes stay valid as failure
predictors; only previously-working routines become stale/invalid).

### 2.2 Active-list Q(λ) (`teka_brain/learning/rl/active_list.py`)
Sparse eligibility traces with guaranteed bit-exact equivalence to the reference
matrix implementation (IEEE-754 zero-add invariance; no mid-episode pruning; clip
applied only to touched entries). Measured speedups: ×1.68 in the truncation-heavy
exploratory regime, ×0.87 in the dense-trace regime on small grids (honest negative —
the Python loop loses to NumPy vectorization), ×1.38 in full training. Cross-loadable
snapshots in both directions.

### 2.3 Transfer learning (`teka_brain/learning/rl/environments.py`, `transfer.py`)
Five BFS-validated grid layouts (classic identical to TEK01.2), four equal-budget
transfer arms (scratch / Q-only / episodic-guided / semantic+procedural), a
semantic wall prior with local verification (observations override stale predictions),
and versioned procedural skills. Transfer beats scratch in every arm; memory layers
did not additionally beat plain Q-transfer in this domain (documented honestly); the
semantic prior cut wall collisions by 81%.

### 2.4 Cognitive evaluation (seven metrics)
Generalization, adaptation speed, error correction, retention, confidence
calibration, knowledge transfer and robustness to misleading observations — each with
pre-registered criteria, per-seed verdicts and raw JSON output.

### 2.5 Connector interfaces (`teka_brain/ai/connectors.py`)
Language/Vision/Audio contracts, explicit `AuthorizationToken` (no implicit grants),
offline-first refusal behavior, and a registry separating "describable" from
"allowed". No external model is activated; no data is transmitted (test-enforced).

## 3. Documented negative results

1. **Zero-shot policy transfer is zero** (E11-G): a tabular greedy policy does not
   transfer to any wall/goal variant (only the wall-free `open` env succeeds).
   Effective transfer in this architecture is *faster re-learning*, not direct reuse.
2. **Memory layers were not faster than plain Q transfer** in this domain
   (episodic 35 and semantic+procedural 50 vs Q-only 30).
3. **Active-list is slower in the dense-trace regime** on small grids (×0.87).

## 4. Verification

- 197 tests pass (142 TEK01.3 regressions preserved + 55 new capability tests).
- Multi-seed runs: E8 ×10 seeds, E9/E10/E11 ×8 seeds each; criteria pre-registered
  inside every raw-result JSON (`results/tek01_4/`).
- Resources: peak RAM 38.4 MB, CPU 0.43 s on the combined new-capability workload
  (limits: 200 MB / 90 s — 4 GB RAM, Windows 10 compatible, no GPU).
- Component classification (per acceptance rules) and known limitations are listed in
  the Persian release report (§9–§10).

## 5. Known limitations

- Routine discovery is evaluated on synthetic planted streams; wiring discovered
  routines into the cognitive loop's operational behavior is future work.
- The calibration predictor is a simple rolling mean (0.5 prior for the first 10
  episodes).
- Routine outcome-crediting is O(R×E); indexing needed beyond a few thousand episodes.
- Connectors are contracts only — activation requires explicit user authorization and
  a real transport implementation.

## 6. Reproduction

```bash
python -m pytest tests/ -q
python -m teka_brain.experiments.tek01_4_routines.run
python -m teka_brain.experiments.tek01_4_active_list.run
python -m teka_brain.experiments.tek01_4_transfer.run
python -m teka_brain.experiments.tek01_4_evaluation.run
python -m teka_brain.experiments.tek01_4_resources.run
python3 scripts/render_tek01_4_figures.py
```

**TEKA BRAIN — Intelligence Beyond Assistance**
