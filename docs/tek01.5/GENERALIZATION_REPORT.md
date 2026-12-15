# TEK01.5 — Phase 6: Generalization & Transfer Report

Date: 2026-12-15 · Source `benchmarks/generalization/run.py` · Raw results
`results/tek01_5/generalization.json` (6 held-out variants × 6 arms × 2 pretrain
seeds × 2 held-out eval seeds; 30 eval episodes per phase).

## 1. Design and leakage control

- Training: **only** `classic`, pretrain seeds {11, 53}; evaluation environments use
  the disjoint seed set {211, 229} and six held-out configurations:
  - `ring`, `two_rooms`, `slalom` — new wall topologies (BFS-verified reachable;
    optimal lengths 16/16/16),
  - `shifted_goalflip` — a **novel combination** (shifted walls × goal at the
    opposite corner; optimal length 8),
  - `sparse_reward` — classic geometry, `step_reward = 0.0` (changed reward),
  - `slip0.1` — classic geometry, `slip_prob = 0.1` (changed dynamics).
- Reporting is separated: **zero-shot** (no eval-env training) / **few-shot**
  (15 episodes) / **from-scratch** (150 episodes). Relearning speed is never
  presented as zero-shot ability.
- No data leakage: held-out layouts, combinations, reward and dynamics variants
  never appear in any training phase.

## 2. Results (mean over 4 seed-pairs; full per-run data in the JSON)

### Zero-shot success by variant

| Variant | random | tabular | feature (TEKA) | feature_partial | episodic-mem | loop (operational, ε-greedy) |
| --- | --- | --- | --- | --- | --- | --- |
| ring | 0.30 | **1.00** | **1.00** | 0.00 | 1.00 | 1.00 |
| two_rooms | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.95 |
| slalom | 0.30 | 0.00 | 0.00 | 0.00 | 0.00 | 0.93 |
| shifted_goalflip | 0.48 | 0.00 | 0.00 | 0.00 | 0.00 | 0.12 |
| sparse_reward | 0.22 | **1.00** | **1.00** | 0.00 | 1.00 | 1.00 |
| slip0.1 | 0.15 | **1.00** | **0.98** | 0.00 | 1.00 | 1.00 |

### feature arm across phases

| Variant | zero-shot | few-shot (15) | from-scratch (150) |
| --- | --- | --- | --- |
| ring | 1.00 | 0.75 | 1.00 |
| two_rooms | 0.00 | 0.00 | 1.00 |
| slalom | 0.00 | 0.25 | 1.00 |
| shifted_goalflip | 0.00 | **1.00** | 1.00 |
| sparse_reward | 1.00 | 1.00 | 1.00 |
| slip0.1 | 0.98 | 0.74 | 1.00 |

## 3. Honest findings

1. **Zero-shot transfer exists only where the pretrained trajectory/representation
   remains valid.** `ring`/`sparse_reward`/`slip0.1` keep the classic corridor along
   the left/bottom edge free — the transferred policy stays optimal (1.00).
   `two_rooms`/`slalom` introduce constraint *concepts* (single-gap crossing,
   staggered barriers) absent from training → 0.00. The novel combination
   (`shifted_goalflip`) → 0.00.
2. **The random baseline is non-trivial (0.15–0.48)** — every zero-shot number must
   be read against it. The tabular/feature 1.00s on `ring` are meaningful because the
   transferred policy is *optimal*, but the margin over random on easy variants is
   modest; on hard variants everything except `loop`'s operational episodes fails.
3. **Goal-relative direction features carry the transfer.** Masking the four
   goal-direction inputs (`feature_partial`) collapses zero-shot to **0.00
   everywhere**. This *narrower* interpretation also bounds the E12 mirror result:
   the "structural" transfer is largely goal-relative direction following over a
   shared feature distribution, not deep structural understanding.
4. **Few-shot (15 episodes) rescues the novel combination (0.00 → 1.00)** but not
   the gap/barrier layouts within budget (0.00/0.25). Note that few-shot *hurt* on
   `ring` (1.00 → 0.75) — 15 exploratory episodes perturb already-optimal weights.
5. **From-scratch (150 episodes) solves all six variants (1.00 everywhere)** — the
   sample-efficiency value of transfer must therefore be judged on `episodes-to-90`
   style metrics (E12's fine-tune arm), not on final success alone.
6. **The integrated loop is robust operationally** (0.93–1.00 on five variants with
   a restored Q-agent) but cannot compensate for a wrong transferred policy on the
   novel combination (0.12) — honest: planning+routines assist execution, they do
   not synthesize missing knowledge.
7. Tabular transfer to a different grid size is impossible by construction
   (state-index space mismatch) — recorded as `compatible: false`, not silently 0.

## 4. Scope statement (mandatory)

These results are **narrow-benchmark transfer** on 9×9 GridWorld variants. They do
not evidence general intelligence, and no such claim is made anywhere in TEK01.5.
The valuable, defensible claims are: (a) representation-based transfer works when
the feature distribution is shared and the goal-relative policy remains valid;
(b) transferred policies can be *silently wrong* on genuinely novel constraint
patterns — which is exactly why zero-shot, few-shot, and scratch reporting are
kept separate and why the random baseline is mandatory.
