"""Phase 6 benchmark — generalization and transfer to genuinely unfamiliar tasks.

Held-out evaluation configurations (never used in training):
  ring              new wall topology (3x3 ring with one opening)
  two_rooms         vertical divider with a single gap
  slalom            staggered barriers
  shifted_goalflip  novel COMBINATION: shifted walls + goal at opposite corner
  sparse_reward     classic walls but step_reward = 0.0 (changed reward structure)
  slip0.1           classic walls but slip_prob = 0.1 (changed dynamics)

Leakage control: training uses pretrain seeds {11, 53} on `classic` only;
evaluation envs derive seeds from the disjoint set {211, 229}; the two new
compositions (shifted_goalflip) and reward/dynamics variants never appear in any
training phase.

Arms: random / tabular transfer / feature (TEKA) / feature_partial (observation
restriction: goal-direction inputs masked) / episodic-memory-assisted /
integrated loop (planning+routines+memory, operational episodes).

Separate reporting: zero-shot (no eval-env training) / few-shot (15 eps) /
from-scratch (150 eps) — relearning speed is NEVER reported as zero-shot ability.

Usage: python benchmarks/generalization/run.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed  # noqa: E402
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop  # noqa: E402
from teka_brain.core.planning import LightweightPlanner  # noqa: E402
from teka_brain.core.routine_exec import RoutineExecutor  # noqa: E402
from teka_brain.learning.rl.agents import QLearningAgent, RandomAgent  # noqa: E402
from teka_brain.learning.rl.environments import WALL_LAYOUTS  # noqa: E402
from teka_brain.learning.rl.gridworld import GridWorld  # noqa: E402
from teka_brain.learning.rl.runner import evaluate, train  # noqa: E402
from teka_brain.learning.rl.structural import (  # noqa: E402
    FeatureExtractor, FeatureQLearningAgent)
from teka_brain.learning.rl.transfer import EpisodicGuidedAgent  # noqa: E402
from teka_brain.memory.associations import AssociationEngine  # noqa: E402
from teka_brain.memory.episodic import EpisodicMemory  # noqa: E402
from teka_brain.memory.metacog_v2 import ExtendedMetacognition  # noqa: E402
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector  # noqa: E402
from teka_brain.memory.store import MemoryStore  # noqa: E402
from teka_brain.memory.working import WorkingMemory  # noqa: E402

PRETRAIN_SEEDS = (11, 53)
EVAL_SEEDS = (211, 229)
EVAL_EPISODES = 30
FEWSHOT_EPISODES = 15
SCRATCH_EPISODES = 150

# ---- held-out layouts (registered at benchmark runtime, additive) ----
WALL_LAYOUTS["ring"] = {
    "walls": ({(r, c) for r in (3, 4, 5) for c in (3, 4, 5)}
              - {(4, 3)}),
    "start": (0, 0), "goal": (8, 8),
    "desc": "held-out: ring with west opening"}
WALL_LAYOUTS["two_rooms"] = {
    "walls": {(r, 4) for r in range(9)} - {(4, 4)},
    "start": (0, 0), "goal": (8, 8),
    "desc": "held-out: two rooms, single gap"}
WALL_LAYOUTS["slalom"] = {
    "walls": {(1, 2), (2, 2), (4, 5), (5, 5), (3, 7), (4, 7)},
    "start": (0, 0), "goal": (8, 8),
    "desc": "held-out: staggered barriers"}
WALL_LAYOUTS["shifted_goalflip"] = {
    "walls": {(r + 1, c + 1) for (r, c) in WALL_LAYOUTS["classic"]["walls"]
              if 0 <= r + 1 < 9 and 0 <= c + 1 < 9},
    "start": (0, 0), "goal": (0, 8),
    "desc": "held-out: novel combination (shifted walls x flipped goal)"}

EVAL_VARIANTS = ("ring", "two_rooms", "slalom", "shifted_goalflip",
                 "sparse_reward", "slip0.1")


def make_eval_env(variant: str, seed: int) -> GridWorld:
    if variant == "sparse_reward":
        return GridWorld(GridWorldConfig(wall_layout="classic",
                                         step_reward=0.0), seed=seed)
    if variant == "slip0.1":
        return GridWorld(GridWorldConfig(wall_layout="classic",
                                         slip_prob=0.1), seed=seed)
    return GridWorld(GridWorldConfig(wall_layout=variant), seed=seed)


def validate_variants() -> dict:
    out = {}
    for v in EVAL_VARIANTS:
        env = make_eval_env(v, 0)
        out[v] = env.optimal_path_length()
    return out


class PartialGoalFeatureExtractor(FeatureExtractor):
    """Observation restriction: goal-direction inputs are masked out."""

    def __call__(self, state):  # type: ignore[override]
        f = super().__call__(state)
        f = f.copy()
        f[0:4] = 0.0                     # goal_dr_pos/neg, goal_dc_pos/neg
        return f


def pretrain(seed: int) -> dict:
    cfg = GridWorldConfig(wall_layout="classic")
    eval_cfg = __import__("teka_brain.config", fromlist=["EvalConfig"]).EvalConfig(
        eval_every=100, eval_episodes=20)
    env_t = GridWorld(cfg, seed=derive_seed(seed, "env:train"))
    tab = QLearningAgent(env_t.n_states, 4, seed=derive_seed(seed, "agent:q"))
    train(env_t, tab, 250, eval_cfg, seed)

    env_f = GridWorld(cfg, seed=derive_seed(seed, "env:train"))
    feat = FeatureQLearningAgent(env_f.n_states, 4,
                                 seed=derive_seed(seed, "agent:q"))
    feat.bind_extractor(FeatureExtractor(env_f))
    train(env_f, feat, 250, eval_cfg, seed)

    records = []
    env_r = GridWorld(cfg, seed=derive_seed(seed, "env:train"))
    runner = QLearningAgent(env_r.n_states, 4, seed=derive_seed(seed, "agent:q"))
    runner.restore(tab.snapshot())
    for _ in range(60):
        runner.start_episode()
        s = env_r.reset()
        a = runner.act(s, greedy=False)
        for _step in range(env_r.cfg.max_steps):
            st = env_r.step(a)
            records.append((s, a, st.reward))
            s = st.obs
            if st.done:
                break
            a = runner.act(s, greedy=False)
        runner.end_episode()
    return {"tab": tab, "feat": feat, "records": records}


def eval_arm(arm: str, pre: dict, variant: str, eval_seed: int) -> dict:
    env = make_eval_env(variant, derive_seed(eval_seed, "env:train"))
    n_states, n_actions = env.n_states, env.n_actions
    compatible = n_states == 81
    out = {"arm": arm, "variant": variant, "eval_seed": eval_seed,
           "compatible": compatible}

    def restore_of(kind: str):
        if kind == "tabular":
            a = QLearningAgent(n_states, n_actions,
                               seed=derive_seed(eval_seed, "agent:q"))
            a.restore(pre["tab"].snapshot())
            return a
        if kind == "feature":
            a = FeatureQLearningAgent(n_states, n_actions,
                                      seed=derive_seed(eval_seed, "agent:q"))
            a.restore(pre["feat"].snapshot())
            a.bind_extractor(FeatureExtractor(env))
            return a
        if kind == "feature_partial":
            a = FeatureQLearningAgent(n_states, n_actions,
                                      seed=derive_seed(eval_seed, "agent:q"))
            a.restore(pre["feat"].snapshot())
            a.bind_extractor(PartialGoalFeatureExtractor(env))
            return a
        if kind == "episodic":
            a = EpisodicGuidedAgent(n_states, n_actions,
                                    seed=derive_seed(eval_seed, "agent:q"),
                                    memory_records=pre["records"],
                                    memory_guidance=0.5)
            a.restore(pre["tab"].snapshot())
            return a
        raise ValueError(kind)

    if arm == "random":
        zs = evaluate(env, RandomAgent(n_states, n_actions, seed=eval_seed),
                      EVAL_EPISODES, derive_seed(eval_seed, "eval-env"))
        out.update(zero_shot=zs.success_rate, fewshot=None, scratch=None)
        return out

    if arm == "loop":
        if not compatible:
            out.update(zero_shot=None, fewshot=None, scratch=None,
                       note="state space mismatch (11x11 not applicable here)")
            return out
        store = MemoryStore(db_path=":memory:")
        agent = QLearningAgent(n_states, n_actions,
                               seed=derive_seed(eval_seed, "agent:q"))
        agent.restore(pre["tab"].snapshot())
        working, episodic = WorkingMemory(), EpisodicMemory(store, tag="gen")
        reg = RoutineRegistry(store)
        for seq in (("down", "down", "down", "right", "right"),):
            r = reg.register(seq, provenance={"source": "gen_bench"})
            for k in range(6):
                reg.record_outcome(r.routine_id, success=(k < 4),
                                   context="gridworld", episode_idx=k)
        loop = IntegratedCognitiveLoop(
            env, agent, working=working, episodic=episodic,
            metacog=ExtendedMetacognition(store), associations=AssociationEngine(store),
            semantic=None, executor=RoutineExecutor(reg, RoutineSelector(
                min_outcomes=2, min_score=0.1)),
            planner=LightweightPlanner(registry=reg, selector=RoutineSelector(
                min_outcomes=2, min_score=0.1)), store=store)
        succ = []
        for _ in range(EVAL_EPISODES):
            r = loop.run_episode()
            succ.append(1.0 if r["success"] else 0.0)
        store.close()
        # operational episodes (epsilon-greedy), NOT a greedy zero-shot claim
        out.update(zero_shot=round(sum(succ) / len(succ), 4), fewshot=None,
                   scratch=None, note="loop operational episodes (epsilon-greedy)")
        return out

    agent0 = restore_of(arm)
    zs = evaluate(env, agent0, EVAL_EPISODES, derive_seed(eval_seed, "eval-env"))
    train(env, agent0, FEWSHOT_EPISODES,
          __import__("teka_brain.config", fromlist=["EvalConfig"]).EvalConfig(
              eval_every=1000, eval_episodes=1),
          derive_seed(eval_seed, "agent:q"))
    fs = evaluate(env, agent0, EVAL_EPISODES, derive_seed(eval_seed, "eval-env"))
    fresh = QLearningAgent(n_states, n_actions, seed=derive_seed(eval_seed, "agent:q"))
    train(env, fresh, SCRATCH_EPISODES,
          __import__("teka_brain.config", fromlist=["EvalConfig"]).EvalConfig(
              eval_every=1000, eval_episodes=1),
          derive_seed(eval_seed, "agent:q"))
    sc = evaluate(env, fresh, EVAL_EPISODES, derive_seed(eval_seed, "eval-env"))
    out.update(zero_shot=zs.success_rate, fewshot=fs.success_rate,
               scratch=sc.success_rate)
    return out


def main() -> int:
    from teka_brain.experiments.common import environment_fingerprint
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tek01_5/generalization.json")
    args = ap.parse_args()
    t0 = time.monotonic()
    reach = validate_variants()
    print("variant reachability (BFS optimal lengths):", reach, flush=True)

    arms = ("random", "tabular", "feature", "feature_partial", "episodic",
            "loop")
    measurements = []
    for pseed in PRETRAIN_SEEDS:
        pre = pretrain(pseed)
        for variant in EVAL_VARIANTS:
            for eseed in EVAL_SEEDS:
                for arm in arms:
                    try:
                        m = eval_arm(arm, pre, variant, eseed)
                    except Exception as e:  # noqa: BLE001 — record, never fake
                        m = {"arm": arm, "variant": variant, "eval_seed": eseed,
                             "error": f"{type(e).__name__}: {e}"[:200]}
                    m["pretrain_seed"] = pseed
                    measurements.append(m)
                    print("p=%d %-16s %-11s es=%-4d zs=%s few=%s scratch=%s" % (
                        pseed, variant, arm, eseed,
                        m.get("zero_shot"), m.get("fewshot"),
                        m.get("scratch")), flush=True)

    # aggregate: mean per arm per variant across seed pairs
    agg = {}
    for arm in arms:
        agg[arm] = {}
        for variant in EVAL_VARIANTS:
            rows = [m for m in measurements
                    if m["arm"] == arm and m["variant"] == variant
                    and "error" not in m]
            def mean_of(key):
                xs = [r[key] for r in rows if r.get(key) is not None]
                return round(sum(xs) / len(xs), 4) if xs else None
            agg[arm][variant] = {k: mean_of(k) for k in
                                 ("zero_shot", "fewshot", "scratch")}
    out = {
        "name": "generalization_benchmark",
        "environment": environment_fingerprint(),
        "question": ("آیا هستهٔ شناختی دانش آموخته‌شده را به وظایف واقعاً ناآشنا "
                     "(چیدمان تازه، ترکیب تازه، پاداش و پویایی متفاوت) منتقل می‌کند؟"),
        "leakage_control": {
            "pretrain_seeds": list(PRETRAIN_SEEDS),
            "eval_seeds": list(EVAL_SEEDS),
            "training_layout": "classic only",
            "note": "eval seeds and layouts/combinations are disjoint from training",
        },
        "variant_optimal_lengths": reach,
        "arms": list(arms),
        "budgets": {"zero_shot_eps": 0, "fewshot_eps": FEWSHOT_EPISODES,
                    "scratch_eps": SCRATCH_EPISODES,
                    "eval_episodes": EVAL_EPISODES},
        "aggregate": agg,
        "measurements": measurements,
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
