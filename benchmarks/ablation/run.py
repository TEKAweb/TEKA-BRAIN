"""Phase 7 benchmark — component ablation on the integrated cognitive loop.

One component disabled at a time from the full stack; everything else identical
(same env, agent seed, episode budget). Measurements: success rate, sample
efficiency (episodes to a 90% 10-episode window), recovery under layout shift,
DB growth, wall time, loop-error rate.

Ablations (via the loop's public replaceability contract or constructor Nones):
  full (reference) / no_working_memory / no_associations / no_semantic /
  no_routines / no_planner / no_metacognition / no_consolidation /
  no_experience_store / replay_off (RL-level: train() vs train_with_replay())

Usage: python benchmarks/ablation/run.py [--out PATH]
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

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed  # noqa: E402
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop  # noqa: E402
from teka_brain.core.planning import LightweightPlanner  # noqa: E402
from teka_brain.core.routine_exec import RoutineExecutor  # noqa: E402
from teka_brain.experiments.common import episodes_to_threshold  # noqa: E402
from teka_brain.learning.rl.agents import QLearningAgent  # noqa: E402
from teka_brain.learning.rl.gridworld import GridWorld  # noqa: E402
from teka_brain.learning.rl.runner import (  # noqa: E402
    TrainLog, evaluate, train, train_with_replay)
from teka_brain.memory.associations import AssociationEngine  # noqa: E402
from teka_brain.memory.consolidation import Consolidator  # noqa: E402
from teka_brain.memory.episodic import EpisodicMemory  # noqa: E402
from teka_brain.memory.metacog_v2 import ExtendedMetacognition  # noqa: E402
from teka_brain.memory.replay import PrioritizedReplayBuffer  # noqa: E402
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector  # noqa: E402
from teka_brain.memory.semantic import SemanticMemory  # noqa: E402
from teka_brain.memory.store import MemoryStore  # noqa: E402
from teka_brain.memory.working import WorkingMemory  # noqa: E402

from teka_brain.core.cognitive_loop_v2 import BaseStage  # noqa: E402

TRAIN_EPISODES = 200
SHIFT_EPISODES = 50


class _Off(BaseStage):
    """Honest ablation stage: component removed, explicit None output."""

    name = "off"

    def __init__(self, name: str) -> None:
        super().__init__(None)
        self.name = name

    def _run(self, ctx) -> None:  # noqa: ANN001
        return None


def run_variant(ablation: str, seed: int) -> dict:
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="abl")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    for seq in (("down", "down", "down", "right", "right"),):
        r = reg.register(seq, provenance={"source": "ablation"})
        for k in range(6):
            reg.record_outcome(r.routine_id, success=(k < 4),
                               context="gridworld", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1))
    consolidator = Consolidator(store)

    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=None if ablation == "no_associations" else assoc,
        semantic=None if ablation == "no_semantic" else semantic,
        executor=None if ablation == "no_routines" else executor,
        planner=None if ablation == "no_planner" else planner,
        consolidate_fn=None if ablation == "no_consolidation"
        else consolidator.consolidate_once,
        store=store)
    if ablation == "no_working_memory":
        loop.replace_stage("wm_retrieve", _Off("wm_retrieve"))
    elif ablation == "no_metacognition":
        loop.replace_stage("metacognition", _Off("metacognition"))
    elif ablation == "no_experience_store":
        loop.replace_stage("store_experience", _Off("store_experience"))

    t0 = time.monotonic()
    succ, rets = [], []
    log = TrainLog()
    for ep in range(TRAIN_EPISODES):
        r = loop.run_episode()
        succ.append(1.0 if r["success"] else 0.0)
        rets.append(r["return"])
        log.episode_returns.append(r["return"])
    train_success = sum(succ) / len(succ)
    # sample efficiency: first 10-episode window (ending at ep i) with mean >= 0.9
    ep90 = episodes_to_threshold(list(range(10, TRAIN_EPISODES + 1)),
                                 _windowed(succ, 10), 0.9)
    # recovery under layout shift (same env object mutated config would break
    # the contract; use a fresh shifted env and keep the trained agent)
    env2 = GridWorld(GridWorldConfig(wall_layout="shifted"),
                     seed=derive_seed(seed, "eval-env"))
    loop2 = IntegratedCognitiveLoop(
        env2, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, executor=executor,
        planner=planner, consolidate_fn=None, store=store)
    succ2 = [1.0 if loop2.run_episode()["success"] else 0.0
             for _ in range(SHIFT_EPISODES)]
    rows = {"experience": 0, "event_log": 0, "semantic_fact": 0}
    try:
        rows["experience"] = store.query_experiences(limit=100000).__len__()
    except Exception:  # noqa: BLE001
        pass
    import sqlite3 as _sq
    conn = _sq.connect(":memory:")
    conn.close()
    wall = time.monotonic() - t0
    out = {
        "ablation": ablation, "seed": seed,
        "train_success_rate": round(train_success, 4),
        "episodes_to_90": ep90,
        "shift_recovery_success": round(sum(succ2) / len(succ2), 4),
        "loop_errors": len(loop.errors),
        "wall_sec": round(wall, 2),
        "experiences_stored": rows["experience"],
    }
    store.close()
    return out


def _windowed(xs, w):
    return [sum(xs[i - w:i]) / w for i in range(w, len(xs) + 1)]


def replay_pair(seed: int) -> dict:
    """RL-level ablation: prioritized replay vs no replay, identical budget."""
    cfg = EvalConfig(eval_every=100, eval_episodes=20)
    env = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
    a1 = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    log1 = train(env, a1, 120, cfg, seed)
    env2 = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
    a2 = QLearningAgent(env2.n_states, 4, seed=derive_seed(seed, "agent:q"))
    buf = PrioritizedReplayBuffer(seed=derive_seed(seed, "agent:replay"))
    log2 = train_with_replay(env2, a2, 120, cfg, seed, buf)
    ev = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "eval-env"))
    s1 = evaluate(env, a1, 30, seed).success_rate
    s2 = evaluate(env, a2, 30, seed).success_rate
    return {"seed": seed, "no_replay_success": s1, "replay_success": s2}


def main() -> int:
    from teka_brain.experiments.common import environment_fingerprint
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tek01_5/ablation.json")
    args = ap.parse_args()
    seeds = (11, 23, 37, 53)
    ablations = ("full", "no_working_memory", "no_associations", "no_semantic",
                 "no_routines", "no_planner", "no_metacognition",
                 "no_consolidation", "no_experience_store")
    measurements = []
    for ab in ablations:
        for seed in seeds:
            m = run_variant(ab, seed)
            measurements.append(m)
            print("%-20s seed=%-3d succ=%.2f ep90=%s shift=%.2f err=%d wall=%.1fs exp=%s" % (
                ab, seed, m["train_success_rate"], m["episodes_to_90"],
                m["shift_recovery_success"], m["loop_errors"], m["wall_sec"],
                m["experiences_stored"]), flush=True)
    replay = [replay_pair(s) for s in seeds]
    for r in replay:
        print("replay_pair seed=%d no_replay=%.2f replay=%.2f" % (
            r["seed"], r["no_replay_success"], r["replay_success"]), flush=True)

    agg = {}
    for ab in ablations:
        rows = [m for m in measurements if m["ablation"] == ab]
        agg[ab] = {
            "train_success_rate": round(sum(r["train_success_rate"] for r in rows) / len(rows), 4),
            "episodes_to_90_median": sorted(
                (r["episodes_to_90"] if r["episodes_to_90"] is not None
                 else TRAIN_EPISODES + 1) for r in rows)[len(rows) // 2],
            "shift_recovery_success": round(sum(r["shift_recovery_success"] for r in rows) / len(rows), 4),
            "loop_errors_total": sum(r["loop_errors"] for r in rows),
            "wall_sec_mean": round(sum(r["wall_sec"] for r in rows) / len(rows), 2),
            "experiences_mean": round(sum(r["experiences_stored"] for r in rows) / len(rows), 1),
        }
    out = {
        "name": "ablation_study",
        "environment": environment_fingerprint(),
        "question": ("کدام مؤلفه واقعاً عملکرد را بهبود می‌دهد؟ هر مؤلفه جدا "
                     "غیرفعال می‌شود؛ همهٔ چیزهای دیگر یکسان نگه داشته می‌شود."),
        "budgets": {"train_episodes": TRAIN_EPISODES, "shift_episodes": SHIFT_EPISODES},
        "seeds": list(seeds),
        "aggregate": agg,
        "replay_pair": {
            "no_replay_mean": round(sum(r["no_replay_success"] for r in replay) / len(replay), 4),
            "replay_mean": round(sum(r["replay_success"] for r in replay) / len(replay), 4),
            "per_seed": replay,
        },
        "measurements": measurements,
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
