"""Reproducibility test suite — TEK01.5 Phase 3.

Contracts tested (evidence in docs/tek01.5/E12_ROOT_CAUSE_ANALYSIS.md):
1. Same-runtime determinism: two in-process feature pretrains from the same seed
   produce bit-identical weight matrices and identical zero-shot evaluations.
2. Hash-seed invariance: results must not depend on PYTHONHASHSEED (subprocess probe
   with two different forced hash seeds must agree bit-for-bit).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "benchmarks" / "reproducibility" / "e12_probe.py"
sys.path.insert(0, str(REPO))


def _w_sha(agent) -> str:
    return hashlib.sha256(agent.W.tobytes()).hexdigest()


def _pretrain_feature(seed: int):
    from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.learning.rl.runner import run_episode, evaluate
    from teka_brain.learning.rl.structural import (FeatureExtractor,
                                                   FeatureQLearningAgent)

    eval_cfg = EvalConfig(eval_every=100, eval_episodes=20)
    env = GridWorld(GridWorldConfig(wall_layout="classic"),
                    seed=derive_seed(seed, "env:train"))
    agent = FeatureQLearningAgent(env.n_states, 4,
                                  seed=derive_seed(seed, "agent:q"))
    agent.bind_extractor(FeatureExtractor(env))
    for ep in range(1, 101):           # 100 pretrain episodes keep the test fast
        run_episode(env, agent, greedy=False)
        agent.end_episode()
        if ep % eval_cfg.eval_every == 0:
            evaluate(env, agent, eval_cfg.eval_episodes, seed)
    return env, agent


def _zero_shot_mirror(agent, seed: int) -> float:
    from teka_brain.config import GridWorldConfig, derive_seed
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.learning.rl.runner import evaluate
    from teka_brain.learning.rl.structural import FeatureExtractor

    eval_env = GridWorld(GridWorldConfig(wall_layout="mirror"),
                         seed=derive_seed(seed, "env:train"))
    clone = type(agent)(eval_env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    clone.restore(agent.snapshot())
    clone.bind_extractor(FeatureExtractor(eval_env))
    stats = evaluate(eval_env, clone, 30, derive_seed(seed, "eval-env"))
    return stats.success_rate


def test_feature_pretrain_bitwise_deterministic_same_process():
    a_env, a = _pretrain_feature(11)
    b_env, b = _pretrain_feature(11)
    assert _w_sha(a) == _w_sha(b)
    assert np.array_equal(a.W, b.W)
    assert _zero_shot_mirror(a, 11) == _zero_shot_mirror(b, 11)


def test_results_independent_of_pythonhashseed():
    """Subprocess probe: two different PYTHONHASHSEED values must agree exactly."""
    env_base = {k: v for k, v in os.environ.items()
                if k not in ("PYTHONHASHSEED",)}
    outs = []
    for hs in ("0", "99"):
        env = dict(env_base, PYTHONHASHSEED=hs)
        proc = subprocess.run([sys.executable, str(PROBE), "--seeds", "11",
                               "--checkpoint-every", "50"],
                              cwd=str(REPO), capture_output=True, text=True,
                              env=env, timeout=600)
        assert proc.returncode == 0, proc.stderr[-400:]
        rec = json.loads(proc.stdout.splitlines()[0])
        outs.append((rec["w_sha256"],
                     rec["layouts"]["mirror"]["zero_shot_success"],
                     rec["layouts"]["shifted"]["zero_shot_success"]))
    assert outs[0] == outs[1]
