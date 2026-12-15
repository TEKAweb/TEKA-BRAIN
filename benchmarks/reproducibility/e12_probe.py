"""E12 probe — isolates the feature arm's full trajectory for reproducibility forensics.

Replicates teka_brain/experiments/tek01_4_1_structural/run.py exactly for the
`structural_feature` arm (pretrain 250 ep on classic; zero-shot / few-shot(15) /
fine-tune(120) on shifted|mirror|goalflip; 30 eval episodes), plus incremental
SHA-256 checkpoints of the weight matrix W during pretrain so the earliest
divergence point between two runs can be located.

Deterministic given: numpy build/BLAS dispatch + threading + PYTHONHASHSEED.
Output: one JSON object per line on stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def run_seed(seed: int, checkpoint_every: int = 25) -> dict:
    import numpy as np

    from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
    from teka_brain.experiments.tek01_4_1_structural.run import (
        EVAL_EPISODES, FEWSHOT_EPISODES, FINETUNE_EPISODES, PRETRAIN_EPISODES)
    from teka_brain.learning.rl.agents import QLearningAgent  # noqa: F401 (parity)
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.learning.rl.runner import evaluate, train
    from teka_brain.learning.rl.structural import (FeatureExtractor,
                                                   FeatureQLearningAgent)

    # ---- pretrain: exact replica of run.py::_pretrain feature branch ----
    eval_cfg = EvalConfig(eval_every=100, eval_episodes=20)
    env_feat = GridWorld(GridWorldConfig(wall_layout="classic"),
                         seed=derive_seed(seed, "env:train"))
    feat = FeatureQLearningAgent(env_feat.n_states, 4,
                                 seed=derive_seed(seed, "agent:q"))
    feat.bind_extractor(FeatureExtractor(env_feat))
    checkpoints = []
    for ep in range(1, PRETRAIN_EPISODES + 1):
        from teka_brain.learning.rl.runner import run_episode
        run_episode(env_feat, feat, greedy=False)
        feat.end_episode()
        if ep % eval_cfg.eval_every == 0:
            evaluate(env_feat, feat, eval_cfg.eval_episodes, seed)
        if ep % checkpoint_every == 0 or ep == PRETRAIN_EPISODES:
            checkpoints.append({
                "episode": ep,
                "w_sha256": hashlib.sha256(feat.W.tobytes()).hexdigest(),
            })

    w_sha = hashlib.sha256(feat.W.tobytes()).hexdigest()

    # ---- evaluation layouts: exact replica of run.py body ----
    layouts = {}
    for layout in ("shifted", "mirror", "goalflip"):
        eval_env = GridWorld(GridWorldConfig(wall_layout=layout),
                             seed=derive_seed(seed, "env:train"))
        agent = FeatureQLearningAgent(eval_env.n_states, 4,
                                      seed=derive_seed(seed, "agent:q"))
        agent.restore(feat.snapshot())
        agent.bind_extractor(FeatureExtractor(eval_env))
        zs = evaluate(eval_env, agent, EVAL_EPISODES,
                      derive_seed(seed, "eval-env"))
        train(eval_env, agent, FEWSHOT_EPISODES,
              EvalConfig(eval_every=1000, eval_episodes=1),
              derive_seed(seed, "agent:q"))
        fs = evaluate(eval_env, agent, EVAL_EPISODES,
                      derive_seed(seed, "eval-env"))
        ft_log = train(eval_env, agent, FINETUNE_EPISODES - FEWSHOT_EPISODES,
                       EvalConfig(eval_every=10, eval_episodes=EVAL_EPISODES),
                       derive_seed(seed, "agent:q"))
        layouts[layout] = {
            "zero_shot_success": zs.success_rate,
            "fewshot_success": fs.success_rate,
            "finetune_final_success": (ft_log.eval_success_rates[-1]
                                       if ft_log.eval_success_rates else 0.0),
        }
    return {"seed": seed, "w_sha256": w_sha, "w_checkpoints": checkpoints,
            "layouts": layouts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53,71,89,107,131")
    ap.add_argument("--checkpoint-every", type=int, default=25)
    args = ap.parse_args()
    for s in [int(x) for x in args.seeds.split(",")]:
        print(json.dumps(run_seed(s, args.checkpoint_every), sort_keys=True),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
