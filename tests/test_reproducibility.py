"""آزمون جداسازی train/eval و بازتولیدپذیری سرتاسری (seed واحد)."""

import numpy as np

from teka_brain.config import EvalConfig, ExperimentConfig, derive_seed
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.runner import evaluate, run_episode, train


def test_eval_does_not_mutate_Q():
    """ارزیابی حریصانه نباید جدول Q را تغییر دهد."""
    env = GridWorld(GridWorldConfig(), seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=1)
    for _ in range(50):
        run_episode(env, agent)
        agent.end_episode()
    before = agent.Q.copy()
    ev = GridWorld(GridWorldConfig(), seed=2)
    evaluate(ev, agent, n_episodes=30, base_seed=100)
    assert np.array_equal(before, agent.Q)


def test_train_eval_use_independent_rng_streams():
    """seed ارزیابی مستقل از seed آموزش است؛ همان base_seed => همان اپیزودهای ارزیابی."""
    assert derive_seed(123, "eval-env") == derive_seed(123, "eval-env")
    assert derive_seed(123, "eval-env") != derive_seed(124, "eval-env")
    assert derive_seed(123, "eval-env") != derive_seed(123, "env:train:q_learning")


def test_full_pipeline_reproducibility():
    """دو اجرای کامل با یک seed: جدول Q و بازده ارزیابی باید دقیقاً برابر باشند."""
    cfg = ExperimentConfig(seed=777)
    cfg.q_learning.n_episodes = 80
    cfg.evaluation = EvalConfig(eval_episodes=10, eval_every=40, final_eval_episodes=30)

    def one_run():
        env = GridWorld(cfg.grid, seed=derive_seed(cfg.seed, "env:train:q_learning"))
        agent = QLearningAgent(env.n_states, env.n_actions, seed=derive_seed(cfg.seed, "agent:q"),
                               alpha=0.3, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.97)
        train(env, agent, 80, cfg.evaluation, cfg.seed)
        ev = GridWorld(cfg.grid, seed=derive_seed(cfg.seed, "eval-env"))
        return evaluate(ev, agent, cfg.evaluation.final_eval_episodes, cfg.seed), agent.Q

    s1, Q1 = one_run()
    s2, Q2 = one_run()
    assert s1.mean_return == s2.mean_return
    assert s1.returns == s2.returns
    assert np.array_equal(Q1, Q2)
