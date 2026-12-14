"""آزمون‌های محیط GridWorld: قواعد پویایی، چیدمان دیوار، قابل‌دسترس بودن هدف."""

import numpy as np
import pytest

from teka_brain.learning.rl.gridworld import (GridWorld, GridWorldConfig, DOWN, LEFT,
                                              RIGHT, UP)


def make_env(**kw) -> GridWorld:
    return GridWorld(GridWorldConfig(**kw), seed=42)


def test_goal_reachable_bfs():
    env = make_env()
    opt = env.optimal_path_length()  # اگر هدف غیرقابل‌دسترس بود، RuntimeError می‌دهد
    assert opt > 0


def test_wall_collision_stays_in_place():
    env = make_env()
    env.reset()
    # حرکت صعودی از (0,0) به مرز بالایی: بی‌حرکت + جریمه گام
    res = env.step(UP)
    assert env.pos == env.start
    assert res.reward == pytest.approx(env.cfg.step_reward)
    assert not res.done


def test_goal_reward_and_termination():
    env = make_env()
    env.reset()
    env.pos = (env.goal[0], env.goal[1] - 1)   # یک خانه مانده به هدف
    res = env.step(RIGHT)
    assert res.done and res.success
    assert res.reward == pytest.approx(env.cfg.goal_reward)


def test_max_steps_terminates_without_success():
    env = make_env(max_steps=5)
    env.reset()
    done, success = False, False
    for _ in range(5):
        res = env.step(LEFT)
        done, success = res.done, res.success
    assert done and not success


def test_observation_indexing_roundtrip():
    env = make_env()
    for s in range(env.n_states):
        assert env._to_idx(env._to_rc(s)) == s


def test_seed_reproducibility_with_slip():
    e1 = GridWorld(GridWorldConfig(slip_prob=0.5), seed=7)
    e2 = GridWorld(GridWorldConfig(slip_prob=0.5), seed=7)
    traj1 = [e1.step(1).obs for _ in range(30)]
    traj2 = [e2.step(1).obs for _ in range(30)]
    assert traj1 == traj2


def test_optimal_path_length_value():
    # عدد مرجع برای تحلیل سیاست؛ اگر چیدمان تغییر کند این آزمون باید به‌روزرسانی شود
    assert make_env().optimal_path_length() == 16
