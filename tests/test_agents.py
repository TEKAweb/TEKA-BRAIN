"""آزمون عامل‌ها: سقوط خطای TD به صفر روی مسیر بهینه، رفتار اکتشاف، اثرهای واجدیت."""

import numpy as np

from teka_brain.learning.rl.agents import (QLearningAgent, RandomAgent,
                                           WatkinsQLambdaAgent)
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.runner import run_episode


def test_random_agent_uniform_actions():
    a = RandomAgent(n_states=9, n_actions=4, seed=3)
    counts = np.bincount([a.act(0) for _ in range(4000)], minlength=4)
    assert counts.min() > 700 and counts.max() < 1300  # حول 1000 با نوسان


def test_q_learning_zeroes_td_error_on_optimal_loop():
    env = GridWorld(GridWorldConfig(), seed=0)
    # جدول Q که سیاست بهینه + مقادیر دقیق دارد => خطای TD روی هر انتقال = 0
    Q = np.zeros((env.n_states, env.n_actions))
    # مسیر بهینه: از هر حالتِ مسیر، پاداش تنزیل‌شده تا هدف
    from teka_brain.learning.rl.gridworld import ACTION_DELTAS

    dist = {}
    import collections

    dq = collections.deque([(env.goal, 0)])
    dist[env.goal] = 0
    while dq:
        (r, c), d = dq.popleft()
        for dr, dc in ACTION_DELTAS.values():
            pr, pc = r - dr, c - dc
            if 0 <= pr < env.rows and 0 <= pc < env.cols and (pr, pc) not in env.walls and (pr, pc) not in dist:
                dist[(pr, pc)] = d + 1
                dq.append(((pr, pc), d + 1))
    for (r, c), d in dist.items():
        s = r * env.cols + c
        for ai, (dr, dc) in ACTION_DELTAS.items():
            nr, nc = r + dr, c + dc
            if (nr, nc) in dist and dist[(nr, nc)] < d:  # اکشن بهینه: به هدف نزدیک‌تر می‌برد
                # مقدار بهینه از روی فاصله همین حالت: جریمه گام‌های میانی + پاداش هدف در گام آخر
                val = 0.0
                for k in range(d):
                    r_k = env.cfg.goal_reward if k == d - 1 else env.cfg.step_reward
                    val += (0.99 ** k) * r_k
                Q[s, ai] = val
    agent = QLearningAgent(env.n_states, env.n_actions, seed=0)
    agent.Q = Q.copy()
    agent.epsilon = 0.0
    # TD-error روی مسیر بهینه باید ناچیز باشد
    env.reset()
    s = env._to_idx(env.start)
    max_td = 0.0
    for _ in range(env.optimal_path_length()):
        a = agent.act(s, greedy=True)
        step = env.step(a)
        td = step.reward + 0.99 * (0.0 if step.done else float(np.max(Q[step.obs]))) - Q[s, a]
        max_td = max(max_td, abs(td))
        s = step.obs
    assert max_td < 1e-6, f"خطای TD غیرصفر: {max_td}"


def test_q_learning_learns_deterministic_env():
    env = GridWorld(GridWorldConfig(), seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=11,
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.99)
    for _ in range(300):
        run_episode(env, agent, greedy=False)
        agent.end_episode()
    env.rng = np.random.default_rng(0)
    rec = run_episode(env, agent, greedy=True)
    assert rec.success and rec.steps <= env.optimal_path_length() + 4


def test_q_lambda_traces_decay_and_cut():
    agent = WatkinsQLambdaAgent(n_states=4, n_actions=2, seed=0, lam=0.8,
                                alpha=0.5, epsilon_start=0.0, epsilon_min=0.0)
    agent.Q[1] = [1.0, 0.0]                    # حریصانه در s2=1 قطعی است: اکشن 0
    agent.start_episode()
    agent.learn(0, 0, 0.0, 1, False, a2=0)     # اکشن بعدی حریصانه => اثر واجدیت باقی می‌ماند
    assert agent.e[0, 0] > 0
    agent.e.fill(0.0)
    agent.learn(0, 0, 0.0, 1, False, a2=1)     # اکشن بعدی غیرحریصانه => قطع واتکینز
    assert agent.e.sum() == 0.0                # قطع کامل اثرها


def test_agent_seed_determinism():
    env = GridWorld(GridWorldConfig(), seed=0)
    a1 = QLearningAgent(env.n_states, env.n_actions, seed=5)
    a2 = QLearningAgent(env.n_states, env.n_actions, seed=5)
    for _ in range(20):
        run_episode(env, a1, greedy=False)
        agent_env_rng = env.rng
        env.rng = np.random.default_rng(0)
        run_episode(env, a2, greedy=False)
        env.rng = agent_env_rng
    assert np.allclose(a1.Q, a2.Q)
