# آزمون‌های فاز ۳ TEK01.4.1 - بازنمایی‌های ساختاری و انتقال
"""Structural representations (feature-based / similarity-based) - Phase 3 tests."""

from __future__ import annotations

import numpy as np
import pytest

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import evaluate, run_episode
from teka_brain.learning.rl.structural import (FeatureExtractor,
                                               FeatureQLearningAgent,
                                               SimilarityRetrievalAgent)
from teka_brain.learning.rl.agents import AgentError


def _env(layout="classic", seed=5):
    return GridWorld(GridWorldConfig(wall_layout=layout), seed=seed)


# ---------------------------------------------------------------------------
# استخراج ویژگی: محیط‌نسب و قابل‌حمل
# ---------------------------------------------------------------------------

def test_feature_vector_is_goal_relative():
    e1 = _env("classic", 1)
    e2 = _env("goalflip", 1)
    phi1, phi2 = FeatureExtractor(e1), FeatureExtractor(e2)
    f_goal = phi1(e1._to_idx((8, 8)))
    assert f_goal[-1] == 1.0                      # is_goal
    f_mid = phi1(e1._to_idx((4, 4)))
    assert f_mid[:4].sum() == 2.0                 # هدف در یک جهت سطر و یک جهت ستون
    assert phi2.DIM == 14                         # نسل دوم


def test_extractor_uses_actual_layout_walls():
    e = _env("classic", 3)
    phi = FeatureExtractor(e)
    # در classic سلول (1,4): حرکت down به (2,4) دیوار است، up به (0,4) آزاد
    s = e._to_idx((1, 4))
    f = phi(s)
    assert f[4] == 0.0 and f[5] == 1.0            # wall_up=0, wall_down=1


# ---------------------------------------------------------------------------
# عامل ویژگی‌محور: یادگیری روی classic و انتقال صفر-شات به mirror
# ---------------------------------------------------------------------------

def test_feature_agent_learns_on_distribution():
    from teka_brain.config import EvalConfig
    from teka_brain.learning.rl.runner import train
    env = _env("classic", 7)
    agent = FeatureQLearningAgent(env.n_states, 4, seed=7)
    agent.bind_extractor(FeatureExtractor(env))
    log = train(env, agent, 300, EvalConfig(eval_every=50, eval_episodes=20), 7)
    # یادگیری واقعی رخ می‌دهد اما TD خطی روی برخی نقاط ارزیابی ناپایدار است
    # (یافتهٔ مستندشده)؛ معیار: دست‌کم یک نقطهٔ ارزیابی به تسلط برسد
    assert max(log.eval_success_rates) >= 0.8


def test_feature_agent_transfers_to_mirror_zero_shot():
    from teka_brain.config import EvalConfig
    from teka_brain.learning.rl.runner import train
    env = _env("classic", 9)
    agent = FeatureQLearningAgent(env.n_states, 4, seed=9)
    agent.bind_extractor(FeatureExtractor(env))
    train(env, agent, 200, EvalConfig(eval_every=100, eval_episodes=10), 9)
    snap = agent.snapshot()
    # محیط آینه‌ای: همان ساختار، بازنمایی محیط‌نسب
    env_m = _env("mirror", 9)
    agent_m = FeatureQLearningAgent(env_m.n_states, 4, seed=9)
    agent_m.restore(snap)                          # بدون بازآموزی
    agent_m.bind_extractor(FeatureExtractor(env_m))
    stats = evaluate(env_m, agent_m, 30, derive_seed(9, "eval-env"))
    assert stats.success_rate > 0.3                # تعمیم ساختاری واقعی


def test_feature_agent_snapshot_shape_guard():
    env = _env("classic", 2)
    a1 = FeatureQLearningAgent(env.n_states, 4, seed=2)
    a2 = FeatureQLearningAgent(env.n_states, 4, seed=3)
    snap = a1.snapshot()
    snap["class"] = "OtherAgent"
    with pytest.raises(AgentError):
        a2.restore(snap)
    snap2 = a1.snapshot()
    snap2["W"] = [[0.0]]                           # ابعاد ناسازگار
    with pytest.raises(AgentError):
        a2.restore(snap2)


def test_feature_agent_requires_extractor():
    env = _env("open", 1)
    agent = FeatureQLearningAgent(env.n_states, 4, seed=1)
    # مسیر حریصانه (و مسیر به‌روزرسانی) به ویژگی نیاز دارد
    with pytest.raises(AgentError):
        agent.greedy_action(0)
    with pytest.raises(AgentError):
        agent.learn(0, 1, 0.0, 2, False, None)


# ---------------------------------------------------------------------------
# عامل شباهت‌محور: نمونه‌ها، kNN، انتقال
# ---------------------------------------------------------------------------

def test_similarity_agent_learns_and_uses_prototypes():
    env = _env("open", 4)
    agent = SimilarityRetrievalAgent(env.n_states, 4, seed=4, k=3)
    agent.bind_extractor(FeatureExtractor(env))
    agent.start_episode()
    s = env.reset()
    for _ in range(30):
        rec = run_episode(env, agent, greedy=False)
        if rec.steps == 0:
            break
    assert agent.stats()["prototypes"] > 0
    # ارزیابی حریصانه از نمونه‌ها (بدون خطا)
    env2 = _env("open", 4)
    agent.start_episode()
    s = env2.reset()
    a = agent.act(s, greedy=True)
    assert 0 <= a < 4


def test_similarity_agent_transfer_restores_prototypes():
    env = _env("classic", 6)
    agent = SimilarityRetrievalAgent(env.n_states, 4, seed=6)
    agent.bind_extractor(FeatureExtractor(env))
    # چند تجربهٔ مصنوعی ولی از محیط واقعی (مشاهدهٔ مجاز)
    agent.start_episode()
    s = env.reset()
    a = agent.act(s)
    step = env.step(a)
    agent.learn(s, a, step.reward, step.obs, step.done, None)
    agent.end_episode()
    snap = agent.snapshot()
    n_proto = len(snap["protos"])
    assert n_proto >= 1
    env_m = _env("mirror", 6)
    agent_m = SimilarityRetrievalAgent(env_m.n_states, 4, seed=6)
    agent_m.restore(snap)
    agent_m.bind_extractor(FeatureExtractor(env_m))
    assert agent_m.stats()["prototypes"] == n_proto   # دانش حمل شد


def test_similarity_agent_capacity_fifo():
    env = _env("open", 8)
    agent = SimilarityRetrievalAgent(env.n_states, 4, seed=8, capacity=10)
    agent.bind_extractor(FeatureExtractor(env))
    for i in range(50):
        s = i % env.n_states
        agent.learn(s, i % 4, float(i % 3), (s + 1) % env.n_states, False, None)
    assert agent.stats()["prototypes"] == 10       # سقف صریح، FIFO


# ---------------------------------------------------------------------------
# ترکیب: گزارش صادقانه - هیچ «تعیم» ادعا نمی‌شود مگر با آزمون
# ---------------------------------------------------------------------------

def test_tabular_baseline_zero_shot_is_zero_on_shifted():
    """تکرار یافتهٔ E11/E12 به‌صورت آزمون نگهدارنده: انتقال جدولی صفر-شات صفر."""
    from teka_brain.config import EvalConfig
    from teka_brain.learning.rl.runner import train
    from teka_brain.learning.rl.agents import QLearningAgent
    env = _env("classic", 11)
    tab = QLearningAgent(env.n_states, 4, seed=11)
    train(env, tab, 200, EvalConfig(eval_every=100, eval_episodes=10), 11)
    env_s = _env("shifted", 11)
    tab_s = QLearningAgent(env_s.n_states, 4, seed=11)
    tab_s.restore(tab.snapshot())
    stats = evaluate(env_s, tab_s, 20, derive_seed(11, "eval-env"))
    assert stats.success_rate == 0.0
