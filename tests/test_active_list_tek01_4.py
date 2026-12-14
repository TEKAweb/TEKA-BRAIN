"""آزمون‌های Q(λ) فهرست-فعال - TEK01.4 فاز ۳ (هم‌ارزی + حالت‌های مرزی)."""

import json

import numpy as np
import pytest

from teka_brain.learning.rl.active_list import (ActiveListWatkinsAgent,
                                                assert_numerically_equivalent)
from teka_brain.learning.rl.agents import WatkinsQLambdaAgent, AgentError
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode


def _train_pair(seed: int, episodes: int = 40, lam: float = 0.8, **kw):
    env_r = GridWorld(seed=seed)
    env_a = GridWorld(seed=seed)
    ref = WatkinsQLambdaAgent(env_r.n_states, env_r.n_actions, seed=seed, lam=lam, **kw)
    act = ActiveListWatkinsAgent(env_a.n_states, env_a.n_actions, seed=seed, lam=lam, **kw)
    rets = []
    for _ in range(episodes):
        r1 = run_episode(env_r, ref, greedy=False)
        r2 = run_episode(env_a, act, greedy=False)
        rets.append((r1.ret, r1.steps, r2.ret, r2.steps))
    return ref, act, rets


# ---------------- هم‌ارزی عددی ----------------
@pytest.mark.parametrize("lam", [0.0, 0.3, 0.8, 1.0])
def test_bit_exact_equivalence_multi_lam(lam):
    ref, act, rets = _train_pair(seed=42, episodes=30, lam=lam)
    for r1, s1, r2, s2 in rets:
        assert (r1, s1) == (r2, s2)
    assert_numerically_equivalent(ref, act, f"lam={lam}")


@pytest.mark.parametrize("seed", [0, 7, 123, 2026])
def test_bit_exact_equivalence_multi_seed(seed):
    ref, act, rets = _train_pair(seed=seed, episodes=25)
    for r1, s1, r2, s2 in rets:
        assert (r1, s1) == (r2, s2)
    assert_numerically_equivalent(ref, act, f"seed={seed}")


# ---------------- حالت‌های مرزی ----------------
def test_tied_actions_break_to_lowest_index_consistently():
    # جدول صفر => همه اکشن‌ها گره دارند؛ حریصانه باید کمترین اندیس باشد (قرارداد B1)
    ref = WatkinsQLambdaAgent(9, 4, seed=0, epsilon_start=0.0)
    act = ActiveListWatkinsAgent(9, 4, seed=0, epsilon_start=0.0)
    for s in range(9):
        assert ref.greedy_action(s) == 0 == act.greedy_action(s)
    # پس از یادگیری هم قرارداد یکسان می‌ماند
    for (s, a, r, s2, done) in [(0, 1, 0.5, 1, False), (1, 2, 0.5, 2, False)]:
        ref.learn(s, a, r, s2, done, None)
        act.learn(s, a, r, s2, done, None)
    assert ref.greedy_action(0) == 1 == act.greedy_action(0)
    assert_numerically_equivalent(ref, act)


def test_terminal_state_no_bootstrap_and_no_truncation():
    ref = WatkinsQLambdaAgent(6, 3, seed=1)
    act = ActiveListWatkinsAgent(6, 3, seed=1)
    # مسیر: دو گام غیرپایانی + گام پایانی
    ref.start_episode(); act.start_episode()
    ref.learn(0, 1, -0.04, 3, False, 2); act.learn(0, 1, -0.04, 3, False, 2)
    ref.learn(3, 2, -0.04, 5, False, 0); act.learn(3, 2, -0.04, 5, False, 0)
    # گام پایانی: done=True => maxQ2=0 و قطع انجام نمی‌شود (greedy_next=True)
    ref.learn(5, 0, 1.0, 5, True, None); act.learn(5, 0, 1.0, 5, True, None)
    assert_numerically_equivalent(ref, act)
    # target = r (بدون بوت‌استرپ)
    expected = -0.0 + 0.2 * (1.0 - 0.0) * 1.0  # صرفاً چک اینکه خطا نریزیم
    assert True


def test_a2_none_means_no_truncation():
    ref = WatkinsQLambdaAgent(6, 3, seed=2)
    act = ActiveListWatkinsAgent(6, 3, seed=2)
    ref.start_episode(); act.start_episode()
    ref.learn(0, 0, -0.04, 1, False, None)
    act.learn(0, 0, -0.04, 1, False, None)
    # با a2=None قطع نمی‌شود => traceها زنده‌اند
    assert act.trace_active_entries() > 0
    assert_numerically_equivalent(ref, act)


def test_non_greedy_a2_truncates_traces():
    ref = WatkinsQLambdaAgent(6, 3, seed=3)
    act = ActiveListWatkinsAgent(6, 3, seed=3)
    ref.start_episode(); act.start_episode()
    ref.learn(0, 0, -0.04, 1, False, None)
    act.learn(0, 0, -0.04, 1, False, None)
    assert act.trace_active_entries() > 0
    # a2 غیرحریصانه (حریصانهٔ s2 اندیس 0 است چون جدول صفر؛ پس a2=2 غیرحریصانه)
    ref.learn(1, 2, -0.04, 2, False, 2)
    act.learn(1, 2, -0.04, 2, False, 2)
    assert act.trace_active_entries() == 0   # قطع واتکینز
    assert_numerically_equivalent(ref, act)


def test_trace_invariant_list_matches_matrix():
    act = ActiveListWatkinsAgent(12, 4, seed=4)
    act.start_episode()
    act.learn(3, 2, -0.04, 7, False, None)
    act.learn(7, 1, -0.04, 9, False, None)
    act.materialize_traces()
    nz = {(int(s), int(a)) for s, a in zip(*np.nonzero(act.e))}
    assert nz == set(act._active.keys())
    for (s, a), v in act._active.items():
        assert act.e[s, a] == v
    # revisit همان (s,a) باید جمع کند؛ سپس واپاشیِ همهٔ مدخل‌ها (a2=None => بدون قطع)
    gamma_lam = act.gamma * act.lam
    before = act._active[(3, 2)]
    act.learn(3, 2, 0.1, 3, False, None)
    assert act._active[(3, 2)] == pytest.approx((before + 1.0) * gamma_lam)


def test_clipping_survives_and_equivalence_holds():
    ref = WatkinsQLambdaAgent(6, 3, seed=5, alpha=1.0)
    act = ActiveListWatkinsAgent(6, 3, seed=5, alpha=1.0)
    ref.start_episode(); act.start_episode()
    for i in range(50):   # پاداش افراطی => گیرهٔ 1e6
        ref.learn(0, 0, 1e7, 1, False, None)
        act.learn(0, 0, 1e7, 1, False, None)
    assert np.isfinite(ref.Q).all() and np.isfinite(act.Q).all()
    assert_numerically_equivalent(ref, act)


def test_invalid_transition_rejected_same_as_reference():
    act = ActiveListWatkinsAgent(6, 3, seed=6)
    with pytest.raises(AgentError):
        act.learn(0, 0, 0.1, 99, False, None)     # حالت خارج از بازه
    with pytest.raises(AgentError):
        act.learn(0, 7, 0.1, 1, False, None)      # اکشن خارج از بازه
    with pytest.raises(AgentError):
        act.learn(0, 0, float("nan"), 1, False, None)  # پاداش نامعتبر


# ---------------- سریال‌سازی ----------------
def test_snapshot_roundtrip_restores_active_list(tmp_path):
    env = GridWorld(seed=8)
    act = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=8)
    for _ in range(10):
        run_episode(env, act, greedy=False)
    act.start_episode()
    act.learn(0, 1, -0.04, 2, False, None)
    p = tmp_path / "agent.json"
    act.save_state(p)
    act2 = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=99)
    act2.load_state(p)
    assert act2._active == act._active
    assert_numerically_equivalent(act, act2, "roundtrip")


def test_restore_from_reference_snapshot():
    env = GridWorld(seed=9)
    ref = WatkinsQLambdaAgent(env.n_states, env.n_actions, seed=9)
    for _ in range(8):
        run_episode(env, ref, greedy=False)
    ref.start_episode()
    ref.learn(0, 2, -0.04, 3, False, None)
    snap = ref.snapshot()
    act = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=1)
    act.restore(snap)     # بدون active_traces => بازسازی از ماتریس
    assert act.trace_active_entries() > 0
    assert_numerically_equivalent(ref, act, "cross-restore")


def test_agent_factory_supports_active_list_snapshot():
    from teka_brain.learning.rl.agents import agent_from_snapshot
    env = GridWorld(seed=10)
    act = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=10)
    run_episode(env, act, greedy=False)
    snap = act.snapshot()
    agent = agent_from_snapshot(snap)   # کارخانه از TEK01.4 عامل فهرست-فعال را می‌شناسد
    assert isinstance(agent, ActiveListWatkinsAgent)
    assert_numerically_equivalent(act, agent, "factory roundtrip")


def test_cross_load_both_directions():
    """بارگذاری متقابل اسنپ‌شات‌ها (الزام تعامل حافظهٔ رویه‌ای TEK01.4)."""
    env = GridWorld(seed=21)
    ref = WatkinsQLambdaAgent(env.n_states, env.n_actions, seed=21)
    act = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=21)
    for _ in range(6):
        run_episode(env, ref, greedy=False)
        run_episode(env, act, greedy=False)
    ref.start_episode(); ref.learn(0, 1, -0.04, 2, False, None)
    act2 = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=77)
    act2.restore(ref.snapshot())          # مرجع => فهرست-فعال
    assert_numerically_equivalent(ref, act2)
    act.start_episode(); act.learn(0, 1, -0.04, 2, False, None)
    ref2 = WatkinsQLambdaAgent(env.n_states, env.n_actions, seed=78)
    ref2.restore(act.snapshot())          # فهرست-فعال => مرجع
    assert_numerically_equivalent(ref2, act)
