"""آزمون‌های قفل ترمیم‌های ممیزی TEK01.3 - هر اشکال B1..B7 باید بسته بماند."""

import json
import sqlite3
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from teka_brain.config import (ConfigError, GridWorldConfig, QLearningConfig,
                               ExperimentConfig, derive_seed)
from teka_brain.learning.rl.agents import (AgentError, QLearningAgent,
                                           WatkinsQLambdaAgent)
from teka_brain.learning.rl.metrics import welch_t
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode
from teka_brain.memory.store import MemoryStore, Experience


# ---------------- B1: سازگاری قطع واتکینز با تای‌بریک act ----------------

def test_b1_watkins_cut_consistent_with_greedy_definition():
    """قرارداد: حریصانه = کمترین اندیسِ بیشینه. اکشن حریصانه اثر را حفظ می‌کند.

    اکشن متصل ولی غیرحریصانه (به‌موجب قرارداد تای‌بریک قطعی) قطع می‌شود —
    اما act(greedy=True) هرگز چنین اکشنی انتخاب نمی‌کند، پس ناسازگاری
    B1 قدیمی (انتخاب تصادفی tie در act در برابر قطع در learn) منتفی است.
    """
    ag = WatkinsQLambdaAgent(n_states=2, n_actions=2, seed=0, lam=0.8,
                             alpha=0.5, epsilon_start=0.0, epsilon_min=0.0)
    ag.Q[1] = [1.0, 1.0]                       # تساوی دقیق
    assert ag.greedy_action(1) == 0            # قرارداد: کمترین اندیس
    assert ag.act(1, greedy=True) == 0         # ارزیابی همیشه همان را می‌گیرد
    ag.start_episode()
    ag.learn(0, 0, 0.0, 1, False, a2=0)        # a2 == اکشن حریصانه
    assert ag.e[0, 0] > 0.0                    # اثر حفظ می‌شود
    ag.start_episode()
    ag.learn(0, 0, 0.0, 1, False, a2=1)        # a2 متصل ولی قراردادی حریصانه نیست
    assert ag.e.sum() == 0.0                   # قطع مستند و درست


def test_b1_watkins_cut_only_on_truly_nongreedy():
    ag = WatkinsQLambdaAgent(n_states=2, n_actions=2, seed=0, lam=0.8,
                             alpha=0.5, epsilon_start=0.0, epsilon_min=0.0)
    ag.Q[1] = [1.0, 0.5]                       # حریصانه قطعی: 0
    ag.start_episode()
    ag.learn(0, 0, 0.0, 1, False, a2=1)        # اکشن واقعی غیرحریصانه
    assert ag.e.sum() == 0.0                   # قطع کامل درست


def test_b1_greedy_action_deterministic_lowest_index():
    ag = QLearningAgent(n_states=3, n_actions=3, seed=0)
    ag.Q[0] = [0.1, 0.5, 0.5]
    assert ag.greedy_action(0) == 1
    assert ag.act(0, greedy=True) == 1         # بدون مصرف RNG و قطعی


# ---------------- B2: جداسازی جریان RNG در ارزیابی ----------------

def test_b2_greedy_act_consumes_no_rng():
    ag = QLearningAgent(n_states=4, n_actions=4, seed=7)
    state = ag.rng.bit_generator.state
    for s in range(4):
        ag.act(s, greedy=True)
    assert ag.rng.bit_generator.state == state


def test_b2_intermediate_evals_do_not_shift_training():
    """دو آموزش با نقاط ارزیابی متفاوت باید همان توالی اکتشاف داشته باشند."""
    def train_with(eval_every):
        env = GridWorld(GridWorldConfig(), seed=3)
        ag = QLearningAgent(env.n_states, env.n_actions, seed=5)
        for ep in range(40):
            run_episode(env, ag)
            ag.end_episode()
            if ep % eval_every == 0:
                run_episode(env, ag, greedy=True)   # ارزیابی همان محیط
        return ag.Q.copy()

    Q1 = train_with(5)
    Q2 = train_with(9)          # تعداد ارزیابی متفاوت
    assert np.array_equal(Q1, Q2), "ارزیابی جریان آموزش را جابه‌جا کرده است (B2)"


# ---------------- B3: بازیابی فایل خراب ----------------

def test_b3_corrupted_db_recovers_and_quarantines(tmp_path):
    p = tmp_path / "corrupt.db"
    p.write_bytes(b"this is not a database" * 50)
    ms = MemoryStore(db_path=p)                    # نباید استثنا بدهد
    assert ms.recovery_performed is not None
    assert Path(ms.recovery_performed).exists()    # فایل خراب کمانچه شده
    assert ms.integrity_check() == "ok"
    ms.close()


def test_b3_no_recovery_when_disabled(tmp_path):
    from teka_brain.memory.store import MemoryStoreError
    p = tmp_path / "corrupt2.db"
    p.write_bytes(b"junk" * 100)
    with pytest.raises(MemoryStoreError):
        MemoryStore(db_path=p, allow_recovery=False)


# ---------------- B4: جلوگیری از تجربهٔ تکراری ----------------

def test_b4_duplicate_payload_bumps_occurrences(tmp_path):
    ms = MemoryStore(db_path=tmp_path / "m.db")
    payload = '{"state": 5, "action": 2}'
    id1 = ms.store("t", payload)
    id2 = ms.store("t", payload)
    assert id1 == id2
    exp = ms.get_experience(id1)
    assert exp.occurrences == 2
    assert ms.count() == 1
    ms.close()


def test_b4_dedup_scoped_by_tag(tmp_path):
    ms = MemoryStore(db_path=tmp_path / "m.db")
    ms.store("a", "same-payload")
    ms.store("b", "same-payload")
    assert ms.count() == 2
    ms.close()


# ---------------- B5: حلقهٔ شناختی واقعی ----------------

def _make_loop(tmp_path):
    from teka_brain.memory.episodic import EpisodicMemory
    from teka_brain.memory.working import WorkingMemory
    from teka_brain.memory.metacog import MetacognitiveMonitor
    from teka_brain.core.cognitive_loop import CognitiveLoop

    store = MemoryStore(db_path=tmp_path / "brain.db")
    env = GridWorld(GridWorldConfig(), seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=1, alpha=0.3)
    loop = CognitiveLoop(env, agent,
                         episodic=EpisodicMemory(store),
                         working=WorkingMemory(capacity=8),
                         metacog=MetacognitiveMonitor(store),
                         store=store)
    return store, loop


def test_b5_loop_records_real_fields(tmp_path):
    store, loop = _make_loop(tmp_path)
    recs = loop.run(episodes=3)
    assert len(recs) == 3
    for r in recs:
        assert r.prediction is not None            # پیش‌بینی واقعی از Q
        assert r.prediction_error is not None      # خطای پیش‌بینی واقعی
        assert r.representation["state"] is not None
        assert len(r.memory_ids) > 0               # تجربه‌ها ثبت شده‌اند
        assert r.evaluation["steps"] > 0
    store.close()


def test_b5_invalid_transition_never_enters_memory(tmp_path):
    store, loop = _make_loop(tmp_path)
    n_before = store.count()
    with pytest.raises(ValueError):
        loop.episodic.add_transition(-5, 0, 0.1, 0, False)   # حالت منفی => رد
    with pytest.raises(ValueError):
        loop.episodic.add_transition(0, 0, float("nan"), 0, False)
    assert store.count() == n_before
    store.close()


def test_b5_loop_events_are_recorded(tmp_path):
    store, loop = _make_loop(tmp_path)
    loop.run(episodes=1)
    events = store.get_events(limit=100, channel="loop")
    assert any(e["event_type"] == "cycle_complete" for e in events)
    store.close()


# ---------------- B6: امضای welch_t ----------------

def test_b6_welch_t_signature_matches_return():
    out = welch_t([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
    assert isinstance(out, tuple) and len(out) == 3
    import inspect
    sig = inspect.signature(welch_t)
    assert "Tuple" in str(sig.return_annotation)


# ---------------- B7: اعتبارسنجی پیکربندی ----------------

def test_b7_config_rejects_invalid_values():
    with pytest.raises(ConfigError):
        QLearningConfig(alpha=-0.5)
    with pytest.raises(ConfigError):
        GridWorldConfig(slip_prob=1.5)
    with pytest.raises(ConfigError):
        QLearningConfig(epsilon_min=0.5, epsilon_start=0.2)


def test_b7_from_dict_clear_error_for_unknown_keys():
    with pytest.raises(ConfigError, match="ناشناخته"):
        ExperimentConfig.from_dict({"seed": 1, "unknown_section": {}})


def test_b7_from_dict_tolerates_missing_sections():
    cfg = ExperimentConfig.from_dict({"seed": 42})
    assert cfg.q_lambda.lam == 0.8 and cfg.grid.rows == 9


def test_b7_backward_compat_with_tek01_2_config():
    p = Path(__file__).parent.parent / "teka_brain/experiments/tek01_2_first_learning/config.json"
    cfg = ExperimentConfig.from_dict(json.loads(p.read_text("utf-8")))
    assert cfg.seed == 20260314 and cfg.q_learning.n_episodes == 600


def test_b7_derive_seed_official_stream_registry():
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # هر هشدار => خطا
        assert derive_seed(1, "eval-env") == derive_seed(1, "eval-env")
        assert derive_seed(1, "env:train:q_learning") != derive_seed(1, "env:train:random")
    with pytest.warns(UserWarning):
        derive_seed(1, "typo-stream")


# ---------------- ترمیم‌های تکمیلی: سریال‌سازی و اعتبارسنجی عامل ----------------

def test_agent_snapshot_roundtrip(tmp_path):
    env = GridWorld(GridWorldConfig(), seed=0)
    ag = QLearningAgent(env.n_states, env.n_actions, seed=5)
    for _ in range(30):
        run_episode(env, ag)
        ag.end_episode()
    p = tmp_path / "agent.json"
    ag.save_state(p)
    ag2 = QLearningAgent(env.n_states, env.n_actions, seed=99)
    ag2.load_state(p)
    assert np.array_equal(ag.Q, ag2.Q)


def test_agent_rejects_invalid_transitions():
    ag = QLearningAgent(n_states=4, n_actions=2, seed=0)
    with pytest.raises(AgentError):
        ag.learn(0, 0, 0.5, 99, False)          # حالت خارج از بازه
    with pytest.raises(AgentError):
        ag.learn(0, 0, float("inf"), 1, False)  # پاداش نامتناهی


def test_agent_numeric_stability_extreme_rewards():
    ag = QLearningAgent(n_states=4, n_actions=2, seed=0, alpha=1.0, gamma=0.99)
    for _ in range(200):
        ag.learn(0, 0, 1e5, 1, False)
    assert np.isfinite(ag.Q).all() and np.abs(ag.Q).max() <= 1e6 + 1e-9
