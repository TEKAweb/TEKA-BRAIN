"""آزمون بازپخش اولویت‌دار، الگویابی، فراشناخت، هدف، زمان و توضیح‌پذیری."""

import numpy as np
import pytest

from teka_brain.config import ReplayConfig
from teka_brain.memory.replay import (PrioritizedReplayBuffer,
                                      ReplaySampleReport, ReplayTransition)
from teka_brain.memory.patterns import (AnomalyDetector, ExperienceClusterer,
                                        FailurePatternRegistry,
                                        SimilarityMeasurer, SequenceDetector)
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.store import MemoryStore
from teka_brain.learning.rl.agents import QLearningAgent


# ---------------- بازپخش ----------------

def _fill_buffer(seed=0, n=200):
    buf = PrioritizedReplayBuffer(ReplayConfig(min_buffer=50), seed=seed)
    rng = np.random.default_rng(seed)
    for i in range(n):
        td = abs(rng.normal()) if i < 100 else 0.0   # نیمهٔ اول اولویت بالا
        buf.push(ReplayTransition(i % 81, i % 4, 0.1, (i + 1) % 81, False), td)
    return buf


def test_replay_priority_sampling_favors_high_td():
    buf = _fill_buffer()
    picked = []
    for _ in range(10):
        batch = buf.sample(20)
        picked.extend(t.state for t, _ in batch)
    high_td = sum(1 for s in picked if s < 100)
    low_td = sum(1 for s in picked if s >= 100)
    assert high_td > low_td                            # اولویت بر پایهٔ TD


def test_replay_no_duplicates_within_batch():
    buf = _fill_buffer()
    batch = buf.sample(50)
    identities = [id(t) for t, _ in batch]
    assert len(identities) == len(set(identities))     # هر ورودی بافر حداکثر یک‌بار
    # ساختار بازگشتی: (انتقال، اولویت میانگین دسته)
    assert all(isinstance(p, float) and p >= 0 for _, p in batch)


def test_replay_requires_no_env_interaction():
    """بازپخش فقط جدول Q عامل را به‌روزرسانی می‌کند - بدون محیط."""
    buf = _fill_buffer()
    agent = QLearningAgent(81, 4, seed=1)
    before = agent.Q.copy()
    report = buf.replay_into(agent)
    assert not np.array_equal(before, agent.Q)         # یادگیری رخ داد
    assert isinstance(report, ReplaySampleReport)
    assert report.sampled > 0
    assert report.mean_td_after <= report.mean_td_before + 1e-9  # TD کم شد


def test_replay_deterministic_with_same_seed():
    b1, b2 = _fill_buffer(seed=5), _fill_buffer(seed=5)
    s1 = [(t.state, t.action) for t, _ in b1.sample(10)]
    s2 = [(t.state, t.action) for t, _ in b2.sample(10)]
    assert s1 == s2


def test_replay_effectiveness_tracked():
    buf = _fill_buffer()
    agent = QLearningAgent(81, 4, seed=3)
    for _ in range(5):
        buf.replay_into(agent)
    assert buf.stats["batches"] == 5
    assert buf.stats["total_sampled"] == 5 * buf.cfg.sample_size


def test_replay_ready_gate():
    buf = PrioritizedReplayBuffer(ReplayConfig(min_buffer=10), seed=0)
    assert not buf.ready()
    for i in range(10):
        buf.push(ReplayTransition(0, 0, 0.0, 1, False), 0.1)
    assert buf.ready()


# ---------------- الگویابی ----------------

def test_sequence_detector_counts():
    sd = SequenceDetector(max_n=3, min_support=2)
    sd.observe_stream(["a", "b", "a", "b", "a"])
    rec = dict(sd.recurring())
    assert rec[("a", "b")] == 2 and rec[("b", "a")] == 2


def test_similarity_jaccard():
    a = {"type": "transition", "reward": 1.0, "done": True, "context": "x"}
    b = {"type": "transition", "reward": 1.0, "done": True, "context": "x"}
    c = {"type": "transition", "reward": -0.04, "done": False, "context": "y"}
    assert SimilarityMeasurer.jaccard(a, b) == 1.0
    assert 0.0 <= SimilarityMeasurer.jaccard(a, c) < 1.0


def test_anomaly_detector():
    det = AnomalyDetector(window=50, z_threshold=3.0)
    flagged = None
    for v in [5.0 + 0.1 * ((-1) ** i) for i in range(20)]:
        flagged = det.observe(v)
    assert flagged is None                             # نویز عادی
    flagged = det.observe(50.0)                        # جهش بزرگ
    assert flagged is not None and flagged["z"] >= 3.0


def test_anomaly_zero_variance():
    det = AnomalyDetector(window=20)
    for _ in range(12):
        det.observe(1.0)
    assert det.observe(9.0) is not None                # واریانس صفر + مقدار متفاوت


def test_clusterer_groups_similar():
    cl = ExperienceClusterer(threshold=0.9)
    e1 = {"type": "transition", "reward": 1.0, "done": True}
    e2 = {"type": "transition", "reward": 1.0, "done": True}
    e3 = {"type": "transition", "reward": -0.04, "done": False, "extra": "x"}
    c1, c2, c3 = cl.add(e1), cl.add(e2), cl.add(e3)
    assert c1 == c2 and c3 != c1
    assert len(cl.clusters()) == 2


def test_failure_pattern_registry():
    reg = FailurePatternRegistry(prelude_len=2, min_occurrences=3, failure_threshold=0.5)
    for _ in range(4):
        reg.observe_outcome(["w", "w"], failed=True)   # برخورد به دیوار => شکست
    for _ in range(2):
        reg.observe_outcome(["w", "w"], failed=False)
    prons = reg.failure_prone()
    assert prons and prons[0].failure_rate > 0.5
    assert prons[0].prelude == ("w", "w")


# ---------------- فراشناخت ----------------

def test_metacog_prediction_calibration():
    m = MetacognitiveMonitor()
    # اطمینان بالا با نرخ موفقیت بالا => کالیبراسیون خوب
    for _ in range(80):
        m.record_prediction("ctx", predicted=0.4, actual=0.4, confidence=0.9, success=True)
    for _ in range(20):
        m.record_prediction("ctx", predicted=0.0, actual=-2.0, confidence=0.9, success=False)
    cal = m.calibration()
    assert cal["brier_score"] is not None
    assert abs(cal["brier_score"] - 0.2) < 0.05        # 80% موفق با conf 0.9 => Brier ~0.2
    rows = cal["rows"]
    top_bin = rows[-1]
    assert abs(top_bin["observed_success_rate"] - 0.8) < 1e-9


def test_metacog_overconfidence_detected():
    m = MetacognitiveMonitor()
    for _ in range(50):
        m.record_prediction("ctx", predicted=0.5, actual=-1.0, confidence=0.95, success=False)
    cal = m.calibration()
    top = cal["rows"][-1]
    assert top["observed_success_rate"] == 0.0          # اطمینان ۰.۹۵ ولی موفقیت ۰


def test_metacog_repeated_mistakes():
    m = MetacognitiveMonitor(cfg=None)
    m.cfg.repeated_mistake_min = 3
    for _ in range(5):
        m.record_mistake("c|s10", 2)
    mistakes = m.repeated_mistakes()
    assert mistakes and mistakes[0]["failures"] == 5


def test_metacog_performance_trend():
    m = MetacognitiveMonitor()
    m.cfg.performance_window = 10
    for i in range(60):
        m.record_prediction("ctx", predicted=0.0, actual=-3.0 + i * 0.1,
                            confidence=0.5, success=i > 30)
    trend = m.performance_trend()
    assert trend["trend"] == "improving" and trend["slope"] > 0


def test_metacog_measured_confidence_is_statistical():
    m = MetacognitiveMonitor()
    for _ in range(10):
        m.record_prediction("ctx", 0.0, 0.0, 0.5, success=True)
    assert m.measured_confidence("ctx") == 1.0
    rep = m.report()
    assert rep["measured_confidence_is_statistical_not_feeling"] is True


def test_metacog_knowledge_gaps():
    m = MetacognitiveMonitor()
    m.record_visit("c|s1"); m.record_visit("c|s1")
    m.record_visit("c|s99")
    gaps = m.knowledge_gaps(min_visits=2)
    assert "c|s99" in gaps["low_visit_states"]


def test_metacog_records_to_store(tmp_path):
    store = MemoryStore(db_path=tmp_path / "meta.db")
    m = MetacognitiveMonitor(store)
    m.record_prediction("ctx", 0.5, 0.2, 0.7, True)
    events = store.get_events(channel="metacog")
    assert len(events) == 1
    store.close()


# ---------------- هدف، زمان، توضیح ----------------

def test_goals_full_lifecycle(tmp_path):
    from teka_brain.core.goals import GoalManager

    store = MemoryStore(db_path=tmp_path / "g.db")
    gm = GoalManager(store)
    parent = gm.create("رسیدن به هدف", criteria={"metric": "progress", ">=": 1.0})
    subs = gm.decompose(parent, ["نیمهٔ اول مسیر", "نیمهٔ دوم مسیر"])
    assert len(subs) == 2
    gm.update_progress(parent, 0.5)
    assert gm.evaluate_completion(parent) is False
    gm.update_progress(parent, 1.0)
    assert gm.evaluate_completion(parent) is True
    assert store.get_goals(status="active") == [] or all(
        g["id"] != parent for g in store.get_goals(status="active"))
    ranked = gm.prioritize()
    assert ranked == sorted(ranked, key=lambda g: (-g["priority"], -g["progress"]))
    store.close()


def test_goals_external_requires_authorization(tmp_path):
    from teka_brain.core.goals import GoalManager

    store = MemoryStore(db_path=tmp_path / "g2.db")
    gm = GoalManager(store)
    with pytest.raises(PermissionError):
        gm.create("ارسال داده به بیرون", external_effect=True)
    gid = gm.create("ارسال داده به بیرون", external_effect=True, authorized=True)
    assert gid
    store.close()


def test_goals_criteria_without_metric_returns_none(tmp_path):
    from teka_brain.core.goals import GoalManager

    store = MemoryStore(db_path=tmp_path / "g3.db")
    gm = GoalManager(store)
    gid = gm.create("بدون معیار")
    assert gm.evaluate_completion(gid) is None          # بدون معیار، حدس نمی‌زند
    store.close()


def test_temporal_index_layers(tmp_path):
    from teka_brain.core.temporal import TemporalIndex, TemporalContext
    from teka_brain.memory.episodic import EpisodicMemory
    from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
    from teka_brain.learning.rl.agents import QLearningAgent

    store = MemoryStore(db_path=tmp_path / "t.db")
    epi = EpisodicMemory(store)
    epi.add_transition(1, 0, -0.04, 2, False, temporal_state="past")
    ti = TemporalIndex(store)
    past = ti.past_experiences()
    assert len(past) == 1 and past[0].temporal_state == "past"
    env = GridWorld(GridWorldConfig(), seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=0)
    exps = ti.expected_outcomes(agent, [0, 1, 2])
    assert all(e["temporal"] == TemporalContext.EXPECTED.value for e in exps)
    assert all(e["expected_return"] == 0.0 for e in exps)   # Q صفر: پیش‌بینی صادقانه
    pres = ti.present_context(["obs-now"])
    assert pres["temporal"] == "present"
    store.close()


def test_explain_decision_roundtrip(tmp_path):
    from teka_brain.core.explain import Explainer

    store = MemoryStore(db_path=tmp_path / "x.db")
    ex = Explainer(store)
    did = ex.record("episode:1", ["m1", "m2"], ["ev1"], "epsilon-greedy",
                    0.8, expected=0.4, actual=0.4, success=True, steps=16)
    d = ex.explain(did)
    assert d["strategy"] == "epsilon-greedy"
    assert d["expected"] == "0.4000"
    assert "success=True" in d["actual"]
    rendered = ex.render(did)
    assert "اطمینان اندازه‌گیری‌شده" in rendered
    assert ex.render("nonexistent") == "تصمیم یافت نشد."
    store.close()
