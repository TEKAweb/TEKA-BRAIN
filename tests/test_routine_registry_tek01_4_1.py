# آزمون‌های فاز ۲ TEK01.4.1 - رجیستری روتین، انتخاب زمینه‌آگاه، اجرای کنترل‌شده
"""Routine Registry / Selector / Executor - TEK01.4.1 Phase 2.

همهٔ آزمون‌ها با دادهٔ واقعی اجرا می‌شوند؛ هیچ مسیرِ شابه‌زیستی وجود ندارد.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from teka_brain.config import GridWorldConfig
from teka_brain.core.routine_exec import (
    RoutineExecutor, RoutineExecutionError, SYMBOL_TO_ACTION,
)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.routine_registry import (
    RoutineRegistry, RoutineRecord, RoutineSelector, AdaptiveRoutineManager,
    STATUS_ACTIVE, STATUS_CONFLICT, STATUS_INVALID, STATUS_STALE,
)
from teka_brain.memory.routines import RoutineDiscovery, RoutineDiscoveryConfig
from teka_brain.memory.store import MemoryStore


@pytest.fixture()
def store():
    tmp = tempfile.mktemp(suffix="_rr.db")
    s = MemoryStore(db_path=tmp)
    yield s
    s.close()
    Path(tmp).unlink(missing_ok=True)


def _reg(store) -> RoutineRegistry:
    return RoutineRegistry(store)


# ---------------------------------------------------------------------------
# رجیستری: ثبت، نسخه‌بندی، منشأ
# ---------------------------------------------------------------------------

def test_register_and_load_roundtrip(store):
    reg = _reg(store)
    rec = reg.register(("up", "right"), ("up", None),
                       contexts={"gridworld": 4},
                       provenance={"source": "test"})
    assert rec.routine_id == "R(up|*)"
    got = reg.load("R(up|*)")
    assert got is not None and got.version == 1
    assert got.contexts == {"gridworld": 4}
    assert got.provenance["source"] == "test"


def test_re_register_bumps_version_and_keeps_history(store):
    reg = _reg(store)
    reg.register(("a", "b"), ("a", "b"), contexts={"c1": 2})
    # همان الگو (routine_id یکسان)، نمونهٔ عینی تازه => نسخهٔ ۲
    rec2 = reg.register(("a", "c"), ("a", "b"), contexts={"c1": 1})
    assert rec2.routine_id == "R(a|b)"
    assert rec2.version == 2
    assert any(h["action"] == "re-register" for h in rec2.history)
    assert rec2.contexts["c1"] == 3          # پشتیبان زمینه انباشته می‌شود


def test_ingest_discovery_creates_versioned_records(store):
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_len=2, max_len=4,
                                                 min_support=3))
    for i in range(12):
        rd.observe_episode("ctx", ("up", "right", "down", "right"), success=True,
                           episode_idx=i)
    ids = _reg(store).ingest_discovery(rd, run_label="audit-test")
    assert ids, "کشف باید دست‌کم یک روتین بدهد"
    rec = _reg(store).load(ids[0])
    assert rec.provenance["run_label"] == "audit-test"
    assert rec.occurrences == 0              # کشف، نتیجهٔ اجرا نیست
    assert rec.confidence() == 0.0           # فراوانیِ کشف اطمینان نمی‌سازد


# ---------------------------------------------------------------------------
# نتیجه‌سنجی و اطمینان - «فراوانی هرگز خودکار درست نیست»
# ---------------------------------------------------------------------------

def test_confidence_zero_without_validated_outcomes(store):
    reg = _reg(store)
    rec = reg.register(("a", "b"), ("a", "b"), contexts={"c": 100})
    assert rec.contexts["c"] == 100          # پشتیبان کشف بالا
    assert rec.confidence() == 0.0           # اما اطمینان صفر


def test_record_outcome_feeds_confidence(store):
    reg = _reg(store)
    rid = reg.register(("a", "b"), ("a", "b")).routine_id
    for i in range(6):
        reg.record_outcome(rid, success=True, context="ctx", episode_idx=i)
    rec = reg.load(rid)
    assert rec.successes == 6 and rec.occurrences == 6
    # کران پایین ویلسون × ضریب پشتیبان: محافظه‌کارانه اما بالاتر از بی‌اعتمادیِ کامل
    assert 0.35 < rec.confidence() < 0.62
    for i in range(6, 10):
        reg.record_outcome(rid, success=False, context="ctx", episode_idx=i)
    rec = reg.load(rid)
    assert rec.failures == 4
    assert rec.confidence() < rec.success_rate   # کران محافظه‌کارانه


def test_collapse_marks_invalid_but_always_failing_stays_failure_predictor(store):
    reg = _reg(store)
    rid_ok = reg.register(("x", "y")).routine_id
    for i in range(6):
        reg.record_outcome(rid_ok, success=True, context="c", episode_idx=i)
    for i in range(10):
        reg.record_outcome(rid_ok, success=False, context="c", episode_idx=6 + i)
    assert reg.load(rid_ok).status == STATUS_INVALID

    rid_bad = reg.register(("w", "z")).routine_id   # همیشه‌شکست‌خورده از ابتدا
    for i in range(10):
        reg.record_outcome(rid_bad, success=False, context="c", episode_idx=i)
    rec = reg.load(rid_bad)
    assert rec.status == STATUS_ACTIVE       # الگوی پیش‌بینِ شکست معتبر است
    assert rec.failure_prone


def test_expected_reward_running_mean(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id
    reg.record_outcome(rid, success=True, context="c", episode_idx=0, reward=0.5)
    reg.record_outcome(rid, success=True, context="c", episode_idx=1, reward=1.0)
    assert reg.load(rid).expected_reward == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# کهنه‌شماری، تناقض، بازگشت
# ---------------------------------------------------------------------------

def test_detect_outdated_marks_stale(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id
    reg.record_outcome(rid, success=True, context="c", episode_idx=1)
    out = reg.detect_outdated(current_episode=30, gap=20)
    assert rid in out
    assert reg.load(rid).status == STATUS_STALE


def test_detect_contradictory_flags_weaker(store):
    reg = _reg(store)
    good = reg.register(("a", "b", "c")).routine_id
    bad = reg.register(("a", "b", "d"), ("a", "b", "*")).routine_id  # هم‌پوشان با good
    for i in range(8):
        reg.record_outcome(good, success=True, context="g", episode_idx=i)
    for i in range(8):
        reg.record_outcome(bad, success=False, context="g", episode_idx=i)
    conflicts = reg.detect_contradictory()
    assert len(conflicts) == 1
    strong_id, weak_id, why = conflicts[0]
    assert strong_id == good and weak_id == bad
    assert reg.load(bad).status == STATUS_CONFLICT
    assert reg.load(good).status == STATUS_ACTIVE


def test_disjoint_patterns_never_conflict(store):
    """الگوهای با قید متضاد مجموعهٔ تطبیق جدادارند - تناقض نیستند."""
    reg = _reg(store)
    good = reg.register(("a", "b", "c")).routine_id
    other = reg.register(("a", "b", "d")).routine_id   # عینیِ متفاوت در همان جایگاه
    for i in range(8):
        reg.record_outcome(good, success=True, context="g", episode_idx=i)
    for i in range(8):
        reg.record_outcome(other, success=False, context="g", episode_idx=i)
    assert reg.detect_contradictory() == []


def test_rollback_restores_definition_and_stats(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id           # نسخهٔ ۱: نمونهٔ (a,b)
    for i in range(5):
        reg.record_outcome(rid, success=True, context="c", episode_idx=i)
    # نسخهٔ ۲: همان الگو، نمونهٔ عینی تازه (تعریفِ نسخه‌دارِ همان روتین)
    rec2 = reg.register(("a", "x"), ("a", "b"))
    assert rec2.version == 2 and rec2.sequence == ("a", "x")
    for i in range(9):
        reg.record_outcome(rid, success=False, context="c", episode_idx=5 + i)
    bad = reg.load(rid)
    assert bad.failures == 9
    assert reg.rollback(rid, to_version=1) is True
    back = reg.load(rid)
    assert back.sequence == ("a", "b")                  # تعریف نسخهٔ ۱ بازگشت
    assert back.failures == 0                            # آمارِ همان لحظه
    assert any("rollback" in h["action"] for h in back.history)
    # تاریخچهٔ نتایج پاک نمی‌شود - راستی‌آزماییِ گذشته قابل‌مطالعه می‌ماند
    assert len(back.outcome_log) == 14


def test_rollback_unknown_version_returns_false(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id
    assert reg.rollback(rid, to_version=99) is False
    assert reg.rollback("missing", to_version=1) is False


# ---------------------------------------------------------------------------
# انتخاب زمینه‌آگاه - امتناع با شواهد ناکافی
# ---------------------------------------------------------------------------

def test_selector_abstains_without_validated_evidence(store):
    reg = _reg(store)
    reg.register(("a", "b"), ("a", "b"), contexts={"ctx": 50})
    res = RoutineSelector().select(reg, context="ctx")
    assert res.routine_id is None
    assert res.reason.startswith("abstained")


def test_selector_picks_highest_confidence(store):
    reg = _reg(store)
    rid_a = reg.register(("a", "b")).routine_id
    rid_b = reg.register(("c", "d")).routine_id
    for i in range(8):
        reg.record_outcome(rid_a, success=True, context="ctx", episode_idx=i)
    for i in range(4):                       # نیمه‌موفق
        reg.record_outcome(rid_b, success=(i < 2), context="ctx", episode_idx=i)
    res = RoutineSelector().select(reg, context="ctx")
    assert res.routine_id == rid_a
    assert res.reason == "selected"
    assert res.components["confidence"] > res.components["evidence"] - 1.0


def test_selector_context_fit_matters_and_few_shot_adapts(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id
    for i in range(8):
        reg.record_outcome(rid, success=True, context="home", episode_idx=i)
    sel = RoutineSelector()
    home = sel.select(reg, context="home")
    away = sel.select(reg, context="elsewhere")
    assert home.score > away.score           # تناسب زمینه کمتر => امتیاز کمتر
    # صفر-شات در زمینهٔ بدون شاهد: امتناعِ صادقانه (نه تحمیلِ روتین بی‌ازماایش)
    assert away.routine_id is None
    # few-shot: پس از چند نتیجهٔ راستی‌آزمایی‌شده در زمینهٔ تازه، انتخاب می‌شود
    for i in range(4):
        reg.record_outcome(rid, success=True, context="elsewhere",
                           episode_idx=8 + i)
    away2 = sel.select(reg, context="elsewhere")
    assert away2.routine_id == rid


def test_selector_abstains_when_score_below_threshold(store):
    reg = _reg(store)
    rid = reg.register(("a", "b")).routine_id
    reg.record_outcome(rid, success=True, context="ctx", episode_idx=0)
    reg.record_outcome(rid, success=False, context="ctx", episode_idx=1)
    reg.record_outcome(rid, success=False, context="ctx", episode_idx=2)
    res = RoutineSelector(min_score=0.25).select(reg, context="ctx")
    assert res.routine_id is None
    assert "below_score" in res.reason


# ---------------------------------------------------------------------------
# اجرای کنترل‌شده روی GridWorld واقعی
# ---------------------------------------------------------------------------

def _open_env() -> GridWorld:
    return GridWorld(GridWorldConfig(wall_layout="open"), seed=20260314)


def test_precondition_ok_rejects_wall(store):
    env = GridWorld(GridWorldConfig(wall_layout="classic"), seed=1)
    ex = RoutineExecutor(_reg(store), RoutineSelector())
    s0 = env.reset()
    # در (0,0) سلول (1,5)... دیوار کلاسیک سطر ۲: حرکت down از (0,4) به دیوار می‌خورد
    s_wall = env._to_rc.index((0, 4)) if hasattr(env._to_rc, "index") else None
    # از وضعیت (0,0): up مرز است => رد
    assert ex.precondition_ok(env, s0, "up") is False
    assert ex.precondition_ok(env, s0, "right") is True


def test_execute_completes_sequence_and_learns(store):
    env = _open_env()
    store_ = store
    reg = _reg(store_)
    rec = reg.register(("right", "right", "down", "down"),
                       ("right", "right", "down", "down"))
    agent = QLearningAgent(env.n_states, 4, seed=7)
    ex = RoutineExecutor(reg, RoutineSelector())
    agent.start_episode()
    s0 = env.reset()
    rep, s_end, total, done = ex.execute(env, agent, s0, rec)
    assert rep.completed and rep.aborted_at is None
    assert rep.actions_taken == 4
    assert rep.bumps == 0
    assert rep.expected_success == 0.0       # بدون شاهد، اطمینان صفر - صادقانه
    agent.end_episode()


def test_execute_aborts_on_wall_with_safe_fallback(store):
    env = GridWorld(GridWorldConfig(wall_layout="classic"), seed=3)
    reg = _reg(store)
    # دنباله‌ای که گام دومش به دیوار می‌خورد (از (0,0): down به (1,0) آزاد،
    # اما در گام دوم down به (2,0) آزاد است؛ (2,1) دیوار است => right در (1,0) آزاد؛
    # برای لغو قطعی: از (0,0) مستقیم up = مرز)
    rec = reg.register(("up", "right"), ("up", "right"))
    agent = QLearningAgent(env.n_states, 4, seed=11)
    ex = RoutineExecutor(reg, RoutineSelector())
    agent.start_episode()
    s0 = env.reset()
    rep, s_end, total, done = ex.execute(env, agent, s0, rec)
    assert rep.aborted_at == 0
    assert rep.fallback_used is True
    assert rep.actions_taken == 0
    agent.end_episode()


def test_continue_with_policy_finishes_episode(store):
    env = _open_env()
    reg = _reg(store)
    rec = reg.register(("right", "down"), ("right", "down"))
    agent = QLearningAgent(env.n_states, 4, seed=5, epsilon_start=0.3)
    ex = RoutineExecutor(reg, RoutineSelector())
    agent.start_episode()
    s0 = env.reset()
    rep, s_end, total, done = ex.execute(env, agent, s0, rec)
    assert rep.completed
    t2, done2, succ2 = ex.continue_with_policy(env, agent, s_end, rep)
    assert done2 is True
    agent.end_episode()


def test_symbol_map_roundtrip():
    assert len(SYMBOL_TO_ACTION) == 4
    assert SYMBOL_TO_ACTION["up"] == 0 and SYMBOL_TO_ACTION["right"] == 3


def test_execution_error_class_exists():
    assert issubclass(RoutineExecutionError, RuntimeError)


# ---------------------------------------------------------------------------
# مدیریت تطبیقی
# ---------------------------------------------------------------------------

def test_manager_after_episode_updates_registry(store):
    reg = _reg(store)
    mgr = AdaptiveRoutineManager(reg)
    rid = reg.register(("a", "b")).routine_id
    for ep in range(5):
        mgr.after_episode(routine_id=rid, success=True, context="ctx",
                          episode_idx=ep, reward=0.5)
    rec = reg.load(rid)
    assert rec.occurrences == 5 and rec.last_used_episode == 4
    assert rec.expected_reward == pytest.approx(0.5)


def test_manager_cycle_reports_outdated_and_conflicts(store):
    reg = _reg(store)
    mgr = AdaptiveRoutineManager(reg)
    a = reg.register(("a", "b", "c")).routine_id
    b = reg.register(("a", "b", "d"), ("a", "b", "*")).routine_id
    for i in range(8):
        mgr.after_episode(routine_id=a, success=True, context="g", episode_idx=i)
    for i in range(8, 16):
        mgr.after_episode(routine_id=b, success=False, context="g", episode_idx=i)
    report = mgr.cycle(current_episode=100, staleness_gap=200)
    assert len(report["conflicts"]) == 1
    assert isinstance(report["outdated"], list)


def test_routine_record_roundtrip_through_dict(store):
    rec = RoutineRecord(
        routine_id="R(x|*)", sequence=("x", "y"), wildcard=("x", None),
        contexts={"c": 2}, occurrences=3, successes=2, failures=1,
        dependencies=["R(p)"], provenance={"k": "v"})
    rec2 = RoutineRecord.from_dict(rec.to_dict())
    assert rec2.wildcard == ("x", None)
    assert rec2.dependencies == ["R(p)"]
    assert rec2.confidence() == pytest.approx(rec.confidence())
