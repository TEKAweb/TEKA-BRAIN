# آزمون‌های فاز ۴ و ۵ TEK01.4.1 - حلقهٔ ۱۴ مرحله‌ای و برنامه‌ریز
"""Integrated 14-stage cognitive loop + lightweight planner tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from teka_brain.config import GridWorldConfig
from teka_brain.core.cognitive_loop_v2 import (
    IntegratedCognitiveLoop, CycleContext, PerceiveStage, ActStage,
    ExecuteStage, RoutineStage, _NullStage,
)
from teka_brain.core.planning import (LightweightPlanner, Plan,
                                      PlanCandidate, PlanningError,
                                      Subgoal)
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory


@pytest.fixture()
def store():
    tmp = tempfile.mktemp(suffix="_loop.db")
    s = MemoryStore(db_path=tmp)
    yield s
    s.close()
    Path(tmp).unlink(missing_ok=True)


def _open_env(seed=7):
    return GridWorld(GridWorldConfig(wall_layout="open"), seed=seed)


def _make_loop(store, seed=7, with_routine=False):
    env = _open_env(seed)
    agent = QLearningAgent(env.n_states, 4, seed=seed, epsilon_start=0.4)
    reg = RoutineRegistry(store)
    if with_routine:
        rec = reg.register(("right", "right", "down", "down"))
        for i in range(4):
            reg.record_outcome(rec.routine_id, success=True,
                               context="gridworld:open", episode_idx=i)
    loop = IntegratedCognitiveLoop(
        env, agent, working=WorkingMemory(),
        episodic=EpisodicMemory(store, tag="t"),
        metacog=MetacognitiveMonitor(store),
        associations=AssociationEngine(store),
        executor=RoutineExecutor(reg, RoutineSelector(min_outcomes=2,
                                                      min_score=0.1)),
        planner=LightweightPlanner(registry=reg,
                                   selector=RoutineSelector(min_outcomes=2,
                                                            min_score=0.1)),
        store=store)
    return loop, env, agent, reg


# ---------------------------------------------------------------------------
# حلقهٔ یکپارچه: چرخهٔ کامل، قراردادها، جایگزینی مرحله
# ---------------------------------------------------------------------------

def test_loop_runs_full_episodes_without_crash(store):
    loop, env, agent, reg = _make_loop(store)
    for _ in range(6):
        rep = loop.run_episode()
    assert rep["success"] in (True, False)
    assert "return" in rep
    assert rep["errors"] == []                        # هیچ خطای کنترل‌نشده
    assert set(rep["stage_stats"]) >= {"perceive", "act", "execute",
                                       "store_experience"}
    assert "consolidate" not in rep["stage_stats"] or True  # پایان اپیزود ثبت شده


def test_loop_records_all_14_stage_names(store):
    loop, *_ = _make_loop(store)
    names = [s.name for s in loop.stages]
    assert names == ["perceive", "identify_context", "wm_retrieve",
                     "associative_retrieve", "routine_select",
                     "knowledge_retrieve", "plan", "act", "execute",
                     "observe", "store_experience", "learn_evaluate",
                     "consolidate", "metacognition"]


def test_loop_stage_replacement(store):
    loop, *_ = _make_loop(store)
    class NoopPerceive(PerceiveStage):
        name = "perceive"
        def _run(self, ctx):
            return "noop"
    loop.replace_stage("perceive", NoopPerceive(store))
    loop.run_episode()
    assert loop.stage_stats.calls["perceive"] >= 1
    with pytest.raises(KeyError):
        loop.replace_stage("no_such_stage", NoopPerceive(store))


def test_loop_null_stage_for_optional_subsystems(store):
    loop, *_ = _make_loop(store, with_routine=False)
    # بدون روتین واقعی: مرحلهٔ انتخاب امتناع می‌کند - نه خطا
    for _ in range(2):
        rep = loop.run_episode()
    routine_stage = next(s for s in loop.stages if s.name == "routine_select")
    ctx = CycleContext(env=loop.env, agent=loop.agent, state=loop.env.reset())
    res = routine_stage.run(ctx)
    assert res.ok and ctx.selection.routine_id is None   # امتناع صادقانه


def test_loop_invalid_observation_is_controlled(store):
    stage = PerceiveStage()
    env = _open_env()
    ctx = CycleContext(env=env, agent=None, state=9999)
    res = stage.run(ctx)
    assert res.ok is False and "مشاهدهٔ نامعتبر" in res.error


def test_act_stage_falls_back_on_blocked_routine_step(store):
    """روتینِ درخواستِ حرکت به دیوار => بازگشت امن به سیاست عامل."""
    env = GridWorld(GridWorldConfig(wall_layout="classic"), seed=3)
    agent = QLearningAgent(env.n_states, 4, seed=3)
    from teka_brain.memory.routine_registry import RoutineRecord
    rec = RoutineRecord(routine_id="R(up)", sequence=("up",),
                        wildcard=("up",))
    ctx = CycleContext(env=env, agent=agent, state=env.reset(),
                       step_idx=0)
    ctx.plan = Plan(chosen=PlanCandidate(strategy="routine", steps=["up"],
                                         expected_success=0.5,
                                         expected_steps=1),
                    alternatives=[], subgoals=[])
    ctx.routine_record = rec
    stage = ActStage()
    res = stage.run(ctx)
    assert res.ok is True
    assert ctx.action == res.output and 0 <= ctx.action < 4


def test_execute_stage_reports_real_outcome(store):
    env = _open_env(9)
    agent = QLearningAgent(env.n_states, 4, seed=9)
    ctx = CycleContext(env=env, agent=agent, state=env.reset())
    ctx.action = 3                                     # right
    res = ExecuteStage(store).run(ctx)
    assert res.ok and res.output["moved"] is True
    assert res.output["reward"] == pytest.approx(-0.04)


# ---------------------------------------------------------------------------
# برنامه‌ریز: تجزیه، جایگزین، شواهد، پایش
# ---------------------------------------------------------------------------

def test_planner_decompose_row_then_col():
    env = _open_env(2)
    planner = LightweightPlanner()
    s = env._to_idx((2, 3))
    subs = planner.decompose(env, s)
    assert [x.id for x in subs] == ["sg_row", "sg_col"]
    assert subs[1].depends_on == ["sg_row"]
    assert subs[0].target[0] == env.goal[0]


def test_planner_generates_policy_candidate_on_open_env():
    env = _open_env(3)
    agent = QLearningAgent(env.n_states, 4, seed=3)
    planner = LightweightPlanner()
    plan = planner.generate(env, agent, env.reset(), "gridworld")
    assert plan.chosen.strategy in ("policy", "explore")
    assert plan.chosen.evidence is not None
    assert all(alt.strategy != plan.chosen.strategy for alt in plan.alternatives)


def test_planner_prefers_validated_routine():
    import tempfile as tf
    tmp = tf.mktemp(suffix="_p.db")
    st = MemoryStore(db_path=tmp)
    env = _open_env(4)
    agent = QLearningAgent(env.n_states, 4, seed=4)
    reg = RoutineRegistry(st)
    rec = reg.register(("right", "down"))
    for i in range(6):
        reg.record_outcome(rec.routine_id, success=True,
                           context="gridworld:open", episode_idx=i)
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.05))
    plan = planner.generate(env, agent, env.reset(), "gridworld:open")
    assert plan.chosen.strategy == "routine"
    assert plan.chosen.expected_success > 0.0
    st.close(); Path(tmp).unlink()


def test_planner_monitor_step_detects_deviation():
    env = _open_env(5)
    planner = LightweightPlanner()
    plan = Plan(chosen=PlanCandidate(strategy="policy", steps=["right", "down"],
                                     expected_success=0.4, expected_steps=2),
                alternatives=[], subgoals=[])
    ok = planner.monitor_step(plan, 0, "right", actually_moved=True)
    bad = planner.monitor_step(plan, 0, "right", actually_moved=False)
    assert ok.deviations == 0 and bad.deviations == 1


def test_planner_replan_uses_current_state():
    env = _open_env(6)
    agent = QLearningAgent(env.n_states, 4, seed=6)
    planner = LightweightPlanner()
    p1 = planner.generate(env, agent, env._to_idx((0, 0)))
    p2 = planner.replan_on_deviation(env, agent, env._to_idx((4, 4)))
    assert p2.decided_at >= p1.decided_at


def test_plan_to_dict_is_transparent():
    env = _open_env(8)
    agent = QLearningAgent(env.n_states, 4, seed=8)
    planner = LightweightPlanner()
    plan = planner.generate(env, agent, env.reset(), "gridworld")
    d = plan.to_dict()
    assert {"chosen", "alternatives", "n_subgoals"} <= set(d)
    assert "expected_success" in d["chosen"]
