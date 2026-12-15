"""TEK01.5.1 — آزمون‌های سازوکارهای تصمیم شناختی (فاز ۱).

هر آزمون اثر علّی یک سازوکار را جدا از بقیه ثابت می‌کند + پین سازگاری legacy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.decision import (CognitiveDecisionConfig,
                                      CognitiveDecisionPolicy)
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import (RoutineRegistry,
                                                RoutineSelector)
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory


def make_parts(seed: int = 5):
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="t")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    return store, env, agent, working, episodic, assoc, semantic, metacog, reg


def make_decision(parts, cfg=None, registry="default"):
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    return CognitiveDecisionPolicy(
        cfg=cfg, working=working, episodic=episodic, store=store,
        associations=assoc, semantic=semantic, metacog=metacog,
        registry=reg if registry == "default" else registry)


# ---------------------------------------------------------------------------
# سازوکار ۱: نگهبان تکرار حافظهٔ کاری (wm_guard)
# ---------------------------------------------------------------------------

def test_wm_guard_records_bump_and_excludes_within_episode():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts)
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   store=store, decision=dec)
    # یک گام مصنوعی: برخورد واقعی در وضعیت فعلی ایجاد و ثبت می‌شود
    s = env.reset()
    a = 0  # up از (0,0) برخورد با مرز است
    ctx = type(loop.stages[0]).__mro__  # noqa: F841 (فقط اطمینان از import)
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    c = CycleContext(env=env, agent=agent, state=s, episode_idx=7, step_idx=0)
    c.action = a
    c.step_result = env.step(a)
    dec.record_bump(c)
    items = [it.content for it in working.items()]
    bumps = [it for it in items if it.get("kind") == "bump"]
    assert bumps and bumps[0]["state"] == s and bumps[0]["action"] == a
    excluded = dec._wm_excluded(c)
    assert a in excluded
    # اپیزود دیگر: همان وضعیت ممنوع نیست (فیلتر هم-اپیزود)
    c_other_ep = CycleContext(env=env, agent=agent, state=s, episode_idx=8,
                              step_idx=0)
    assert a not in dec._wm_excluded(c_other_ep)


def test_agent_act_exclude_never_returns_banned():
    agent = QLearningAgent(9, 4, seed=3)
    for _ in range(200):
        got = agent.act(0, greedy=False, exclude={1, 2})
        assert got in (0, 3)
    agent.Q[4] = [0.5, 1.0, 0.7, 0.2]
    assert agent.act(4, greedy=True, exclude={1}) in (0, 2, 3)
    assert agent.act(4, greedy=True) == 1            # بدون exclude: همان legacy
    # جریان RNG با exclude=None باید عین legacy باشد
    a1 = QLearningAgent(9, 4, seed=3)
    a2 = QLearningAgent(9, 4, seed=3)
    seq1 = [a1.act(0) for _ in range(30)]
    seq2 = [a2.act(0, exclude=None) for _ in range(30)]
    assert seq1 == seq2


# ---------------------------------------------------------------------------
# سازوکار ۲: اجرای واقعی راهبردهای برنامه (plan_execution)
# ---------------------------------------------------------------------------

def test_policy_plan_step_followed_and_blocked_step_falls_back():
    parts = make_parts(seed=9)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, assoc_prior=False, fact_guidance=False))
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    from teka_brain.core.planning import Plan, PlanCandidate
    s = env.reset()
    cand = PlanCandidate(strategy="policy", steps=["down", "down"],
                         expected_success=0.9, expected_steps=2)
    plan = Plan(chosen=cand, alternatives=[], subgoals=[])
    c = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=0)
    c.plan = plan
    a, tr = dec.decide(c)
    assert tr.source == "plan_policy_step" and a == 1      # down
    # گام برنامه به دیوار می‌خورد => بازگشت امن به سیاست (نه اجرای کورکورانه)
    plan.chosen.steps = ["up", "down"]                      # up از (0,0) ممنوع
    c2 = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=0)
    c2.plan = plan
    a2, tr2 = dec.decide(c2)
    assert tr2.source in ("policy_fallback", "wm_guard_active")


def test_explore_strategy_is_uniform_not_epsilon_greedy():
    parts = make_parts(seed=13)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    agent.Q[env._to_idx(env.start)] = [10.0, -5.0, -5.0, -5.0]  # حریص: up (برخورد)
    agent.epsilon = 0.0                                          # سیاست کاملاً حریص
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, assoc_prior=False, fact_guidance=False))
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    from teka_brain.core.planning import Plan, PlanCandidate
    s = env.reset()
    plan = Plan(chosen=PlanCandidate(strategy="explore", steps=[],
                                     expected_success=0.1, expected_steps=0),
                alternatives=[], subgoals=[])
    acts = set()
    for k in range(60):
        c = CycleContext(env=env, agent=agent, state=s, episode_idx=0,
                         step_idx=k)
        c.plan = plan
        a, tr = dec.decide(c)
        assert tr.source == "plan_explore"
        acts.add(a)
    assert acts != {0}   # حریصِ سیاست فقط up می‌داد؛ explore واقعی متنوع است


# ---------------------------------------------------------------------------
# سازوکار ۳: پیشین تداعی زیر سیاست سرد (assoc_prior)
# ---------------------------------------------------------------------------

def test_assoc_prior_fires_only_on_cold_q_and_uses_correct_key():
    parts = make_parts(seed=21)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, fact_guidance=False))
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    ctx_name = "gridworld:classic"
    # تجربه‌های واقعی در وضعیت هدف با کلید درست + یال تداعی
    s_target = env._to_idx((0, 1))
    e1, _ = episodic.add_transition(s_target, 1, -0.04, s_target + env.cols,
                                    False, context=ctx_name)
    e2, _ = episodic.add_transition(s_target + env.cols, 1, 1.0,
                                    s_target + env.cols, True, context=ctx_name)
    assoc.associate_co_occurrence([e1, e2])
    from teka_brain.core.planning import Plan, PlanCandidate
    plan = Plan(chosen=PlanCandidate(strategy="explore", steps=[],
                                     expected_success=0.1, expected_steps=0),
                alternatives=[], subgoals=[])   # عمداً explore تا به مرحلهٔ ۴ نرسیم؟
    # خیر: explore زودتر برمی‌گردد؛ برای رسیدن به fallback از no_plan استفاده می‌کنیم
    c = CycleContext(env=env, agent=agent, state=s_target, episode_idx=0,
                     step_idx=0, context_name=ctx_name)
    c.plan = None
    a, tr = dec.decide(c)
    assert tr.source == "assoc_prior"          # Q سرد است => حافظه راهنمایی می‌کند
    assert tr.details.get("retrieved", 0) >= 1  # کلید درست => گراف واقعاً بازیابی شد
    # Q گرم: دیگر راهنمایی نمی‌کند
    agent.Q[s_target] = [0.1, 0.9, 0.0, 0.0]
    c2 = CycleContext(env=env, agent=agent, state=s_target, episode_idx=1,
                      step_idx=0, context_name=ctx_name)
    c2.plan = None
    a2, tr2 = dec.decide(c2)
    assert tr2.source == "policy_fallback"


# ---------------------------------------------------------------------------
# سازوکار ۴: راهنمای دانش تجمیع‌شده (fact_guidance) با محدودهٔ زمینه
# ---------------------------------------------------------------------------

def test_fact_reward_guides_cold_policy_and_respects_context():
    parts = make_parts(seed=33)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False))
    ctx_name = "gridworld:classic"
    s_target = env._to_idx((0, 1))
    semantic.assert_fact(f"state:{s_target}", "action:1@ctx:" + ctx_name,
                         "outcome:reward", 0.9, ["ev1"], origin="internal",
                         validation_status="verified")
    semantic.assert_fact(f"state:{s_target}", "action:1@ctx:gridworld:shifted",
                         "outcome:failure(p=0.80)", 0.95, ["ev2"],
                         origin="internal", validation_status="verified")
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    c = CycleContext(env=env, agent=agent, state=s_target, episode_idx=0,
                     step_idx=0, context_name=ctx_name)
    c.plan = None
    a, tr = dec.decide(c)
    assert tr.source == "fact_reward" and a == 1   # واقعیت زمینهٔ جاری راهنماست
    # واقعیت زمینهٔ دیگر در همان وضعیت اعمال نمی‌شود (بدون انتقال نادرست)
    semantic.query  # noqa: B018
    facts = semantic.facts_for_state(s_target)
    assert len(facts) == 2                          # هر دو واقعیت ذخیره‌اند؛
    # ولی پرسش تصمیم فقط زمینهٔ جاری را می‌بیند:
    seen = dec._state_facts(c)
    assert len(seen) == 1 and seen[0]["action"] == 1


def test_fact_avoid_blocks_planned_step_with_verified_failure():
    parts = make_parts(seed=41)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(wm_guard=False))
    ctx_name = "gridworld:classic"
    s = env.reset()
    semantic.assert_fact(f"state:{s}", "action:1@ctx:" + ctx_name,
                         "outcome:failure(p=0.85)", 0.9, ["ev"],
                         origin="internal", validation_status="verified")
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    from teka_brain.core.planning import Plan, PlanCandidate
    plan = Plan(chosen=PlanCandidate(strategy="policy", steps=["down", "right"],
                                     expected_success=0.9, expected_steps=2),
                alternatives=[], subgoals=[])
    c = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=0,
                     context_name=ctx_name)
    c.plan = plan
    a, tr = dec.decide(c)
    assert tr.source == "fact_avoid" and a != 1     # گام برنامه با خطر آموخته عوض شد


# ---------------------------------------------------------------------------
# سازوکار ۵: معناشناسی اصلاح‌شدهٔ نتیجهٔ روتین (قرارداد E15)
# ---------------------------------------------------------------------------

def test_routine_outcome_semantics_delivered_failed_neutral():
    parts = make_parts(seed=7)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    r = reg.register(("down", "down"), provenance={"source": "t"})
    rid = r.routine_id
    dec = make_decision(parts, registry=reg)
    n0 = reg.load(rid).occurrences
    # delivered: کامل + موفق => success
    dec.begin_episode()
    dec.note_routine_step(None, rid, 2, True)
    dec.note_routine_step(None, rid, 2, True)
    rec = dec.after_episode(episode_idx=1, context="gridworld:classic",
                            episode_success=True, episode_return=1.0)
    assert rec["routine"]["semantics"] == "success"
    # precondition-broken => failure
    dec.begin_episode()
    dec.note_routine_step(None, rid, 2, True)
    dec.note_routine_step(None, rid, 2, False)
    rec = dec.after_episode(episode_idx=2, context="gridworld:classic",
                            episode_success=False, episode_return=-8.0)
    assert rec["routine"]["semantics"] == "failure"
    # completed ولی اپیزود ناکام => خنثی (نه موفقیت نه شکست) — هستهٔ اصلاح E15
    dec.begin_episode()
    dec.note_routine_step(None, rid, 2, True)
    dec.note_routine_step(None, rid, 2, True)
    rec = dec.after_episode(episode_idx=3, context="gridworld:classic",
                            episode_success=False, episode_return=-8.0)
    assert rec["routine"]["semantics"] == "neutral_completed_but_episode_failed"
    after = reg.load(rid)
    assert after.occurrences == n0 + 2               # فقط success+failure ثبت شد
    assert after.successes == 1 and after.failures == 1


def test_routine_confidence_grows_from_real_in_loop_outcomes():
    parts = make_parts(seed=11)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    ctx = "gridworld:classic"
    r = reg.register(("down", "down", "down", "right", "right"),
                     provenance={"source": "t"})
    for k in range(3):
        reg.record_outcome(r.routine_id, success=True, context=ctx,
                           episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1))
    cons = Consolidator(store)
    dec = make_decision(parts, registry=reg)
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   associations=assoc, semantic=semantic,
                                   executor=executor, planner=planner,
                                   consolidate_fn=cons.consolidate_once,
                                   store=store, decision=dec)
    for _ in range(12):
        loop.run_episode()
    rec = reg.load(r.routine_id)
    assert rec.occurrences >= 3                       # نتایج واقعی درون‌حلقه‌ای ثبت شد
    assert rec.usage_contexts.get(ctx, 0) >= 1        # با زمینهٔ واقعی حلقه


# ---------------------------------------------------------------------------
# سازوکار ۶: فرمان فراشنویت (meta_steering)
# ---------------------------------------------------------------------------

def test_meta_steering_shifts_candidate_ranking():
    parts = make_parts(seed=17)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    # explore واقعاً موفق بوده؛ policy ضعیف
    for _ in range(8):
        metacog.record_strategy_outcome("explore", True)
        metacog.record_strategy_outcome("policy", False)
    planner = LightweightPlanner(metacog=metacog)
    s = env.reset()
    plan = planner.generate(env, agent, s, "gridworld:classic")
    # policy حریص روی Q سرد بلافاصله بلوکه می‌شود؛ نرخ موفقیت explore بالا
    # امیدش را بالا می‌برد — اما کاندیدای policy بدون گام اصلاً کاندید نیست؛
    # در این حالت انتظار: explore انتخاب شود (شواهد فراشنویتی واقعی)
    assert plan.chosen.strategy == "explore"
    assert "meta_rate" in plan.chosen.evidence
    # بدون metacog: همان ورودی، انتخاب بدون تعدیل (legacy)
    planner2 = LightweightPlanner()
    plan2 = planner2.generate(env, agent, s, "gridworld:classic")
    assert "meta_rate" not in plan2.chosen.evidence


def test_loop_records_strategy_outcomes_for_metacognition():
    parts = make_parts(seed=19)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, assoc_prior=False, fact_guidance=False))
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   store=store, decision=dec)
    for _ in range(10):
        loop.run_episode()
    eff = metacog.strategy_effectiveness()
    assert eff and sum(v["n"] for v in eff.values()) == 10


# ---------------------------------------------------------------------------
# پین سازگاری legacy (قرارداد بازتولیدپذیری TEK01.5)
# ---------------------------------------------------------------------------

def test_legacy_trajectory_pin_unchanged():
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(11, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(11, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    loop = IntegratedCognitiveLoop(env, agent, working=WorkingMemory(),
                                   episodic=EpisodicMemory(store, tag="pin"),
                                   metacog=ExtendedMetacognition(store),
                                   store=store)
    rets = [round(loop.run_episode()["return"], 4) for _ in range(6)]
    assert rets == [-8.0, -5.16, -8.0, -8.0, -8.0, -8.0]


def test_decision_mode_deterministic_same_seed():
    def run_once():
        parts = make_parts(seed=29)
        store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
        dec = make_decision(parts)
        loop = IntegratedCognitiveLoop(env, agent, working=working,
                                       episodic=episodic, metacog=metacog,
                                       associations=assoc, semantic=semantic,
                                       store=store, decision=dec)
        return [round(loop.run_episode()["return"], 6) for _ in range(15)]
    assert run_once() == run_once()


def test_plan_evidence_gate_blocks_weak_plans():
    parts = make_parts(seed=23)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_decision(parts, CognitiveDecisionConfig(
        wm_guard=False, assoc_prior=False, fact_guidance=False,
        plan_min_evidence=0.5))
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    from teka_brain.core.planning import Plan, PlanCandidate
    s = env.reset()
    weak = Plan(chosen=PlanCandidate(strategy="policy", steps=["down", "down"],
                                     expected_success=0.3, expected_steps=2),
                alternatives=[], subgoals=[])
    c = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=0)
    c.plan = weak
    a, tr = dec.decide(c)
    assert tr.source in ("policy_fallback", "wm_guard_active")  # دروازه بست
    strong = Plan(chosen=PlanCandidate(strategy="policy", steps=["down", "down"],
                                       expected_success=0.8, expected_steps=2),
                  alternatives=[], subgoals=[])
    c2 = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=0)
    c2.plan = strong
    a2, tr2 = dec.decide(c2)
    assert tr2.source == "plan_policy_step" and a2 == 1   # دروازه باز
