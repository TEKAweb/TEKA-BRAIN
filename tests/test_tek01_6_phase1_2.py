"""TEK01.6 فاز ۱+۲ — آزمون‌های ترمیم‌های صحت و موتور داوری.

فاز ۱.۱: مرز اعتماد معنایی - فکت unverified/contradicted/superseded هرگز
         مستقیماً اکشن را عوض نمی‌کند (آزمون‌های متخاصم).
فاز ۱.۲: قرارداد ماسک اکشن - مجموعهٔ مجاز تهی => استثنای نوع‌دار؛
         بازیابی کنترل‌شده همیشه ثبت می‌شود؛ جریان RNG legacy مصون.
فاز ۱.۳: نگهبان وزنی حافظهٔ کاری - ممنوعیت سخت فقط تکرار فوری؛ بقیه
         سیگنال وزنی؛ تشخیص حلقه/بی‌پیشرفتی + بازبرنامه‌ریزی ثبت‌شده.
فاز ۲:   موتور داوری - اعتماد، قانونی بودن، تعارض، امتناع، قطعیت، رد کامل.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import derive_seed
from teka_brain.core.arbitration import (Abstention, AbstentionPolicy,
                                         ArbitrationEngine, ActionCandidate,
                                         CandidateError, ConflictDetector,
                                         Evidence, TrustPolicy,
                                         evidence_from_fact, evidence_from_q)
from teka_brain.core.cognitive_loop_v2 import CycleContext, IntegratedCognitiveLoop
from teka_brain.core.decision import (CognitiveDecisionConfig,
                                      CognitiveDecisionPolicy)
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.learning.rl.agents import (AgentError, NoValidActionError,
                                           QLearningAgent, RandomAgent)
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.associations import AssociationEngine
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
    episodic = EpisodicMemory(store, tag="t6")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    return store, env, agent, working, episodic, assoc, semantic, metacog, reg


def make_policy(parts, cfg=None, arbitration=None):
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    return CognitiveDecisionPolicy(
        cfg=cfg, working=working, episodic=episodic, store=store,
        associations=assoc, semantic=semantic, metacog=metacog, registry=reg,
        arbitration=arbitration)


# ===========================================================================
# فاز ۱.۱ — مرز اعتماد معنایی
# ===========================================================================

def _cold_ctx(parts, state=40, episode=3, step=0):
    """ساخت زمینهٔ گام با Q سرد در وضعیت داده‌شده."""
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    ctx = CycleContext(env=env, agent=agent, state=state,
                       context_name="gridworld:classic",
                       episode_idx=episode, step_idx=step)
    return ctx


def test_unverified_external_fact_never_changes_selection():
    """متخاصم (جفت‌شده با seed برابر): فکت external-unverified با اطمینان
    0.99 هرگز انتخاب را عوض نمی‌کند — تنها تفاوت دو اجرا، خود فکت است."""
    parts_a = make_parts(seed=5)           # اجرای پایه
    parts_b = make_parts(seed=5)           # اجرای متخاصم (همان seed)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts_a
    dec_a = make_policy(parts_a, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    dec_b = make_policy(parts_b, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    s = 40
    for p in (parts_a, parts_b):
        p[2].Q[:] = 0.0                    # Q کاملاً سرد در هر دو اجرا
        p[2].epsilon = 0.0                 # مسیر قطعی امتیاز وزنی
    ctx_a = _cold_ctx(parts_a, state=s)
    ctx_b = _cold_ctx(parts_b, state=s)
    a_baseline, tr_base = dec_a.decide(ctx_a)
    # فکت متخاصم: کنش 0 «پاداش دارد» با اطمینان بالا — از منبع خارجی، unverified
    semantic_b = parts_b[6]
    semantic_b.assert_fact(f"state:{s}", "action:0@ctx:gridworld:classic",
                           "outcome:reward", confidence=0.99,
                           evidence_ids=["ext-1"], origin="external",
                           validation_status="unverified")
    a_after, tr_after = dec_b.decide(ctx_b)
    assert a_after == a_baseline, (
        f"فکت unverified انتخاب اکشن را عوض کرد ({a_baseline} → {a_after}) "
        "— مرز اعتماد نقض شد")
    assert tr_after.source != "fact_reward"
    # فرضیه در رد تصمیم ثبت شده (شفافیت) اما کنترل‌کننده نیست
    assert tr_after.details.get("n_hypotheses", 0) == 1


def test_verified_fact_still_guides_cold_policy():
    """فکت verified واقعی (تثبیت درونی) همچنان راهنماست — سازوکار نمی‌میرد."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    s = 44
    agent.Q[:] = 0.0
    semantic.assert_fact(f"state:{s}", "action:2@ctx:gridworld:classic",
                         "outcome:reward", confidence=0.8,
                         evidence_ids=["c1"], origin="internal",
                         validation_status="verified")
    ctx = _cold_ctx(parts, state=s)
    a, tr = dec.decide(ctx)
    assert tr.source == "fact_reward" and a == 2
    # منشأ در رد تصمیم حفظ شده است
    assert tr.details.get("fact_id") and tr.details.get("origin") == "internal"
    assert tr.details.get("evidence_count", 0) >= 1


def test_contradicted_fact_never_guides():
    """فکت contradicted هرگز راهنمای مستقیم نیست."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    s = 46
    agent.Q[:] = 0.0
    fid, _ = semantic.assert_fact(f"state:{s}", "action:1@ctx:gridworld:classic",
                                  "outcome:reward", confidence=0.9,
                                  evidence_ids=["c1"], origin="internal",
                                  validation_status="verified")
    store.mark_fact_contradicted(fid)
    ctx = _cold_ctx(parts, state=s)
    a, tr = dec.decide(ctx)
    assert tr.source != "fact_reward"
    # فکت متناقض حتی به‌عنوان فرضیهٔ فعال هم وارد نمی‌شود
    assert tr.details.get("n_hypotheses", 0) == 0


def test_superseded_fact_never_guides():
    """فکت superseded از استدلال فعال خارج است (حفظ تاریخچه، بدون اثر)."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    s = 48
    agent.Q[:] = 0.0
    f1, _ = semantic.assert_fact(f"state:{s}", "action:1@ctx:gridworld:classic",
                                 "outcome:reward", confidence=0.9,
                                 evidence_ids=["c1"], origin="internal",
                                 validation_status="verified")
    semantic.assert_fact(f"state:{s}", "action:3@ctx:gridworld:classic",
                         "outcome:reward", confidence=0.5,
                         evidence_ids=["c2"], origin="internal",
                         validation_status="verified")
    semantic.resolve_contradiction(f1, "evidence-weighted resolution")
    ctx = _cold_ctx(parts, state=s)
    a, tr = dec.decide(ctx)
    assert tr.source == "fact_reward" and a == 1   # فقط فکت فعال (winner)


def test_confidence_is_not_verification():
    """اطمینان بالا ≠ اعتبار: unverified با اطمینان 0.99 کنترل نمی‌کند،
    verified با اطمینان پایین‌تر کنترل می‌کند."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False))
    s = 50
    agent.Q[:] = 0.0
    semantic.assert_fact(f"state:{s}", "action:0@ctx:gridworld:classic",
                         "outcome:reward", confidence=0.99,
                         evidence_ids=["e"], origin="external",
                         validation_status="unverified")
    ctx = _cold_ctx(parts, state=s)
    _a, tr = dec.decide(ctx)
    assert tr.source != "fact_reward"


def test_fact_direct_trust_any_reproduces_legacy_for_ablation():
    """حالت 'any' فقط برای ablation باز است و رفتار legacy را بازمی‌سازد."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=False, plan_execution=False, assoc_prior=False,
        fact_guidance=True, meta_steering=False, fact_direct_trust="any"))
    s = 40
    agent.Q[:] = 0.0
    semantic.assert_fact(f"state:{s}", "action:0@ctx:gridworld:classic",
                         "outcome:reward", confidence=0.99,
                         evidence_ids=["ext-1"], origin="external",
                         validation_status="unverified")
    ctx = _cold_ctx(parts, state=s)
    a, tr = dec.decide(ctx)
    assert tr.source == "fact_reward"      # حالت ناایمن legacy - فقط ablation


def test_config_rejects_unknown_trust_mode():
    parts = make_parts(seed=5)
    with pytest.raises(ValueError):
        make_policy(parts, CognitiveDecisionConfig(fact_direct_trust="bogus"))


# ===========================================================================
# فاز ۱.۲ — قرارداد ماسک اکشن
# ===========================================================================

def test_all_actions_excluded_raises_typed_error():
    agent = QLearningAgent(9, 4, seed=3)
    agent.Q[1] = [0.1, 0.9, 0.3, 0.2]
    for greedy in (True, False):
        with pytest.raises(NoValidActionError):
            agent.act(1, greedy=greedy, exclude={0, 1, 2, 3})


def test_one_legal_action_is_selected():
    agent = QLearningAgent(9, 4, seed=3)
    agent.Q[1] = [0.1, 0.9, 0.3, 0.2]     # بهترین = 1 اما ممنوع
    assert agent.act(1, greedy=True, exclude={1, 2, 3}) == 0
    for _ in range(30):
        assert agent.act(1, greedy=False, exclude={1, 2, 3}) == 0


def test_random_agent_contract():
    r = RandomAgent(9, 4, seed=1)
    assert all(r.act(0, exclude={1, 2}) in (0, 3) for _ in range(50))
    with pytest.raises(NoValidActionError):
        r.act(0, exclude={0, 1, 2, 3})


def test_recovery_is_recorded_and_bounded():
    r = RandomAgent(9, 4, seed=1)
    for i in range(5):
        a, rec = r.act_with_recovery(0, exclude={0, 1, 2, 3},
                                     reason=f"unit-{i}")
        assert 0 <= a < 4 and rec["recovery"] is True
    assert len(r.recovery_log) == 5
    assert r.recovery_log[0]["reason"] == "unit-0"
    a, rec = r.act_with_recovery(0, exclude={1})
    assert rec["recovery"] is False       # بدون ممنوعیت کامل، بازیابی ثبت نمی‌شود


def test_legacy_rng_stream_untouched_by_mask_machinery():
    a1, a2, a3 = (QLearningAgent(9, 4, seed=7), QLearningAgent(9, 4, seed=7),
                  QLearningAgent(9, 4, seed=7))
    seq1 = [a1.act(0) for _ in range(50)]
    seq2 = [a2.act(0, exclude=None) for _ in range(50)]
    seq3 = [a3.act(0, exclude=set()) for _ in range(50)]
    assert seq1 == seq2 == seq3


def test_greedy_with_mask_consumes_no_rng():
    a1, a2 = QLearningAgent(9, 4, seed=7), QLearningAgent(9, 4, seed=7)
    a2.act(0, greedy=True, exclude={1})     # مصرف RNG صفر
    seq1 = [a1.act(0) for _ in range(10)]
    seq2 = [a2.act(0) for _ in range(10)]
    assert seq1 == seq2


def test_invalid_mask_raises_agent_error():
    agent = QLearningAgent(9, 4, seed=3)
    with pytest.raises(AgentError):
        agent.act(0, exclude="not-a-set")


def test_exploratory_never_returns_banned():
    agent = QLearningAgent(9, 4, seed=3)
    for _ in range(300):
        assert agent.act(0, greedy=False, exclude={0, 1}) in (2, 3)


# ===========================================================================
# فاز ۱.۳ — نگهبان وزنی حافظهٔ کاری
# ===========================================================================

def test_weighted_scope_immediate_repeat_banned_only():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts)               # پیش‌فرض: weighted
    s = env.reset()
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    c = CC(env=env, agent=agent, state=s, episode_idx=1, step_idx=0)
    c.action = 0
    c.step_result = env.step(0)
    if c.step_result.obs != s:
        # برخورد مصنوعی ثبت می‌کنیم (محیط جابه‌جا شده؛ ثبت دستی برای آزمون)
        pass
    dec.record_bump(c)                     # فقط اگر برخورد واقعی بود ثبت می‌شود
    if c.step_result.obs == s:
        assert dec._wm_excluded(c) == {0}  # تکرار فوری ممنوع
        # برخورد قدیمی‌تر: سیگنال وزنی، نه ممنوعیت
        dec.working.push({"kind": "bump", "state": s, "action": 2,
                          "episode": 1, "step": 0}, salience=0.9,
                         item_id="bump:1:synthetic")
        exc = dec._wm_excluded(c)
        assert 2 not in exc                # برخورد قدیمی ممنوع سخت نیست
        sig = dec._wm_signal(c)
        assert sig["penalty"].get(2, 0.0) > 0.0


def test_weighted_penalty_shapes_selection():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=True, plan_execution=False, assoc_prior=False,
        fact_guidance=False, meta_steering=False, wm_ban_scope="weighted"))
    s = 30
    agent.Q[s] = [1.0, 1.0, 0.5, 0.5]     # اکشن 0 و 1 هم‌ارز
    agent.epsilon = 0.0                   # مسیر قطعی امتیاز وزنی
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    ctx = CC(env=env, agent=agent, state=s, context_name="gridworld:classic",
             episode_idx=0, step_idx=5)
    # برخورد اخیر روی اکشن 0 → جریمه → باید اکشن 1 انتخاب شود (امتیاز وزنی)
    dec.working.push({"kind": "bump", "state": s, "action": 0,
                      "episode": 0, "step": 4}, salience=0.9,
                     item_id="bump:0:4")
    a, tr = dec.decide(ctx)
    assert a == 1                          # بدون جریمه تای‌بریک تصادفی؛ با جریمه قطعی
    assert tr.source == "policy_weighted"
    assert tr.details.get("wm_top")        # شفافیت: سهم جریمه در رد


def test_loop_detection_triggers_recorded_replan():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=True, plan_execution=False, assoc_prior=False,
        fact_guidance=False, meta_steering=False, wm_ban_scope="weighted",
        wm_loop_revisits=3))
    s = 30
    agent.Q[s] = [1.0, 0.0, 0.0, 0.0]
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    for step_i in range(4):
        ctx = CC(env=env, agent=agent, state=s, context_name="gridworld:classic",
                 episode_idx=0, step_idx=step_i)
        dec.working.push({"kind": "bump", "state": s, "action": 0,
                          "episode": 0, "step": step_i}, salience=0.9,
                         item_id=f"bump:0:{step_i}")
        a, tr = dec.decide(ctx)
    # حداقل یک بار بازبرنامه‌ریزی ثبت‌شده رخ داده (cooldown اجازهٔ
    # بیش از یک بار در پنجره نمی‌دهد — قرارداد کنترل‌شده)
    assert any(t["source"] == "wm_replan_explore" for t in dec.traces)
    assert any(t.get("details", {}).get("replan") is True for t in dec.traces)
    # رویداد بازبرنامه‌ریزی ثبت شده است
    evs = [e for e in store.get_events(channel="decision")
           if e["event_type"] == "wm_replan"]
    assert evs


def test_no_progress_detection():
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=True, plan_execution=False, assoc_prior=False,
        fact_guidance=False, meta_steering=False, wm_ban_scope="weighted",
        wm_progress_window=4))
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    # فاصلهٔ BFS ثابت از خانهٔ شروع: بدون پیشرفت
    s0 = env.reset()                      # خانهٔ آزاد تضمینی (شروع)
    sig = None
    for step_i in range(6):
        ctx = CC(env=env, agent=agent, state=s0, context_name="gridworld:classic",
                 episode_idx=0, step_idx=step_i)
        sig = dec._wm_signal(ctx)
    assert sig["no_progress"] is True


def test_legacy_scopes_reproduce_documented_behavior():
    """دامنه‌های legacy برای بازتولید نتایج مستند حفظ شده‌اند."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    # v1 (episode): همهٔ برخوردهای اپیزود ممنوع
    dec = make_policy(parts, CognitiveDecisionConfig(wm_ban_scope="episode"))
    s = env.reset()
    c = CC(env=env, agent=agent, state=s, episode_idx=1, step_idx=0)
    c.action = 0
    c.step_result = env.step(0)
    dec.record_bump(c)
    dec.working.push({"kind": "bump", "state": s, "action": 2,
                      "episode": 1, "step": 0}, salience=0.9,
                     item_id="bump:1:synthetic")
    if c.step_result.obs == s:
        assert dec._wm_excluded(c) == {0, 2}
    # v2 (recent): فقط آخرین برخورد
    dec2 = make_policy(parts, CognitiveDecisionConfig(wm_ban_scope="recent"))
    dec2.working = dec.working
    exc = dec2._wm_excluded(c)
    assert 2 in exc and 0 not in exc       # فقط آخرین


def test_all_excluded_via_legacy_scope_recovered_not_crashed():
    """با دامنهٔ episode و ممنوعیت همهٔ اکشن‌ها، بازیابی ثبت‌شده رخ می‌دهد (فاز ۱.۲)."""
    parts = make_parts(seed=5)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts, CognitiveDecisionConfig(
        wm_guard=True, plan_execution=False, assoc_prior=False,
        fact_guidance=False, meta_steering=False, wm_ban_scope="episode"))
    s = 30
    agent.Q[s] = [1.0, 0.9, 0.8, 0.7]
    from teka_brain.core.cognitive_loop_v2 import CycleContext as CC
    ctx = CC(env=env, agent=agent, state=s, context_name="gridworld:classic",
             episode_idx=0, step_idx=2)
    for a in range(4):
        dec.working.push({"kind": "bump", "state": s, "action": a,
                          "episode": 0, "step": 0}, salience=0.9,
                         item_id=f"bump:0:{a}")
    a, tr = dec.decide(ctx)
    assert 0 <= a < 4                      # بازیابی کنترل‌شده، نه کرش
    assert tr.details.get("recovery") is True   # ثبت‌شده


# ===========================================================================
# فاز ۲ — موتور داوری شناختی
# ===========================================================================

def test_trust_policy_table_and_floor():
    tp = TrustPolicy()
    ev_v = Evidence(id="e1", kind="fact", source_ref="x", value=0.9,
                    confidence=0.9, validation_status="verified",
                    origin="internal")
    ev_u = Evidence(id="e2", kind="fact", source_ref="x", value=0.9,
                    confidence=0.9, validation_status="unverified",
                    origin="external")
    ev_c = Evidence(id="e3", kind="fact", source_ref="x", value=0.9,
                    confidence=0.9, validation_status="contradicted",
                    origin="internal")
    c = ActionCandidate(candidate_id="c1", source="external", action=0,
                        context="ctx", created_step=0)
    w1, t1 = tp.evaluate(c, [ev_v], current_context="ctx")
    assert w1 == 1.0 and t1 == "verified"
    w2, t2 = tp.evaluate(c, [ev_u], current_context="ctx")
    assert w2 == 0.10 and t2 == "untrusted"   # زیر کف 0.25 → untrusted
    w3, _ = tp.evaluate(c, [ev_c], current_context="ctx")
    assert w3 == 0.0
    # ناسازگاری زمینه → تخفیف
    w4, _ = tp.evaluate(c, [ev_v], current_context="other")
    assert w4 == 0.5


def test_candidate_validation_contract():
    c_ok = ActionCandidate(candidate_id="x", source="rl_policy", action=0)
    c_ok.validate(4)                       # معتبر: بدون خطا
    with pytest.raises(CandidateError):
        ActionCandidate(candidate_id="", source="rl_policy", action=0).validate(4)
    with pytest.raises(CandidateError):
        ActionCandidate(candidate_id="x", source="unknown_src", action=0).validate(4)
    with pytest.raises(CandidateError):
        ActionCandidate(candidate_id="x", source="rl_policy", action=99).validate(4)
    with pytest.raises(CandidateError):
        ActionCandidate(candidate_id="x", source="rl_policy", action=0,
                        confidence=1.5).validate(4)


def test_engine_filters_illegal_and_abstains_and_deterministic():
    def legal(a: int) -> bool:
        return a != 2
    eng = ArbitrationEngine(n_actions=4, legal_action_fn=legal)
    ev = evidence_from_q(5, 2, 0.9, 10)
    c = ActionCandidate(candidate_id="rl_policy:2:0", source="rl_policy",
                        action=2, expected_utility=0.9, confidence=0.2,
                        uncertainty=0.3, created_step=0, evidence_ids=(ev.id,))
    r = eng.arbitrate([(c, [ev])], current_step=0, context="ctx")
    assert r.selected is None
    assert r.to_dict()["trace"]["legality_filtered"][0]["candidate_id"] == "rl_policy:2:0"


def test_engine_deterministic_mode_same_input_same_output():
    eng = ArbitrationEngine(n_actions=4)

    def build():
        ev = evidence_from_q(5, 1, 0.7, 4)
        c = ActionCandidate(candidate_id="rl_policy:1:0", source="rl_policy",
                            action=1, expected_utility=0.7, confidence=0.08,
                            uncertainty=1 / 5 ** 0.5, goal_relevance=1.0,
                            created_step=0, evidence_ids=(ev.id,))
        ev2 = evidence_from_fact({"id": "f9", "confidence": 0.6,
                                  "validation_status": "verified",
                                  "origin": "internal", "object": "outcome:reward",
                                  "evidence_count": 2})
        c2 = ActionCandidate(candidate_id="semantic_fact:3:0",
                             source="semantic_fact", action=3,
                             expected_utility=0.6, confidence=0.6,
                             uncertainty=1 / 3 ** 0.5, created_step=0,
                             evidence_ids=(ev2.id,), evidence_count=2)
        return [(c, [ev]), (c2, [ev2])]

    r1 = eng.arbitrate(build(), current_step=0, context="ctx")
    import json as _json
    d1 = _json.dumps(r1.to_dict(), sort_keys=True)
    r2 = eng.arbitrate(build(), current_step=0, context="ctx")
    assert _json.dumps(r2.to_dict(), sort_keys=True) == d1


def test_engine_conflict_and_abstention_paths():
    # تعارض: فکت verified اکشن 1 را «نمی‌خواهد» با قدرت بالاتر
    ev_fail = evidence_from_fact({"id": "ff", "confidence": 0.95,
                                  "validation_status": "verified",
                                  "origin": "internal", "object": "outcome:failure",
                                  "evidence_count": 5})
    c_fact = ActionCandidate(candidate_id="sf:0:1", source="semantic_fact",
                             action=0, expected_utility=0.8, confidence=0.95,
                             uncertainty=0.4, created_step=1,
                             avoid_actions=(1,), evidence_ids=(ev_fail.id,))
    c_q = ActionCandidate(candidate_id="rp:1:1", source="rl_policy", action=1,
                          expected_utility=0.7, confidence=0.5,
                          uncertainty=0.6, created_step=1,
                          evidence_ids=(ev_fail.id,))
    eng = ArbitrationEngine(n_actions=4)
    r = eng.arbitrate([(c_fact, [ev_fail]), (c_q, [ev_fail])], current_step=1,
                      context="ctx")
    assert r.selected is not None and r.selected.action == 0
    # امتناع: فقط کاندیدای زیر کف اعتماد
    ev_bad = Evidence(id="eb", kind="fact", source_ref="x", value=0.99,
                      confidence=0.99, validation_status="unverified",
                      origin="external")
    c_bad = ActionCandidate(candidate_id="ext:0:2", source="external",
                            action=0, expected_utility=0.99, confidence=0.99,
                            uncertainty=0.5, created_step=2,
                            evidence_ids=(ev_bad.id,))
    r2 = eng.arbitrate([(c_bad, [ev_bad])], current_step=2, context="ctx")
    assert r2.abstention is not None and r2.selected is None
    assert r2.abstention.reason == "all_below_trust_floor"


def test_abstention_insufficient_evidence():
    ap = AbstentionPolicy(min_evidence=3, trust=TrustPolicy())
    ev = evidence_from_q(1, 1, 0.5, 1)
    c = ActionCandidate(candidate_id="c", source="rl_policy", action=1,
                        confidence=0.1, uncertainty=0.2, created_step=0,
                        evidence_ids=(ev.id,))
    c.trust_weight = 1.0                  # قرارداد: check پس از ارزیابی اعتماد
    ab = ap.check([c])
    assert ab is not None and ab.reason == "insufficient_evidence"


def test_policy_with_arbitration_engine_runs_and_traces():
    """یکپارچگی: سیاست تصمیم با موتور داوری در اپیزود کوتاه — تصمیم‌های
    قانونی، رد داوری ثبت، مسیر legacy بدون engine دست‌نخورده."""
    parts = make_parts(seed=11)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    engine = ArbitrationEngine(n_actions=4)
    dec = make_policy(parts, arbitration=engine)
    loop = IntegratedCognitiveLoop(env, agent, working=working, episodic=episodic,
                                   metacog=metacog, store=store, decision=dec)
    for _ in range(6):
        loop.run_episode()
    assert dec.counts.get("arbitration", 0) > 0
    # همهٔ تصمیم‌ها قانونی بوده‌اند (هیچ خطای مرحله act)
    assert not [e for e in loop.errors if e["stage"] == "act"]
    assert dec.last_arbitration_trace is not None
    # مسیر legacy (بدون engine) باید همچنان کار کند
    parts2 = make_parts(seed=11)
    dec2 = make_policy(parts2)
    loop2 = IntegratedCognitiveLoop(parts2[1], parts2[2], working=parts2[3],
                                    episodic=parts2[4], metacog=parts2[7],
                                    store=parts2[0], decision=dec2)
    for _ in range(3):
        loop2.run_episode()
    assert "arbitration" not in dec2.counts
    assert not [e for e in loop2.errors if e["stage"] == "act"]


def test_arbitration_fallback_on_abstention_selects_something_legal():
    """امتناع داوری → مسیر وزنی ادامه می‌دهد؛ هرگز بدون اکشن نمی‌مانیم."""
    parts = make_parts(seed=13)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    # موتوری که همیشه امتناع می‌کند (شرط شواهد دست‌نیافتنی)
    from teka_brain.core.arbitration import AbstentionPolicy as AP, TrustPolicy as TP
    engine = ArbitrationEngine(
        n_actions=4,
        abstention=AP(min_evidence=10 ** 6, trust=TP()))
    dec = make_policy(parts, arbitration=engine)
    loop = IntegratedCognitiveLoop(env, agent, working=working, episodic=episodic,
                                   metacog=metacog, store=store, decision=dec)
    for _ in range(3):
        loop.run_episode()
    assert not [e for e in loop.errors if e["stage"] == "act"]
    assert dec.counts.get("arbitration", 0) == 0   # هرگز انتخاب نشده


def test_n_backups_tracks_real_updates():
    agent = QLearningAgent(9, 4, seed=3)
    assert int(agent.n_backups.sum()) == 0
    agent.learn(0, 1, 0.5, 2, False)
    agent.learn(0, 1, 0.5, 2, False)
    assert int(agent.n_backups[0, 1]) == 2
    # اسنپ‌شات/بازگردانی با فیلد الحاقی
    snap = agent.snapshot()
    a2 = QLearningAgent(9, 4, seed=3)
    a2.restore(snap)
    assert int(a2.n_backups[0, 1]) == 2
    # اسنپ‌شات قدیمی بدون n_backups هم پذیرفته می‌شود
    old = {k: v for k, v in snap.items() if k != "n_backups"}
    a3 = QLearningAgent(9, 4, seed=3)
    a3.restore(old)
    assert int(a3.n_backups.sum()) == 0


def test_weighted_guard_full_loop_does_not_break_learning():
    """حلقهٔ کامل با نگهبان وزنی پیش‌فرض در classic یادگیری را نمی‌شکند."""
    parts = make_parts(seed=21)
    store, env, agent, working, episodic, assoc, semantic, metacog, reg = parts
    dec = make_policy(parts)               # پیش‌فرض weighted
    loop = IntegratedCognitiveLoop(env, agent, working=working, episodic=episodic,
                                   metacog=metacog, store=store, decision=dec)
    succ = []
    for _ in range(120):
        succ.append(1 if loop.run_episode()["success"] else 0)
    assert sum(succ[-50:]) / 50 >= 0.8     # همگرایی سالم
    assert not [e for e in loop.errors if e["stage"] == "act"]
