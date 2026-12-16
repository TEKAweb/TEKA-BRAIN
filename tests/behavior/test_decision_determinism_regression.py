"""ترمیم قطعیت اجرا — آزمون‌های رگرسیون متمرکز (root-cause: WM wall-clock).

علت ریشه‌ای مستندشده: ``WorkingMemory`` با ساعت پیش‌فرض (``time.time``)،
ترتیب/تخلیهٔ آیتم‌ها را به سرعت اجرای واقعی وابسته می‌کرد؛ سیگنال نگهبان
وزنی تصمیم فقط از برخوردهای زنده‌ماندهٔ همین اپیزود تغذیه می‌شود، پس دو
نمونهٔ مستقل با یک seed می‌توانستند واگرا شوند.

قرارداد ترمیم: ``IntegratedCognitiveLoop`` وقتی حافظهٔ کاری ساعت صریحی
نداشته باشد، ``LogicalStepClock`` تزریق می‌کند (سنّ آیتم‌ها بر حسب گام
شناختی)؛ ساعت صریحِ داده‌شده توسط مصرف‌کننده محترم شمرده می‌شود.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.decision import CognitiveDecisionPolicy
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import LogicalStepClock, WorkingMemory


class CountingClock:
    """ساعت صریح آزمون: هر فراخوان شمرده می‌شود (برای اثبات احترام به ساعت صریح)."""

    def __init__(self) -> None:
        self.calls = 0
        self.t = 500.0

    def __call__(self) -> float:
        self.calls += 1
        return self.t


def make_parts(seed: int = 29):
    """ساخت پشتهٔ شناختی مستقل — عین harness آزمون اصلی (بدون ساعت صریح)."""
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="t")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    dec = CognitiveDecisionPolicy(
        working=working, episodic=episodic, store=store,
        associations=assoc, semantic=semantic, metacog=metacog, registry=reg)
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   associations=assoc, semantic=semantic,
                                   store=store, decision=dec)
    return loop, dec, agent, working


def run_stack(seed: int = 29, episodes: int = 15):
    loop, dec, agent, working = make_parts(seed)
    rets = [round(loop.run_episode()["return"], 6) for _ in range(episodes)]
    traj = [(t["episode"], t["step"], t["state"], t["source"], t["action"])
            for t in dec.traces]
    return rets, traj, agent.Q.copy(), dec, working


# ---------------------------------------------------------------------------
# ۱+۳) یک seed + دو نمونهٔ مستقل => دنبالهٔ بازگشت و جدول Q یکسان
# ---------------------------------------------------------------------------

def test_same_seed_identical_returns_and_equivalent_q():
    rets_a, _traj_a, q_a, _dec_a, _wm_a = run_stack(29)
    rets_b, _traj_b, q_b, _dec_b, _wm_b = run_stack(29)
    assert rets_a == rets_b
    assert np.array_equal(q_a, q_b)


# ---------------------------------------------------------------------------
# ۲) یک seed + دو نمونهٔ مستقل => مسیر اکشن‌ها (trajectory) یکسان
# ---------------------------------------------------------------------------

def test_same_seed_identical_action_trajectories():
    _r_a, traj_a, _q_a, _d_a, _w_a = run_stack(29)
    _r_b, traj_b, _q_b, _d_b, _w_b = run_stack(29)
    assert len(traj_a) > 100            # پوشش واقعی: صدها تصمیم
    assert traj_a == traj_b


# ---------------------------------------------------------------------------
# ۴) seedهای متفاوت همچنان می‌توانند مسیرهای اکتشافی متفاوت بدهند
#    (ترمیم نباید اکتشاف واقعی را از بین ببرد)
# ---------------------------------------------------------------------------

def test_different_seed_different_trajectory():
    rets_a, traj_a, _q_a, _d_a, _w_a = run_stack(29, episodes=4)
    rets_b, traj_b, _q_b, _d_b, _w_b = run_stack(31, episodes=4)
    differs = (rets_a != rets_b) or (traj_a != traj_b)
    assert differs


# ---------------------------------------------------------------------------
# ۵) نگهبان وزنی حافظهٔ کاری همچنان فعال و کاراست
#    (جریمهٔ وزنی + ممنوعیت فوری — بدون تغییر معناشناسی)
# ---------------------------------------------------------------------------

def test_weighted_wm_penalty_active_and_functional():
    loop, dec, agent, working = make_parts(seed=5)
    env = loop.env
    s = env.reset()
    from teka_brain.core.cognitive_loop_v2 import CycleContext
    # برخورد واقعی: اکشن up از (0,0) به دیوار می‌خورد (مشاهده تغییر نمی‌کند)
    c = CycleContext(env=env, agent=agent, state=s, episode_idx=0, step_idx=3)
    c.action = 0
    c.step_result = env.step(0)
    assert c.step_result.obs == s       # برخورد واقعی ثبت‌شدنی
    dec.begin_episode()
    dec.record_bump(c)
    sig = dec._wm_signal(c)
    assert sig["penalty_mass"] > 0.0                    # جریمهٔ وزنی فعال
    assert sig["penalty"].get(0, 0.0) > 0.0             # وزن بر اکشن برخورد
    excluded = dec._wm_excluded(c)
    assert 0 in excluded                                # ممنوعیت فوریِ تکرار
    # واپاشی جریمه بر حسب گام (قطعی): برخورد کهنه‌تر وزن کمتری دارد
    c_far = CycleContext(env=env, agent=agent, state=s, episode_idx=0,
                         step_idx=30)
    sig_far = dec._wm_signal(c_far)
    assert (sig_far["penalty"].get(0, 0.0)
            < sig["penalty"].get(0, 0.0))
    # انتخاب در مسیر وزنی با جریمه نامش «policy_weighted» می‌ماند
    a, tr = dec.decide(c)
    assert tr.source == "policy_weighted"


# ---------------------------------------------------------------------------
# ساعت منطقی حلقه: نصب، گام‌بودن تیک، و احترام به ساعت صریح مصرف‌کننده
# ---------------------------------------------------------------------------

def test_loop_installs_logical_clock_for_default_wm():
    loop, dec, agent, working = make_parts(seed=29)
    assert working.uses_default_clock is False      # ساعت حلقه نصب شد
    clock = working._now
    assert isinstance(clock, LogicalStepClock)
    assert loop._wm_clock is clock
    # هر گام شناختی دقیقاً یک تیک (این پیکربندی: هر گام یک تصمیم)
    for _ in range(3):
        loop.run_episode()
    n_steps = len(dec.traces)
    assert clock() == pytest.approx(n_steps * 0.1, abs=1e-9)


def test_loop_respects_explicit_now_provider():
    parts_store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(29, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(29, "agent:q"))
    clock = CountingClock()
    working = WorkingMemory(now_provider=clock)     # ساعت صریح
    episodic = EpisodicMemory(parts_store, tag="t")
    metacog = ExtendedMetacognition(parts_store)
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   store=parts_store, decision=None)
    assert working.uses_default_clock is False      # بازنویسی نشد
    assert working._now is clock
    loop.run_episode()
    assert clock.calls > 0                          # از ساعت صریح خوانده شده
    assert clock.t == 500.0                         # حلقه آن را جلو نبرده


# ---------------------------------------------------------------------------
# استقلال نمونه‌ها: هیچ وضعیت تغیرپذیر مشترکی میان دو پشتهٔ مستقل نیست
# ---------------------------------------------------------------------------

def test_independent_instances_share_no_mutable_state():
    _r_a, _t_a, _q_a, dec_a, wm_a = run_stack(29, episodes=2)
    _r_b, _t_b, _q_b, dec_b, wm_b = run_stack(29, episodes=2)
    assert wm_a is not wm_b
    assert wm_a._items is not wm_b._items
    assert dec_a is not dec_b
    assert dec_a._bfs_cache is not dec_b._bfs_cache
    # و قضاوت رفتاری: نتایج یکسان اما اشیاء جداست (نباید جدول Q مشترک باشد)
    assert dec_a._ep_visits is not dec_b._ep_visits


# ---------------------------------------------------------------------------
# ۶) پین رفتار legacy دست‌نخورده: حلقه بدون decision همان دنبالهٔ قدیمی را
#    می‌دهد (ساعت منطقی در مسیر legacy هیچ اثری بر بازگشت اپیزود ندارد)
# ---------------------------------------------------------------------------

def test_legacy_pin_unchanged_with_logical_clock():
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
