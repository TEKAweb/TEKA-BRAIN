"""آزمون‌های TEK01.4 فاز ۴ (انتقال) و فاز ۶ (کانکتورها)."""

import json

import numpy as np
import pytest

from teka_brain.config import GridWorldConfig, EvalConfig, derive_seed
from teka_brain.experiments.common import episodes_to_threshold
from teka_brain.learning.rl.agents import QLearningAgent, AgentError
from teka_brain.learning.rl.environments import WALL_LAYOUTS, validate_layouts
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode, train
from teka_brain.learning.rl.transfer import (EpisodicGuidedAgent,
                                             SemanticProceduralAgent,
                                             SemanticWallPrior)
from teka_brain.ai.connectors import (AudioConnector, AuthorizationDenied,
                                      AuthorizationToken, BaseConnector,
                                      ConnectorRegistry, LanguageConnector,
                                      VisionConnector)


# ================= محیط‌ها =================
def test_layouts_solvable_and_classic_unchanged():
    lengths = validate_layouts()
    assert lengths["classic"] == 16          # همان مسیر بهینهٔ TEK01.2
    assert all(v >= 1 for v in lengths.values())
    env = GridWorld(GridWorldConfig(), seed=0)
    classic = {(2, c) for c in range(1, 6)} | {(r, 5) for r in range(5, 9)} | {(6, 7)}
    assert env.walls == classic              # سازگاری رو به عقب دقیق
    assert env.start == (0, 0) and env.goal == (8, 8)


def test_unknown_layout_raises():
    with pytest.raises(ValueError):
        GridWorld(GridWorldConfig(wall_layout="nonexistent"))


def test_goalflip_optimal_length():
    env = GridWorld(GridWorldConfig(wall_layout="goalflip"))
    assert env.goal == (0, 8)
    assert env.optimal_path_length() == 8


def test_layout_backward_compatible_with_saved_config(tmp_path):
    cfg = GridWorldConfig()
    d = {"rows": 9, "cols": 9, "step_reward": -0.04, "goal_reward": 1.0,
         "max_steps": 200, "slip_prob": 0.0}   # بدون wall_layout (پیکربندی قدیمی)
    c2 = GridWorldConfig(**d)
    assert c2.wall_layout == "classic"


# ================= عامل اپیزودیک‌راهنما =================
def test_episodic_guidance_uses_memory_in_exploration():
    recs = [(10, 2, 1.0), (10, 2, 1.0), (10, 0, -0.04), (20, 1, 1.0)]
    agent = EpisodicGuidedAgent(81, 4, seed=1, memory_records=recs,
                                memory_guidance=1.0, epsilon_start=1.0)
    assert agent.suggest_action(10) == 2      # مجموع پاداش اکشن 2 بیشتر است
    assert agent.suggest_action(20) == 1
    assert agent.suggest_action(30) is None
    # در اکتشافِ کامل، اکشنِ پیشنهادی حافظه باید برود
    for _ in range(30):
        assert agent.act(10, greedy=False) == 2


def test_episodic_greedy_policy_untouched():
    recs = [(10, 3, 100.0)]
    agent = EpisodicGuidedAgent(81, 4, seed=2, memory_records=recs,
                                memory_guidance=1.0, epsilon_start=0.0)
    # Q صفر => حریصانه = اندیس 0، نه پیشنهاد حافظه (حافظه فقط در اکتشاف است)
    assert agent.act(10, greedy=True) == 0


def test_episodic_record_validation():
    with pytest.raises(AgentError):
        EpisodicGuidedAgent(81, 4, memory_records=[(999, 0, 1.0)])
    with pytest.raises(AgentError):
        EpisodicGuidedAgent(81, 4, memory_records=[(0, 9, 1.0)])


# ================= پیشینهٔ دیواری معنایی =================
def test_wall_prior_seeding_and_masking():
    walls = {(0, 1)}          # فقط یک سلول دیوار در شبکهٔ ۳×۳
    prior = SemanticWallPrior(9 * 9, 4)
    n_wall = prior.seed_from_walls(walls, 3, 3)
    assert n_wall > 0
    # وضعیت 0=(0,0): اکشن راست(3) به سلول (0,1) دیوار => ماسک
    assert prior.masked(0, 3) is True
    assert prior.masked(0, 0) is True         # بالا به (-1,0) بیرون مرز => دیوار
    assert prior.masked(0, 1) is False        # پایین به (1,0) آزاد
    # اکشن‌های غیرماسک باید موجود باشند تا اکتشاف گریزناپذیر نشود
    allowed = [a for a in range(4) if not prior.masked(0, a)]
    assert allowed, "حداقل یک اکشن آزاد باید بماند"


def test_wall_prior_verification_overrides_prediction():
    """دانش کهنهٔ غلط با مشاهدهٔ واقعی عقب می‌نشیند."""
    walls = {(0, 1)}   # پیش‌بینی: (0,1) دیوار است
    prior = SemanticWallPrior(9 * 9, 4, contradiction_tolerance=1)
    prior.seed_from_walls(walls, 3, 3)
    # عامل در محیط جدید می‌تواند از (0,0) به راست حرکت کند (سلول دیگر دیوار نیست)
    prior.observe(0, 3, moved=True)           # شاهد «آزاد»
    prior.observe(0, 3, moved=True)           # تناقض دوم => بیش از tolerance
    assert prior.masked(0, 3) is False        # دیگر ماسک نمی‌شود


def test_wall_prior_stats():
    prior = SemanticWallPrior(16, 4)
    prior.seed_from_walls({(0, 1)}, 4, 4)
    st = prior.stats()
    assert st["entries"] == 16 * 4
    assert st["wall_predictions"] > 0
    assert 0.0 <= st["contradiction_rate"] <= 1.0


# ================= انتقال: هم‌ارزی بودجه و سازوکار =================
def _pretrain(seed: int, episodes: int = 300) -> QLearningAgent:
    env = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train:tp"))
    agent = QLearningAgent(env.n_states, env.n_actions, seed=seed)
    train(env, agent, episodes, EvalConfig(eval_every=100, eval_episodes=30), seed)
    return agent


def test_transfer_faster_than_scratch_on_shifted():
    seed = 42
    base = _pretrain(seed)
    scratch = QLearningAgent(81, 4, seed=seed)
    transferred = QLearningAgent(81, 4, seed=seed)
    transferred.Q = base.Q.copy()
    cfg = EvalConfig(eval_every=10, eval_episodes=30)
    log_s = train(GridWorld(GridWorldConfig(wall_layout="shifted"),
                            seed=derive_seed(seed, "env:train:a")), scratch, 120, cfg, seed)
    log_t = train(GridWorld(GridWorldConfig(wall_layout="shifted"),
                            seed=derive_seed(seed, "env:train:b")), transferred, 120, cfg, seed)
    s_e2t = episodes_to_threshold(log_s.eval_points, log_s.eval_success_rates, 0.9)
    t_e2t = episodes_to_threshold(log_t.eval_points, log_t.eval_success_rates, 0.9)
    assert t_e2t is not None
    assert s_e2t is None or t_e2t <= s_e2t     # انتقال دست‌کم کندتر از صفر نیست


def test_semantic_agent_reduces_wall_bumps():
    seed = 7
    base = _pretrain(seed, 200)
    scratch = QLearningAgent(81, 4, seed=seed)
    sem = SemanticProceduralAgent(81, 4, seed=seed)
    sem.Q = base.Q.copy()
    sem.prior.seed_from_walls(GridWorld(GridWorldConfig()).walls, 9, 9)

    def bump_frac(agent, n_eps=20):
        env = GridWorld(GridWorldConfig(wall_layout="shifted"),
                        seed=derive_seed(seed, "env:train:bump-probe"))
        blocked = total = 0
        for _ in range(n_eps):
            agent.start_episode()
            s = env.reset()
            a = agent.act(s, greedy=False)
            for _ in range(env.cfg.max_steps):
                step = env.step(a)
                total += 1
                blocked += (step.obs == s)
                s = step.obs
                if step.done:
                    break
                a = agent.act(s, greedy=False)
            agent.end_episode()
        return blocked / total

    f_scratch = bump_frac(scratch)
    f_sem = bump_frac(sem)
    assert f_sem <= f_scratch + 0.05          # پیشینه نباید برخورد را زیاد کند
    assert f_sem < 0.5                        # و در عمل برخورد کمی داشته باشد


def test_semantic_agent_accepts_qlearning_snapshot():
    agent = SemanticProceduralAgent(81, 4, seed=3)
    plain = QLearningAgent(81, 4, seed=3)
    plain.Q[5, 1] = 0.7
    agent.restore(plain.snapshot())           # بارگذاری از حافظهٔ رویه‌ای
    assert agent.Q[5, 1] == 0.7


# ================= کانکتورها =================
def test_connectors_inactive_by_default():
    reg = ConnectorRegistry()
    reg.register(LanguageConnector("llm"))
    reg.register(VisionConnector("vis"))
    reg.register(AudioConnector("aud"))
    for d in reg.describe():
        assert d["active"] is False
        assert d["requires_authorization"] is True


def test_invoke_without_authorization_refused():
    reg = ConnectorRegistry()
    reg.register(LanguageConnector("llm"))
    r = reg.invoke("language", "hello")
    assert r.ok is False
    assert r.error == "no_authorization"


def test_invoke_wrong_capability_token_refused():
    reg = ConnectorRegistry()
    reg.register(LanguageConnector("llm"))
    bad = AuthorizationToken("vision", granted=True)   # توکن قابلیت متفاوت
    r = reg.invoke("language", "hello", auth=bad)
    assert r.ok is False


def test_invoke_with_grant_but_offline_refused():
    reg = ConnectorRegistry()
    reg.register(LanguageConnector("llm"))
    reg.grant(AuthorizationToken("language", granted=True))
    r = reg.invoke("language", "hello")
    assert r.ok is False
    assert r.error == "offline_mode_no_network"


def test_ungranted_token_rejected():
    reg = ConnectorRegistry()
    reg.register(LanguageConnector("llm"))
    with pytest.raises(AuthorizationDenied):
        reg.grant(AuthorizationToken("language", granted=False))


def test_unknown_connector_refused():
    reg = ConnectorRegistry()
    r = reg.invoke("audio", "x")
    assert r.ok is False and r.error == "connector_not_registered"


def test_connector_never_returns_content_offline():
    reg = ConnectorRegistry()
    reg.register(AudioConnector("aud"))
    reg.grant(AuthorizationToken("audio", granted=True))
    r = reg.invoke("audio", "audio-bytes-here")
    assert r.content is None                  # هیچ داده‌ای منتقل/دریافت نشده
    assert r.ok is False
