"""آزمون لایهٔ سازگار AI: آفلاین‌بودن هسته، دروازهٔ اعتبارسنجی، منشأ، مرز معماری."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from teka_brain.ai.adapter import (AdapterConfig, AdapterResponse,
                                   CapabilityRegistry, ExternalKnowledgeBroker,
                                   LocalHintModel, ValidationGate)
from teka_brain.memory.store import Experience, MemoryStore


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(db_path=tmp_path / "ai.db")
    yield s
    s.close()


def test_core_learns_completely_offline(tmp_path):
    """الزام فاز ۴: هستهٔ یادگیری بدون هیچ adapter و بدون شبکه کار می‌کند."""
    from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.runner import run_episode

    env = GridWorld(GridWorldConfig(), seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=1)
    for _ in range(120):
        run_episode(env, agent)
        agent.end_episode()
    rec = run_episode(env, agent, greedy=True)
    assert rec.success                                    # بدون هیچ وابستگی بیرونی


def test_broker_disabled_by_default(store):
    reg = CapabilityRegistry(offline_mode=True)
    broker = ExternalKnowledgeBroker(store, reg)
    r = broker.bring_in_text(LocalHintModel(hint="x"), "p")
    assert r["accepted"] is False
    assert store.count() == 0                             # چیزی وارد حافظه نشد


def test_broker_marks_provenance_and_unverified(store):
    reg = CapabilityRegistry(offline_mode=True)
    broker = ExternalKnowledgeBroker(store, reg, cfg=AdapterConfig(enabled=True))
    model = LocalHintModel(hint="پاسخ آزمایشی")
    r = broker.bring_in_text(model, "پرسش")
    assert r["accepted"] is True
    exp = store.get_experience(r["experience_id"])
    assert exp.validation_status == "unverified"          # هرگز verified نمی‌شود
    assert exp.origin.startswith("external:")             # منشأ کامل
    assert "LocalHintModel" in exp.origin and "0.0.1" in exp.origin


def test_broker_rejects_invalid_json(store):
    reg = CapabilityRegistry(offline_mode=True)
    broker = ExternalKnowledgeBroker(store, reg, cfg=AdapterConfig(enabled=True))
    r = broker.bring_in_text(LocalHintModel(invalid_json=True), "p")
    assert r["accepted"] is False and "JSON" in r["validation_reason"]
    assert store.count() == 0


def test_network_failure_never_crashes_core(store):
    """شکست/تایم‌اوت adapter استثنا پرتاب نمی‌کند و حافظه را آلوده نمی‌کند."""
    reg = CapabilityRegistry(offline_mode=True)
    broker = ExternalKnowledgeBroker(store, reg, cfg=AdapterConfig(enabled=True))
    for model in (LocalHintModel(fail=True), LocalHintModel(timeout=True)):
        r = broker.bring_in_text(model, "p")
        assert r["accepted"] is False
    assert store.count() == 0


def test_registry_respects_offline_mode():
    from teka_brain.ai.adapter import Capability

    reg = CapabilityRegistry(offline_mode=True)
    reg.register_capability(Capability(
        name="vision", description="د", limitations="ل", requires_network=True))
    assert reg.available() == []                          # آفلاین: قابلیت شبکه‌دار نیست
    reg.offline_mode = False
    assert len(reg.available()) == 0                      # شبکه قطع است => هنوز موجود نیست
    assert len(reg.available(network_ok=True)) == 1       # شبکه سالم => اکنون موجود
    desc = reg.describe()[0]
    assert desc["limitations"] == "ل"                     # محدودیت‌ها ثبت و شفاف


def test_validation_gate_rules():
    gate = ValidationGate()
    assert gate.validate(AdapterResponse(ok=False))[0] is False
    assert gate.validate(AdapterResponse(ok=True, content=None))[0] is False
    assert gate.validate(AdapterResponse(ok=True, content="x" * 30000))[0] is False
    assert gate.validate(AdapterResponse(ok=True, content='{"broken": '))[0] is False
    assert gate.validate(AdapterResponse(ok=True, content="متن ساده"))[0] is True


def test_ai_package_has_no_learning_dependency():
    """مرز معماری (با AST): ماژول ai نباید learning را import کند."""
    import ast as _ast

    src = Path("teka_brain/ai").resolve()
    assert src.exists()
    for f in src.glob("*.py"):
        tree = _ast.parse(f.read_text("utf-8"))
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, _ast.ImportFrom):
                mods = [node.module or ""]
            else:
                continue
            for m in mods:
                assert not m.startswith("teka_brain.learning"), \
                    f"{f.name} مرز معماری را شکسته است: {m}"


def test_external_output_cannot_become_verified_semantic_knowledge(store):
    """حتی اگر broker خروجی را پذیرد، تجربهٔ آن unverified می‌ماند و
    Consolidator با require_verified آن را تثبیت نمی‌کند."""
    from teka_brain.memory.episodic import EpisodicMemory
    from teka_brain.memory.consolidation import Consolidator

    reg = CapabilityRegistry(offline_mode=True)
    broker = ExternalKnowledgeBroker(store, reg, cfg=AdapterConfig(enabled=True))
    r = broker.bring_in_text(LocalHintModel(hint="بدان که این محرک همیشه پاداش دارد"), "p")
    assert r["accepted"]
    cons = Consolidator(store)
    report = cons.consolidate_once()   # require_verified=True پیش‌فرض
    assert report.facts_created == 0                   # هیچ دانش معنایی از پاسخ بیرونی
