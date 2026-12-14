# آزمون‌های فاز ۶ و ۷ TEK01.4.1 - فراشنویت گسترش‌یافته و ارکستراتور هیبریدی
"""Extended metacognition (abstention) + hybrid orchestrator (offline) tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from teka_brain.ai.connectors import (AuthorizationDenied, AuthorizationToken,
                                      LanguageConnector)
from teka_brain.ai.adapter import AdapterResponse
from teka_brain.ai.orchestrator import (HybridOrchestrator, ValidationGate,
                                        ValidationGateError)
from teka_brain.memory.metacog_v2 import AbstentionDecision, ExtendedMetacognition
from teka_brain.memory.store import MemoryStore


@pytest.fixture()
def store():
    tmp = tempfile.mktemp(suffix="_meta.db")
    s = MemoryStore(db_path=tmp)
    yield s
    s.close()
    Path(tmp).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# فراشنویت گسترش‌یافته
# ---------------------------------------------------------------------------

def test_retrieval_failure_tracking(store):
    m = ExtendedMetacognition(store)
    m.record_retrieval("semantic", "wall:classic(3,4)", success=True)
    for _ in range(3):
        m.record_retrieval("episodic", "cue:x", success=False)
    assert m.retrieval_failure_rate() == pytest.approx(0.75)
    assert m.retrieval_failure_rate("episodic") == 1.0
    top = m.top_retrieval_failures()
    assert top[0]["key"] == "cue:x"


def test_routine_failure_tracking(store):
    m = ExtendedMetacognition(store)
    m.record_routine_failure("R(a|b)", "abort:wall")
    m.record_routine_failure("R(a|b)", "abort:wall")
    m.record_routine_failure("R(c|d)", "insufficient_evidence")
    s = m.routine_failure_summary()
    assert s["by_reason"]["abort:wall"] == 2
    assert s["by_routine"]["R(a|b)"] == 2


def test_strategy_effectiveness_and_best(store):
    m = ExtendedMetacognition(store)
    for i in range(10):
        m.record_strategy_outcome("policy", i < 8)
        m.record_strategy_outcome("routine", i < 4)
    stats = m.strategy_effectiveness()
    assert stats["policy"]["success_rate"] == pytest.approx(0.8)
    assert m.best_strategy(min_n=5) == "policy"
    assert m.best_strategy(min_n=50) is None


def test_learning_progress_trend(store):
    m = ExtendedMetacognition(store)
    for i in range(50):
        m.record_prediction("ctx", predicted=0.5, actual=0.0,
                            confidence=0.5, success=i > 25)
    prog = m.learning_progress(window=20)
    assert prog["trend"] == "improving" and prog["delta"] > 0.4


def test_abstention_insufficient_evidence(store):
    m = ExtendedMetacognition(store)
    d = m.answer_or_abstain(lambda: "پاسخ", confidence=0.9,
                            evidence_count=1, min_evidence=3)
    assert d.abstained and "insufficient_evidence" in d.reason
    assert d.answer is None


def test_abstention_low_confidence(store):
    m = ExtendedMetacognition(store)
    d = m.answer_or_abstain(lambda: "پاسخ", confidence=0.1,
                            evidence_count=10, min_confidence=0.35)
    assert d.abstained and "low_confidence" in d.reason


def test_abstention_brier_tightens_threshold(store):
    m = ExtendedMetacognition(store)
    # کالیبراسیون بد: اطمینان بالا اما شکست مکرر
    for _ in range(30):
        m.record_prediction("c", predicted=1.0, actual=0.0,
                            confidence=0.95, success=False)
    abstain, why = m.should_abstain(confidence=0.45, evidence_count=10,
                                    min_confidence=0.35)
    assert abstain and "low_confidence" in why    # آستانهٔ سخت‌گیرانه‌تر


def test_answer_with_sufficient_evidence(store):
    m = ExtendedMetacognition(store)
    d = m.answer_or_abstain(lambda: {"value": 42}, confidence=0.8,
                            evidence_count=9)
    assert not d.abstained and d.answer == {"value": 42}


def test_extended_report_has_all_sections(store):
    m = ExtendedMetacognition(store)
    rep = m.extended_report()
    assert {"retrieval_failure_rate", "routine_failures",
            "strategy_effectiveness", "learning_progress",
            "abstention_is_policy_not_feeling"} <= set(rep)


# ---------------------------------------------------------------------------
# ارکستراتور هیبریدی - آفلاین، مجوز صریح، قرنطینه، منشأ
# ---------------------------------------------------------------------------

def test_connector_refuses_without_authorization():
    c = LanguageConnector("lang")
    tok = AuthorizationToken(capability="language", granted=False)
    r = c.invoke("hello", tok)
    assert r.ok is False and r.error == "authorization_denied"
    tok2 = AuthorizationToken(capability="vision", granted=True)   # قابلیت ناهمسان
    r2 = c.invoke("hello", tok2)
    assert r2.error == "authorization_denied"


def test_orchestrator_offline_never_transmits(store):
    orch = HybridOrchestrator(store=store)
    orch.connectors.register(LanguageConnector("lang"))
    tok = AuthorizationToken(capability="language", granted=True,
                             reason="offline-check")
    out = orch.invoke_external("language", "دادهٔ خصوصی", tok)
    assert out["accepted"] is False
    assert out["reason"] == "offline_mode_no_network"
    assert len(orch.quarantine) == 1               # خروجیِ ردشده قرنطینه شد
    assert len(orch.provenance) == 1               # با منشأ کامل
    e = orch.provenance[0]
    assert e.accepted is False and e.model_id == "offline"


def test_orchestrator_denies_ungranted_token(store):
    orch = HybridOrchestrator(store=store)
    tok = AuthorizationToken(capability="language", granted=False)
    out = orch.invoke_external("language", "x", tok)
    assert out["accepted"] is False and out["reason"] == "authorization_denied"
    assert orch.provenance == []                   # فراخوانی ردشده ثبت نمی‌شود


def test_validation_gate_rejects_bad_outputs(store):
    orch = HybridOrchestrator(store=store)
    gate = ValidationGate()
    bad = AdapterResponse(capability="language", content=None, ok=True,
                          model_id="m", model_version="1")
    ok_flag, why = gate.check(bad)
    assert not ok_flag and why == "empty_content"
    big = AdapterResponse(capability="language", content="x" * 200_000, ok=True,
                          model_id="m", model_version="1")
    ok2, why2 = gate.check(big)
    assert not ok2 and why2 == "content_too_large"


def test_promote_quarantine_is_manual_only(store):
    orch = HybridOrchestrator(store=store)
    orch.connectors.register(LanguageConnector("lang"))
    tok = AuthorizationToken(capability="language", granted=True)
    orch.invoke_external("language", "x", tok)     # رد آفلاین => قرنطینه
    item = orch.promote_quarantined(0, reviewer="human-admin")
    assert item["validation_status"] == "human_reviewed"
    assert item["reviewer"] == "human-admin"
    assert orch.promote_quarantined(99, reviewer="x") is None


def test_answer_prefers_internal_and_never_writes_trusted_memory(store):
    orch = HybridOrchestrator(store=store)
    orch.connectors.register(LanguageConnector("lang"))
    tok = AuthorizationToken(capability="language", granted=True)
    n_events_before = len(store.get_routines())    # حافظهٔ مورداطمینان دست‌نخورده
    out = orch.answer("پرسش",
                      internal_answer_fn=lambda: {"answer": "درونی", "src": "internal"},
                      auth=tok)
    assert out["internal"]["src"] == "internal"
    assert out["external"] is not None and out["external"]["accepted"] is False
    assert out["hybrid_used"] is False
    # هیچ واقعیت/سیاست درونی از خروجی بیرونی تغییر نکرده است
    assert len(store.get_routines()) == n_events_before


def test_orchestrator_describe_offline_state(store):
    orch = HybridOrchestrator(store=store)
    d = orch.describe()
    assert d["offline_core_intact"] is True
    assert d["provenance_entries"] == 0 and d["quarantined"] == 0
