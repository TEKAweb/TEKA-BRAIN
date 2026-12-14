"""آزمون چهار حافظه: کاری، اپیزودیک، معنایی، رویه‌ای (هر یک رفتار مستقل)."""

import json
import time

import pytest

from teka_brain.memory.working import WorkingMemory
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.procedural import ProceduralMemory
from teka_brain.memory.store import MemoryStore


# ---------------- حافظهٔ کاری ----------------

def test_working_capacity_never_exceeded():
    wm = WorkingMemory(capacity=5)
    for i in range(20):
        wm.push({"i": i}, salience=0.5)
    assert len(wm) == 5
    assert wm.stats["evicted"] == 15


def test_working_salience_survives_eviction():
    wm = WorkingMemory(capacity=3)
    wm.push("مهم", salience=1.0, item_id="important")
    for i in range(10):
        wm.push({"عادی": i}, salience=0.2)
    assert wm.get("important") == "مهم"      # پربرجستگی حذف نشد
    top = wm.items()[0]
    assert top.id == "important"


def test_working_touch_boosts_survival():
    wm = WorkingMemory(capacity=2)
    wm.push("الف", salience=0.5, item_id="a")
    wm.push("ب", salience=0.5, item_id="b")
    wm.push("ج", salience=0.5, item_id="c")   # الف تخلیه می‌شود
    assert wm.get("a") is None
    wm.touch("b")
    wm.push("د", salience=0.5, item_id="d")   # با لمس ب، ج تخلیه می‌شود
    assert wm.get("b") == "ب" and wm.get("c") is None


def test_working_rejects_invalid_salience():
    wm = WorkingMemory(capacity=3)
    with pytest.raises(ValueError):
        wm.push("x", salience=1.5)


# ---------------- حافظهٔ اپیزودیک ----------------

@pytest.fixture
def epi(tmp_path):
    store = MemoryStore(db_path=tmp_path / "e.db")
    yield EpisodicMemory(store)
    store.close()


def test_episodic_record_transition_validation(epi):
    with pytest.raises(ValueError):
        EpisodicMemory.record_transition(-1, 0, 0.0, 1, False)
    with pytest.raises(ValueError):
        EpisodicMemory.record_transition(0, -3, 0.0, 1, False)
    with pytest.raises(ValueError):
        EpisodicMemory.record_transition(0, 0, float("nan"), 1, False)


def test_episodic_store_and_query_by_state(epi):
    epi.add_transition(10, 2, -0.04, 11, False, context="gridworld")
    epi.add_transition(10, 3, 1.0, 11, True, context="gridworld")
    rows = epi.by_state(10, context="gridworld")
    assert len(rows) == 2
    assert all(r.state_key == "gridworld|s10" for r in rows)


def test_episodic_dedup_counts_occurrences(epi):
    epi.add_transition(5, 1, -0.04, 6, False, context="c")
    epi.add_transition(5, 1, -0.04, 6, False, context="c")
    rows = epi.by_state(5, context="c")
    assert len(rows) == 1 and rows[0].occurrences == 2


def test_episodic_partial_cue_search(epi):
    # سه تجربه با نشانه‌های قابل تفکیک
    epi.add_transition(20, 3, 1.0, 21, True, context="gridworld")
    epi.add_transition(20, 2, -0.04, 21, False, context="gridworld")
    epi.add_transition(7, 0, -0.04, 8, False, context="gridworld")
    res = epi.partial_cue_search(state=20, done=True)
    assert len(res) > 0
    best_exp, best_score = res[0]
    assert best_exp.action == 3 and best_score == 1.0     # عیناً منطبق
    res2 = epi.partial_cue_search(action=3)               # فقط اکشن
    assert any(e.reward and e.reward > 0 for e, _ in res2)


def test_episodic_mark_retrieved_feeds_forgetting(epi):
    exp_id, _ = epi.add_transition(1, 1, -0.04, 2, False)
    epi.mark_retrieved([exp_id])
    e = epi.store.get_experience(exp_id)
    assert e.access_count == 1


def test_episodic_stats(epi):
    epi.add_transition(1, 1, -0.04, 2, False, validation_status="verified")
    epi.add_transition(2, 1, -0.04, 3, False, validation_status="unverified")
    st = epi.stats()
    assert st["total"] == 2 and st["verified"] == 1 and st["unverified"] == 1


# ---------------- حافظهٔ معنایی ----------------

@pytest.fixture
def sem(tmp_path):
    store = MemoryStore(db_path=tmp_path / "s.db")
    yield SemanticMemory(store)
    store.close()


def test_semantic_rejects_external_verified(sem):
    with pytest.raises(ValueError):
        sem.assert_fact("x", "y", "z", 0.9, [], origin="external:llm", validation_status="verified")
    # اما unverified مجاز است با منشأ کامل
    fid, _ = sem.assert_fact("x", "y", "z", 0.9, [], origin="external:llm@v1",
                             validation_status="unverified")
    assert fid


def test_semantic_confidence_bounds(sem):
    with pytest.raises(ValueError):
        sem.assert_fact("s", "p", "o", 1.5, [])
    with pytest.raises(ValueError):
        sem.assert_fact("s", "p", "o", -0.1, [])


def test_semantic_contradictions_kept_not_overwritten(sem):
    sem.assert_fact("state:3", "action:1", "outcome:reward", 0.8, ["e1"])
    sem.assert_fact("state:3", "action:1", "outcome:failure", 0.6, ["e2"])
    contras = sem.detect_contradictions()
    assert len(contras) == 1
    claims = contras[0]["claims"]
    assert len(claims) == 2                            # هر دو ادعا موجودند
    objs = {c["object"] for c in claims}
    assert objs == {"outcome:reward", "outcome:failure"}


def test_semantic_resolve_contradiction_supersedes_with_history(sem):
    f1, _ = sem.assert_fact("s", "p", "o1", 0.5, ["e1"])
    f2, _ = sem.assert_fact("s", "p", "o2", 0.9, ["e2"])
    assert sem.resolve_contradiction(f2, "برنده بر پایهٔ شواهد بیشتر")
    superseded = sem.lookup("s", "p")
    winner = [f for f in superseded if f["id"] == f2][0]
    loser = [f for f in superseded if f["id"] == f1][0]
    assert winner["superseded_by"] is None
    assert loser["superseded_by"] == f2
    assert loser["history"][-1]["rationale"] == "برنده بر پایهٔ شواهد بیشتر"


def test_semantic_knowledge_gaps(sem):
    sem.assert_fact("s", "p", "o", 0.2, ["e1"])
    sem.assert_fact("s2", "p2", "o2", 0.8, ["e2"])
    gaps = sem.knowledge_gaps(min_confidence=0.4)
    assert len(gaps) == 1 and gaps[0]["subject"] == "s"


# ---------------- حافظهٔ رویه‌ای ----------------

@pytest.fixture
def proc(tmp_path):
    store = MemoryStore(db_path=tmp_path / "p.db")
    yield ProceduralMemory(store)
    store.close()


def test_procedural_save_load_latest(proc):
    v1 = proc.save_skill("policy", json.dumps({"Q": [[1, 2]]}), {"success_rate": 0.5})
    v2 = proc.save_skill("policy", json.dumps({"Q": [[3, 4]]}), {"success_rate": 0.95})
    assert (v1, v2) == (1, 2)
    cur = proc.load_skill("policy")
    assert json.loads(cur["payload"])["Q"] == [[3, 4]]


def test_procedural_rollback(proc):
    proc.save_skill("policy", json.dumps({"v": 1}), {"success_rate": 0.5})
    proc.save_skill("policy", json.dumps({"v": 2}), {"success_rate": 0.4})   # بدتر شد
    assert proc.rollback("policy", 1)
    assert json.loads(proc.load_skill("policy")["payload"])["v"] == 1
    # تاریخچه هر دو نسخه حفظ شده
    assert len(proc.history("policy")) == 2


def test_procedural_best_version_by_benchmark(proc):
    proc.save_skill("p", json.dumps({"v": 1}), {"success_rate": 0.5})
    proc.save_skill("p", json.dumps({"v": 2}), {"success_rate": 0.95})
    proc.save_skill("p", json.dumps({"v": 3}), {"success_rate": 0.7})
    best = proc.best_version("p", metric="success_rate")
    assert best["version"] == 2 and best["benchmark"]["success_rate"] == 0.95


def test_procedural_rejects_non_json_payload(proc):
    with pytest.raises(ValueError):
        proc.save_skill("bad", "نه جیسون", {})
