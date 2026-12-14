"""آزمون تثبیت حافظه و فراموشی سازگار (فاز ۳.۳ و ۳.۴)."""

import pytest
import time

from teka_brain.config import ConsolidationConfig, ForgettingConfig
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.forgetting import AdaptiveForgetting, math_exp_decay
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore


@pytest.fixture
def trio(tmp_path):
    store = MemoryStore(db_path=tmp_path / "c.db")
    yield store, EpisodicMemory(store), Consolidator(store), SemanticMemory(store)
    store.close()


def _repeat_pattern(epi, state, action, reward, times, ctx="task"):
    for _ in range(times):
        epi.add_transition(state, action, reward, state + 1, reward > 0, context=ctx)


# ---------------- تثبیت ----------------

def test_consolidation_creates_fact_from_repeated_evidence(trio):
    store, epi, cons, sem = trio
    _repeat_pattern(epi, 42, 1, 1.0, 10)          # ۱۰ بار نتیجهٔ مثبت (dedup => occurrences=10)
    report = cons.consolidate_once()
    assert report.facts_created >= 1
    facts = sem.query(subject="state:42")
    assert any(f["object"] == "outcome:reward" for f in facts)
    # اطمینان از ۱۰ مشاهده (شواهد کافی => کران پایین بتا بالا)
    fact = facts[0]
    assert fact["confidence"] >= 0.7
    assert len(fact["evidence"]) >= 1             # شناسهٔ تجربهٔ شاهد
    assert fact["origin"] == "consolidation"
    # تاریخچهٔ تثبیت ثبت شده و قابل بازگشت است
    assert store.get_consolidation_history()


def test_consolidation_requires_min_repeats(trio):
    store, epi, cons, sem = trio
    _repeat_pattern(epi, 7, 0, 1.0, 2)            # زیر حد تکرار
    report = cons.consolidate_once(min_repeats=3)
    assert report.facts_created == 0 and report.candidate_patterns == 0


def test_consolidation_low_confidence_not_promoted(trio):
    store, epi, cons, sem = trio
    _repeat_pattern(epi, 5, 2, 1.0, 3)            # شواهد اندک => اطمینان پایین
    report = cons.consolidate_once()
    for d in report.details:
        if "skipped_low_confidence" in d:
            assert d["skipped_low_confidence"] < ConsolidationConfig().min_confidence


def test_consolidation_flags_contradiction_no_silent_merge(trio):
    store, epi, cons, sem = trio
    # همان الگو با نتایج متناقض: ۶ موفق و ۴ شکست (اقلیت ۴۰٪ >= ۱۵٪)
    for _ in range(6):
        epi.add_transition(9, 3, 1.0, 10, True, context="c")
    for _ in range(4):
        epi.add_transition(9, 3, -0.04, 10, False, context="c")
    report = cons.consolidate_once()
    assert report.contradictions_flagged >= 1
    claims = sem.lookup("state:9", "action:3@ctx:c")
    objs = {f["object"] for f in claims}
    assert any("reward" in o for o in objs) and any("failure" in o for o in objs)
    marked = [f for f in claims if f["validation_status"] == "contradicted"]
    assert len(marked) >= 1                        # تناقض علامت خورده، پنهان نشده


def test_consolidation_never_uses_unverified_experiences(trio):
    store, epi, cons, sem = trio
    # تجربهٔ بیرونی تأییدنشده با تکرار بالا: هرگز تثبیت نمی‌شود
    for _ in range(20):
        epi.add_transition(30, 1, 1.0, 31, True, context="c",
                           origin="external:mock@1", validation_status="unverified")
    report = cons.consolidate_once()
    assert report.skipped_unverified >= 1        # رد شدن تجربهٔ بیرونی
    assert report.facts_created == 0             # هیچ واقعیتی از آن ساخته نشد


def test_consolidation_undo_makes_facts_superseded(trio):
    store, epi, cons, sem = trio
    _repeat_pattern(epi, 77, 1, 1.0, 10)
    report = cons.consolidate_once()
    n = cons.undo(report.consolidation_id)
    assert n == len(report.fact_ids)
    for fid in report.fact_ids:
        assert sem.store.get_fact(fid)["superseded_by"] == "__undone__"


def test_consolidation_repeated_sequences_to_routines(trio):
    store, epi, cons, sem = trio
    routines = cons.consolidate_repeated_sequences(
        [["u", "r", "u", "r", "u", "r"], ["u", "r", "u", "r", "u", "r"]], min_support=2)
    assert routines and routines[0]["sequence"] == ["u", "r"]


# ---------------- فراموشی سازگار ----------------

def _fill(store, n=40, tag="ep", old_important=False):
    from teka_brain.memory.store import Experience
    ids = []
    for i in range(n):
        imp = 0.5 if i % 10 else 0.95
        age = (86400 * 60) if (old_important and i % 10 == 0) else 0.0
        e = Experience(tag=tag, payload=f"trans-{i}", kind="transition",
                       importance=imp, created_at=time.time() - age)
        eid, _ = store.store_experience(e)
        ids.append(eid)
    return ids


def test_forgetting_budget_respected_and_soft(tmp_path):
    store = MemoryStore(db_path=tmp_path / "f.db")
    fg = AdaptiveForgetting(store)
    _fill(store, 40)
    rep = fg.forget_to_budget(keep=10)
    assert rep.considered == 40
    assert len(store.query_experiences(kind="transition", include_archived=False)) <= 10
    assert rep.archived > 0 and rep.deleted == 0        # فراموشی نرم
    store.close()


def test_important_experiences_protected_not_deleted(tmp_path):
    store = MemoryStore(db_path=tmp_path / "f2.db")
    fg = AdaptiveForgetting(store, ForgettingConfig(protect_importance=0.85))
    # اهمیت بالا ولی کهنه و بلااستفاده: امتیاز پایین => شاید بدون حفاظ حذف می‌شد
    _fill(store, 40, old_important=True)
    rep = fg.forget_to_budget(keep=5)
    active = store.query_experiences(kind="transition", include_archived=False)
    important_active = [e for e in active if e.importance >= 0.85]
    assert len(important_active) == 4                    # هر ۴ مورد مهم حفظ شده
    assert rep.protected == 4                            # حفاظ صریح فعال شد
    store.close()


def test_adaptive_keeps_useful_not_just_recent(tmp_path):
    """فراموشی سازگار برخلاف خط پایه: تجربهٔ مفید قدیمی از تجربهٔ بلااستفادهٔ تازه جان می‌ماند."""
    store = MemoryStore(db_path=tmp_path / "f3.db")
    fg = AdaptiveForgetting(store)
    from teka_brain.memory.store import Experience
    import time as _t

    old_useful = Experience(tag="ep", payload="old-useful", kind="transition",
                            importance=0.9, created_at=_t.time() - 86400 * 20)
    new_useless = Experience(tag="ep", payload="new-useless", kind="transition",
                             importance=0.1, created_at=_t.time())
    oid, _ = store.store_experience(old_useful)
    nid, _ = store.store_experience(new_useless)
    store.touch([oid]); store.touch([oid])               # استفادهٔ واقعی تاریخی
    fg.forget_to_budget(keep=1)
    active_ids = {e.id for e in store.query_experiences(kind="transition",
                                                       include_archived=False)}
    assert oid in active_ids and nid not in active_ids
    store.close()


def test_fixed_policy_forgot_oldest_first(tmp_path):
    store = MemoryStore(db_path=tmp_path / "f4.db")
    fg = AdaptiveForgetting(store)
    # اهمیت یکنواخت و مهر زمانی جدا: قدیمی‌ترین‌ها دقیقاً حذف می‌شوند
    from teka_brain.memory.store import Experience
    t0 = time.time()
    for i in range(6):
        e = Experience(tag="ep", payload=f"trans-{i}", kind="transition",
                       importance=0.5, created_at=t0 + i * 100.0)
        store.store_experience(e)
    rep = fg.forget_to_budget(keep=3, policy="fixed")
    active = store.query_experiences(kind="transition", include_archived=False,
                                     order="created_at ASC")
    assert len(active) == 3
    assert [e.payload for e in active] == ["trans-3", "trans-4", "trans-5"]
    store.close()


def test_recovery_from_archive(tmp_path):
    store = MemoryStore(db_path=tmp_path / "f5.db")
    fg = AdaptiveForgetting(store)
    ids = _fill(store, 10)
    fg.forget_to_budget(keep=2)
    archived = [e.id for e in store.query_experiences(kind="transition",
                                                      include_archived=True) if e.archived]
    assert archived
    n = fg.recover()
    assert n == len(archived)
    assert all(not e.archived for e in
               store.query_experiences(kind="transition", include_archived=True))
    store.close()


def test_semantic_backed_experience_protected(tmp_path):
    store = MemoryStore(db_path=tmp_path / "f6.db")
    epi = EpisodicMemory(store)
    cons = Consolidator(store)
    fg = AdaptiveForgetting(store)
    for _ in range(8):
        epi.add_transition(50, 2, 1.0, 51, True, context="c")
    cons.consolidate_once()
    backed_ids = []
    for f in store.get_facts(subject="state:50"):
        backed_ids.extend(f["evidence"])
    rep = fg.forget_to_budget(keep=1)
    for eid in backed_ids:
        e = store.get_experience(eid)
        assert e is not None and not e.archived          # پشتیبان دانش حذف نمی‌شود
    store.close()


def test_math_exp_decay():
    assert math_exp_decay(0, 30) == 1.0
    assert abs(math_exp_decay(30, 30) - 0.5) < 1e-9
    assert math_exp_decay(60, 30) < 0.5
