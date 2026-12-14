"""آزمون‌های فروشگاه حافظهٔ نسخهٔ ۲: مهاجرت، تراکنش، صادرات/واردات، پشتیبان."""

import json
import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from teka_brain.memory.store import (Experience, MemoryStore,
                                     MemoryStoreError, SCHEMA_VERSION)


def _mk(tmp_path, name="m.db"):
    return MemoryStore(db_path=tmp_path / name)


# ---------------- مهاجرت v1 -> v2 ----------------

def test_migration_from_tek01_2_schema_preserves_data(tmp_path):
    p = tmp_path / "legacy.db"
    cx = sqlite3.connect(str(p))
    cx.executescript("""
        CREATE TABLE experience (id TEXT PRIMARY KEY, tag TEXT NOT NULL,
            payload TEXT NOT NULL, created_at REAL NOT NULL);
        INSERT INTO experience VALUES ('old1', 'tek01_2', '{"episode": 1}', 1000.0);
        INSERT INTO experience VALUES ('old2', 'tek01_2', '{"episode": 2}', 1001.0);
    """)
    cx.commit(); cx.close()
    ms = MemoryStore(db_path=p)
    assert ms._schema_version() == SCHEMA_VERSION
    rows = ms.recall_by_tag("tek01_2", limit=10)
    assert len(rows) == 2
    assert all(e.payload_hash != "" for e in rows)
    ms.close()


def test_fresh_db_directly_at_v2(tmp_path):
    ms = _mk(tmp_path)
    assert ms._schema_version() == SCHEMA_VERSION
    ms.close()


# ---------------- تراکنش ----------------

def test_transaction_rollback_on_error(tmp_path):
    ms = _mk(tmp_path)
    ms.store("t", "a")
    with pytest.raises(RuntimeError):
        with ms.transaction() as cx:
            cx.execute("INSERT INTO experience (id, tag, payload, payload_hash, created_at) "
                       "VALUES ('x','t','b','hb',1)")
            raise RuntimeError("شکست نیمه‌راه")
    assert ms.count() == 1     # درج نیمه‌کاره برگردانده شد
    ms.close()


def test_store_many_is_atomic(tmp_path):
    ms = _mk(tmp_path)
    exps = [Experience(tag="batch", payload=f"p{i}") for i in range(50)]
    ins, dup = ms.store_many(exps)
    assert ins == 50 and dup == 0
    ins2, dup2 = ms.store_many(exps)
    assert ins2 == 0 and dup2 == 50
    ms.close()


# ---------------- بازیابی و کمانچه ----------------

def test_archive_and_recover(tmp_path):
    ms = _mk(tmp_path)
    ids = [ms.store("t", f"p{i}") for i in range(5)]
    ms.archive(ids[:3])
    assert len(ms.query_experiences(tag="t", include_archived=False)) == 2
    assert len(ms.query_experiences(tag="t", include_archived=True)) == 5
    ms.archive(ids[:3], unarchive=True)
    assert len(ms.query_experiences(tag="t", include_archived=False)) == 5
    ms.close()


def test_touch_updates_access_stats(tmp_path):
    ms = _mk(tmp_path)
    eid = ms.store("t", "payload")
    time.sleep(0.01)
    ms.touch([eid]); ms.touch([eid])
    e = ms.get_experience(eid)
    assert e.access_count == 2 and e.last_access >= e.created_at
    ms.close()


# ---------------- صادرات/واردات و پشتیبان ----------------

def test_export_import_roundtrip(tmp_path):
    ms = _mk(tmp_path)
    ms.store("t", "p1")
    ms.store("t2", "p2")
    ms.record_event("test", "hello", data={"k": 1})
    out = ms.export_jsonl(tmp_path / "dump.jsonl")
    ms2 = MemoryStore(db_path=tmp_path / "m2.db")
    res = ms2.import_jsonl(out)
    assert res["imported"] >= 3
    assert ms2.count() == ms.count()
    ms.close(); ms2.close()


def test_backup_restore_preserves_content(tmp_path):
    ms = _mk(tmp_path)
    ms.store("t", "precious")
    backup = ms.backup_to(tmp_path / "backup.db")
    ms.store("t", "post-backup")
    assert ms.count() == 2
    # شبیه‌سازی آسیب: بازنویسی از پشتیبان
    ms.close()
    import shutil
    shutil.copy(backup, ms.db_path)
    ms2 = MemoryStore(db_path=ms.db_path)
    assert ms2.count() == 1
    assert ms2.recall_by_tag("t")[0].payload == "precious"
    ms2.close()


# ---------------- رویداد، تصمیم، تثبیت، هدف ----------------

def test_event_log_queries(tmp_path):
    ms = _mk(tmp_path)
    ms.record_event("c1", "e1", level="info", data={"x": 1})
    ms.record_event("c2", "e2", level="error", data={"x": 2})
    assert len(ms.get_events(channel="c1")) == 1
    assert len(ms.get_events(level="error")) == 1
    assert len(ms.get_events(limit=1)) == 1
    ms.close()


def test_decision_log_roundtrip(tmp_path):
    ms = _mk(tmp_path)
    did = ms.log_decision("ctx", ["m1"], ["ev1"], "greedy", 0.7, "0.4")
    ms.update_decision_actual(did, "return=0.4, success=True")
    d = ms.get_decisions()[0]
    assert d["actual"].startswith("return=0.4")
    ms.close()


def test_goal_crud(tmp_path):
    ms = _mk(tmp_path)
    gid = ms.add_goal("هدف آزمایشی", priority=0.7, criteria={"metric": "progress", ">=": 1.0})
    ms.update_goal(gid, progress=0.5)
    ms.update_goal(gid, status="completed")
    goals = ms.get_goals(status="completed")
    assert len(goals) == 1 and goals[0]["progress"] == 0.5
    ms.close()


# ---------------- یکپارچگی و آمار ----------------

def test_integrity_check_ok(tmp_path):
    ms = _mk(tmp_path)
    assert ms.integrity_check() == "ok"
    st = ms.stats()
    assert st["schema_version"] == SCHEMA_VERSION
    assert "experience" in st["counts"]
    ms.close()


def test_experience_validation_rejects_bad_enum(tmp_path):
    ms = _mk(tmp_path)
    with pytest.raises(MemoryStoreError):
        ms.store_experience(Experience(tag="t", payload="p", temporal_state="future"))
    with pytest.raises(MemoryStoreError):
        ms.store_experience(Experience(tag="t", payload="p", validation_status="maybe"))
    ms.close()


def test_association_upsert_and_bump_bounds(tmp_path):
    ms = _mk(tmp_path)
    ms.add_association("a", "b", "co-occurrence", 0.3, support_delta=1)
    ms.add_association("a", "b", "co-occurrence", 0.3, support_delta=1)  # upsert
    rows = ms.get_associations_from("a")
    assert len(rows) == 1 and rows[0]["weight"] == 0.3 and rows[0]["support"] == 2
    ms.bump_association("a", "b", "co-occurrence", 0.5)     # w += 0.5 => 0.8
    assert ms.get_associations_from("a")[0]["weight"] == 0.8
    ms.bump_association("a", "b", "co-occurrence", -2.0)    # گیره در 0
    assert ms.get_associations_from("a")[0]["weight"] == 0.0
    ms.close()


def test_semantic_fact_upsert_merges_evidence(tmp_path):
    ms = _mk(tmp_path)
    fid1, new1 = ms.upsert_fact("s", "p", "o", 0.5, ["e1"], "internal", "unverified")
    fid2, new2 = ms.upsert_fact("s", "p", "o", 0.7, ["e2"], "internal", "unverified")
    assert not new2 and fid1 == fid2
    f = ms.get_fact(fid1)
    assert f["evidence_count"] == 2 and set(f["evidence"]) == {"e1", "e2"}
    ms.close()


def test_supersede_preserves_history(tmp_path):
    ms = _mk(tmp_path)
    f1, _ = ms.upsert_fact("s", "p", "o1", 0.5, ["e1"])
    f2, _ = ms.upsert_fact("s", "p", "o2", 0.9, ["e2"])
    ms.supersede_fact(f1, f2, "شواهد قوی‌تر")
    d = ms.get_fact(f1)
    assert d["superseded_by"] == f2
    assert d["history"][-1]["rationale"] == "شواهد قوی‌تر"
    assert ms.get_fact(f2)["superseded_by"] is None   # ادعای رقیب حفظ شده
    ms.close()


def test_skill_versioning_and_rollback(tmp_path):
    ms = _mk(tmp_path)
    ms.save_skill("skill-a", "{}", {"success_rate": 0.5})
    ms.save_skill("skill-a", '{"v":2}', {"success_rate": 0.9})
    cur = ms.load_skill("skill-a")
    assert cur["version"] == 2 and cur["benchmark"]["success_rate"] == 0.9
    assert ms.rollback_skill("skill-a", 1)
    cur = ms.load_skill("skill-a")
    assert cur["version"] == 1
    hist = ms.skill_history("skill-a")
    assert len(hist) == 2
    ms.close()


def test_consolidation_undo_reversibility(tmp_path):
    ms = _mk(tmp_path)
    fid, _ = ms.upsert_fact("s", "p", "o", 0.8, ["e1"], "consolidation", "verified")
    cid = ms.log_consolidation("consolidate", [fid], {})
    n = ms.undo_consolidation(cid)
    assert n == 1
    d = ms.get_fact(fid)
    assert d["superseded_by"] == "__undone__"          # منسوخ، نه حذف
    assert ms.get_consolidation_history()[0]["action"] == "undo"
    ms.close()
