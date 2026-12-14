# آزمون‌های فاز ۹ TEK01.4.1 - پایایی: پایداری، مهاجرت، بازتولیدپذیری، آفلاین
"""Reliability tests: persistence, schema migration, reproducibility, offline."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.planning import LightweightPlanner
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.store import MemoryStore, SCHEMA_VERSION


def _tmp_db():
    return tempfile.mktemp(suffix="_rel.db")


# ---------------------------------------------------------------------------
# پایداری: رجیستری پس از بستن/بازکردن پایگاه برقرار می‌ماند
# ---------------------------------------------------------------------------

def test_registry_persists_across_reopen():
    db = _tmp_db()
    try:
        s1 = MemoryStore(db_path=db)
        reg1 = RoutineRegistry(s1)
        rec = reg1.register(("up", "right"), contexts={"gridworld": 3},
                            provenance={"source": "persistence-test"})
        for i in range(3):
            reg1.record_outcome(rec.routine_id, success=True,
                                context="gridworld", episode_idx=i)
        v_before = rec.version
        conf_before = reg1.load(rec.routine_id).confidence()
        s1.close()

        s2 = MemoryStore(db_path=db)
        reg2 = RoutineRegistry(s2)
        got = reg2.load(rec.routine_id)
        assert got is not None
        assert got.version == v_before
        assert got.occurrences == 3 and got.successes == 3
        assert got.confidence() == pytest.approx(conf_before)
        assert got.provenance["source"] == "persistence-test"
        s2.close()
    finally:
        Path(db).unlink(missing_ok=True)


def test_schema_version_is_3_and_migrate_from_2():
    db = _tmp_db()
    try:
        s = MemoryStore(db_path=db)
        assert s._schema_version() == SCHEMA_VERSION
        s.close()
        # شبیه‌سازی پایگاه نسخهٔ ۲: پس از بازکردن، به ۳ مهاجرت می‌شود
        con = sqlite3.connect(db)
        con.execute("UPDATE schema_meta SET value='2' WHERE key='schema_version'")
        con.commit()
        con.execute("DROP TABLE routine")          # پایگاه پیش از TEK01.4.1
        con.commit()
        con.close()
        s2 = MemoryStore(db_path=db)
        assert s2._schema_version() == SCHEMA_VERSION
        assert s2.get_routines() == []
        s2.upsert_routine("R(a)", 1, "{}")
        assert s2.count_routines() == 1
        s2.close()
    finally:
        Path(db).unlink(missing_ok=True)


def test_no_data_loss_on_migration():
    db = _tmp_db()
    try:
        s = MemoryStore(db_path=db)
        s.record_event("t", "e", data={"k": 1})
        n_exp = s.count_routines()
        s.close()
        con = sqlite3.connect(db)
        con.execute("UPDATE schema_meta SET value='2' WHERE key='schema_version'")
        con.commit()
        con.close()
        s2 = MemoryStore(db_path=db)
        # جدول تجربه دست‌نخورده مانده است
        con2 = sqlite3.connect(db)
        n_events = con2.execute("SELECT COUNT(*) FROM event_log").fetchone()[0]
        con2.close()
        assert n_events >= 1
        s2.close()
    finally:
        Path(db).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# بازتولیدپذیری: جریان‌های seed مستقل، خروجی قطعی
# ---------------------------------------------------------------------------

def test_selector_and_planner_deterministic_given_seed():
    env = GridWorld(GridWorldConfig(wall_layout="open"), seed=13)
    agent = QLearningAgent(env.n_states, 4, seed=13)
    planner = LightweightPlanner()
    plans = [planner.generate(env, agent, env.reset(), "gridworld")
             for _ in range(3)]
    assert plans[0].chosen.strategy == plans[1].chosen.strategy
    assert plans[0].chosen.steps == plans[1].chosen.steps


def test_derive_seed_official_streams_deterministic():
    a = derive_seed(11, "env:train")
    b = derive_seed(11, "env:train")
    assert a == b
    c = derive_seed(11, "eval-env")
    assert c != a


def test_registry_outcome_math_deterministic():
    db = _tmp_db()
    try:
        outs = []
        for _ in range(2):
            s = MemoryStore(db_path=":memory:")
            reg = RoutineRegistry(s)
            rid = reg.register(("a", "b")).routine_id
            for i in range(10):
                reg.record_outcome(rid, success=(i % 3 != 0),
                                   context="c", episode_idx=i)
            outs.append((reg.load(rid).occurrences,
                         reg.load(rid).successes,
                         round(reg.load(rid).confidence(), 12)))
            s.close()
        assert outs[0] == outs[1]
    finally:
        pass


# ---------------------------------------------------------------------------
# آفلاین: هیچ مسیر شبکه‌ای در هسته
# ---------------------------------------------------------------------------

def test_core_has_no_network_imports():
    """هستهٔ شناختی هیچ import شبکه‌ای ندارد (الزام آفلاین)."""
    import subprocess
    code = (
        "import ast, pathlib, sys\n"
        "NET = {'requests','httpx','socket','urllib','urllib.request','http.client',"
        "'websocket','ftplib','telnetlib','smtplib'}\n"
        "bad=[]\n"
        "for p in pathlib.Path('teka_brain').rglob('*.py'):\n"
        "    t=ast.parse(p.read_text(encoding='utf-8'))\n"
        "    for n in ast.walk(t):\n"
        "        if isinstance(n, ast.Import):\n"
        "            for al in n.names:\n"
        "                if al.name.split('.')[0] in NET: bad.append((str(p), al.name))\n"
        "        elif isinstance(n, ast.ImportFrom):\n"
        "            if (n.module or '').split('.')[0] in NET: bad.append((str(p), n.module))\n"
        "print('NET_IMPORTS:', bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    r = subprocess.run(["python", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_offline_connector_refusal_is_structured_not_crash():
    from teka_brain.ai.connectors import (AuthorizationToken, LanguageConnector)
    c = LanguageConnector("lang")
    tok = AuthorizationToken(capability="language", granted=True)
    r = c.invoke("payload", tok)     # آفلاین پیش‌فرض
    assert r.ok is False
    assert r.error == "offline_mode_no_network"
    assert c.invocation_log == []    # هیچ فراخوانی ثبت نشده
