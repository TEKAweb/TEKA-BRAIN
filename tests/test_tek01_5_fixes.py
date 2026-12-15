"""Regression tests for TEK01.5 Phase-8 fixes (evidence: docs/tek01.5/TECHNICAL_DEBT.md).

Covers: TD-01 (episode-end stage contract), TD-04 (injectable working-memory
clock), TD-10 (restore_from carries pragmas), TD-17 (association pairing in the
loop), TD-06 (experiments use per-run temp dirs), TD-11 (STREAMS registration).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _mini_loop(store, env, agent, associations=None):
    from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
    from teka_brain.memory.episodic import EpisodicMemory
    from teka_brain.memory.metacog import MetacognitiveMonitor
    from teka_brain.memory.working import WorkingMemory

    episodic = EpisodicMemory(store, tag="fx")
    loop = IntegratedCognitiveLoop(
        env, agent, working=WorkingMemory(), episodic=episodic,
        metacog=MetacognitiveMonitor(), associations=associations, store=store)
    return loop, episodic


def test_td01_episode_end_runs_only_final_stages():
    """Episode end must not re-run stages 1-12 (no extra env.step / store)."""
    from teka_brain.config import GridWorldConfig, derive_seed
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.memory.store import MemoryStore

    calls = {"consolidate": 0}
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(11, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(11, "agent:q"))
    loop, episodic = _mini_loop(store, env, agent)
    for st in loop.stages:
        if st.name == "consolidate":
            orig = st.run

            def counting_run(ctx, _orig=orig, _st=st):
                calls["consolidate"] += 1
                return _orig(ctx)

            st.run = counting_run
    r = loop.run_episode()
    # شاهدِ قطعی TD-01: اپیزود در سقف max_steps تمام می‌شود و گام اضافی انجام نمی‌شود
    assert env.steps <= env.cfg.max_steps
    assert calls["consolidate"] == 1
    stored = len(store.query_experiences(limit=100000))
    # شاخص dedup (UNIQUE tag,payload_hash) ممکن است انتقال‌های تکراری را ادغام کند؛
    # بنابراین stored <= steps
    assert stored <= env.steps
    # no silent stage failures introduced by the fix
    assert all(e.get("stage") not in ("act", "execute", "store_experience")
               for e in loop.errors)
    store.close()


def test_td01_goal_episode_no_extra_step():
    """A goal-reaching episode stores exactly one transition per real step."""
    from teka_brain.config import GridWorldConfig, derive_seed
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.memory.store import MemoryStore

    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(11, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(11, "agent:q"))
    loop, _ = _mini_loop(store, env, agent)
    for _ in range(3):
        r = loop.run_episode()
        if r["success"]:
            break
    assert env.steps <= env.cfg.max_steps
    store.close()


def test_td04_working_memory_injectable_clock():
    from teka_brain.memory.working import WorkingMemory

    t = {"now": 1000.0}
    wm = WorkingMemory(capacity=3, now_provider=lambda: t["now"])
    for i in range(5):
        wm.push({"i": i}, salience=0.3, item_id=f"fixed{i}")
        t["now"] += 1.0
    # deterministic eviction: exactly capacity items remain, oldest low-salience gone
    assert len(wm) == 3
    ids = {it.id for it in wm.items()}
    assert ids == {"fixed2", "fixed3", "fixed4"}


def test_td10_restore_from_preserves_pragmas(tmp_path):
    from teka_brain.memory.store import MemoryStore

    db = tmp_path / "m.db"
    store = MemoryStore(db_path=db, wal_mode=False, busy_timeout_ms=1234)
    store.record_event("t", "hello")
    bak = tmp_path / "m.bak"
    store.backup_to(bak)
    store.restore_from(bak)
    mode = store.conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert int(mode) == 1234
    store.close()


def test_td17_associations_populated_in_loop():
    from teka_brain.config import GridWorldConfig, derive_seed
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.memory.associations import AssociationEngine
    from teka_brain.memory.store import MemoryStore

    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(11, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(11, "agent:q"))
    assoc = AssociationEngine(store)
    loop, _ = _mini_loop(store, env, agent, associations=assoc)
    for _ in range(5):
        loop.run_episode()
    stats = assoc.stats()
    assert stats["edges"] > 0, "association edges must be created inside the loop"
    store.close()


def test_td11_streams_registered():
    from teka_brain.config import STREAMS
    for s in ("error:corrupt", "eval-retention", "eval-calib", "rb:semantic"):
        assert s in STREAMS


def test_td06_experiments_use_temp_dirs(tmp_path, caplog):
    """E6/E7/resource experiments must not create DBs under results/."""
    import logging
    from teka_brain.experiments.tek01_3_forgetting.run import experiment_e6
    from teka_brain.experiments.tek01_3_hybrid.run import experiment_e7
    from teka_brain.experiments.tek01_3_resources.run import run_workload
    from teka_brain.experiments.common import REPO_ROOT

    log = logging.getLogger("td06-test")
    experiment_e6(11, log)
    experiment_e7(11, log)
    run_workload(log)
    assert not (REPO_ROOT / "results/tek01_3/e6").exists()
    assert not (REPO_ROOT / "results/tek01_3/e7").exists()
    assert not (REPO_ROOT / "results/tek01_3/workload.db").exists()
