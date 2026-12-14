"""آزمون CLI (فاز ۸) و آزمون بازگشت TEK01.2 (سازگاری رو به عقب)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from teka_brain.cli import main as cli_main
from teka_brain.memory.store import MemoryStore


def _seed_db(tmp_path):
    store = MemoryStore(db_path=tmp_path / "cli.db")
    store.store("episodic:c", '{"state": 1}')
    store.record_event("loop", "cycle_complete", data={"episode": 0})
    fid, _ = store.upsert_fact("state:1", "action:3", "outcome:reward", 0.8, ["e1"],
                               "consolidation", "verified")
    store.close()
    return tmp_path / "cli.db"


def test_cli_status_and_integrity(tmp_path):
    db = _seed_db(tmp_path)
    assert cli_main(["--db", str(db), "status"]) == 0
    assert cli_main(["--db", str(db), "integrity"]) == 0


def test_cli_knowledge_and_memory_stats(tmp_path, capsys):
    db = _seed_db(tmp_path)
    assert cli_main(["--db", str(db), "memory-stats"]) == 0
    out = capsys.readouterr().out
    assert "حافظهٔ اپیزودیک" in out
    assert cli_main(["--db", str(db), "knowledge"]) == 0
    out = capsys.readouterr().out
    assert "outcome:reward" in out


def test_cli_backup_then_restore(tmp_path):
    db = _seed_db(tmp_path)
    backup = tmp_path / "backup.db"
    assert cli_main(["--db", str(db), "backup", "--out", str(backup)]) == 0
    assert backup.exists() and backup.stat().st_size > 0
    # بازیابی در پایگاه تازه و مقایسه محتوا
    restored = tmp_path / "restored.db"
    assert cli_main(["--db", str(restored), "restore", "--path", str(backup)]) == 0
    s = MemoryStore(db_path=restored)
    assert s.count() == 1
    s.close()


def test_cli_experiments_listing(tmp_path, capsys):
    db = _seed_db(tmp_path)
    assert cli_main(["--db", str(db), "experiments"]) == 0
    out = capsys.readouterr().out
    assert "tek01_2" in out


def test_cli_no_cognitive_logic_in_module():
    """جداسازی هسته/رابط: CLI فقط می‌خواند؛ عامل RL را import نمی‌کند."""
    src = Path("teka_brain/cli.py").read_text("utf-8")
    assert " WatkinsQLambdaAgent" not in src
    assert "epsilon" not in src


# ---------------- بازگشت TEK01.2 ----------------

def test_tek01_2_results_file_untouched():
    """نتایج منتشرشدهٔ TEK01.2 بدون تغییر مانده‌اند."""
    p = Path("results/tek01_2/results.json")
    d = json.loads(p.read_text("utf-8"))
    assert d["verdict"]["PASS"] is True
    assert d["agents"]["q_learning"]["final"]["mean_return"] == 0.4
    assert d["optimal_path_length"] == 16


def test_tek01_2_still_learns_after_repairs():
    """عامل ترمیم‌شده همچنان به نرخ موفقیت کامل می‌رسد (سازگاری رفتاری)."""
    from teka_brain.config import EvalConfig
    from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.runner import train, evaluate

    cfg = EvalConfig(eval_episodes=10, eval_every=50, final_eval_episodes=40)
    env = GridWorld(GridWorldConfig(), seed=7)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=7,
                           alpha=0.2, gamma=0.99, epsilon_start=1.0,
                           epsilon_min=0.05, epsilon_decay=0.99)
    train(env, agent, 400, cfg, base_seed=20260314)
    final = evaluate(env, agent, cfg.final_eval_episodes, base_seed=20260314)
    assert final.success_rate >= 0.9
    assert final.mean_return >= 0.9 * 0.4


def test_reproducibility_with_independent_seeds_stable():
    """پایداری بین seedهای مستقل (S1 ممیزی): چند seed همه به موفقیت می‌رسند."""
    from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.runner import train, evaluate
    from teka_brain.config import EvalConfig

    cfg = EvalConfig(eval_episodes=5, eval_every=100, final_eval_episodes=25)
    for seed in (1, 7, 42, 1234):
        env = GridWorld(GridWorldConfig(), seed=seed)
        agent = QLearningAgent(env.n_states, env.n_actions, seed=seed,
                               alpha=0.2, gamma=0.99, epsilon_start=1.0,
                               epsilon_min=0.05, epsilon_decay=0.99)
        train(env, agent, 500, cfg, base_seed=seed)
        final = evaluate(env, agent, cfg.final_eval_episodes, base_seed=seed)
        assert final.success_rate >= 0.8, f"seed={seed} شکست خورد: {final.success_rate}"
