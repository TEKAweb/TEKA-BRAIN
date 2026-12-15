"""اندازه‌گیری منابع TEK01.3 - بار کاری استاندارد (فاز ۲.۵ و ۱۰).

بار کاری: حلقهٔ شناختی ۲۰۰ اپیزود + تداعی + تثبیت + فراموشی + بازپخش.
خروجی: RAM اوج، CPU، زمان دیواری، اندازهٔ پایگاه‌داده.
معیار پیش‌ثبت‌شده: RAM اوج < 150 MB و CPU < 60 ثانیه (سازگار با ۴ گیگابایت).
اجرا:  python -m teka_brain.experiments.tek01_3_resources.run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from teka_brain.config import derive_seed
from teka_brain.experiments.common import REPO_ROOT, peak_ram_mb, cpu_seconds
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.logging_utils import get_logger

# ---------- ترمیم TD-06 (ممیزی TEK01.5) ----------
# پایگاه‌های موقت هر اجرا در پوشهٔ موقت اختصاصی ساخته می‌شوند و در پایان
# اجرا پاک می‌شوند؛ هیچ حالتی بین اجراها باقی نمی‌ماند (قبلاً مسیرهای ثابت
# زیر results/ بین اجراها ادغام می‌شدند).
_RUN_DIRS: list = []

def _new_run_dir(label: str) -> Path:
    import shutil
    import tempfile as _tf
    d = Path(_tf.mkdtemp(prefix=f"tek01_3_{label}_"))
    _RUN_DIRS.append(d)
    return d

def _cleanup_run_dirs() -> None:
    import shutil
    for d in _RUN_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    _RUN_DIRS.clear()

from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.replay import PrioritizedReplayBuffer
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory
from teka_brain.core.cognitive_loop import CognitiveLoop

RESULTS_DIR = REPO_ROOT / "results" / "tek01_3"

CRITERIA = {
    "question": "آیا بار کاری استاندارد در محدودیت منابع (RAM ۴GB / بدون GPU) جا می‌گیرد؟",
    "peak_ram_mb_max": 150.0,
    "cpu_sec_max": 60.0,
}


def run_workload(log) -> dict:
    store = MemoryStore(db_path=_new_run_dir("resources") / "workload.db")
    epi = EpisodicMemory(store)
    env = GridWorld(GridWorldConfig(), seed=derive_seed(20260314, "env:train"))
    agent = QLearningAgent(env.n_states, env.n_actions,
                           seed=derive_seed(20260314, "agent:q"))
    loop = CognitiveLoop(env, agent, episodic=epi,
                         working=WorkingMemory(capacity=12),
                         metacog=MetacognitiveMonitor(store),
                         replay=PrioritizedReplayBuffer(seed=1),
                         store=store, replay_every=1)
    loop.run(episodes=200)

    eng = AssociationEngine(store)
    ids = [e.id for e in epi.recent(limit=300)]
    eng.associate_co_occurrence(ids)
    eng.decay_cycle()

    cons = Consolidator(store)
    cons_report = cons.consolidate_once()

    fg = AdaptiveForgetting(store)
    forget_report = fg.forget_to_budget(keep=500)

    stats = store.stats()
    result = {
        "episodes": 200,
        "experiences": stats["counts"]["experience"],
        "associations": stats["counts"]["association"],
        "semantic_facts": stats["counts"]["semantic_fact"],
        "consolidation_facts_created": cons_report.facts_created,
        "forgotten_archived": forget_report.archived,
        "db_bytes": stats["db_bytes"],
    }
    store.close()
    return result


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.3-resources")
    try:
        cpu0 = cpu_seconds()
        ram0 = peak_ram_mb()
        workload = run_workload(log)
        cpu = cpu_seconds() - cpu0
        ram = peak_ram_mb()
        verdict = {
            "peak_ram_mb": round(ram, 1), "ram_limit": CRITERIA["peak_ram_mb_max"],
            "cpu_sec": round(cpu, 2), "cpu_limit": CRITERIA["cpu_sec_max"],
            "workload": workload,
            "PASS": ram < CRITERIA["peak_ram_mb_max"] and cpu < CRITERIA["cpu_sec_max"],
        }
        out = RESULTS_DIR / "resources.json"
        out.write_text(json.dumps({"criteria": CRITERIA, "verdict": verdict},
                                  ensure_ascii=False, indent=2), "utf-8")
        log.info("منابع | RAM اوج=%.1f MB | CPU=%.1f s | PASS=%s | خروجی: %s",
                 ram, cpu, verdict["PASS"], out)
        return bool(verdict["PASS"])
    finally:
        _cleanup_run_dirs()


def main() -> int:
    log = get_logger("tek01.3-resources", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
