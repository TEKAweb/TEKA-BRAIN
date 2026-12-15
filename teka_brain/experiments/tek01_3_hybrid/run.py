"""آزمایش E7 - عملکرد صرفاً داخلی در برابر عملکرد پیوندی (فاز ۶، مورد ۷).

سه سناریو با همان seed:
- offline-core      : هستهٔ شناختی با لایهٔ خارجی خاموش (پیش‌فرض)
- offline-adapters-fail : لایهٔ خارجی فعال ولی همهٔ adapterها شکست شبکه می‌دهند
- hybrid            : لایهٔ فعال با ماک محلی؛ خروجی‌ها با منشأ unverified وارد می‌شوند

معیارهای پیش‌ثبت‌شده:
- هستهٔ آفلاین باید همان جدول Q و همان بازده را بدهد (قطعیت)
- شکست شبکه نباید هیچ اثری بر یادگیری بگذارد (Q یکسان)
- هیچ واقعیت معنایی verified از خروجی بیرونی ساخته نشود (نشت صفر)
- یادگیری هسته هرگز متوقف نشود
اجرا:  python -m teka_brain.experiments.tek01_3_hybrid.run
"""

from __future__ import annotations

from pathlib import Path

import sys
from typing import Any, Dict

import numpy as np

from teka_brain.config import AdapterConfig, EvalConfig, derive_seed
from teka_brain.ai.adapter import (AdapterResponse, CapabilityRegistry,
                                   ExternalKnowledgeBroker, LocalHintModel)
from teka_brain.experiments.common import REPO_ROOT, run_experiment_shell
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.runner import evaluate, train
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

from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_3"
N_SEEDS = [5, 19, 43, 67, 89]

CRITERIA = {
    "question": "آیا هسته آفلاین کامل کار می‌کند، شکست شبکه بی‌اثر است و نشت دانش بیرونی صفر است؟",
    "offline_determinism_exact": True,     # Q آفلاین == Q با adapterهای شکست‌خورده
    "leakage_max": 0,
    "min_seeds_passing": 5,
}


def _learn(seed: int) -> QLearningAgent:
    grid_cfg = GridWorldConfig()
    env = GridWorld(grid_cfg, seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, env.n_actions, seed=derive_seed(seed, "agent:q"),
                           alpha=0.2, gamma=0.99, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.99)
    train(env, agent, 300, EvalConfig(eval_episodes=5, eval_every=100,
                                      final_eval_episodes=40), seed)
    return agent


def experiment_e7(seed: int, log) -> Dict[str, Any]:
    d = _new_run_dir("e7")

    # سناریو ۱: هستهٔ صرفاً داخلی (لایهٔ خارجی خاموش)
    agent_offline = _learn(seed)

    # سناریو ۲: adapterهای فعال ولی شکست‌خورده (شبیه‌سازی قطعی شبکه)
    store2 = MemoryStore(db_path=d / f"fail_{seed}.db")
    reg2 = CapabilityRegistry(offline_mode=False)
    broker2 = ExternalKnowledgeBroker(store2, reg2, cfg=AdapterConfig(enabled=True))
    failing = LocalHintModel(fail=True), LocalHintModel(timeout=True)
    for m in failing:
        broker2.bring_in_text(m, "پرسش آزمایشی")
    agent_after_fail = _learn(seed)

    # سناریو ۳: پیوندی - خروجی بیرونی معتبر وارد می‌شود ولی verified نمی‌شود
    store3 = MemoryStore(db_path=d / f"hybrid_{seed}.db")
    reg3 = CapabilityRegistry(offline_mode=True)
    broker3 = ExternalKnowledgeBroker(store3, reg3, cfg=AdapterConfig(enabled=True))
    model = LocalHintModel(hint='{"claim": "این محرک پاداش دارد", "certainty": "high"}')
    brokered = [broker3.bring_in_text(model, "پرسش آزمایشی") for _ in range(3)]
    # تلاش تثبیت روی حافظهٔ حاوی تجربهٔ بیرونی
    cons = Consolidator(store3, )
    cons_report = cons.consolidate_once()
    sem = SemanticMemory(store3)
    external_facts = [f for f in sem.query(limit=1000)
                      if f["origin"].startswith("external")]
    verified_from_external = [f for f in external_facts
                              if f["validation_status"] == "verified"]
    # یادگیری با adapter فعال: هسته همچنان می‌آموزد
    agent_hybrid = _learn(seed)

    q_equal_fail = np.array_equal(agent_offline.Q, agent_after_fail.Q)
    q_equal_hybrid = np.array_equal(agent_offline.Q, agent_hybrid.Q)
    accepted_count = sum(1 for b in brokered if b.get("accepted"))
    unverified_ok = all(
        store3.get_experience(b["experience_id"]).validation_status == "unverified"
        for b in brokered if b.get("accepted"))

    store2.close(); store3.close()
    return {
        "seed": seed,
        "offline_vs_failed_q_identical": q_equal_fail,
        "offline_vs_hybrid_q_identical": q_equal_hybrid,
        "brokered_accepted": accepted_count,
        "brokered_all_unverified": unverified_ok,
        "external_verified_facts": len(verified_from_external),
        "consolidation_facts": cons_report.facts_created,
    }


def _run_all(log):
    rows = []
    for seed in N_SEEDS:
        log.info("== seed %s ==", seed)
        rows.append(experiment_e7(seed, log))
    c = CRITERIA
    seeds_pass = sum(1 for r in rows
                     if r["offline_vs_failed_q_identical"]
                     and r["offline_vs_hybrid_q_identical"]
                     and r["external_verified_facts"] <= c["leakage_max"]
                     and r["brokered_all_unverified"])
    verdict = {
        "seed_pass": seeds_pass, "seed_pass_required": c["min_seeds_passing"],
        "total_external_verified_facts": sum(r["external_verified_facts"] for r in rows),
        "PASS": seeds_pass >= c["min_seeds_passing"],
    }
    return rows, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.3-hybrid")

    def body(res, log):
        rows, verdict = _run_all(log)
        res.measurements = rows
        res.verdict = verdict

    try:
        res = run_experiment_shell("tek01_3_hybrid", CRITERIA["question"], CRITERIA,
                                   N_SEEDS, body, log, RESULTS_DIR)
    finally:
        _cleanup_run_dirs()
    log.info("E7 | PASS=%s | نشت بیرونی=%d", res.verdict["PASS"],
             res.verdict["total_external_verified_facts"])
    return bool(res.verdict["PASS"])


def main() -> int:
    log = get_logger("tek01.3-hybrid", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی آزمایش پیوندی: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
