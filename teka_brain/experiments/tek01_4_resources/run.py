"""اندازه‌گیری منابع TEK01.4 - بار کاری تلفیقی قابلیت‌های تازه.

بار کاری: کشف روتین روی جریان ۲۰۰ اپیزودی + آموزش عامل فهرست-فعال (۱۲۰ اپیزود)
+ انتقال سریع با عامل اپیزودیک‌راهنما.
معیار پیش‌ثبت‌شده: RAM اوج < 200 MB و CPU < 90 ثانیه (سازگار با ۴ گیگابایت / ویندوز ۱۰).
اجرا:  python -m teka_brain.experiments.tek01_4_resources.run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
from teka_brain.experiments.common import REPO_ROOT, cpu_seconds, peak_ram_mb
from teka_brain.experiments.tek01_4_routines.run import _gen_stream
from teka_brain.learning.rl.active_list import ActiveListWatkinsAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import train
from teka_brain.learning.rl.transfer import EpisodicGuidedAgent
from teka_brain.logging_utils import get_logger

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4"

CRITERIA = {
    "question": "آیا بار کاری قابلیت‌های تازهٔ TEK01.4 در محدودیت منابع جا می‌گیرد؟",
    "peak_ram_mb_max": 200.0,
    "cpu_sec_max": 90.0,
}


def run_workload(log) -> dict:
    # ۱) کشف روتین روی جریان E8
    eps = _gen_stream(7)
    from teka_brain.memory.routines import RoutineDiscovery, RoutineDiscoveryConfig
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=20, max_len=6))
    for ctx, seq, ok, ts, _tp in eps:
        rd.observe_episode(ctx, seq, ok, timestamps=ts)
    routines = rd.discover()
    timed = rd.timed_patterns()

    # ۲) آموزش عامل فهرست-فعال
    env = GridWorld(GridWorldConfig(), seed=derive_seed(20260314, "env:train"))
    agent = ActiveListWatkinsAgent(env.n_states, env.n_actions,
                                   seed=derive_seed(20260314, "agent:ql"))
    log_ep = train(env, agent, 120, EvalConfig(eval_every=40, eval_episodes=30),
                   20260314)

    # ۳) انتقال سریع: یک بازوی اپیزودیک‌راهنما با Q پایه
    recs = [(s, a, -0.04) for s in range(81) for a in range(4)]
    t_agent = EpisodicGuidedAgent(81, 4, seed=5, memory_records=recs)
    t_agent.Q = agent.Q.copy()
    t_env = GridWorld(GridWorldConfig(wall_layout="shifted"),
                      seed=derive_seed(20260314, "env:train:shifted"))
    train(t_env, t_agent, 80, EvalConfig(eval_every=40, eval_episodes=30), 20260314)

    return {
        "routines_discovered": len(routines),
        "timed_patterns": len(timed),
        "active_list_final_success": (log_ep.eval_success_rates[-1]
                                      if log_ep.eval_success_rates else 0.0),
        "grid_states": env.n_states,
    }


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.4-resources", log_file=RESULTS_DIR / "run.log")
    cpu0, _ = cpu_seconds(), peak_ram_mb()
    out = run_workload(log)
    peak = peak_ram_mb()
    cpu_used = cpu_seconds() - cpu0
    db_size = sum(f.stat().st_size for f in RESULTS_DIR.rglob("*.db")) / 1024.0
    result = {**out,
              "peak_ram_mb": round(peak, 1),
              "cpu_sec": round(cpu_used, 2),
              "db_kb_total": round(db_size, 1)}
    ok = (peak < CRITERIA["peak_ram_mb_max"] and cpu_used < CRITERIA["cpu_sec_max"])
    log.info("منابع TEK01.4 | RAM اوج=%.1f MB | CPU=%.1f s | PASS=%s",
             peak, cpu_used, ok)
    (RESULTS_DIR / "tek01_4_resources_results.json").write_text(
        json.dumps({"name": "tek01_4_resources", "criteria": CRITERIA,
                    "measurements": [result],
                    "verdict": {"PASS": ok, "peak_ram_mb": result["peak_ram_mb"],
                                "cpu_sec": result["cpu_sec"]}},
                   ensure_ascii=False, indent=2), "utf-8")
    return ok


def main() -> int:
    log = get_logger("tek01.4-resources", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی منابع TEK01.4: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
