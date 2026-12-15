"""TEK01.6 فاز ۰ — پروب رفتاری پیش‌از-تغییر (Baseline behavioral probe).

هدف: بازتولید شواهد رفتاری ثبت‌شدهٔ TEK01.5.1 روی baseline تأییدشده و ثبت
«پیش‌از-تغییر» برای مقایسهٔ کنترل‌شدهٔ بازطراحی‌های فاز ۱ (نگهبان WM و
قرارداد ماسک اکشن). هیچ بازوی جدیدی در این پروب اجرا نمی‌شود؛ فقط بازوهای
اندازه‌گیری‌شدهٔ قبلی.

بازوها: legacy / wm_episode_v1 / wm_recent_v2
سناریوها: classic و labyrinth · seedهای مستقل · ۲۰۰ اپیزود

خروجی: results/tek01_6/probe_baseline.json + خلاصهٔ چاپی
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.decision import CognitiveDecisionConfig, CognitiveDecisionPolicy
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.experiments.common import environment_fingerprint
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

SEEDS = (11, 23, 37, 53)
TRAIN = 200
LAYOUTS = ("classic", "labyrinth")
ROUTINES = {"classic": ("down", "down", "down", "right", "right"),
            "labyrinth": ("right", "right", "right", "right", "right",
                          "right")}
ARMS = {
    "legacy": None,
    "wm_episode_v1": CognitiveDecisionConfig(
        wm_ban_scope="episode", plan_execution=False, assoc_prior=False,
        fact_guidance=False),
    "wm_recent_v2": CognitiveDecisionConfig(
        wm_ban_scope="recent", plan_execution=False, assoc_prior=False,
        fact_guidance=False),
    # TEK01.6 فاز ۱.۳ — بازطراحی وزنی (پیش‌فرض جدید)
    "wm_weighted": CognitiveDecisionConfig(
        wm_ban_scope="weighted", plan_execution=False, assoc_prior=False,
        fact_guidance=False),
}


def run_variant(arm: str, seed: int, layout: str) -> dict:
    cfg = ARMS[arm]
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(wall_layout=layout),
                    seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="b0")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(ROUTINES[layout], provenance={"source": "tek01_6_probe"})
    for k in range(8):
        reg.record_outcome(r.routine_id, success=(k < 7),
                           context=f"gridworld:{layout}", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1))
    decision = None
    if cfg is not None:
        decision = CognitiveDecisionPolicy(
            cfg=cfg, working=working, episodic=episodic, store=store,
            associations=assoc, semantic=semantic, metacog=metacog,
            registry=reg)
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, executor=executor,
        planner=planner, store=store, decision=decision)
    rets, succs, steps = [], [], []
    t0 = time.perf_counter()
    for _ep in range(TRAIN):
        out = loop.run_episode()
        rets.append(out["return"])
        succs.append(1 if out["success"] else 0)
        steps.append(len([e for e in loop.errors if False]) if False else 0)
    elapsed = time.perf_counter() - t0
    # شمارش گام‌ها: از رویدادهای فروشگاه دقیق‌تر است؛ اینجا از بردار موفقیت
    # استفاده می‌کنیم و طول اپیزود را جداگانه نمی‌نگاریم (پروب سبک).
    last50 = slice(-50, None)
    return {
        "arm": arm, "seed": seed, "layout": layout,
        "success_rate_all": round(sum(succs) / len(succs), 4),
        "success_rate_last50": round(sum(succs[last50]) / 50, 4),
        "mean_return_all": round(statistics.fmean(rets), 4),
        "mean_return_last50": round(statistics.fmean(rets[last50]), 4),
        "episodes": TRAIN, "elapsed_s": round(elapsed, 2),
        "decision_sources": dict(decision.counts) if decision else {},
    }


def main() -> int:
    global SEEDS, TRAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_REPO / "results" / "tek01_6"
                                         / "probe_baseline.json"))
    ap.add_argument("--seeds", default="11,23,37,53")
    ap.add_argument("--train", type=int, default=TRAIN)
    ap.add_argument("--arms", default="", help="فقط این بازوها اجرا شود (جدا با کاما)")
    args = ap.parse_args()

    SEEDS = tuple(int(x) for x in args.seeds.split(","))
    TRAIN = args.train
    arms = ({k: ARMS[k] for k in args.arms.split(",") if k in ARMS}
            if args.arms else ARMS)

    rows = []
    for layout in LAYOUTS:
        for arm in arms:
            for seed in SEEDS:
                r = run_variant(arm, seed, layout)
                rows.append(r)
                print(f"{layout:10s} {arm:16s} seed={seed:4d} "
                      f"succ50={r['success_rate_last50']:.2f} "
                      f"ret50={r['mean_return_last50']:+.2f} "
                      f"({r['elapsed_s']}s)", flush=True)

    # تجمیع بر پایهٔ (layout, arm)
    summary = {}
    for layout in LAYOUTS:
        for arm in arms:
            sel = [r for r in rows
                   if r["layout"] == layout and r["arm"] == arm]
            summary[f"{layout}/{arm}"] = {
                "success_rate_last50_mean": round(
                    statistics.fmean([r["success_rate_last50"] for r in sel]), 4),
                "success_rate_last50_sd": round(
                    statistics.stdev([r["success_rate_last50"] for r in sel]), 4)
                    if len(sel) > 1 else 0.0,
                "mean_return_last50_mean": round(
                    statistics.fmean([r["mean_return_last50"] for r in sel]), 4),
                "seeds": len(sel),
            }
    print("\n=== SUMMARY (mean over seeds) ===")
    for k, v in summary.items():
        print(f"{k:32s} succ50={v['success_rate_last50_mean']:.3f}"
              f"±{v['success_rate_last50_sd']:.3f} "
              f"ret50={v['mean_return_last50_mean']:+.2f}")

    out = {
        "meta": {
            "phase": "TEK01.6 behavioral probe (pre/post-change evidence)",
            "train_episodes": TRAIN, "seeds": list(SEEDS),
            "layouts": list(LAYOUTS), "arms": list(arms),
            "environment": environment_fingerprint(),
        },
        "summary": summary,
        "rows": rows,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
