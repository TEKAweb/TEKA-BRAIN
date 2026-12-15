"""TEK01.5.1 فاز ۲ — آزمایش مؤلفه-محور روی حالت تصمیم شناختی.

طرح: هر سازوکار در یک بازو جدا غیرفعال می‌شود؛ همهٔ بازوها اطلاعات و بودجهٔ
برابر دارند (همان seed محیط/عامل، همان تعداد اپیزود، همان بذر روتین). سه
سناریو با توجیه مستند:

- classic     : بار کاری استاندارد (مقایسه‌پذیر با ablation_TEK01.5) + بازیابی shift
- labyrinth   : کریدورهای اجباری بلند (برخورد-محور) — سازوکار wm_guard و
                اعتبارسنجی گام برنامه باید اینجا معنا پیدا کنند
- restore     : وقفه/بازیابی — سیاست گم می‌شود، حافظه می‌ماند؛ پیشین‌های
                تداعی/دانش (بوت‌استرپ حافظه) فقط اینجا می‌توانند اثر واقعی نشان دهند

آمار: دلتای زوجی به‌ازای هر seed در برابر «cognitive_full»، آزمون جایگشت
علامت-قلاب دوطرفه (2^8) و d کوهن زوجی — بدون وابستگی به scipy.

اجرا: python benchmarks/behavior/component_experiments.py --scenario classic
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import derive_seed
from teka_brain.core.cognitive_loop_v2 import (BaseStage, IntegratedCognitiveLoop)
from teka_brain.core.decision import CognitiveDecisionConfig, CognitiveDecisionPolicy
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.experiments.common import episodes_to_threshold, environment_fingerprint
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

SEEDS = (11, 23, 37, 53, 71, 89, 107, 131)

ARMS = ("legacy", "cognitive_full", "no_wm_guard", "no_assoc_prior",
        "no_fact_guidance", "no_plan_execution", "no_meta_steering",
        "no_routines", "no_planner", "no_consolidation")

SCENARIOS = {
    "classic": {"layout": "classic", "train": 200, "shift_eval": 50},
    "labyrinth": {"layout": "labyrinth", "train": 200, "shift_eval": 0},
    "restore": {"layout": "classic", "train": 150, "restore_wipe": 60},
}

ROUTINES = {
    # روتین راستی‌آزمایی‌شده در زمینهٔ همان چیدمان (7/8 موفق — صادقانه)
    "classic": ("down", "down", "down", "right", "right"),
    "restore": ("down", "down", "down", "right", "right"),
    "labyrinth": ("right", "right", "right", "right", "right", "right"),
}


class BumpCounter(BaseStage):
    """شمارش برخورد واقعی (بدون تغییر رفتار - فقط پوشش ObserveStage)."""

    name = "observe"

    def __init__(self, inner, store=None) -> None:
        super().__init__(store)
        self.inner = inner
        self.bumps = 0
        self.steps = 0

    def run(self, ctx):  # noqa: ANN001
        res = self.inner.run(ctx)
        self.steps += 1
        step = ctx.step_result
        if step is not None and not step.done and step.obs == ctx.state:
            self.bumps += 1
        return res


def build_arm(arm: str, seed: int, scenario: str):
    sc = SCENARIOS[scenario]
    layout = sc["layout"]
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(wall_layout=layout), seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="c51")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    seq = ROUTINES[scenario]
    r = reg.register(seq, provenance={"source": "tek01_5_1_benchmark",
                                      "scenario": scenario})
    for k in range(8):
        reg.record_outcome(r.routine_id, success=(k < 7),
                           context=f"gridworld:{layout}", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1),
                                 metacog=metacog)
    consolidator = Consolidator(store)

    cfg = CognitiveDecisionConfig()
    if arm == "no_wm_guard":
        cfg.wm_guard = False
    elif arm == "no_assoc_prior":
        cfg.assoc_prior = False
    elif arm == "no_fact_guidance":
        cfg.fact_guidance = False
    elif arm == "no_plan_execution":
        cfg.plan_execution = False
    elif arm == "no_meta_steering":
        cfg.meta_steering = False
    decision = None
    if arm != "legacy":
        decision = CognitiveDecisionPolicy(
            cfg=cfg, working=working, episodic=episodic, store=store,
            associations=assoc, semantic=semantic, metacog=metacog, registry=reg)

    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic,
        executor=None if arm == "no_routines" else executor,
        planner=None if arm in ("no_planner", "no_routines") else planner,
        consolidate_fn=None if arm == "no_consolidation"
        else consolidator.consolidate_once,
        store=store, decision=decision)
    # شمارش برخورد: پوشش واقعی ObserveStage (جست‌وجو با نام - نه اندیس)
    observe_stage = next(s for s in loop.stages if s.name == "observe")
    counter = BumpCounter(observe_stage, store)
    loop.replace_stage("observe", counter)
    return {"store": store, "env": env, "agent": agent, "loop": loop,
            "decision": decision, "counter": counter, "reg": reg,
            "semantic": semantic, "assoc": assoc, "working": working,
            "episodic": episodic, "metacog": metacog}


def windowed(xs, w):
    return [sum(xs[i - w:i]) / w for i in range(w, len(xs) + 1)]


def run_variant(arm: str, seed: int, scenario: str) -> dict:
    sc = SCENARIOS[scenario]
    b = build_arm(arm, seed, scenario)
    loop, agent, env = b["loop"], b["agent"], b["env"]
    decision = b["decision"]
    t0 = time.monotonic()
    succ, steps_per_ep = [], []
    for _ in range(sc["train"]):
        r = loop.run_episode()
        succ.append(1.0 if r["success"] else 0.0)
        steps_per_ep.append(env.steps)
    train_success = sum(succ) / len(succ)
    ep90 = episodes_to_threshold(list(range(10, sc["train"] + 1)),
                                 windowed(succ, 10), 0.9)
    out = {"arm": arm, "seed": seed, "scenario": scenario,
           "train_success_rate": round(train_success, 4),
           "episodes_to_90": ep90,
           "mean_steps_per_episode": round(float(np.mean(steps_per_ep)), 2),
           "bumps_per_episode": round(b["counter"].bumps / sc["train"], 2),
           "loop_errors": len(loop.errors),
           "wall_sec": round(time.monotonic() - t0, 2),
           "last50_success": round(sum(succ[-50:]) / 50.0, 4)}
    if decision is not None:
        out["decision_counts"] = dict(decision.counts)
    # بازیابی shift (فقط classic)
    if sc.get("shift_eval"):
        env2 = GridWorld(GridWorldConfig(wall_layout="shifted"), seed=derive_seed(seed, "eval-env"))
        loop2 = IntegratedCognitiveLoop(
            env2, agent, working=b["working"], episodic=b["episodic"],
            metacog=b["metacog"],
            associations=b["assoc"], semantic=b["semantic"],
            store=b["store"], decision=decision)
        succ2 = [1.0 if loop2.run_episode()["success"] else 0.0
                 for _ in range(sc["shift_eval"])]
        out["shift_recovery_success"] = round(sum(succ2) / len(succ2), 4)
    # سناریوی restore: سیاست گم می‌شود، حافظه می‌ماند
    if sc.get("restore_wipe"):
        snap = agent.snapshot()
        import numpy as _np
        snap["Q"] = _np.zeros((env.n_states, 4), dtype=_np.float64).tolist()
        agent.restore(snap)
        agent.epsilon = 1.0            # بازگشت به اکتشاف کامل (شرط عادلانه)
        n_wipe = sc["restore_wipe"]
        t1 = time.monotonic()
        succ_w = []
        for _ in range(n_wipe):
            r = loop.run_episode()
            succ_w.append(1.0 if r["success"] else 0.0)
        out["restore_success_rate"] = round(sum(succ_w) / len(succ_w), 4)
        out["restore_ep90"] = episodes_to_threshold(
            list(range(10, n_wipe + 1)), windowed(succ_w, 10), 0.9)
        out["restore_wall_sec"] = round(time.monotonic() - t1, 2)
        if decision is not None:
            out["restore_decision_counts"] = dict(decision.counts)
    b["store"].close()
    return out


# ---------- آمار بدون وابستگی ----------
def paired_stats(deltas):
    """deltas: دلتای زوجی per-seed (بازو-منهای-مرجع)."""
    n = len(deltas)
    arr = np.asarray(deltas, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    # آزمون جایگشت علامت-قلاب دوطرفه (دقیق تا 2^n)
    flips = min(2 ** n, 4096)
    obs = abs(mean)
    count = 0
    total = 0
    for bits in itertools.product((0, 1), repeat=n):
        v = float(np.dot(arr, [1.0 if b == 0 else -1.0 for b in bits])) / n
        total += 1
        if abs(v) >= obs - 1e-12:
            count += 1
        if total >= flips:
            break
    p = count / total
    d = mean / std if std > 1e-12 else (0.0 if mean == 0 else float("inf"))
    return {"mean_delta": round(mean, 4), "std_delta": round(std, 4),
            "perm_p_two_sided": round(p, 4), "cohens_d": (round(d, 3)
                                                          if d != float("inf")
                                                          else "inf"),
            "n_pairs": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    arms = tuple(a for a in args.arms.split(",") if a)
    sc = SCENARIOS[args.scenario]
    rows = []
    for arm in arms:
        for seed in SEEDS:
            m = run_variant(arm, seed, args.scenario)
            rows.append(m)
            print("%-18s seed=%-4d succ=%.3f ep90=%s steps=%.1f bumps=%.1f w=%.1fs"
                  % (arm, seed, m["train_success_rate"],
                     m["episodes_to_90"], m["mean_steps_per_episode"],
                     m["bumps_per_episode"], m["wall_sec"]), flush=True)
    ref = {r["seed"]: r for r in rows if r["arm"] == "cognitive_full"}
    leg = {r["seed"]: r for r in rows if r["arm"] == "legacy"}
    comparisons = {}
    for metric in ("train_success_rate", "episodes_to_90",
                   "mean_steps_per_episode", "bumps_per_episode",
                   "last50_success", "shift_recovery_success",
                   "restore_success_rate", "restore_ep90"):
        for arm in arms:
            if arm == "cognitive_full":
                continue
            arm_rows = {r["seed"]: r for r in rows if r["arm"] == arm}
            for base_name, base in (("vs_cognitive_full", ref), ("vs_legacy", leg)):
                ds = []
                for s, rr in arm_rows.items():
                    if s in base and base[s].get(metric) is not None \
                            and rr.get(metric) is not None:
                        ds.append(rr[metric] - base[s][metric])
                if ds:
                    comparisons["%s.%s.%s" % (arm, base_name, metric)] = \
                        paired_stats(ds)
    out = {
        "name": "component_experiments_%s" % args.scenario,
        "environment": environment_fingerprint(),
        "config": {"scenario": args.scenario, "scenario_cfg": sc,
                   "seeds": list(SEEDS), "arms": list(arms),
                   "decision_config": CognitiveDecisionConfig().to_dict(),
                   "routine_seeded": list(ROUTINES[args.scenario])},
        "paired_comparisons": comparisons,
        "measurements": rows,
    }
    dest = _REPO / (args.out or ("results/tek01_5_1/component_%s.json"
                                 % args.scenario))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
