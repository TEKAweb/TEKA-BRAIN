"""TEK01.5.1 فاز ۲-الحاق — بازطراحی دروازه‌دار راهبرد برنامه (بر پایهٔ شواهد).

یافتهٔ فاز ۲ (منفی، گزارش‌شده): اجرای همیشه‌گام‌های برنامهٔ policy در
labyrinth اکتشاف را گرسنگانده و یادگیری را خراب کرده است (succ≈0.50 در
برابر legacy≈0.86). بازطراحی مستند: گام‌های برنامه فقط با شواهد کافی اجرا
می‌شوند (plan_min_evidence)؛ زیر دروازه، بازگشت امن به سیاست عامل.

بازوها: legacy / plan_v1_ungated (0.0) / plan_gated_0.35 / plan_gated_0.45
سناریوها: classic و labyrinth · ۸ seed · ۲۰۰ اپیزود
"""
from __future__ import annotations

import argparse
import json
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
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

SEEDS = (11, 23, 37, 53, 71, 89, 107, 131)
TRAIN = 200
LAYOUTS = ("classic", "labyrinth")
ROUTINES = {"classic": ("down", "down", "down", "right", "right"),
            "labyrinth": ("right", "right", "right", "right", "right",
                          "right")}
GATES = {"legacy": None, "plan_v1_ungated": 0.0, "plan_gated_035": 0.35,
         "plan_gated_045": 0.45}


def run_variant(arm: str, seed: int, layout: str) -> dict:
    gate = GATES[arm]
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(wall_layout=layout),
                    seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="pg")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(ROUTINES[layout], provenance={"source": "plan_gating"})
    for k in range(8):
        reg.record_outcome(r.routine_id, success=(k < 7),
                           context=f"gridworld:{layout}", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1),
                                 metacog=metacog)
    cons = Consolidator(store)
    decision = None
    if gate is not None:
        decision = CognitiveDecisionPolicy(
            cfg=CognitiveDecisionConfig(plan_min_evidence=gate),
            working=working, episodic=episodic, store=store,
            associations=assoc, semantic=semantic, metacog=metacog,
            registry=reg)
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, executor=executor,
        planner=planner, consolidate_fn=cons.consolidate_once, store=store,
        decision=decision)
    t0 = time.monotonic()
    succ = []
    for _ in range(TRAIN):
        rr = loop.run_episode()
        succ.append(1.0 if rr["success"] else 0.0)
    out = {"arm": arm, "seed": seed, "layout": layout,
           "train_success_rate": round(sum(succ) / len(succ), 4),
           "last50_success": round(sum(succ[-50:]) / 50.0, 4),
           "ep90": None,
           "wall_sec": round(time.monotonic() - t0, 2)}
    for i in range(10, TRAIN + 1):
        if sum(succ[i - 10:i]) / 10 >= 0.9:
            out["ep90"] = i
            break
    if decision is not None:
        out["decision_counts"] = dict(decision.counts)
    store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tek01_5_1/plan_gating.json")
    args = ap.parse_args()
    rows = []
    for layout in LAYOUTS:
        for arm in GATES:
            for seed in SEEDS:
                rows.append(run_variant(arm, seed, layout))
                m = rows[-1]
                print("%-10s %-16s seed=%-4d succ=%.3f last50=%.2f ep90=%s counts=%s"
                      % (layout, arm, seed, m["train_success_rate"],
                         m["last50_success"], m["ep90"],
                         m.get("decision_counts", {})), flush=True)
    # خلاصهٔ زوجی per-seed در برابر legacy
    import statistics as st
    summary = {}
    for layout in LAYOUTS:
        for arm in GATES:
            ms = [m for m in rows if m["layout"] == layout and m["arm"] == arm]
            summary["%s.%s" % (layout, arm)] = {
                "succ_mean": round(st.mean(m["train_success_rate"] for m in ms), 4),
                "last50_mean": round(st.mean(m["last50_success"] for m in ms), 4),
                "ep90_median": (sorted((m["ep90"] if m["ep90"] else TRAIN + 1)
                                       for m in ms)[len(ms) // 2])}
    out = {
        "name": "plan_gating_redesign",
        "environment": environment_fingerprint(),
        "config": {"layouts": list(LAYOUTS), "train": TRAIN,
                   "seeds": list(SEEDS), "gates": {k: v for k, v in GATES.items()}},
        "summary": summary,
        "measurements": rows,
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
