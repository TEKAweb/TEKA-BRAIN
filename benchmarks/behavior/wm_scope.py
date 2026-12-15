"""TEK01.5.1 فاز ۳-الحاق — بازطراحی دامنهٔ نگهبان برخورد (بر پایهٔ فکتوریل).

یافتهٔ فکتوریل labyrinth (منفی، مستند): ممنوعیت اپیزود-کامل (v1) در مارپیچ
متراکم انباشته می‌شود، نمونه‌گیری را به حلقهٔ اجباری می‌برد و موفقیت را از
0.77 به 0.41 می‌ریزد (تمام بازوهای با نگهبان ≈0.41-0.45، بدون نگهبان ≈0.77).
بازطراحی: دامنهٔ "recent" — فقط آخرین برخورد هر وضعیت ممنوع است.

بازوها: legacy / wm_episode (v1) / wm_recent (v2) / wm_recent+گated-برنامه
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
ARMS = {
    "legacy": None,
    "wm_episode_v1": CognitiveDecisionConfig(
        wm_ban_scope="episode", plan_execution=False, assoc_prior=False,
        fact_guidance=False),
    "wm_recent_v2": CognitiveDecisionConfig(
        wm_ban_scope="recent", plan_execution=False, assoc_prior=False,
        fact_guidance=False),
    "wm_recent_plus_gated_plan": CognitiveDecisionConfig(
        wm_ban_scope="recent", plan_execution=True, plan_min_evidence=0.35,
        assoc_prior=False, fact_guidance=False),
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
    episodic = EpisodicMemory(store, tag="ws")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(ROUTINES[layout], provenance={"source": "wm_scope"})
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
    if cfg is not None:
        decision = CognitiveDecisionPolicy(
            cfg=cfg, working=working, episodic=episodic, store=store,
            associations=assoc, semantic=semantic, metacog=metacog, registry=reg)
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, executor=executor,
        planner=planner, consolidate_fn=cons.consolidate_once, store=store,
        decision=decision)
    t0 = time.monotonic()
    succ, bumps = [], [0]
    for _ in range(TRAIN):
        rr = loop.run_episode()
        succ.append(1.0 if rr["success"] else 0.0)
        bumps[0] += rr.get("stage_stats", {}).get("execute", {}).get("calls", 0)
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
    ap.add_argument("--out", default="results/tek01_5_1/wm_scope.json")
    args = ap.parse_args()
    rows = []
    for layout in LAYOUTS:
        for arm in ARMS:
            for seed in SEEDS:
                rows.append(run_variant(arm, seed, layout))
                m = rows[-1]
                print("%-10s %-26s seed=%-4d succ=%.3f last50=%.2f ep90=%s counts=%s"
                      % (layout, arm, seed, m["train_success_rate"],
                         m["last50_success"], m["ep90"],
                         m.get("decision_counts", {})), flush=True)
    import statistics as st
    summary = {}
    for layout in LAYOUTS:
        for arm in ARMS:
            ms = [m for m in rows if m["layout"] == layout and m["arm"] == arm]
            summary["%s.%s" % (layout, arm)] = {
                "succ_mean": round(st.mean(m["train_success_rate"] for m in ms), 4),
                "last50_mean": round(st.mean(m["last50_success"] for m in ms), 4),
                "ep90_median": (sorted((m["ep90"] if m["ep90"] else TRAIN + 1)
                                       for m in ms)[len(ms) // 2])}
    out = {
        "name": "wm_ban_scope_redesign",
        "environment": environment_fingerprint(),
        "config": {"layouts": list(LAYOUTS), "train": TRAIN,
                   "seeds": list(SEEDS),
                   "arms": {k: (v.to_dict() if v else None)
                            for k, v in ARMS.items()}},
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
