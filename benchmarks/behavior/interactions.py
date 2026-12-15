"""TEK01.5.1 فاز ۳ — اثرات تعاملی مؤلفه‌ها (فکتوریل ترکیب).

الزام فاز ۳: اثر صفرِ تکی نباید «بی‌فایدگی» تفسیر شود؛ ترکیب‌ها، هم‌پوشانی
(افزونگی) و انتقال منفی باید جدا آزموده شوند. طرح:

- بازوهای تکیِ «فقط-یک»: only_wm / only_assoc / only_facts / only_plan
- بازوهای حذف: no_wm_guard / no_plan_execution / no_assoc_prior / no_fact_guidance
- ترکیب‌های معنادار: mem_priors (سه پیشین حافظه بدون برنامه) / cognitive_full / legacy
- سناریو: labyrinth (شاخص‌های تعامل در محیط برخورد-محور) — بدون شیفت

تحلیل تعامل: اثر زوجی AB − A − B + base (فراسنجهٔ تعامل کلاسیک) روی
معیارهای کلیدی از دلتای زوجی seed-محور؛ افزونگی = اثر شرطی wm_guard وقتی
plan فعال است در برابر وقتی plan خاموش است (2×2).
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
TRAIN_EPISODES = 120
LAYOUT = "labyrinth"

# روتین ۶-قدمِ راست: در labyrinth واقعاً مؤثر است (کریدور بالایی)
ROUTINE = ("right", "right", "right", "right", "right", "right")

COMBO_ARMS = {
    "legacy": None,
    "cognitive_full": CognitiveDecisionConfig(),
    "only_wm": CognitiveDecisionConfig(wm_guard=True, plan_execution=False,
                                       assoc_prior=False, fact_guidance=False),
    "only_assoc": CognitiveDecisionConfig(wm_guard=False, plan_execution=False,
                                          assoc_prior=True, fact_guidance=False),
    "only_facts": CognitiveDecisionConfig(wm_guard=False, plan_execution=False,
                                          assoc_prior=False, fact_guidance=True),
    "only_plan": CognitiveDecisionConfig(wm_guard=False, plan_execution=True,
                                         assoc_prior=False, fact_guidance=False),
    "no_wm_guard": CognitiveDecisionConfig(wm_guard=False),
    "no_plan_execution": CognitiveDecisionConfig(plan_execution=False),
    "no_assoc_prior": CognitiveDecisionConfig(assoc_prior=False),
    "no_fact_guidance": CognitiveDecisionConfig(fact_guidance=False),
    "mem_priors": CognitiveDecisionConfig(wm_guard=True, plan_execution=False,
                                          assoc_prior=True, fact_guidance=True),
    "no_meta_steering": CognitiveDecisionConfig(meta_steering=False),
}


def run_variant(arm: str, seed: int, executor_on: bool = True) -> dict:
    cfg = COMBO_ARMS[arm]
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(wall_layout=LAYOUT),
                    seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="int")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(ROUTINE, provenance={"source": "interactions"})
    for k in range(8):
        reg.record_outcome(r.routine_id, success=(k < 7),
                           context=f"gridworld:{LAYOUT}", episode_idx=k)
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
        associations=assoc, semantic=semantic,
        executor=executor if executor_on else None,
        planner=planner if executor_on else None,
        consolidate_fn=cons.consolidate_once, store=store, decision=decision)
    t0 = time.monotonic()
    succ, steps = [], []
    for _ in range(TRAIN_EPISODES):
        rr = loop.run_episode()
        succ.append(1.0 if rr["success"] else 0.0)
        steps.append(env.steps)
    out = {"arm": arm, "seed": seed,
           "train_success_rate": round(sum(succ) / len(succ), 4),
           "last40_success": round(sum(succ[-40:]) / 40.0, 4),
           "mean_steps": round(sum(steps) / len(steps), 2),
           "wall_sec": round(time.monotonic() - t0, 2),
           "loop_errors": len(loop.errors)}
    if decision is not None:
        out["decision_counts"] = dict(decision.counts)
    store.close()
    return out


def paired_deltas(rows, arm, ref, key):
    """دلتای زوجی per-seed: arm − ref."""
    by = lambda a: {r["seed"]: r for r in rows if r["arm"] == a}  # noqa: E731
    A, B = by(arm), by(ref)
    return [A[s][key] - B[s][key] for s in sorted(set(A) & set(B))
            if A[s].get(key) is not None and B[s].get(key) is not None]


def interaction_effect(rows, a_on, b_on, key, base_arm="legacy"):
    """فراسنجهٔ تعامل زوجی: (AB − A) − (B − base) بر پایهٔ دلتاهای seed-زوجی."""
    by = lambda a: {r["seed"]: r for r in rows if r["arm"] == a}  # noqa: E731
    AB, A, B, S = by(a_on + "_" + b_on), by(a_on), by(b_on), by(base_arm)
    out = []
    for s in sorted(set(AB) & set(A) & set(B) & set(S)):
        try:
            out.append((AB[s][key] - A[s][key]) - (B[s][key] - S[s][key]))
        except (KeyError, TypeError):
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tek01_5_1/interactions.json")
    args = ap.parse_args()
    rows = []
    for arm in COMBO_ARMS:
        for seed in SEEDS:
            rows.append(run_variant(arm, seed))
            m = rows[-1]
            print("%-18s seed=%-4d succ=%.3f last40=%.2f steps=%.1f w=%.0fs counts=%s"
                  % (arm, seed, m["train_success_rate"], m["last40_success"],
                     m["mean_steps"], m["wall_sec"],
                     m.get("decision_counts", {})), flush=True)
    # تحلیل افزونگی 2×2: wm_guard × plan_execution روی mean_steps و bumps-proxy
    analysis = {"pairwise_deltas": {}, "interaction_terms": {}}
    for key in ("train_success_rate", "last40_success", "mean_steps"):
        for arm in COMBO_ARMS:
            if arm in ("legacy",):
                continue
            d = paired_deltas(rows, arm, "legacy", key)
            if d:
                analysis["pairwise_deltas"]["%s.%s" % (arm, key)] = {
                    "mean": round(sum(d) / len(d), 4),
                    "n": len(d)}
        # تعامل wm × plan با بازوهای ترکیبیِ در دسترس
        ie = interaction_effect(rows, "no_wm_guard", "no_plan_execution",
                                key, "cognitive_full")
        if ie:
            analysis["interaction_terms"]["%s.wm_x_plan" % key] = {
                "mean": round(sum(ie) / len(ie), 4), "n": len(ie),
                "note": "اثرِ حذف‌wm در حضور حذف-plan منهای اثر حذف‌wm تنها"}
        ie2 = interaction_effect(rows, "only_wm", "only_plan", key, "legacy")
        if ie2:
            pass  # بازوهای only_* فکتوریل کامل نیستند؛ فقط گزارش شرطی
    # اثر شرطی افزونگی: اثر wm_guard وقتی plan فعال است (cognitive_full − no_wm_guard)
    # در برابر وقتی plan خاموش است (only_wm+plan? → mem_priors − only_assoc و ...)
    cond = {}
    by = lambda a: {r["seed"]: r for r in rows if r["arm"] == a}  # noqa: E731
    for key in ("mean_steps", "train_success_rate"):
        wm_effect_with_plan = paired_deltas(rows, "no_wm_guard",
                                            "cognitive_full", key)
        wm_effect_wo_plan = paired_deltas(rows, "only_assoc", "mem_priors", key)
        cond[key] = {
            "wm_marginal_with_plan": (round(sum(wm_effect_with_plan)
                                            / len(wm_effect_with_plan), 4)
                                      if wm_effect_with_plan else None),
            "wm_marginal_without_plan": (round(sum(wm_effect_wo_plan)
                                               / len(wm_effect_wo_plan), 4)
                                         if wm_effect_wo_plan else None),
            "redundancy_note": ("اگر اثر شرطیِ با-plan کوچک‌تر از بدون-plan باشد،"
                                " اعتبارسنجی گام برنامه بخشی از وظیفهٔ wm_guard "
                                "را پوشش داده (افزونگی اندازه‌گیری‌شده)")}
    out = {
        "name": "interaction_effects_labyrinth",
        "environment": environment_fingerprint(),
        "config": {"layout": LAYOUT, "train_episodes": TRAIN_EPISODES,
                   "seeds": list(SEEDS), "arms": list(COMBO_ARMS),
                   "routine": list(ROUTINE)},
        "conditional_redundancy": cond,
        "analysis": analysis,
        "measurements": rows,
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
