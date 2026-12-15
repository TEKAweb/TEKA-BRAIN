"""TEK01.5.1 Phase 0 probe — runtime evidence for why each of the seven
components is behaviorally inert in the TEK01.5 ablation setup.

Probes (each prints measured facts, no assumptions):
  P1  routine selector score/context-fit on the ablation workload
  P2  planner strategy distribution over training episodes
  P3  downstream consumers of ctx.wm_items / ctx.associated / ctx.knowledge
  P4  consolidation facts created in-loop and whether any stage reads them
  P5  metacognition record counts vs. number of decisions influenced
  P6  static consumer counts across teka_brain source
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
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

SEED = 11
EPISODES = 60


def build(seed: int):
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="probe")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(("down", "down", "down", "right", "right"),
                     provenance={"source": "probe"})
    for k in range(6):
        reg.record_outcome(r.routine_id, success=(k < 4),
                           context="gridworld", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1))
    consolidator = Consolidator(store)
    loop = IntegratedCognitiveLoop(env, agent, working=working,
                                   episodic=episodic, metacog=metacog,
                                   associations=assoc, semantic=semantic,
                                   executor=executor, planner=planner,
                                   consolidate_fn=consolidator.consolidate_once,
                                   store=store)
    return loop, reg, planner, executor, store, assoc, semantic, metacog, consolidator


def main() -> int:
    loop, reg, planner, executor, store, assoc, semantic, metacog, cons = build(SEED)

    act_stage = next(s for s in loop.stages if s.name == "act")
    real_act_run = act_stage.run
    strategy_traffic = Counter()

    def counted_act_run(ctx):
        res = real_act_run(ctx)
        plan = ctx.plan
        strat = plan.chosen.strategy if plan is not None else "no_plan"
        used_routine = (ctx.action is not None and plan is not None
                        and plan.chosen.strategy == "routine"
                        and ctx.routine_record is not None)
        strategy_traffic["routine_executed" if used_routine else strat] += 1
        return res

    act_stage.run = counted_act_run  # type: ignore[method-assign]

    sel_reasons = Counter()
    plan_strategies = Counter()
    wm_sizes, assoc_sizes, know_sizes = [], [], []

    for st in loop.stages:
        if st.name in ("routine_select", "plan", "wm_retrieve",
                       "associative_retrieve", "knowledge_retrieve"):
            real_run = st.run

            def wrap(run=real_run, name=st.name):
                def inner(ctx):
                    out = run(ctx)
                    if name == "routine_select":
                        sel_reasons[getattr(ctx.selection, "reason", "none")] += 1
                    elif name == "plan":
                        plan_strategies[ctx.plan.chosen.strategy] += 1
                    elif name == "wm_retrieve":
                        wm_sizes.append(len(ctx.wm_items))
                    elif name == "associative_retrieve":
                        assoc_sizes.append(len(ctx.associated))
                    elif name == "knowledge_retrieve":
                        know_sizes.append(len(ctx.knowledge))
                    return out
                return inner
            st.run = wrap()  # type: ignore[method-assign]

    for ep in range(EPISODES):
        loop.run_episode()

    print("== P1 routine selector over %d episodes ==" % EPISODES)
    for k, v in sel_reasons.most_common():
        print("  %-50s %d" % (k, v))
    rec = reg.all()[0]
    sel = RoutineSelector(min_outcomes=2, min_score=0.1)
    sr = sel.select(reg, context="gridworld:classic")
    print("  routine confidence=%.4f occurrences=%d usage_contexts=%s"
          % (rec.confidence(), rec.occurrences, dict(rec.usage_contexts)))
    print("  select('gridworld:classic'): id=%s score=%.4f reason=%s comps=%s"
          % (sr.routine_id, sr.score, sr.reason,
             {k: round(v, 4) for k, v in sr.components.items()}))
    sr2 = sel.select(reg, context="gridworld")
    print("  select('gridworld')        : id=%s score=%.4f reason=%s"
          % (sr2.routine_id, sr2.score, sr2.reason))

    print("== P2 planner strategies chosen per step ==")
    for k, v in plan_strategies.most_common():
        print("  %-10s %d" % (k, v))
    print("== P2b ActStage real behavior traffic ==")
    for k, v in strategy_traffic.most_common():
        print("  %-18s %d" % (k, v))

    print("== P3 retrieval outputs produced ==")
    print("  wm_retrieve: n=%d mean_size=%.2f" % (
        len(wm_sizes), sum(wm_sizes) / len(wm_sizes) if wm_sizes else 0))
    print("  associative: n=%d mean_size=%.2f" % (
        len(assoc_sizes), sum(assoc_sizes) / len(assoc_sizes) if assoc_sizes else 0))
    print("  knowledge  : n=%d mean_size=%.2f" % (
        len(know_sizes), sum(know_sizes) / len(know_sizes) if know_sizes else 0))
    print("  association stats: %s" % (assoc.stats(),))
    print("  semantic stats: %s" % (semantic.stats(),))

    print("== P4 metacognition ==")
    print("  predictions recorded: %d (episode-end only)" % len(metacog.predictions))
    print("  best_strategy: %s" % metacog.best_strategy())
    print("  strategy_effectiveness: %s" % metacog.strategy_effectiveness())

    facts = semantic.query(subject="gridworld:classic")
    print("== P5 knowledge stage subject='gridworld:classic' facts: %d" % len(facts))
    print("  (consolidation writes subject 'state:<s>', predicate 'action:<a>@ctx:<ctx>')")

    src_files = list((_REPO / "teka_brain").rglob("*.py"))
    counts = {k: 0 for k in ("wm_items", "associated", "knowledge",
                             "selection", "ctx.plan")}
    for f in src_files:
        text = f.read_text(encoding="utf-8")
        counts["wm_items"] += text.count("ctx.wm_items")
        counts["associated"] += text.count("ctx.associated")
        counts["knowledge"] += text.count("ctx.knowledge")
        counts["selection"] += text.count("ctx.selection")
        counts["ctx.plan"] += text.count("ctx.plan")
    print("== P6 static reads of stage outputs in teka_brain source ==")
    print("  " + json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
