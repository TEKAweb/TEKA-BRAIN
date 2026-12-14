# TEKA BRAIN TEK01.3 — API Quick Reference (English)

## MemoryStore (`teka_brain.memory.store`)

```python
from teka_brain.memory.store import MemoryStore, Experience

store = MemoryStore("data/brain.db")            # WAL, migrations, corruption recovery
with store.transaction() as cx: ...             # explicit transaction, rollback on error
exp_id, is_dup = store.store_experience(Experience(
    tag="episodic:gridworld", payload=json.dumps({...}),
    state_key="gridworld|s10", action=2, reward=-0.04,
    origin="internal", validation_status="verified",
    importance=0.8, temporal_state="past"))
store.touch([exp_id])                           # usage tracking (feeds forgetting)
store.archive([exp_id]); store.archive([exp_id], unarchive=True)
store.backup_to("backups/x.db"); store.restore_from("backups/x.db")
store.export_jsonl("dump.jsonl"); store.import_jsonl("dump.jsonl")
store.record_event("channel", "event", data={...}); store.get_events(...)
store.stats(); store.integrity_check(); store.close()
```

Associations: `store.bump_association(src, dst, kind, delta)`, `decay_all_associations(rate)`, `get_all_associations()`, `prune_weak_associations(below)`, `delete_association(src,dst,kind)`, `node_degree(id)`.

Semantic facts: `store.upsert_fact(s, p, o, conf, evidence, origin, status) -> (id, is_new)`, `get_facts(...)`, `supersede_fact(id, by, rationale)`, `mark_fact_contradicted(id)`.

Skills: `store.save_skill(name, payload_json, benchmark) -> version`, `load_skill(name, version=None)`, `rollback_skill(name, v)`, `skill_history(name)`.

Goals/decisions/consolidation: `add_goal/update_goal/get_goals`, `log_decision/update_decision_actual/get_decisions`, `log_consolidation/undo_consolidation/get_consolidation_history`.

## Subsystems

```python
from teka_brain.memory.working import WorkingMemory
wm = WorkingMemory(capacity=12); wid = wm.push(item, salience=0.7); wm.touch(wid)

from teka_brain.memory.episodic import EpisodicMemory
epi = EpisodicMemory(store)
epi.add_transition(s, a, r, s2, done, context="gridworld")
epi.partial_cue_search(state=10, reward_sign=+1, done=False, limit=5)  # [(exp, score)]

from teka_brain.memory.semantic import SemanticMemory
sem = SemanticMemory(store); sem.assert_fact(...); sem.detect_contradictions()
sem.resolve_contradiction(winner_id, rationale); sem.knowledge_gaps()

from teka_brain.memory.procedural import ProceduralMemory
proc = ProceduralMemory(store)
v = proc.save_skill("policy", json.dumps(agent.snapshot()), {"success_rate": 0.9})
proc.load_skill("policy"); proc.rollback("policy", v-1); proc.best_version("policy")

from teka_brain.memory.associations import AssociationEngine
eng = AssociationEngine(store)
eng.associate_co_occurrence([ids...]); eng.strengthen(a, b); eng.decay_cycle()
eng.retrieve_with_cue([seed_id], spread=2, k=10); eng.frequent_pairs(3)
eng.weak_associations(); eng.recurring_sequences(streams, n=2, min_support=3)

from teka_brain.memory.consolidation import Consolidator
report = Consolidator(store).consolidate_once()          # report.fact_ids, .contradictions_flagged
Consolidator(store).undo(report.consolidation_id)

from teka_brain.memory.forgetting import AdaptiveForgetting
fg = AdaptiveForgetting(store)
rep = fg.forget_to_budget(keep=100, policy="adaptive")   # or policy="fixed"
fg.recover(); fg.retention_score(exp)

from teka_brain.memory.replay import PrioritizedReplayBuffer, ReplayConfig
buf = PrioritizedReplayBuffer(ReplayConfig(), seed=0)
buf.push(ReplayTransition(s, a, r, s2, done), td_error)
report = buf.replay_into(agent)                          # mean_td_before/after

from teka_brain.memory.metacog import MetacognitiveMonitor
mon = MetacognitiveMonitor(store)
mon.record_prediction(ctx, predicted, actual, confidence, success)
mon.calibration(); mon.repeated_mistakes(); mon.performance_trend(); mon.report()
```

## Cognitive loop & AI layer

```python
from teka_brain.core.cognitive_loop import CognitiveLoop
from teka_brain.core.goals import GoalManager
from teka_brain.core.explain import Explainer
from teka_brain.ai.adapter import (CapabilityRegistry, ExternalKnowledgeBroker,
                                   AdapterConfig, LocalHintModel)

loop = CognitiveLoop(env, agent, episodic=epi, working=wm, metacog=mon,
                     store=store, explain=Explainer(store))
records = loop.run(episodes=10)                          # real 7-stage cycles

gm = GoalManager(store)
gid = gm.create("internal goal", criteria={"metric": "progress", ">=": 1.0})
# external-effect goals require authorized=True (PermissionError otherwise)

registry = CapabilityRegistry(offline_mode=True)
broker = ExternalKnowledgeBroker(store, registry, cfg=AdapterConfig(enabled=True))
entry = broker.bring_in_text(LocalHintModel(hint="..."), "prompt")   # unverified, provenance kept
```

## CLI

`python -m teka_brain.cli --db data/brain.db {status|memory-stats|experiences|knowledge|associations|skills|goals|decisions|events|experiments|report|backup|restore|integrity}`

## Statistics (no scipy)

`cohens_d`, `welch_t -> (t, p, df)`, `mann_whitney_u -> (U, p)`, `wilson_ci(successes, n)`, `bootstrap_ci(xs, seed=...)`, `moving_average`, `episodes_to_threshold` — all in `teka_brain.learning.rl.metrics` / `teka_brain.experiments.common`.
