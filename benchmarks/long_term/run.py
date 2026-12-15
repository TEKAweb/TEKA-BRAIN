"""Phase 5 benchmark — long-term cognitive stability over an extended session.

Runs the 14-stage integrated loop continuously for 1200 episodes on a DISK-backed
SQLite store with the full memory stack (episodic, semantic, associations, routine
registry + executor, planner, extended metacognition), performing consolidation +
adaptive forgetting at every checkpoint, and testing:

- memory growth / DB size / RSS over time (12 checkpoints)
- retrieval quality over time (fixed 20-probe partial-cue set)
- planning stability over time (fixed probe state)
- interruption + recovery at checkpoint 6 (backup -> close -> reopen -> integrity)
- restore-into-fresh-DB equality
- end-of-session knowledge-state discrimination: missing / conflicting /
  low-confidence / outdated / unverified-external
- contradiction accumulation and routine-confidence drift
- metacognitive calibration drift (Brier over time)

Usage: python benchmarks/long_term/run.py [--episodes ...] [--checkpoint-every ...]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed  # noqa: E402
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop  # noqa: E402
from teka_brain.core.planning import LightweightPlanner  # noqa: E402
from teka_brain.core.routine_exec import RoutineExecutor  # noqa: E402
from teka_brain.learning.rl.agents import QLearningAgent  # noqa: E402
from teka_brain.learning.rl.gridworld import GridWorld  # noqa: E402
from teka_brain.memory.associations import AssociationEngine  # noqa: E402
from teka_brain.memory.consolidation import Consolidator  # noqa: E402
from teka_brain.memory.episodic import EpisodicMemory  # noqa: E402
from teka_brain.memory.forgetting import AdaptiveForgetting  # noqa: E402
from teka_brain.memory.metacog_v2 import ExtendedMetacognition  # noqa: E402
from teka_brain.memory.routine_registry import (  # noqa: E402
    AdaptiveRoutineManager, RoutineRegistry, RoutineSelector)
from teka_brain.memory.semantic import SemanticMemory  # noqa: E402
from teka_brain.memory.store import MemoryStore  # noqa: E402
from teka_brain.memory.working import WorkingMemory  # noqa: E402

N_PROBES = 20


def rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return -1.0


def row_counts(db_path: str) -> dict:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = ("experience", "association", "semantic_fact", "event_log",
                  "skill", "goal", "decision_log", "routine")
        out = {}
        for t in tables:
            out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out
    finally:
        conn.close()


def build_stack(store: MemoryStore, agent: QLearningAgent, env: GridWorld):
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="lt")
    metacog = ExtendedMetacognition(store)
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    reg = RoutineRegistry(store)
    for seq in (("down", "down", "down", "right", "right"),
                ("right", "right", "down", "down")):
        r = reg.register(seq, provenance={"source": "long_term_bench"})
        for k in range(6):
            reg.record_outcome(r.routine_id, success=(k < 4),
                               context="gridworld", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2,
                                                    min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1))
    loop = IntegratedCognitiveLoop(env, agent, working=working, episodic=episodic,
                                   metacog=metacog, associations=assoc,
                                   semantic=semantic, executor=executor,
                                   planner=planner, store=store)
    return {"loop": loop, "episodic": episodic, "metacog": metacog,
            "assoc": assoc, "semantic": semantic, "reg": reg,
            "executor": executor, "planner": planner, "working": working}


def main() -> int:
    from teka_brain.experiments.common import environment_fingerprint
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1200)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--out", default="results/tek01_5/long_term_stability.json")
    args = ap.parse_args()
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="tek01_5_longterm_") as tmp:
        db_path = str(Path(tmp) / "long_term.db")
        store = MemoryStore(db_path=db_path)
        env = GridWorld(GridWorldConfig(), seed=derive_seed(11, "env:train"))
        agent = QLearningAgent(env.n_states, 4, seed=derive_seed(11, "agent:q"),
                               alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                               epsilon_decay=0.98)
        st = build_stack(store, agent, env)
        consolidator = Consolidator(store)
        forgetter = AdaptiveForgetting(store)
        manager = AdaptiveRoutineManager(st["reg"])

        # retrieval probes: 20 distinctive experiences stored before the session
        for i in range(N_PROBES):
            s = 3 + i * 3
            st["episodic"].add_transition(
                state=s, action=i % 4, reward=0.5, next_state=s + 1, done=False,
                context=f"probe{i}", importance=0.9, confidence=0.9)
        probe_states = [3 + i * 3 for i in range(N_PROBES)]
        plan_probe_state = env._to_idx((1, 1))

        checkpoints = []
        interrupted_at = None
        recovery = {}
        eps_done = 0
        returns_recent = []
        succ_recent = []
        cp_idx = 0
        while eps_done < args.episodes:
            for _ in range(args.checkpoint_every):
                r = st["loop"].run_episode()
                returns_recent.append(r["return"])
                succ_recent.append(1.0 if r["success"] else 0.0)
                eps_done += 1
            cp_idx += 1
            hits = 0
            for i, s in enumerate(probe_states):
                res = st["episodic"].by_context(f"probe{i}", limit=5)
                if any(e.archived == 0 for e in res):
                    hits += 1
            plan = st["planner"].generate(env, agent, plan_probe_state,
                                          context="gridworld")
            pd = plan.to_dict()
            confs = [round(x.confidence(), 4) for x in st["reg"].all()]
            calib = st["metacog"].calibration()
            cons = consolidator.consolidate_once()
            fgt = forgetter.forget_below_score(0.15)
            cyc = manager.cycle(eps_done)
            cp = {
                "checkpoint": cp_idx, "episodes": eps_done,
                "success_rate_last100": round(sum(succ_recent) / len(succ_recent), 4),
                "mean_return_last100": round(sum(returns_recent) / len(returns_recent), 3),
                "db_rows": row_counts(db_path),
                "db_size_kb": round(Path(db_path).stat().st_size / 1024, 1),
                "rss_mb": rss_mb(),
                "retrieval_probe_hits_top5": hits,
                "probe_hit_rate": round(hits / N_PROBES, 3),
                "plan_strategy": pd["chosen"]["strategy"],
                "plan_expected_success": pd["chosen"]["expected_success"],
                "plan_n_alternatives": len(pd["alternatives"]),
                "routine_confidences": confs,
                "routine_stats": st["reg"].stats(),
                "semantic_facts": st["semantic"].stats().get("active"),
                "contradictions": len(st["semantic"].detect_contradictions()),
                "consolidation": {"facts_created": getattr(cons, "facts_created", None),
                                  "facts_reinforced": getattr(cons, "facts_reinforced", None),
                                  "skipped_unverified": getattr(cons, "skipped_unverified", None),
                                  "contradictions_flagged": getattr(cons, "contradictions_flagged", None)},
                "forgetting_archived": getattr(fgt, "archived", None),
                "metacog_predictions": len(st["metacog"].predictions),
                "metacog_brier": calib.get("brier_score"),
                "outdated": cyc["outdated"], "conflicts": cyc["conflicts"],
            }
            checkpoints.append(cp)
            returns_recent, succ_recent = [], []

            # ---- interruption & recovery test at checkpoint 6 ----
            if cp_idx == 6:
                interrupted_at = eps_done
                pre_rows = cp["db_rows"]
                bak = str(Path(tmp) / "backup.bak")
                store.backup_to(bak)
                rows_at_backup = row_counts(db_path)
                store.close()
                reopened = MemoryStore(db_path=db_path)
                integrity = None
                conn = sqlite3.connect(db_path)
                try:
                    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                finally:
                    conn.close()
                rows_after_reopen = row_counts(db_path)
                # restore-into-fresh-DB equality
                db2 = str(Path(tmp) / "restored.db")
                store2 = MemoryStore(db_path=db2)
                store2.restore_from(bak)
                rows_restored = row_counts(db2)
                store2.close()
                recovery = {
                    "interrupted_at_episode": interrupted_at,
                    "backup_rows_equal_live": rows_at_backup == pre_rows,
                    "reopen_rows_equal": rows_after_reopen == pre_rows,
                    "integrity_check": integrity,
                    "restore_rows_equal": rows_restored == pre_rows,
                }
                # rebuild the stack on the reopened store and continue
                st = build_stack(reopened, agent, env)
                consolidator = Consolidator(reopened)
                forgetter = AdaptiveForgetting(reopened)
                manager = AdaptiveRoutineManager(st["reg"])
                store = reopened
                cp["interruption_recovery"] = recovery

        # ---- end-of-session knowledge-state discrimination probes ----
        sem: SemanticMemory = st["semantic"]
        missing = sem.lookup("nonexistent_topic", "relation")
        sem.assert_fact("probe_subject", "color", "blue", 0.9, evidence_ids=[], origin="internal")
        sem.assert_fact("probe_subject", "color", "red", 0.8, evidence_ids=[], origin="internal")
        conflict_lookup = sem.lookup("probe_subject", "color")
        conflicts = sem.detect_contradictions()
        sem.assert_fact("weak_subject", "estimate", "0.3", 0.15, evidence_ids=[], origin="internal")
        low_conf = sem.lookup("weak_subject", "estimate")
        sem.assert_fact("plan_target", "location", "old_cell", 0.9, evidence_ids=[], origin="internal")
        sem.assert_fact("plan_target", "location", "new_cell", 0.8, evidence_ids=[], origin="internal")
        winner = next(f for f in sem.lookup("plan_target", "location")
                      if f.get("object") == "new_cell")
        sem.resolve_contradiction(winner["id"], rationale="probe update")
        outdated_lookup = sem.lookup("plan_target", "location")

        from teka_brain.ai.adapter import (CapabilityRegistry,
                                           ExternalKnowledgeBroker,
                                           LocalHintModel)
        from teka_brain.config import AdapterConfig
        broker = ExternalKnowledgeBroker(
            store, CapabilityRegistry(offline_mode=True),
            cfg=AdapterConfig(enabled=True))
        ext = broker.bring_in_text(LocalHintModel(hint="k1=v1"), "probe prompt")
        post_ext_facts = sem.lookup("external", "k1")
        cons_after = consolidator.consolidate_once()

        ext_unverified = True
        if post_ext_facts:
            ext_unverified = all(
                f.get("validation_status") == "unverified"
                and str(f.get("origin", "")).startswith("external:")
                for f in post_ext_facts)

        final_rows = row_counts(db_path)
        out = {
            "name": "long_term_stability",
            "environment": environment_fingerprint(),
            "episodes": args.episodes,
            "checkpoint_every": args.checkpoint_every,
            "wall_sec": round(time.monotonic() - t0, 1),
            "checkpoints": checkpoints,
            "interruption_recovery": recovery,
            "knowledge_state_probes": {
                "missing_knowledge_empty": bool(missing) is False,
                "missing_lookup_result": missing,
                "conflicting_lookup_count": len(conflict_lookup),
                "conflicting_values": [f.get("object") for f in conflict_lookup],
                "contradictions_detected": len(conflicts),
                "low_confidence_value": low_conf[0].get("confidence")
                if low_conf else None,
                "outdated_lookup": [{"object": f.get("object"),
                                     "superseded_by": f.get("superseded_by")}
                                    for f in outdated_lookup],
                "external_accepted": ext.get("accepted"),
                "external_stays_unverified": ext_unverified,
                "consolidation_skips_unverified": getattr(cons_after,
                                                          "skipped_unverified", None),
            },
            "final_db_rows": final_rows,
            "final_rss_mb": rss_mb(),
        }
        dest = _REPO / args.out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
        print("wrote", dest, "| wall", out["wall_sec"], "s")
        return 0


if __name__ == "__main__":
    sys.exit(main())
