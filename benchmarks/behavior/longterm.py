"""TEK01.5.1 فاز ۶ — اعتبارسنجی بلندمدت حالت تصمیم شناختی.

الزام فاز ۶: تکرار آزمون‌های کلیدی در اجرای بلند + وقفه/بازیابی واقعی.
طرح:
  L1  اجرای بلند ۱۲۰۰ اپیزود (cognitive) روی classic — پنجره‌های ۱۰۰-اپیزودی:
      موفقیت، طول اپیزود، شمارش سازوکارها، رشد حافظه (تجربه/واقعیت/یال)،
      کیفیت بازیابی (۱۲ پرسش واقعی وضعیت‌ها)، کالیبراسیون (Brier)
  L2  وقفه/بازیابی در اپیزود ۶۰۰: ذخیرهٔ واقعی روی پایگاه فایل + snapshot عامل؛
      بستن و بازکردن؛ integrity_check؛ ادامهٔ ۲۰۰ اپیزود؛ سقوط رفتاری صفر؟
  L3  بازتولیدپذیری: دو اجرای ۱۵۰-اپیزودی cognitive با همان seed — bitwise
      (قرارداد هم‌runtime؛ اثرانگشت OpenBLAS طبق قرارداد TEK01.5)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.decision import CognitiveDecisionPolicy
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

ROUTINE = ("down", "down", "down", "right", "right")


def build(seed: int, db_path: str = ":memory:", consolid_every: int = 10):
    store = MemoryStore(db_path=db_path)
    env = GridWorld(GridWorldConfig(wall_layout="classic"),
                    seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.99)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="lt")
    assoc = AssociationEngine(store)
    semantic = SemanticMemory(store)
    metacog = ExtendedMetacognition(store)
    reg = RoutineRegistry(store)
    r = reg.register(ROUTINE, provenance={"source": "longterm"})
    for k in range(8):
        reg.record_outcome(r.routine_id, success=(k < 7),
                           context="gridworld:classic", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.1),
                                 metacog=metacog)
    cons = Consolidator(store)
    decision = CognitiveDecisionPolicy(working=working, episodic=episodic,
                                       store=store, associations=assoc,
                                       semantic=semantic, metacog=metacog,
                                       registry=reg)
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, semantic=semantic, executor=executor,
        planner=planner, consolidate_fn=(cons.consolidate_once if consolid_every == 1
                                         else None), store=store, decision=decision)
    return {"store": store, "env": env, "agent": agent, "loop": loop,
            "decision": decision, "semantic": semantic, "assoc": assoc,
            "reg": reg, "cons": cons, "metacog": metacog,
            "consolid_every": consolid_every}


def memory_snapshot(b) -> dict:
    store = b["store"]
    rows = store.count_experiences()
    facts = b["semantic"].stats()
    assoc_stats = b["assoc"].stats()
    integrity = store.conn.execute("PRAGMA integrity_check").fetchone()[0]
    return {"experience_rows": rows, "semantic_active": facts["active"],
            "semantic_contradicted": facts["contradicted"],
            "association_edges": assoc_stats["edges"],
            "integrity": integrity,
            "routine_status": b["reg"].all()[0].status}


def retrieval_quality(b, k: int = 12) -> dict:
    """۱۲ پرسش واقعی بازیابی از وضعیت‌های معتبر محیط."""
    env = b["env"]
    ok = 0
    lat = []
    states = [env._to_idx((r, c)) for r, c in ((0, 0), (1, 0), (3, 0), (3, 6),
                                               (4, 6), (6, 6), (8, 6), (8, 8),
                                               (0, 7), (1, 7), (6, 1), (7, 0))]
    for s in states[:k]:
        t0 = time.perf_counter()
        hits = b["assoc"].retrieve_for_state(s, "gridworld:classic", k=5)
        lat.append(time.perf_counter() - t0)
        if hits:
            ok += 1
    return {"probes": k, "hit_rate": round(ok / k, 3),
            "mean_latency_ms": round(float(np.mean(lat)) * 1000.0, 3)}


def run_long(seed: int, total: int = 1200, interrupt_at: int = 600,
             post: int = 200) -> dict:
    """اجرای بلند با پنجره‌های ۱۰۰-اپیزودی + وقفه/بازیابی واقعی در interrupt_at."""
    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "longterm.db")
        b = build(seed, db_path=db, consolid_every=10)
        env, loop, agent, decision = b["env"], b["loop"], b["agent"], b["decision"]
        cons = b["cons"]
        windows = []
        succ_hist: list = []
        ret_hist: list = []
        interruption = None
        t0 = time.monotonic()
        snap_path = str(Path(td) / "agent_snapshot.json")

        for ep in range(total):
            r = loop.run_episode()
            succ_hist.append(bool(r["success"]))
            ret_hist.append(r["return"])
            if (ep + 1) % 10 == 0:
                cons.consolidate_once()
            if (ep + 1) % 100 == 0:
                w = {
                    "episodes": ep + 1,
                    "window_success_rate": round(
                        sum(succ_hist[-100:]) / min(100, len(succ_hist)), 4),
                    "window_mean_return": round(
                        float(np.mean(ret_hist[-100:])), 3),
                    "decision_counts": dict(decision.counts),
                    "memory": memory_snapshot(b),
                    "retrieval": retrieval_quality(b),
                    "calibration": b["metacog"].calibration(),
                    "routine_confidence": round(
                        b["reg"].all()[0].confidence(), 4)}
                windows.append(w)
            if (ep + 1) == interrupt_at:
                # ---------- وقفه واقعی: ذخیره، بستن، بازکردن ----------
                agent.save_state(snap_path)
                b["store"].close()
                b2 = build(seed, db_path=db, consolid_every=10)
                # حافظهٔ پایدار بازگشته است؛ سیاست از snapshot واقعی بازیابی می‌شود
                b2["agent"].load_state(snap_path)
                b = b2
                env, loop, agent, decision = (b["env"], b["loop"], b["agent"],
                                              b["decision"])
                cons = b["cons"]
                integrity = b["store"].conn.execute(
                    "PRAGMA integrity_check").fetchone()[0]
                interruption = {"at_episode": interrupt_at,
                                "db_integrity_after_reopen": integrity,
                                "agent_restored_from": Path(snap_path).name,
                                "pre_rows": None}
                # ادامهٔ اجرا با همان شیء بازیابی‌شده
                for ep2 in range(interrupt_at, total):
                    r = loop.run_episode()
                    succ_hist.append(bool(r["success"]))
                    ret_hist.append(r["return"])
                    if (ep2 + 1) % 10 == 0:
                        cons.consolidate_once()
                    if (ep2 + 1) % 100 == 0:
                        windows.append({
                            "episodes": ep2 + 1,
                            "window_success_rate": round(
                                sum(succ_hist[-100:])
                                / min(100, len(succ_hist)), 4),
                            "window_mean_return": round(
                                float(np.mean(ret_hist[-100:])), 3),
                            "decision_counts": dict(decision.counts),
                            "memory": memory_snapshot(b),
                            "retrieval": retrieval_quality(b),
                            "calibration": b["metacog"].calibration(),
                            "routine_confidence": round(
                                b["reg"].all()[0].confidence(), 4)})
                break
        wall = time.monotonic() - t0
        post_hist = succ_hist[interrupt_at:interrupt_at + post]
        pre_hist = succ_hist[interrupt_at - 100:interrupt_at]
        out = {"seed": seed, "total_episodes": len(succ_hist),
               "wall_sec": round(wall, 2), "peak_rss_mb": peak_rss_mb(),
               "windows": windows,
               "interruption": interruption,
               "post_interrupt_success": (round(sum(post_hist) / len(post_hist), 4)
                                          if post_hist else None),
               "pre_interrupt_success": (round(sum(pre_hist) / len(pre_hist), 4)
                                         if pre_hist else None),
               "behavioral_drop_at_interrupt": (
                   round((sum(pre_hist) / len(pre_hist))
                         - (sum(post_hist) / len(post_hist)), 4)
                   if post_hist and pre_hist else None)}
        b["store"].close()
        return out


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return -1.0


def run_repro(seed: int = 11, episodes: int = 150) -> dict:
    """دو اجرای هم-runtime با همان seed — مقایسه bitwise."""

    def once():
        b = build(seed, consolid_every=10)
        rets, succs = [], []
        cons = b["cons"]
        for ep in range(episodes):
            r = b["loop"].run_episode()
            rets.append(round(r["return"], 9))
            succs.append(bool(r["success"]))
            if (ep + 1) % 10 == 0:
                cons.consolidate_once()
        b["store"].close()
        return {"returns": rets, "success": succs}

    a, b2 = once(), once()
    return {"episodes": episodes, "identical": a == b2,
            "first_returns_head": a["returns"][:5],
            "second_returns_head": b2["returns"][:5]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23")
    ap.add_argument("--total", type=int, default=1200)
    ap.add_argument("--out", default="results/tek01_5_1/longterm_cognitive.json")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    long_runs = []
    for seed in seeds:
        long_runs.append(run_long(seed, total=args.total))
        print("long seed=%d done wall=%.1fs peak=%.1fMB"
              % (seed, long_runs[-1]["wall_sec"], long_runs[-1]["peak_rss_mb"]),
              flush=True)
    out = {
        "name": "longterm_cognitive_validation",
        "environment": environment_fingerprint(),
        "config": {"layout": "classic", "total": args.total,
                   "consolidation": "checkpoint_every_10"},
        "long_runs": long_runs,
        "reproducibility": run_repro(),
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
