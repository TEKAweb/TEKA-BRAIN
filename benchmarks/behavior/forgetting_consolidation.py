"""TEK01.5.1 فاز ۵ — بنچمارک فراموشی و تثبیت با کنترل تجربی.

پنج پرسش مستند (الزام فاز ۵):
  F1  حساسیت آستانهٔ فراموشی: sweep آستانهٔ امتیاز نگهداشت → کمانه/حذف
  F2  حفظ دانش مهم در برابر غیرمهم: تجربه‌های بااهمیت باید از کمانه مصون بمانند
  F3  دانش متناقض: واقعیت رقیب ثبت می‌شود، حل صریح، رفتار پس از حل
  F4  زمان‌بندی تثبیت: per-episode در برابر checkpoint و هزینهٔ زمان
  F5  تثبیت افزایشی در برابر جدول-کامل: خروجی هم‌ارز + هزینهٔ زمان/رشد

همهٔ اعداد از اجرای واقعی روی MemoryStore درون-حافظه‌ای؛ خروجی JSON با
اثرانگشت محیط. بدون هیچ شبیه‌سازی نتیجه.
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

from teka_brain.config import ConsolidationConfig, derive_seed
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore

from teka_brain.experiments.common import environment_fingerprint


def fill_store(seed: int, episodes: int = 40, db=":memory:"):
    """پرکردن واقعی حافظه با حلقهٔ یادگیری (همان قرارداد بنچمارک‌های دیگر)."""
    store = MemoryStore(db_path=db)
    env = GridWorld(seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.98)
    episodic = EpisodicMemory(store, tag="f51")
    for _ in range(episodes):
        s = env.reset()
        agent.start_episode()
        done = False
        while not done and env.steps < env.cfg.max_steps:
            a = agent.act(s, greedy=False)
            step = env.step(a)
            episodic.add_transition(s, a, step.reward, step.obs, step.done,
                                    context="gridworld:classic",
                                    episode_id=f"ep{episodes}",
                                    importance=0.9 if step.success else 0.4,
                                    confidence=1.0 if step.done else 0.5)
            agent.learn(s, a, step.reward, step.obs, step.done, None)
            s = step.obs
            done = step.done
        agent.end_episode()
    return store, episodic


def f1_threshold_sensitivity(seeds) -> list:
    """F1: sweep آستانهٔ فراموشی نرم (score<threshold → کمانهٔ بازیابی‌پذیر)."""
    rows = []
    for threshold in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        agg = {"archived": 0, "considered": 0, "protected": 0, "active_after": 0}
        for seed in seeds:
            store, _ = fill_store(seed)
            fg = AdaptiveForgetting(store)
            rep = fg.forget_below_score(threshold)
            agg["archived"] += rep.archived
            agg["considered"] += rep.considered
            agg["protected"] += rep.protected
            st = fg.stats()
            agg["active_after"] += st["active"]
            store.close()
        n = len(seeds)
        rows.append({"threshold": threshold,
                     "archived_mean": round(agg["archived"] / n, 1),
                     "considered_mean": round(agg["considered"] / n, 1),
                     "protected_mean": round(agg["protected"] / n, 1),
                     "active_after_mean": round(agg["active_after"] / n, 1)})
    return rows


def f2_important_vs_irrelevant(seeds) -> dict:
    """F2: تجربه‌های بااهمیت (importance>=protect_importance) مصون می‌مانند."""
    out = {"irrelevant_archived": [], "important_archived": [],
           "important_recoverable": []}
    for seed in seeds:
        store, episodic = fill_store(seed)
        # برچسب‌گذاری واقعی: تجربه‌های با پاداش مثبت = «مهم» (گام‌های هدف)
        imp_ids, irr_ids = [], []
        for e in store.query_experiences(kind="transition", limit=100000):
            if e.reward is not None and e.reward > 0.5:
                store.update_experience_importance(e.id, 0.95)
                imp_ids.append(e.id)
            elif e.reward is not None and e.reward <= 0.0:
                irr_ids.append(e.id)
        fg = AdaptiveForgetting(store)
        rep = fg.forget_to_budget(keep=max(1, len(irr_ids) // 2))
        imp_archived = sum(1 for i in imp_ids
                           if store.get_experience(i).archived)
        out["irrelevant_archived"].append(rep.archived)
        out["important_archived"].append(imp_archived)
        out["important_total"] = len(imp_ids)
        store.close()
    return out


def f3_contradictory_knowledge(seeds) -> dict:
    """F3: واقعیت متناقض → دو ادعای رقیب + حل صریح + رفتار پس از حل."""
    rows = []
    for seed in seeds:
        store, _ = fill_store(seed, episodes=10)
        semantic = SemanticMemory(store)
        subject, predicate = "state:40", "action:1@ctx:gridworld:classic"
        f1, _ = semantic.assert_fact(subject, predicate, "outcome:reward",
                                     0.8, ["e1"], origin="internal",
                                     validation_status="verified")
        f2, _ = semantic.assert_fact(subject, predicate,
                                     "outcome:failure(p=0.60)", 0.7, ["e2"],
                                     origin="internal",
                                     validation_status="verified")
        groups = [g for g in semantic.detect_contradictions()
                  if g["subject"] == subject and g["predicate"] == predicate]
        resolved = semantic.resolve_contradiction(f1, "higher confidence wins")
        lookup = semantic.lookup(subject, predicate)
        active = [f for f in lookup if not f.get("superseded_by")]
        rows.append({"seed": seed, "contradiction_detected": bool(groups),
                     "resolved": bool(resolved),
                     "active_claims_after": len(active),
                     "superseded_kept": len(lookup) - len(active)})
        store.close()
    return rows


def f4_consolidation_scheduling(seeds, train_episodes=200) -> dict:
    """F4: تثبیت per-episode در برابر checkpoint (هر ۲۵ اپیزود): هزینهٔ زمان.

    کیفیت خروجی هم با ارزیابی واقعی عامل پس از آموزش سنجیده می‌شود
    (تا نشان داده شود زمان‌بندی کم‌هزینه کیفیت دانش را قربانی نمی‌کند).
    """
    from teka_brain.learning.rl.runner import evaluate
    from teka_brain.config import EvalConfig
    out = {"per_episode": [], "checkpoint25": []}
    for seed in seeds:
        for mode, every in (("per_episode", 1), ("checkpoint25", 25)):
            store = MemoryStore(db_path=":memory:")
            env = GridWorld(seed=derive_seed(seed, "env:train"))
            agent = QLearningAgent(env.n_states, 4,
                                   seed=derive_seed(seed, "agent:q"),
                                   alpha=0.3, epsilon_start=1.0,
                                   epsilon_min=0.05, epsilon_decay=0.98)
            episodic = EpisodicMemory(store, tag="f4")
            cons = Consolidator(store)
            t0 = time.monotonic()
            facts = 0
            for ep in range(train_episodes):
                s = env.reset()
                agent.start_episode()
                done = False
                while not done and env.steps < env.cfg.max_steps:
                    a = agent.act(s, greedy=False)
                    step = env.step(a)
                    episodic.add_transition(s, a, step.reward, step.obs,
                                            step.done, context="gridworld:classic",
                                            episode_id=f"ep{ep}")
                    agent.learn(s, a, step.reward, step.obs, step.done, None)
                    s = step.obs
                    done = step.done
                agent.end_episode()
                if (ep + 1) % every == 0:
                    facts += cons.consolidate_once().facts_created
            wall = time.monotonic() - t0
            ev_env = GridWorld(seed=derive_seed(seed, "eval-env"))
            sr = evaluate(ev_env, agent, 20, seed).success_rate
            out[mode].append({"seed": seed, "wall_sec": round(wall, 2),
                              "facts_created": facts,
                              "final_eval_success": round(sr, 4)})
            store.close()
    return out


def f5_incremental_vs_full(seeds, episodes=60) -> dict:
    """F5: تثبیت افزایشی (فقط تجربه‌های تازه، نشان‌water زمانی) در برابر جدول-کامل.

    نکتهٔ طراحی (صادقانه): افزایشیِ فقط-تازه، الگوهایی را که پشتوانه‌شان
    پیش از نشان‌water انباشته شده پوشش نمی‌دهد — هم‌ارزی خروجی «ادعا»
    نیست و اندازه‌گیری می‌شود: اختلاف شمارش واقعیت‌ها گزارش می‌شود
    (محدودیت مستند + راهکار عملیاتی: افزایشی + دورهٔ کامل).
    """
    from teka_brain.memory.store import MemoryStore as MS
    out = {"full": [], "incremental": []}
    for seed in seeds:
        for mode in ("full", "incremental"):
            store = MS(db_path=":memory:")
            env = GridWorld(seed=derive_seed(seed, "env:train"))
            agent = QLearningAgent(env.n_states, 4,
                                   seed=derive_seed(seed, "agent:q"))
            episodic = EpisodicMemory(store, tag="f5")
            cons = Consolidator(store)
            scan_time = 0.0
            watermark = 0.0
            for ep in range(episodes):
                s = env.reset()
                agent.start_episode()
                done = False
                while not done and env.steps < env.cfg.max_steps:
                    a = agent.act(s, greedy=False)
                    step = env.step(a)
                    episodic.add_transition(s, a, step.reward, step.obs,
                                            step.done, context="gridworld:classic",
                                            episode_id=f"ep{ep}")
                    agent.learn(s, a, step.reward, step.obs, step.done, None)
                    s = step.obs
                    done = step.done
                agent.end_episode()
                if (ep + 1) % 10 == 0:
                    if mode == "incremental":
                        t0 = time.monotonic()
                        rep = cons.consolidate_since(since=watermark)
                        scan_time += time.monotonic() - t0
                    else:
                        t0 = time.monotonic()
                        rep = cons.consolidate_once()
                        scan_time += time.monotonic() - t0
                    # نشانwater از created_at آخرین تجربه (مرز inclusive؛
                    # باز-شمولِ مرز بی‌ضرر است چون تثبیت idempotent است)
                    last = store.query_experiences(kind="transition", limit=1,
                                                   order="created_at DESC")
                    watermark = last[0].created_at if last else 0.0
            stats = SemanticMemory(store).stats()
            out[mode].append({"seed": seed,
                              "facts_total": stats["total"],
                              "active_facts": stats["active"],
                              "scan_time_sec": round(scan_time, 3)})
            store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53,71,89")
    ap.add_argument("--out", default="results/tek01_5_1/forgetting_consolidation.json")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    out = {
        "name": "forgetting_consolidation_benchmarks",
        "environment": environment_fingerprint(),
        "seeds": seeds,
        "f1_threshold_sensitivity": f1_threshold_sensitivity(seeds),
        "f2_important_vs_irrelevant": f2_important_vs_irrelevant(seeds),
        "f3_contradictory_knowledge": f3_contradictory_knowledge(seeds),
        "f4_consolidation_scheduling": f4_consolidation_scheduling(seeds),
        "f5_incremental_vs_full": f5_incremental_vs_full(seeds),
    }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
