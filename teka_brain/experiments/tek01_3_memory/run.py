"""آزمایش‌های حافظهٔ TEK01.3 - چهار مقایسهٔ مستقل (فاز ۶، موارد ۱-۴).

E1: بدون حافظهٔ پایدار در برابر با حافظهٔ پایدار (سرعت یادگیری مجدد)
E2: بازیابی tag-محور در برابر حافظهٔ تداعی (دقت بازیابی مرتبط‌ها)
E3: بازیابی دقیق در برابر بازیابی با نشانهٔ ناقص (دقت top-1)
E4: بدون تثبیت در برابر با تثبیت (استخراج دانش معنایی + تشخیص تناقض)

هر مقایسه: ۵ seed مستقل، معیارهای پیش‌ثبت‌شده، حکم خودکار PASS/FAIL.
اجرا:  python -m teka_brain.experiments.tek01_3_memory.run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from teka_brain.config import EvalConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, compare_groups,
                                           episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent, agent_from_snapshot
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.runner import evaluate, train
from teka_brain.logging_utils import get_logger
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.procedural import ProceduralMemory
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_3"
N_SEEDS = [11, 23, 37, 53, 71]          # پنج seed مستقل

# ---------- ترمیم TD-06 (ممیزی TEK01.5) ----------
# پایگاه‌های موقت هر اجرا در پوشهٔ موقت اختصاصی ساخته می‌شوند و در پایان
# اجرا پاک می‌شوند؛ هیچ حالتی بین اجراها باقی نمی‌ماند (قبلاً مسیرهای ثابت
# زیر results/ بین اجراها ادغام می‌شدند).
_RUN_DIRS: list = []

def _new_run_dir(label: str) -> Path:
    import shutil
    import tempfile as _tf
    d = Path(_tf.mkdtemp(prefix=f"tek01_3_{label}_"))
    _RUN_DIRS.append(d)
    return d

def _cleanup_run_dirs() -> None:
    import shutil
    for d in _RUN_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    _RUN_DIRS.clear()



def _scratch() -> Path:
    """پوشهٔ موقت تازه برای پایگاه‌های هر اجرا (جلوگیری از آلودگی بین اجراها)."""
    d = _new_run_dir("memory_seed")
    return d

# ---------- معیارهای پیش‌ثبت‌شده (پیش از هر اجرا نوشته می‌شوند) ----------
CRITERIA = {
    "E1": {
        "question": "آیا حافظهٔ پایدار (مهارت ذخیره‌شده) یادگیری مجدد را تسریع می‌کند؟",
        "warm_episodes_ratio_max": 0.5,
        "warm_final_return_min": 0.36,
        "min_seeds_passing": 4,
    },
    "E2": {
        "question": "آیا موتور تداعی، بازیابی تجربه‌های مرتبط را از بازیابی tag-محور بهتر می‌کند؟",
        "assoc_precision_at_5_min": 0.6,
        "improvement_over_tag_min": 0.15,
        "min_seeds_passing": 4,
    },
    "E3": {
        "question": "آیا بازیابی با نشانهٔ ناقص، تجربهٔ موردنظر را بهتر از تطبیق دقیق می‌یابد؟",
        "partial_top1_accuracy_min": 0.8,
        "improvement_over_exact_min": 0.2,
        "min_seeds_passing": 4,
    },
    "E4": {
        "question": "آیا تثبیت، دانش معنایی درست با تشخیص تناقض و بدون نشت بیرونی می‌سازد؟",
        "fact_precision_min": 0.9,
        "fact_recall_min": 0.8,
        "contradiction_accuracy_min": 0.9,
        "external_leakage_max": 0,
        "min_seeds_passing": 5,
    },
}


# ================================================================ E1

def _train_curve(env, agent, n_episodes, eval_every, base_seed) -> Tuple[Dict, float]:
    eval_cfg = EvalConfig(eval_episodes=10, eval_every=eval_every, final_eval_episodes=30)
    tl = train(env, agent, n_episodes, eval_cfg, base_seed)
    log = {"eval_points": tl.eval_points, "success_rates": tl.eval_success_rates}
    final = evaluate(env, agent, eval_cfg.final_eval_episodes, base_seed)
    return log, final.mean_return


def experiment_e1(seed: int, log) -> Dict[str, Any]:
    """نشست ۱: آموزش و ذخیرهٔ مهارت در حافظهٔ رویه‌ای. نشست ۲: cold در برابر warm."""
    store = MemoryStore(db_path=_scratch() / f"e1_seed{seed}.db")
    proc = ProceduralMemory(store)
    grid_cfg = GridWorldConfig()

    # --- نشست ۱ ---
    env1 = GridWorld(grid_cfg, seed=derive_seed(seed, "env:train"))
    a1 = QLearningAgent(env1.n_states, env1.n_actions, seed=derive_seed(seed, "agent:q"),
                        alpha=0.2, gamma=0.99, epsilon_start=1.0, epsilon_min=0.05,
                        epsilon_decay=0.99)
    curve1, ret1 = _train_curve(env1, a1, 300, 20, seed)
    version = proc.save_skill("gridworld-policy", json.dumps(a1.snapshot()),
                              {"mean_return": ret1, "seed": seed},
                              dependencies=["gridworld-9x9"])

    # --- نشست ۲ ---
    n_relearn = 300
    env2 = GridWorld(grid_cfg, seed=derive_seed(seed, "env:train"))
    cold = QLearningAgent(env2.n_states, env2.n_actions, seed=derive_seed(seed, "agent:q"),
                          alpha=0.2, gamma=0.99, epsilon_start=1.0, epsilon_min=0.05,
                          epsilon_decay=0.99)
    cold_curve, cold_ret = _train_curve(env2, cold, n_relearn, 20, seed + 1)

    skill = proc.load_skill("gridworld-policy", version=version)
    warm = QLearningAgent(env2.n_states, env2.n_actions, seed=derive_seed(seed, "agent:q"),
                          alpha=0.2, gamma=0.99, epsilon_start=1.0, epsilon_min=0.05,
                          epsilon_decay=0.99)
    warm.restore(agent_from_snapshot(json.loads(skill["payload"])).snapshot())
    warm_curve, warm_ret = _train_curve(env2, warm, n_relearn, 20, seed + 1)

    cold_eps = episodes_to_threshold(cold_curve["eval_points"], cold_curve["success_rates"], 0.9)
    warm_eps = episodes_to_threshold(warm_curve["eval_points"], warm_curve["success_rates"], 0.9)
    ratio = (warm_eps / cold_eps) if (cold_eps and warm_eps) else None
    store.record_event("experiment", "e1_seed_done", data={"seed": seed, "ratio": ratio})
    store.close()
    return {
        "seed": seed, "session1_return": ret1,
        "cold_episodes_to_90": cold_eps, "warm_episodes_to_90": warm_eps,
        "warm_ratio_of_cold": ratio,
        "cold_final_return": cold_ret, "warm_final_return": warm_ret,
        "skill_version": version,
    }


# ================================================================ E2

def experiment_e2(seed: int, log) -> Dict[str, Any]:
    """دقت بازیابی مرتبط‌ها: tag-only در برابر گراف تداعی و فعال‌سازی گسترشیابی."""
    store = MemoryStore(db_path=_scratch() / f"e2_seed{seed}.db")
    epi = EpisodicMemory(store)
    eng = AssociationEngine(store)
    rng = np.random.default_rng(derive_seed(seed, "memory:generator"))

    episode_exps: Dict[str, List[str]] = {}
    for ep_i in range(12):
        ctx = f"ep{ep_i}"
        ids = []
        for step in range(10):
            state = int(rng.integers(0, 60))
            action = int(rng.integers(0, 4))
            exp_id, _ = epi.add_transition(state, action, -0.04, state + 1, False,
                                           context=ctx)
            ids.append(exp_id)
        episode_exps[ctx] = ids
        eng.associate_co_occurrence(ids)
        if ep_i > 0:
            prev = episode_exps[f"ep{ep_i - 1}"][0]
            eng.associate_similarity(prev, ids[0], 0.8)

    k = 5
    tag_hits, assoc_hits, trials = 0.0, 0.0, 0
    for ctx, ids in episode_exps.items():
        rel = set(episode_exps[ctx])
        prev_ctx = f"ep{int(ctx[2:]) - 1}"
        if prev_ctx in episode_exps:
            rel.add(episode_exps[prev_ctx][0])
        query = ids[0]
        # خط پایه tag-only: بازیابی برچسب‌محور بدون ساختار (همه tag یکسان => نزدیک‌ترین زمانی)
        tag_only = epi.recent(limit=k)
        tag_precision = len(rel & {e.id for e in tag_only}) / k
        # تداعی: فعال‌سازی گسترشیابی از تجربهٔ پرس‌وجو
        assoc_res = eng.retrieve_with_cue([query], spread=2, k=k)
        assoc_precision = len(rel & {node for node, _ in assoc_res}) / k
        tag_hits += tag_precision; assoc_hits += assoc_precision; trials += 1
    tag_p = tag_hits / trials
    assoc_p = assoc_hits / trials
    store.close()
    return {"seed": seed, "tag_precision_at_5": tag_p,
            "assoc_precision_at_5": assoc_p, "improvement": assoc_p - tag_p}


# ================================================================ E3

def experiment_e3(seed: int, log) -> Dict[str, Any]:
    """بازیابی معمولی (تک‌شاخص state_key) در برابر نشانهٔ ناقص چندمیدانی.

    طرح: هر حالت چند تجربه با علامت پاداش متفاوت دارد؛ پرس‌وجوی ترکیبی
    (حالت + علامت پاداش) با تک‌شاخص مبهم است اما امتیازدهی چندمیدانی
    تجربهٔ هدف را بی‌ابهامی می‌یابد.
    """
    store = MemoryStore(db_path=_scratch() / f"e3_seed{seed}.db")
    epi = EpisodicMemory(store)
    rng = np.random.default_rng(derive_seed(seed, "memory:generator"))

    # ۲۰ حالت × ۴ تجربه: هر تجربه next_state متمایز دارد تا نشانهٔ چندمیدانی
    # بتواند بی‌ابهام تشخیص دهد؛ تک‌شاخصِ حالت همچنان مبهم می‌ماند (۴ کاندید).
    targets = []
    for state in range(20):
        pos_exp, _ = epi.add_transition(state, 3, 1.0, state + 10, True,
                                        context="gridworld")
        targets.append((state, +1, True, state + 10, pos_exp))
        for k in range(3):
            neg_exp, _ = epi.add_transition(state, k, -0.04, state + 2 + k, False,
                                            context="gridworld")
            targets.append((state, -1, False, state + 2 + k, neg_exp))

    exact_hits, partial_hits, n = 0, 0, 0
    for (state, rsign, done, nxt, exp_id) in targets:
        # بازیابی معمولی: فقط تک‌شاخص state_key (نخستین نتیجه = جدیدترینِ حالت)
        exact = epi.store.query_experiences(state_key=f"gridworld|s{state}", limit=1)
        exact_hits += bool(exact) and exact[0].id == exp_id
        # نشانهٔ ناقص چندمیدانی: حالت + علامت پاداش + وضعیت پایان + حالت بعد
        # (فیلد اکشن نامعلوم است - این «ناقص بودن» نشانه است)
        cue_res = epi.partial_cue_search(state=state, reward_sign=rsign, done=done,
                                         next_state=nxt, limit=1)
        partial_hits += bool(cue_res) and cue_res[0][0].id == exp_id
        n += 1
    exact_acc = exact_hits / n
    partial_acc = partial_hits / n
    store.close()
    return {"seed": seed, "exact_top1": exact_acc, "partial_top1": partial_acc,
            "improvement": partial_acc - exact_acc, "n_trials": n}


# ================================================================ E4

def experiment_e4(seed: int, log) -> Dict[str, Any]:
    """تثبیت: دقت/فراخوانی واقعیت‌ها + تشخیص تناقض + صفر نشت بیرونی."""
    store = MemoryStore(db_path=_scratch() / f"e4_seed{seed}.db")
    epi = EpisodicMemory(store)
    cons = Consolidator(store)
    sem = SemanticMemory(store)
    rng = np.random.default_rng(derive_seed(seed, "memory:generator"))

    ground_truth_positive, ground_truth_contra = set(), set()
    for pid in range(20):
        st, act = 100 + pid, pid % 4
        for _ in range(int(rng.integers(8, 15))):
            epi.add_transition(st, act, 1.0, st + 1, True, context="task")
        ground_truth_positive.add((st, act))
    for pid in range(6):
        st, act = 200 + pid, pid % 4
        for _ in range(6):
            epi.add_transition(st, act, 1.0, st + 1, True, context="task")
        for _ in range(4):
            epi.add_transition(st, act, -0.04, st + 1, False, context="task")
        ground_truth_contra.add((st, act))
    for pid in range(5):
        st, act = 300 + pid, pid % 4
        epi.add_transition(st, act, 1.0, st + 1, True, context="task")
    for pid in range(4):
        st, act = 400 + pid, pid % 4
        for _ in range(10):
            epi.add_transition(st, act, 1.0, st + 1, True, context="task",
                               origin="external:mock@1", validation_status="unverified")

    report = cons.consolidate_once()

    facts = sem.query(limit=10000)
    # سنجش دقت فقط روی الگوهای «سازگار»: ادعاهای الگوهای متناقض انتظاراً
    # ساخته می‌شوند (دو ادعای رقیب) و در دقت شمرده نمی‌شوند؛ الگوهای
    # کم‌شواهد (300+) و بیرونی (400+) نباید واقعیت داشته باشند.
    fact_keys, leakage = set(), 0
    for f in facts:
        if not f["predicate"].startswith("action:"):
            continue
        if "failure" in f["object"]:
            continue
        act = int(f["predicate"].split(":")[1].split("@")[0])
        st = int(f["subject"].split(":")[1])
        if st >= 400:
            leakage += 1
        elif st >= 300:
            fact_keys.add((st, act))          # کاندیدای FP (نباید ساخته می‌شد)
        elif st >= 200:
            continue                          # الگوی متناقض: انتظار رقتش دارد
        else:
            fact_keys.add((st, act))
    tp = len(fact_keys & ground_truth_positive)
    precision = tp / len(fact_keys) if fact_keys else 1.0
    recall = tp / len(ground_truth_positive)

    detected_contra = 0
    for (st, act) in ground_truth_contra:
        claims = sem.lookup(f"state:{st}", f"action:{act}@ctx:task")
        if any(f["validation_status"] == "contradicted" for f in claims):
            detected_contra += 1
    contra_acc = detected_contra / len(ground_truth_contra) if ground_truth_contra else 1.0

    store.close()
    return {"seed": seed, "fact_precision": precision, "fact_recall": recall,
            "contradiction_accuracy": contra_acc, "external_leakage": leakage,
            "facts_created": report.facts_created,
            "skipped_unverified": report.skipped_unverified}


# ================================================================ runner

def _run_all(log):
    results = {"E1": [], "E2": [], "E3": [], "E4": []}
    for seed in N_SEEDS:
        log.info("== seed %s ==", seed)
        results["E1"].append(experiment_e1(seed, log))
        results["E2"].append(experiment_e2(seed, log))
        results["E3"].append(experiment_e3(seed, log))
        results["E4"].append(experiment_e4(seed, log))

    verdict = {}
    c1 = CRITERIA["E1"]
    seeds_pass = sum(1 for r in results["E1"]
                     if (r["warm_ratio_of_cold"] is not None
                         and r["warm_ratio_of_cold"] <= c1["warm_episodes_ratio_max"]
                         and r["warm_final_return"] >= c1["warm_final_return_min"]))
    comp1 = compare_groups([r["warm_final_return"] for r in results["E1"]],
                           [r["cold_final_return"] for r in results["E1"]])
    ratios = [r["warm_ratio_of_cold"] for r in results["E1"]
              if r["warm_ratio_of_cold"] is not None]
    verdict["E1"] = {
        "seed_pass": seeds_pass, "seed_pass_required": c1["min_seeds_passing"],
        "mean_ratio": float(np.mean(ratios)) if ratios else None,
        "stats_final_return_warm_vs_cold": comp1,
        "PASS": seeds_pass >= c1["min_seeds_passing"],
    }
    c2 = CRITERIA["E2"]
    seeds_pass2 = sum(1 for r in results["E2"]
                      if r["assoc_precision_at_5"] >= c2["assoc_precision_at_5_min"]
                      and r["improvement"] >= c2["improvement_over_tag_min"])
    comp2 = compare_groups([r["assoc_precision_at_5"] for r in results["E2"]],
                           [r["tag_precision_at_5"] for r in results["E2"]])
    verdict["E2"] = {
        "seed_pass": seeds_pass2, "seed_pass_required": c2["min_seeds_passing"],
        "stats": comp2, "PASS": seeds_pass2 >= c2["min_seeds_passing"],
    }
    c3 = CRITERIA["E3"]
    seeds_pass3 = sum(1 for r in results["E3"]
                      if r["partial_top1"] >= c3["partial_top1_accuracy_min"]
                      and r["improvement"] >= c3["improvement_over_exact_min"])
    comp3 = compare_groups([r["partial_top1"] for r in results["E3"]],
                           [r["exact_top1"] for r in results["E3"]])
    verdict["E3"] = {
        "seed_pass": seeds_pass3, "seed_pass_required": c3["min_seeds_passing"],
        "stats": comp3, "PASS": seeds_pass3 >= c3["min_seeds_passing"],
    }
    c4 = CRITERIA["E4"]
    seeds_pass4 = sum(1 for r in results["E4"]
                      if r["fact_precision"] >= c4["fact_precision_min"]
                      and r["fact_recall"] >= c4["fact_recall_min"]
                      and r["contradiction_accuracy"] >= c4["contradiction_accuracy_min"]
                      and r["external_leakage"] <= c4["external_leakage_max"])
    verdict["E4"] = {
        "seed_pass": seeds_pass4, "seed_pass_required": c4["min_seeds_passing"],
        "mean_precision": float(np.mean([r["fact_precision"] for r in results["E4"]])),
        "mean_recall": float(np.mean([r["fact_recall"] for r in results["E4"]])),
        "mean_contradiction_accuracy": float(np.mean(
            [r["contradiction_accuracy"] for r in results["E4"]])),
        "total_leakage": sum(r["external_leakage"] for r in results["E4"]),
        "PASS": seeds_pass4 >= c4["min_seeds_passing"],
    }
    return results, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.3-memory")

    def body(res, log):
        results, verdict = _run_all(log)
        res.measurements = results
        res.verdict = verdict

    try:
        res = run_experiment_shell("tek01_3_memory", "حافظهٔ پایدار، تداعی، نشانهٔ ناقص، تثبیت",
                                   CRITERIA, N_SEEDS, body, log, RESULTS_DIR)
    finally:
        _cleanup_run_dirs()
    for k, v in res.verdict.items():
        log.info("E=%s | PASS=%s | جزئیات=%s", k, v["PASS"],
                 {kk: vv for kk, vv in v.items() if kk != "stats"})
    return all(v["PASS"] for v in res.verdict.values())


def main() -> int:
    log = get_logger("tek01.3-memory", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی آزمایش حافظه: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
