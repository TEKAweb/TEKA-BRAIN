"""آزمایش E10 - انتقال یادگیری به محیط‌های مرتبط اما ناآشنا (فاز ۴ TEK01.4).

طرح کنترل‌شده با چهار بازو (همه با بودجهٔ آموزش یکسان در محیط انتقال «shifted»):
A) از صفر                     - کنترل
B) انتقال بی‌حافظه            - جدول Q پیش‌آموزش‌دیده
C) انتقال با حافظهٔ اپیزودیک   - Q + راهنمای اکتشاف از تجربه‌های محیط پایه
D) انتقال با حافظهٔ معنایی+رویه‌ای - Q از مهارت نسخه‌داری + پیشینهٔ دیواری راستی‌آزمایی‌شونده

محیط‌های آموزش و ارزیابی جدا هستند (runner.evaluate). پیش‌آموزش روی محیط
«classic» انجام می‌شود؛ ارزیابی نهایی تعمیم روی محیط «goalflip» نیز ثبت می‌شود.

معیارهای پیش‌ثبت‌شده در CRITERIA؛ اگر انتقال کار نکند، همان‌طور صادقانه گزارش می‌شود.
اجرا:  python -m teka_brain.experiments.tek01_4_transfer.run
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, compare_groups,
                                           episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.environments import WALL_LAYOUTS
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode, train
from teka_brain.learning.rl.transfer import (EpisodicGuidedAgent,
                                             SemanticProceduralAgent,
                                             SemanticWallPrior)
from teka_brain.logging_utils import get_logger
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.procedural import ProceduralMemory
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]

TRANSFER_LAYOUT = "shifted"
GENERALIZE_LAYOUT = "goalflip"
BASE_EPISODES = 400
TRANSFER_EPISODES = 250
EVAL_EVERY = 10
EVAL_EPISODES = 40

CRITERIA = {
    "question": ("آیا TEK01 می‌تواند دانش آموخته در محیط پایه را در محیط مرتبط اما "
                 "ناآشنا بازبه‌کار گیرد؟ کدام شکل حافظه (اپیزودیک / معنایی+رویه‌ای) "
                 "به بازآموزی کمک بیشتری می‌کند؟ آیا انتقال منفی رخ می‌دهد؟"),
    "best_transfer_beats_scratch_median": True,   # دست‌کم یک بازوی انتقال، میانهٔ بهتر
    "episodic_not_worse_than_scratch_seed_share": 0.6,  # در حداقل ۶/۸ seed
    "semantic_wall_bump_reduction_min": 0.15,     # کاهش نسبت برخورد با دیوار در ۳۰ اپیزود اول
    "negative_transfer_max_final_drop": 0.15,     # هیچ بازویی نباید بیش از این بدتر شود
    "min_seeds_passing": 6,
}


def _pretrain_base(seed: int, store: MemoryStore, log) -> Dict[str, Any]:
    """پیش‌آموزش روی محیط کلاسیک + ثبت حافظهٔ اپیزودیک/معنایی/رویه‌ای."""
    env = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train:base"))
    agent = QLearningAgent(env.n_states, env.n_actions, seed=seed)
    epi = EpisodicMemory(store, tag="episodic:base")
    eval_cfg = EvalConfig(eval_every=100, eval_episodes=40)
    log_ep = train(env, agent, BASE_EPISODES, eval_cfg, seed)
    # ثبت تجربه‌های پایه: اجرای دوبارهٔ سیاست اکتشافی ثبت نمی‌شود؛ به‌جایش یک
    # دورهٔ ثبت مستقل با همان عامل اجرا می‌کنیم (episodic جریان مشتق‌شدهٔ جدا دارد)
    env2 = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train:base-record"))
    records = []
    for ep in range(60):
        agent.start_episode()
        s = env2.reset()
        a = agent.act(s, greedy=False)
        for _ in range(env2.cfg.max_steps):
            step = env2.step(a)
            epi.add_transition(s, a, step.reward, step.obs, step.done, context="classic")
            records.append((s, a, step.reward))
            s = step.obs
            if step.done:
                break
            a = agent.act(s, greedy=False)
        agent.end_episode()
    # حقیقت معنایی: نقشهٔ دیوار محیط پایه
    walls = env.walls
    # مهارت رویه‌ای نسخه‌دار: سیاست پایه
    pm = ProceduralMemory(store)
    pm.save_skill("policy:classic", json.dumps(agent.snapshot()), benchmark={
        "success_rate": float(log_ep.eval_success_rates[-1]) if log_ep.eval_success_rates else 0.0,
        "episodes": BASE_EPISODES, "phase": "pretrain",
    })
    return {"agent": agent, "walls": walls, "records": records,
            "base_final_success": log_ep.eval_success_rates[-1] if log_ep.eval_success_rates else 0.0}


def _build_arms(seed: int, pre: Dict[str, Any], store: MemoryStore) -> Dict[str, Any]:
    """ساخت چهار بازو با همان seed و همان برنامهٔ اکتشاف."""
    n_states = 81
    n_actions = 4
    base_agent: QLearningAgent = pre["agent"]
    base_walls = pre["walls"]
    # A) از صفر
    a_scratch = QLearningAgent(n_states, n_actions, seed=seed)
    # B) انتقال بی‌حافظه: Q مستقیم
    b_q = QLearningAgent(n_states, n_actions, seed=seed)
    b_q.Q = base_agent.Q.copy()
    # C) انتقال اپیزودیک: Q + حافظهٔ اپیزودیکِ ثبت‌شده از محیط پایه
    epi = EpisodicMemory(store, tag="episodic:base")
    recs: List[tuple] = []
    for s_idx in range(n_states):
        for exp in epi.by_state(s_idx, "classic", limit=1000):
            recs.append((s_idx, int(exp.action), float(exp.reward)))
    c_epi = EpisodicGuidedAgent(n_states, n_actions, seed=seed,
                                memory_records=recs, memory_guidance=0.5)
    c_epi.Q = base_agent.Q.copy()
    # D) معنایی + رویه‌ای: Q از مهارت نسخه‌داری بارگذاری می‌شود
    pm = ProceduralMemory(store)
    skill = pm.load_skill("policy:classic", version=None)   # آخرین نسخه
    d_sp = SemanticProceduralAgent(n_states, n_actions, seed=seed)
    snap = json.loads(skill["payload"])
    d_sp.restore(snap)
    d_sp.Q = np.asarray(snap["Q"], dtype=np.float64)
    prior = SemanticWallPrior(n_states, n_actions, prior_strength=0.9)
    prior.seed_from_walls(base_walls, 9, 9)
    d_sp.prior = prior
    return {"scratch": a_scratch, "q_only": b_q, "episodic": c_epi,
            "semantic_procedural": d_sp}


def _wall_bump_fraction(agent, seed: int, n_episodes: int = 30) -> float:
    """نسبت گام‌های برخورد با دیوار/مرز در ابتدای آموزش انتقال (سازوکار پیشینه)."""
    env = GridWorld(GridWorldConfig(wall_layout=TRANSFER_LAYOUT),
                    seed=derive_seed(seed, "env:train:bumpcheck"))
    blocked = total = 0
    for _ in range(n_episodes):
        agent.start_episode()
        s = env.reset()
        a = agent.act(s, greedy=False)
        for _ in range(env.cfg.max_steps):
            step = env.step(a)
            total += 1
            if step.obs == s:
                blocked += 1
            s = step.obs
            if step.done:
                break
            a = agent.act(s, greedy=False)
        agent.end_episode()
    return blocked / total if total else 0.0


def experiment_e10(seed: int, log) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=str(Path(td) / "e10.db"))
        pre = _pretrain_base(seed, store, log)
        arms = _build_arms(seed, pre, store)
        eval_cfg = EvalConfig(eval_every=EVAL_EVERY, eval_episodes=EVAL_EPISODES,
                              final_eval_episodes=100)
        t_env = GridWorldConfig(wall_layout=TRANSFER_LAYOUT)
        row: Dict[str, Any] = {"seed": seed,
                               "base_final_success": pre["base_final_success"]}
        # آماده‌سازی: نسخهٔ دوم مهارت پس از انتقال (رویه‌ای) در بازوی D ثبت می‌شود
        pm = ProceduralMemory(store)
        for name, agent in arms.items():
            tr_env = GridWorld(t_env, seed=derive_seed(seed, f"env:train:{name}"))
            log_ep = train(tr_env, agent, TRANSFER_EPISODES, eval_cfg, seed)
            e2t = episodes_to_threshold(log_ep.eval_points, log_ep.eval_success_rates, 0.9)
            final = log_ep.eval_mean_returns[-1] if log_ep.eval_mean_returns else 0.0
            final_sr = log_ep.eval_success_rates[-1] if log_ep.eval_success_rates else 0.0
            auc = float(np.mean(log_ep.eval_success_rates)) if log_ep.eval_success_rates else 0.0
            # تعمیم: ارزیابی حریصانه روی محیط ناآشنا اما مرتبط دیگر
            g_env = GridWorld(GridWorldConfig(wall_layout=GENERALIZE_LAYOUT),
                              seed=derive_seed(seed, "eval-goalflip"))
            g_stats = run_episode(g_env, agent, greedy=True)
            bumps = _wall_bump_fraction(agent, seed) if name in ("scratch", "semantic_procedural") else None
            row[name] = {"episodes_to_90": e2t, "final_return": final,
                         "final_success": final_sr, "success_auc": auc,
                         "goalflip_success": 1.0 if g_stats.success else 0.0,
                         "wall_bump_fraction_early": bumps}
        # ثبت نسخهٔ دوم مهارت رویه‌ای پس از انتقال (نسخه‌داری + مقایسه)
        pm.save_skill("policy:classic", json.dumps(arms["semantic_procedural"].snapshot()),
                      benchmark={"success_rate": row["semantic_procedural"]["final_success"],
                                 "episodes": TRANSFER_EPISODES,
                                 "env": TRANSFER_LAYOUT, "phase": "post-transfer"})
        hist = pm.history("policy:classic")
        best = pm.best_version("policy:classic", metric="success_rate")
        row["procedural_versions"] = len(hist)
        row["procedural_best_version"] = best["version"] if best else None
        store.close()
    return row


def _run_all(log):
    rows = []
    for seed in SEEDS:
        log.info("== seed %s ==", seed)
        rows.append(experiment_e10(seed, log))
    arms = ["scratch", "q_only", "episodic", "semantic_procedural"]

    def med(name):
        vals = [r[name]["episodes_to_90"] for r in rows if r[name]["episodes_to_90"] is not None]
        return float(np.median(vals)) if vals else None

    medians = {a: med(a) for a in arms}
    best_transfer = min((v for k, v in medians.items() if k != "scratch" and v is not None),
                        default=None)
    c1 = best_transfer is not None and medians["scratch"] is not None \
        and best_transfer < medians["scratch"]
    c2 = sum(1 for r in rows
             if r["episodic"]["episodes_to_90"] is not None
             and (r["scratch"]["episodes_to_90"] is None
                  or r["episodic"]["episodes_to_90"] <= r["scratch"]["episodes_to_90"]))
    bump_red = None
    bump_pairs = [(r["scratch"]["wall_bump_fraction_early"],
                   r["semantic_procedural"]["wall_bump_fraction_early"]) for r in rows]
    valid_pairs = [(s, b) for s, b in bump_pairs if s > 0 or b > 0]
    if valid_pairs:
        reductions = []
        for s, b in valid_pairs:
            if b == 0.0 and s == 0.0:
                continue
            reductions.append(1.0 if b == 0.0 else 1 - b / s)
        if reductions:
            bump_red = float(np.mean(reductions))
    c3 = bump_red is not None and bump_red >= CRITERIA["semantic_wall_bump_reduction_min"]
    neg_drop = max(max(r[a]["final_success"] for a in arms if r[a]["final_success"] is not None)
                   - r[a]["final_success"] for r in rows for a in ["scratch"])
    # بررسی انتقال منفی: هر بازو در مقابل کنترل خودِ seed
    negative_cases = 0
    for r in rows:
        for a in arms[1:]:
            if r["scratch"]["final_success"] - r[a]["final_success"] > CRITERIA["negative_transfer_max_final_drop"]:
                negative_cases += 1
    comp = {a: compare_groups([r[a]["episodes_to_90"] or TRANSFER_EPISODES * 2 for r in rows],
                              [r["scratch"]["episodes_to_90"] or TRANSFER_EPISODES * 2 for r in rows])
            for a in arms[1:]}
    seeds_pass = sum(1 for r in rows
                     if (r["episodic"]["episodes_to_90"] is not None
                         and (r["scratch"]["episodes_to_90"] is None
                              or r["episodic"]["episodes_to_90"] <= r["scratch"]["episodes_to_90"]))
                     and max((r["scratch"]["final_success"] - r[a]["final_success"]
                              for a in arms[1:]), default=0.0) <= CRITERIA["negative_transfer_max_final_drop"])
    verdict = {
        "medians_episodes_to_90": medians,
        "c1_best_transfer_beats_scratch": c1,
        "c2_episodic_seed_share": c2 / len(rows),
        "c2_pass": c2 / len(rows) >= CRITERIA["episodic_not_worse_than_scratch_seed_share"],
        "wall_bump_reduction": bump_red,
        "c3_pass": c3,
        "negative_transfer_cases": negative_cases,
        "stats_vs_scratch": comp,
        "seed_pass": seeds_pass, "seed_pass_required": CRITERIA["min_seeds_passing"],
        "PASS": (c1 and seeds_pass >= CRITERIA["min_seeds_passing"]
                 and negative_cases == 0),
    }
    return rows, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.4-transfer", log_file=RESULTS_DIR / "run.log")

    def body(res, log):
        rows, verdict = _run_all(log)
        res.measurements = rows
        res.verdict = verdict

    res = run_experiment_shell("tek01_4_transfer", CRITERIA["question"], CRITERIA,
                               SEEDS, body, log, RESULTS_DIR)
    v = res.verdict
    log.info("E10 | PASS=%s | میانهٔ اپیزود-تا-۹۰٪: scratch=%s q=%s episodic=%s sem+proc=%s | "
             "کاهش برخورد دیوار=%s | انتقال منفی=%d",
             v["PASS"],
             v["medians_episodes_to_90"]["scratch"],
             v["medians_episodes_to_90"]["q_only"],
             v["medians_episodes_to_90"]["episodic"],
             v["medians_episodes_to_90"]["semantic_procedural"],
             f"{v['wall_bump_reduction']:.2f}" if v["wall_bump_reduction"] is not None else "n/a",
             v["negative_transfer_cases"])
    return bool(v["PASS"])


def main() -> int:
    log = get_logger("tek01.4-transfer", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی E10: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
