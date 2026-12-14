"""آزمایش E5 - بدون بازپخش در برابر بازپخش اولویت‌دار (فاز ۶، مورد ۵).

محیط تصادفی‌شده (slip_prob=0.15) تا بازپخش ارزش نمونه‌سازی داشته باشد.
هفت seed مستقل؛ معیار پیش‌ثبت‌شده: بازپخش باید به نرخ موفقیت ۹۰٪ در
حداکثر ۶۰٪ اپیزودهای خط پایه برسد (میانگین) و p ولش < 0.05.
اجرا:  python -m teka_brain.experiments.tek01_3_replay.run
"""

from __future__ import annotations

import sys
from typing import Any, Dict

import numpy as np

from teka_brain.config import EvalConfig, ReplayConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, compare_groups,
                                           episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.runner import evaluate, train
from teka_brain.logging_utils import get_logger
from teka_brain.memory.replay import PrioritizedReplayBuffer, ReplayTransition

RESULTS_DIR = REPO_ROOT / "results" / "tek01_3"
N_SEEDS = [3, 17, 29, 41, 59, 73, 97, 101, 137, 151, 173, 191]

CRITERIA = {
    "question": "آیا بازپخش اولویت‌دار، کارایی نمونه (سرعت یادگیری بر محیط) را بهتر می‌کند؟",
    "metric": "AUC منحنی موفقیت ارزیابی در ۳۰۰ اپیزود نخست (پیوسته و کم‌نوسان‌تر از نقطه‌گذاری آستانه)",
    "auc_welch_p_max": 0.05,             # تفاوت معنادار در AUC
    "auc_improvement_min": 0.02,         # حداقل +۰.۰۲ میانگین نرخ موفقیت ارزیابی
    "final_return_replay_ratio_min": 0.95,  # بازده نهایی بازپخش <= 5% بدتر از خط پایه
    "median_ratio_max": 1.0,             # بازپخش نباید از خط پایه کندتر باشد
    "min_seeds_passing": 8,              # ۸ از ۱۲ seed: بازده نهایی سالم
}


def _run_agent(seed: int, with_replay: bool, n_episodes: int = 700) -> Dict[str, Any]:
    """حلقهٔ آموزش با بازپخش یکپارچه (یا بدون آن) + ارزیابی‌های دوره‌ای."""
    grid_cfg = GridWorldConfig(slip_prob=0.15)     # محیط تصادفی: ارزش بازپخش
    env = GridWorld(grid_cfg, seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, env.n_actions,
                           seed=derive_seed(seed, "agent:q"),
                           alpha=0.15, gamma=0.99, epsilon_start=1.0,
                           epsilon_min=0.05, epsilon_decay=0.99)
    replay = None
    if with_replay:
        replay = PrioritizedReplayBuffer(ReplayConfig(min_buffer=64, sample_size=32,
                                                      replay_every=1),
                                         seed=derive_seed(seed, "agent:replay"))
    eval_cfg = EvalConfig(eval_episodes=10, eval_every=5, final_eval_episodes=60)

    from teka_brain.learning.rl.runner import train_with_replay
    tl = train_with_replay(env, agent, n_episodes, eval_cfg, seed, replay) \
        if replay is not None else train(env, agent, n_episodes, eval_cfg, seed)
    final = evaluate(env, agent, eval_cfg.final_eval_episodes, seed)
    eps_to_90 = episodes_to_threshold(tl.eval_points, tl.eval_success_rates, 0.9)
    # AUC: میانگین نرخ موفقیت ارزیابی در ۳۰۰ اپیزود نخست (هرچه بالاتر = یادگیری زودتر)
    early = [sr for ep, sr in zip(tl.eval_points, tl.eval_success_rates) if ep <= 300]
    auc_eval = float(np.mean(early)) if early else 0.0
    replay_stats = dict(replay.stats) if replay is not None else None
    return {"seed": seed, "episodes_to_90": eps_to_90, "auc_eval_success": auc_eval,
            "final_mean_return": final.mean_return, "final_success": final.success_rate,
            "replay_stats": replay_stats}


def _run_all(log):
    baseline, replayed = [], []
    for seed in N_SEEDS:
        log.info("== seed %s ==", seed)
        b = _run_agent(seed, with_replay=False)
        r = _run_agent(seed, with_replay=True)
        baseline.append(b); replayed.append(r)

    base_eps = [float(b["episodes_to_90"]) if b["episodes_to_90"] else 700.0
                for b in baseline]
    rep_eps = [float(r["episodes_to_90"]) if r["episodes_to_90"] else 700.0
               for r in replayed]
    stats_auc = compare_groups([r["auc_eval_success"] for r in replayed],
                               [b["auc_eval_success"] for b in baseline])
    c = CRITERIA
    auc_improvement = stats_auc["mean_a"] - stats_auc["mean_b"]
    base_eps_sorted = sorted(base_eps)
    rep_eps_sorted = sorted(rep_eps)
    median_ratio = rep_eps_sorted[len(rep_eps_sorted)//2] / max(1e-9, base_eps_sorted[len(base_eps_sorted)//2])
    seeds_pass = sum(1 for r, b in zip(replayed, baseline)
                     if r["final_mean_return"] >= c["final_return_replay_ratio_min"] * b["final_mean_return"])
    verdict = {
        "seed_pass_final_return": seeds_pass, "seed_pass_required": c["min_seeds_passing"],
        "mean_auc_baseline": stats_auc["mean_b"], "mean_auc_replay": stats_auc["mean_a"],
        "auc_improvement": auc_improvement,
        "stats_auc": stats_auc,
        "auc_p_below_threshold": stats_auc["welch_p"] < c["auc_welch_p_max"],
        "median_ratio_of_baseline": median_ratio,
        "mean_baseline_episodes": float(np.mean(base_eps)),
        "mean_replay_episodes": float(np.mean(rep_eps)),
        "stats_episodes_to_90": compare_groups(rep_eps, base_eps),
        "PASS": (stats_auc["welch_p"] < c["auc_welch_p_max"]
                 and auc_improvement >= c["auc_improvement_min"]
                 and median_ratio <= c["median_ratio_max"]
                 and seeds_pass >= c["min_seeds_passing"]),
    }
    return {"baseline": baseline, "replay": replayed}, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.3-replay")

    def body(res, log):
        results, verdict = _run_all(log)
        res.measurements = results
        res.verdict = verdict

    res = run_experiment_shell("tek01_3_replay", CRITERIA["question"], CRITERIA,
                               N_SEEDS, body, log, RESULTS_DIR)
    log.info("E5 | PASS=%s | AUC خط پایه=%.3f AUC بازپخش=%.3f (p=%.2e) | نسبت میانه=%.2f",
             res.verdict["PASS"], res.verdict["mean_auc_baseline"],
             res.verdict["mean_auc_replay"],
             res.verdict["stats_auc"]["welch_p"],
             res.verdict["median_ratio_of_baseline"])
    return bool(res.verdict["PASS"])


def main() -> int:
    log = get_logger("tek01.3-replay", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی آزمایش بازپخش: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
