"""آزمایش TEK01.2 - نخستین نمونه قابل‌سنجش «یادگیری واقعی» در TEKA BRAIN.

سؤال آزمایش: آیا یک عامل جدولی Q-learning می‌تواند از تعامل با محیط، سیاستی
فراتر از خط پایه تصادفی کسب کند و این تفاوت به‌صورت آماری قابل دفاع باشد؟

ساختار اجرا:
1. سه عامل: RandomAgent (خط پایه)، QLearningAgent، WatkinsQLambdaAgent
2. آموزش و ارزیابی کاملاً جداسازی‌شده (runner.py)
3. seed واحد و بازتولیدپذیر؛ دو اجرای هم-seed باید نتیجه یکسان بدهند
4. ارزیابی هم‌گفتار (paired): هر سه عامل دقیقاً همان اپیزودهای ارزیابی را می‌بینند
5. خروجی: results.json + منحنی یادگیری + نقشه سیاست
6. قضاوت خودکار بر اساس success_criteria در config.json

اجرا (روی Windows 10 / 4GB RAM، بدون GPU و بدون اینترنت):
    python -m teka_brain.experiments.tek01_2_first_learning.run
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from teka_brain.config import EvalConfig, ExperimentConfig, derive_seed
from teka_brain.learning.rl.agents import (QLearningAgent, RandomAgent,
                                           WatkinsQLambdaAgent)
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.metrics import cohens_d, summarize, welch_t
from teka_brain.learning.rl.runner import evaluate, train
from teka_brain.logging_utils import get_logger

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results" / "tek01_2"


# ---------- کارخانه‌های عامل: ساخت تکرارپذیر (همان seed => همان عامل) ----------

def make_random_agent(cfg: ExperimentConfig, n_states: int, n_actions: int, stream: str = "agent:random") -> RandomAgent:
    return RandomAgent(n_states, n_actions, seed=derive_seed(cfg.seed, stream))


def make_q_agent(cfg: ExperimentConfig, n_states: int, n_actions: int) -> QLearningAgent:
    q = cfg.q_learning
    return QLearningAgent(n_states, n_actions, seed=derive_seed(cfg.seed, "agent:q"),
                          alpha=q.alpha, gamma=q.gamma,
                          epsilon_start=q.epsilon_start, epsilon_min=q.epsilon_min,
                          epsilon_decay=q.epsilon_decay)


def make_ql_agent(cfg: ExperimentConfig, n_states: int, n_actions: int) -> WatkinsQLambdaAgent:
    q = cfg.q_lambda
    return WatkinsQLambdaAgent(n_states, n_actions, seed=derive_seed(cfg.seed, "agent:ql"),
                               lam=q.lam, alpha=q.alpha, gamma=q.gamma,
                               epsilon_start=q.epsilon_start, epsilon_min=q.epsilon_min,
                               epsilon_decay=q.epsilon_decay)


def run(cfg: ExperimentConfig, crit: dict, log) -> dict:
    n_episodes_cfg = cfg.evaluation
    env_proto = cfg.grid
    n_states = env_proto.rows * env_proto.cols
    n_actions = 4
    results: dict = {"config": cfg.to_dict(), "success_criteria": crit, "agents": {}}

    # طول مسیر بهینه - مرجع تفسیر «طول اپیزود»
    probe = GridWorld(env_proto, seed=0)
    results["optimal_path_length"] = probe.optimal_path_length()
    log.info("GridWorld %dx%d | کوتاه‌ترین مسیر بهینه = %d گام", env_proto.rows, env_proto.cols, results["optimal_path_length"])

    stats_by_agent: dict = {}

    # ---------- عامل‌ها: خط پایه + دو یادگیرنده ----------
    n_train = cfg.q_learning.n_episodes  # طول آموزش یکسان برای هر سه عامل (هم‌زمانی منحنی‌ها)
    for name, agent in [
        ("random", make_random_agent(cfg, n_states, n_actions)),
        ("q_learning", make_q_agent(cfg, n_states, n_actions)),
        ("q_lambda", make_ql_agent(cfg, n_states, n_actions)),
    ]:
        t0 = time.time()
        log.info("== عامل %s ==", name)
        env_train = GridWorld(env_proto, seed=derive_seed(cfg.seed, f"env:train:{name}"))
        train_log = train(env_train, agent, n_train, n_episodes_cfg, cfg.seed)

        # --- ارزیابی نهایی: حریصانه، بدون یادگیری، اپیزودهای مشترک برای همه عامل‌ها ---
        eval_env = GridWorld(env_proto, seed=derive_seed(cfg.seed, "eval-env"))
        final = evaluate(eval_env, agent, n_episodes_cfg.final_eval_episodes, cfg.seed)
        stats_by_agent[name] = final

        results["agents"][name] = {
            "train_returns": train_log.episode_returns,
            "eval_curve": {
                "episodes": train_log.eval_points,
                "mean_returns": train_log.eval_mean_returns,
                "success_rates": train_log.eval_success_rates,
            },
            "final": {
                "mean_return": final.mean_return,
                "std_return": final.std_return,
                "success_rate": final.success_rate,
                "mean_steps": final.mean_steps,
                "n_episodes": final.n_episodes,
            },
            "runtime_sec": round(time.time() - t0, 2),
        }
        if isinstance(agent, (QLearningAgent,)):
            results["agents"][name]["Q"] = agent.Q.tolist()
        log.info(summarize(name, final))

    # ---------- مقایسه آماری یادگیرنده در برابر خط پایه (هم‌گفتار) ----------
    d = cohens_d(stats_by_agent["q_learning"].returns, stats_by_agent["random"].returns)
    t, p, df = welch_t(stats_by_agent["q_learning"].returns, stats_by_agent["random"].returns)
    results["comparison"] = {"cohens_d": d, "welch_t": t, "welch_p": p, "welch_df": df}
    log.info("Cohen's d = %.2f | Welch t = %.2f (p ~= %.2e)", d, t, p)

    # ---------- بازتولیدپذیری: اجرای دوم مستقل با همان seed ----------
    log.info("== آزمون بازتولیدپذیری (اجرای دوم مستقل، همان seed) ==")
    q2 = make_q_agent(cfg, n_states, n_actions)
    env2 = GridWorld(env_proto, seed=derive_seed(cfg.seed, "env:train:q_learning"))
    train(env2, q2, n_train, n_episodes_cfg, cfg.seed)
    rep = evaluate(GridWorld(env_proto, seed=derive_seed(cfg.seed, "eval-env")),
                   q2, n_episodes_cfg.final_eval_episodes, cfg.seed)
    ref = stats_by_agent["q_learning"].mean_return
    results["reproducibility"] = {
        "second_mean_return": rep.mean_return,
        "identical": abs(rep.mean_return - ref) < 1e-9,
    }
    log.info("اجرای دوم: mean_return=%.6f | یکسان با اجرای اول: %s", rep.mean_return, results["reproducibility"]["identical"])

    # ---------- قضاوت خودکار: هیچ ادعای «یادگیری» بدون این معیارها مجاز نیست ----------
    q = results["agents"]["q_learning"]["final"]
    base = results["agents"]["random"]["final"]
    # بازده نظری حداکثری: پاداش هدف منهای جریمه گام‌های مسیر بهینه (مبنای نسبی معیار)
    theo_max = cfg.grid.goal_reward + (results["optimal_path_length"] - 1) * cfg.grid.step_reward
    min_return = crit["min_return_ratio_of_optimal"] * theo_max
    results["theoretical_max_return"] = theo_max
    results["min_mean_return_threshold"] = min_return
    verdict = {
        "success_rate_ge_threshold": q["success_rate"] >= crit["min_success_rate"],
        "mean_return_ge_threshold": q["mean_return"] >= min_return,
        "random_below_threshold": base["success_rate"] < crit["max_random_success_rate"],
        "effect_size_ge_threshold": results["comparison"]["cohens_d"] >= crit["min_cohens_d"],
        "reproducible": results["reproducibility"]["identical"],
    }
    verdict["PASS"] = all(verdict.values())
    results["verdict"] = verdict
    log.info("حکم نهایی TEK01.2: %s | جزئیات: %s", "PASS" if verdict["PASS"] else "FAIL", verdict)
    return results


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(__file__).parent / "config.json"
    raw = json.loads(cfg_path.read_text("utf-8"))
    cfg = ExperimentConfig.from_dict(raw)
    crit = raw["success_criteria"]
    log = get_logger("tek01.2", log_file=RESULTS_DIR / "run.log")

    results = run(cfg, crit, log)

    out_json = RESULTS_DIR / "results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    log.info("نتایج در %s ذخیره شد", out_json)

    try:
        from teka_brain.experiments.tek01_2_first_learning.plots import render_figures

        render_figures(results, RESULTS_DIR, log)
    except ImportError:
        log.warning("ماژول plots در دسترس نیست؛ فقط JSON ذخیره شد.")

    return 0 if results["verdict"]["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
