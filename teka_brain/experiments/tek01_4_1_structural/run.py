"""آزمایش E12 - تعمیم ساختاری در برابر انتقال جدولی (فاز ۳ TEK01.4.1).

ادامهٔ مستقیم یافتهٔ منفی E11: سیاست جدولی تعمیم صفر-شات ندارد.
طرح کنترل‌شده با شش بازو و بودجهٔ برابر:
A) از صفر (کنترل)          B) انتقال جدولی Q        C) انتقال اپیزودیک
D) انتقال معنایی+رویه‌ای    E) ساختاری: ویژگی‌محور    F) ساختاری: شباهت‌محور

سه بخشِ جداگانه و صادقانه:
- صفر-شات: هیچ آموزشی در محیط ارزیابی
- کم-شات: ۱۵ اپیزود آموزش در محیط ارزیابی
- تنظیم‌مجدد: تا ۱۲۰ اپیزود، معیار «اپیزود تا ۹۰٪»

هیچ‌گاه «بازآموزی سریع‌تر» به‌عنوان تعمیم صفر-شات گزارش نمی‌شود.
اجرا:  python -m teka_brain.experiments.tek01_4_1_structural.run
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.environments import WALL_LAYOUTS
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import evaluate, train
from teka_brain.learning.rl.structural import (FeatureExtractor,
                                               FeatureQLearningAgent,
                                               SimilarityRetrievalAgent)
from teka_brain.learning.rl.transfer import (EpisodicGuidedAgent,
                                             SemanticProceduralAgent,
                                             SemanticWallPrior)
from teka_brain.logging_utils import get_logger

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]

PRETRAIN_EPISODES = 250
FEWSHOT_EPISODES = 15
FINETUNE_EPISODES = 120
EVAL_EPISODES = 30
EVAL_LAYOUTS = ("shifted", "mirror", "goalflip")
ARMS = ("scratch", "tabular", "episodic", "semantic_procedural",
        "structural_feature", "structural_similarity")

CRITERIA = {
    "question": ("آیا بازنمایی ساختاری (ویژگی‌محور / شباهت‌محور) تعمیمی فراتر از "
                 "انتقال جدولی می‌دهد؟ صفر-شات، کم-شات و تنظیم‌مجدد جداگانه گزارش می‌شوند."),
    "zero_shot_structural_min_mean_shifted": 0.30,
    "fewshot_structural_ge_tabular_seed_share": 0.6,
    "finetune_structural_not_worse_than_scratch_seed_share": 0.6,
    "min_seeds_passing": 6,
    "evaluations": list(EVAL_LAYOUTS),
    "budgets": {"pretrain": PRETRAIN_EPISODES, "fewshot": FEWSHOT_EPISODES,
                "finetune": FINETUNE_EPISODES, "eval_episodes": EVAL_EPISODES},
}


def _make_env(layout: str, seed: int) -> GridWorld:
    return GridWorld(GridWorldConfig(wall_layout=layout), seed=seed)


def _pretrain(seed: int) -> Dict[str, Any]:
    """پیش‌آموزش همهٔ بازنمایی‌ها روی classic با بودجهٔ برابر."""
    eval_cfg = EvalConfig(eval_every=100, eval_episodes=20)
    env_tab = _make_env("classic", derive_seed(seed, "env:train"))
    tab = QLearningAgent(env_tab.n_states, 4, seed=derive_seed(seed, "agent:q"))
    train(env_tab, tab, PRETRAIN_EPISODES, eval_cfg, seed)

    env_feat = _make_env("classic", derive_seed(seed, "env:train"))
    feat = FeatureQLearningAgent(env_feat.n_states, 4, seed=derive_seed(seed, "agent:q"))
    feat.bind_extractor(FeatureExtractor(env_feat))
    train(env_feat, feat, PRETRAIN_EPISODES, eval_cfg, seed)

    env_sim = _make_env("classic", derive_seed(seed, "env:train"))
    sim = SimilarityRetrievalAgent(env_sim.n_states, 4, seed=derive_seed(seed, "agent:q"))
    sim.bind_extractor(FeatureExtractor(env_sim))
    train(env_sim, sim, PRETRAIN_EPISODES, eval_cfg, seed)

    # تجربه‌های (s,a,Σr) برای راهنمای اپیزودیک، از سیاست جدولیِ آموزش‌دیده
    env_rec = _make_env("classic", derive_seed(seed, "env:train"))
    records: List = []
    rec_runner = QLearningAgent(env_rec.n_states, 4, seed=derive_seed(seed, "agent:q"))
    rec_runner.restore(tab.snapshot())
    for _ in range(60):
        rec_runner.start_episode()
        s = env_rec.reset()
        a = rec_runner.act(s, greedy=False)
        for _step in range(env_rec.cfg.max_steps):
            st = env_rec.step(a)
            records.append((s, a, st.reward))
            s = st.obs
            if st.done:
                break
            a = rec_runner.act(s, greedy=False)
        rec_runner.end_episode()
    return {"tab": tab, "feat": feat, "sim": sim, "records": records}


def _build_arms(seed: int, pre: Dict[str, Any],
                eval_env: GridWorld) -> Dict[str, Any]:
    """بازوها با همان seed؛ هر بازوی انتقال‌گر، دانش محیط پایه را حمل می‌کند."""
    n_states = eval_env.n_states
    a_scratch = QLearningAgent(n_states, 4, seed=derive_seed(seed, "agent:q"))
    b_tab = QLearningAgent(n_states, 4, seed=derive_seed(seed, "agent:q"))
    b_tab.restore(pre["tab"].snapshot())
    c_epi = EpisodicGuidedAgent(n_states, 4, seed=derive_seed(seed, "agent:q"),
                                memory_records=pre["records"], memory_guidance=0.5)
    c_epi.restore(pre["tab"].snapshot())
    prior = SemanticWallPrior(n_states, 4)
    prior.seed_from_walls(WALL_LAYOUTS["classic"]["walls"], 9, 9)
    d_sem = SemanticProceduralAgent(n_states, 4, seed=derive_seed(seed, "agent:q"),
                                    prior=prior)
    d_sem.restore(pre["tab"].snapshot())
    e_feat = FeatureQLearningAgent(n_states, 4, seed=derive_seed(seed, "agent:q"))
    e_feat.restore(pre["feat"].snapshot())
    e_feat.bind_extractor(FeatureExtractor(eval_env))     # محیط تازه متصل می‌شود
    f_sim = SimilarityRetrievalAgent(n_states, 4, seed=derive_seed(seed, "agent:q"))
    f_sim.restore(pre["sim"].snapshot())
    f_sim.bind_extractor(FeatureExtractor(eval_env))
    return {"scratch": a_scratch, "tabular": b_tab, "episodic": c_epi,
            "semantic_procedural": d_sem, "structural_feature": e_feat,
            "structural_similarity": f_sim}


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-structural")
    log.info("E12 | شش بازو × %d seed | چیدمان‌های ارزیابی: %s",
             len(SEEDS), ",".join(EVAL_LAYOUTS))

    def body(res, log) -> None:
        for seed in SEEDS:
            log.info("== seed %d ==", seed)
            pre = _pretrain(seed)
            for layout in EVAL_LAYOUTS:
                eval_env = _make_env(layout, derive_seed(seed, "env:train"))
                arms = _build_arms(seed, pre, eval_env)
                m: Dict[str, Any] = {"seed": seed, "layout": layout}
                for arm, agent in arms.items():
                    # --- صفر-شات: هیچ آموزشی در محیط ارزیابی ---
                    zs = evaluate(eval_env, agent, EVAL_EPISODES,
                                  derive_seed(seed, "eval-env"))
                    # --- کم-شات: ۱۵ اپیزود آموزش، سپس ارزیابی ---
                    train(eval_env, agent, FEWSHOT_EPISODES,
                          EvalConfig(eval_every=1000, eval_episodes=1),
                          derive_seed(seed, "agent:q"))
                    fs = evaluate(eval_env, agent, EVAL_EPISODES,
                                  derive_seed(seed, "eval-env"))
                    # --- تنظیم‌مجدد تا سقف بودجه ---
                    ft_log = train(eval_env, agent,
                                   FINETUNE_EPISODES - FEWSHOT_EPISODES,
                                   EvalConfig(eval_every=10, eval_episodes=EVAL_EPISODES),
                                   derive_seed(seed, "agent:q"))
                    ep90 = episodes_to_threshold(ft_log.eval_points,
                                                 ft_log.eval_success_rates, 0.9)
                    m[arm] = {
                        "zero_shot_success": zs.success_rate,
                        "fewshot_success": fs.success_rate,
                        "finetune_final_success": (ft_log.eval_success_rates[-1]
                                                   if ft_log.eval_success_rates else 0.0),
                        "episodes_to_90": ep90,
                    }
                res.measurements.append(m)

        # ---------- خلاصهٔ آماری ----------
        def agg(layout: str, arm: str, field: str, missing: float) -> List[float]:
            return [m[arm][field] if m[arm][field] is not None else missing
                    for m in res.measurements if m["layout"] == layout]

        summary: Dict[str, Any] = {"zero_shot_mean": {}, "fewshot_mean": {},
                                   "finetune_ep90_median": {}}
        for layout in EVAL_LAYOUTS:
            for arm in ARMS:
                zs = agg(layout, arm, "zero_shot_success", 0.0)
                fs = agg(layout, arm, "fewshot_success", 0.0)
                e90 = agg(layout, arm, "episodes_to_90", FINETUNE_EPISODES + 1)
                summary["zero_shot_mean"].setdefault(layout, {})[arm] = \
                    round(float(np.mean(zs)), 4)
                summary["fewshot_mean"].setdefault(layout, {})[arm] = \
                    round(float(np.mean(fs)), 4)
                summary["finetune_ep90_median"].setdefault(layout, {})[arm] = \
                    float(np.median(e90))
        res.summary.update(summary)

        # ---------- حکم ----------
        zs_sf = summary["zero_shot_mean"]["shifted"]
        best_structural_zs = max(zs_sf["structural_feature"],
                                 zs_sf["structural_similarity"])
        share_fewshot, share_ft, pairs = 0.0, 0.0, 0
        for m in res.measurements:
            pairs += 1
            st = max(m["structural_feature"]["fewshot_success"],
                     m["structural_similarity"]["fewshot_success"])
            if st >= m["tabular"]["fewshot_success"]:
                share_fewshot += 1
            e90s = min(m["structural_feature"]["episodes_to_90"] or FINETUNE_EPISODES + 1,
                       m["structural_similarity"]["episodes_to_90"] or FINETUNE_EPISODES + 1)
            e90a = m["scratch"]["episodes_to_90"] or FINETUNE_EPISODES + 1
            if e90s <= e90a:
                share_ft += 1
        share_fewshot /= pairs
        share_ft /= pairs
        c1 = best_structural_zs >= CRITERIA["zero_shot_structural_min_mean_shifted"]
        c2 = share_fewshot >= CRITERIA["fewshot_structural_ge_tabular_seed_share"]
        c3 = share_ft >= CRITERIA["finetune_structural_not_worse_than_scratch_seed_share"]
        res.verdict = {
            "zero_shot_structural_shifted": round(best_structural_zs, 4),
            "c1_zero_shot_pass": bool(c1),
            "fewshot_structural_ge_tabular_share": round(share_fewshot, 3),
            "c2_fewshot_pass": bool(c2),
            "finetune_not_worse_than_scratch_share": round(share_ft, 3),
            "c3_finetune_pass": bool(c3),
            "PASS": bool(c1 and c2 and c3),
            "honest_note": ("صفر-شاتِ زیر آستانه به‌معنای «تعمیم ساختاری ناکافی» است؛ "
                            "این یافتهٔ منفی مستند می‌شود و هرگز به‌عنوان موفقیتِ "
                            "بازآموزی گزارش نمی‌شود."),
        }
        log.info("E12 | صفر-شات ساختاری(shifted)=%.3f | کم-شات سهم=%.2f | "
                 "تنظیم‌مجدد سهم=%.2f | PASS=%s",
                 best_structural_zs, share_fewshot, share_ft, res.verdict["PASS"])

    shell = run_experiment_shell("tek01_4_1_structural", CRITERIA["question"],
                                 CRITERIA, SEEDS, body, log, RESULTS_DIR)
    return bool(shell.verdict.get("PASS", False))


def main() -> int:
    ok = run_experiment()
    print("E12:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
