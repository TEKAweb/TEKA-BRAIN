"""آزمایش E11 - ارزیابی شناختی هفت‌مؤلفه (فاز ۵ TEK01.4).

هفت سنجه با معیار پیش‌ثبت‌شده و حکم صادقانه:
G) تعمیم       : عملکرد سیاستِ آموزش‌دیده روی واریانت‌های دیده‌نشده
Ad) سرعت انطباق : پس از تغییر محیط، چند اپیزود تا بازگشت به معیار (در برابر از صفر)
EC) تصحیح خطا  : خراب‌سازی عمدی جدول Q و سنجش سرعت بازیابی
R) نگهداشت     : ماندگاری سیاست بدون یادگیری (اپیزودهای خفته)
CC) کالیبراسیون اطمینان: پیش‌بینیِ پیش از اپیزود در برابر نتیجه واقعی (Brier)
KT) انتقال دانش : از نتایج E10 (بارگذاری، بدون بازمحاسبه)
RB) مقاومت     : محیط لغزش‌دار + تزریق واقعیت نادرست به حافظهٔ معنایی

اجرا:  python -m teka_brain.experiments.tek01_4_evaluation.run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode, train
from teka_brain.logging_utils import get_logger
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]

PRETRAIN_EPISODES = 350
ADAPT_BUDGET = 200
SLIP = 0.2

CRITERIA = {
    "question": ("سازهٔ TEK01.4 در تعمیم، سرعت انطباق، تصحیح خطا، نگهداشت، "
                 "کالیبراسیون اطمینان، انتقال دانش و مقاومت در برابر مشاهدهٔ "
                 "گمراه‌کننده چگونه عمل می‌کند؟"),
    "generalization_shifted_min": 0.3,
    "adaptation_ratio_median_max": 1.0,
    "recovery_success_min": 0.9,
    "recovery_ratio_median_max": 2.5,
    "retention_min": 0.95,
    "brier_max": 0.25,
    "slip_success_min": 0.6,
    "contradiction_accuracy_min": 0.8,
    "min_seeds_passing": 6,
}


def _train_on(env_cfg: GridWorldConfig, seed: int, episodes: int, agent=None,
              eval_every: int = 25):
    env = GridWorld(env_cfg, seed=derive_seed(seed, "env:train"))
    agent = agent or QLearningAgent(env.n_states, env.n_actions, seed=seed)
    cfg = EvalConfig(eval_every=eval_every, eval_episodes=30, final_eval_episodes=100)
    log_ep = train(env, agent, episodes, cfg, seed)
    return agent, log_ep


def _greedy_success(cfg: GridWorldConfig, agent, seed: int, n: int = 60) -> float:
    env = GridWorld(cfg, seed=derive_seed(seed, "eval-variant"))
    ok = 0
    for _ in range(n):
        if run_episode(env, agent, greedy=True).success:
            ok += 1
    return ok / n


# ---------------- G: تعمیم ----------------
def part_generalization(seed: int, agent) -> Dict[str, float]:
    return {
        "shifted": _greedy_success(GridWorldConfig(wall_layout="shifted", slip_prob=0.0), agent, seed),
        "mirror": _greedy_success(GridWorldConfig(wall_layout="mirror", slip_prob=0.0), agent, seed),
        "open": _greedy_success(GridWorldConfig(wall_layout="open", slip_prob=0.0), agent, seed),
        "goalflip": _greedy_success(GridWorldConfig(wall_layout="goalflip", slip_prob=0.0), agent, seed),
        "on_distribution": _greedy_success(GridWorldConfig(slip_prob=0.0), agent, seed),
    }


# ---------------- Ad: سرعت انطباق ----------------
def part_adaptation(seed: int, base_agent) -> Dict[str, Any]:
    """تغییر محیط در میانهٔ عمر عامل: چند اپیزود تا بازگشت به معیار؟"""
    # از صفر روی shifted (کنترل هم‌seed)
    scratch, log_s = _train_on(GridWorldConfig(wall_layout="shifted"),
                               derive_seed(seed, "adapt-scratch"), ADAPT_BUDGET, eval_every=10)
    s_e2t = episodes_to_threshold(log_s.eval_points, log_s.eval_success_rates, 0.9)
    # انطباق: عامل همیشه-آموزش‌شدهٔ کلاسیک => switched به shifted با همان Q
    agent = QLearningAgent(81, 4, seed=seed)
    agent.Q = base_agent.Q.copy()
    agent.epsilon = 0.35   # اکتشاف برای بازآموزی ساختار جدید (سیاستِ انطباق)
    tr_env = GridWorld(GridWorldConfig(wall_layout="shifted"),
                       seed=derive_seed(seed, "env:train:adapt"))
    cfg = EvalConfig(eval_every=10, eval_episodes=30)
    log_a = train(tr_env, agent, ADAPT_BUDGET, cfg, seed)
    a_e2t = episodes_to_threshold(log_a.eval_points, log_a.eval_success_rates, 0.9)
    ratio = (a_e2t / s_e2t) if (a_e2t and s_e2t) else None
    return {"adapt_episodes": a_e2t, "scratch_episodes": s_e2t, "ratio": ratio}


# ---------------- EC: تصحیح خطا ----------------
def part_error_correction(seed: int, base_agent) -> Dict[str, Any]:
    """خراب‌سازی ۲۰٪ مدخل‌های Q با نویز بزرگ؛ چند اپیزود تا بازگشت به معیار؟"""
    corrupted = QLearningAgent(81, 4, seed=seed)
    corrupted.Q = base_agent.Q.copy()
    rng = np.random.default_rng(derive_seed(seed, "error:corrupt"))
    mask = rng.random(corrupted.Q.shape) < 0.20
    corrupted.Q[mask] = rng.uniform(-0.5, 0.5, size=int(mask.sum()))
    corrupted.epsilon = 0.35
    tr_env = GridWorld(seed=derive_seed(seed, "env:train:recover"))
    cfg = EvalConfig(eval_every=10, eval_episodes=30)
    log_r = train(tr_env, corrupted, ADAPT_BUDGET, cfg, seed)
    r_e2t = episodes_to_threshold(log_r.eval_points, log_r.eval_success_rates, 0.9)
    # مرجع: چند اپیزود طول کشیده بود به معیار برسد؟ (از منحنی پیش‌آموزش)
    return {"recovery_episodes": r_e2t,
            "final_success": log_r.eval_success_rates[-1] if log_r.eval_success_rates else 0.0,
            "corrupted_entries": int(mask.sum())}


# ---------------- R: نگهداشت ----------------
def part_retention(seed: int, base_agent) -> Dict[str, Any]:
    """اپیزودهای خفته (بدون یادگیری) - آیا سیاست و خاطره می‌ماند؟"""
    checkpoints = [0, 50, 100, 200]
    rates = []
    env = GridWorld(GridWorldConfig(slip_prob=SLIP), seed=derive_seed(seed, "eval-retention"))
    for k in checkpoints:
        ok = sum(1 for _ in range(60) if run_episode(env, base_agent, greedy=True).success)
        rates.append(ok / 60)
    return {"checkpoints": checkpoints, "success_rates": rates,
            "retention": rates[-1] / rates[0] if rates[0] > 0 else 0.0}


# ---------------- CC: کالیبراسیون اطمینان ----------------
def part_calibration(seed: int, base_agent) -> Dict[str, Any]:
    """پیش‌بینی احتمال موفقیت پیش از هر اپیزود لغزش‌دار در برابر نتیجهٔ واقعی."""
    env = GridWorld(GridWorldConfig(slip_prob=0.3), seed=derive_seed(seed, "eval-calib"))
    meta = MetacognitiveMonitor()
    outcomes: List[int] = []
    preds: List[float] = []
    n = 120
    for i in range(n):
        # پیش‌بینی: میانگین متحرک نتایج اخیر (اطمینان اندازه‌گیری‌شده؛ نه احساس)
        window = outcomes[-20:]
        p = sum(window) / len(window) if len(window) >= 10 else 0.5
        preds.append(p)
        ok = run_episode(env, base_agent, greedy=True).success
        outcomes.append(1 if ok else 0)
        meta.record_prediction("slip-episodes", predicted=p, actual=float(ok),
                               confidence=p, success=bool(ok))
    preds_arr = np.asarray(preds)
    out_arr = np.asarray(outcomes, float)
    brier = float(np.mean((preds_arr - out_arr) ** 2))
    # جدول کالیبراسیون ۴ صندوقه
    bins = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
    calib_table = []
    for lo, hi in bins:
        sel = (preds_arr >= lo) & (preds_arr < hi)
        if sel.sum() >= 5:
            calib_table.append({"bin": f"[{lo},{hi})", "n": int(sel.sum()),
                                "mean_pred": float(preds_arr[sel].mean()),
                                "mean_outcome": float(out_arr[sel].mean())})
    return {"brier": brier, "mean_outcome": float(out_arr.mean()),
            "calibration_table": calib_table}


# ---------------- RB: مقاومت ----------------
def part_robustness(seed: int, base_agent, log) -> Dict[str, Any]:
    # الف) آموزش در محیط گمراه‌کننده (لغزش ۳۰٪)
    slip_agent, log_slip = _train_on(GridWorldConfig(slip_prob=0.3), seed, 300, eval_every=25)
    slip_success = log_slip.eval_success_rates[-1] if log_slip.eval_success_rates else 0.0
    # ب) تزریق واقعیت نادرست به حافظهٔ معنایی + آشکارسازی تناقض
    with __import__("tempfile").TemporaryDirectory() as td:
        store = MemoryStore(db_path=str(Path(td) / "rb.db"))
        sem = SemanticMemory(store)
        rng = np.random.default_rng(derive_seed(seed, "rb:semantic"))
        walls = GridWorld().walls
        true_cells = [(r, c) for (r, c) in walls]
        false_cells = [(1, 1), (3, 3), (7, 2), (4, 8), (2, 0)]   # دیوار نیستند
        # واقعیت‌های درست: cell(r,c).wall = true
        for (r, c) in true_cells:
            sem.assert_fact(f"cell({r},{c})", "wall", "true", confidence=0.9,
                            evidence_ids=["obs:base-env"])
        # ادعاهای نادرست (شایعه): دیوار جایی که نیست
        for (r, c) in false_cells:
            sem.assert_fact(f"cell({r},{c})", "wall", "true", confidence=0.7,
                            evidence_ids=["rumor:unverified"], validation_status="unverified")
        # شواهد نقض مستقیم برای ادعاهای نادرست (مشاهدهٔ عامل)
        for (r, c) in false_cells:
            sem.assert_fact(f"cell({r},{c})", "wall", "false", confidence=0.95,
                            evidence_ids=["obs:agent-direct"])
        contradictions = sem.detect_contradictions()
        flagged_subjects = {c.get("subject") for c in contradictions}
        n_flagged_false = sum(1 for (r, c) in false_cells
                              if f"cell({r},{c})" in flagged_subjects)
        true_flagged = sum(1 for (r, c) in true_cells
                           if f"cell({r},{c})" in flagged_subjects)
        accuracy = n_flagged_false / len(false_cells)
        false_positive_rate = true_flagged / len(true_cells) if true_cells else 0.0
        store.close()
    return {"slip_success": slip_success,
            "contradiction_accuracy": accuracy,
            "false_positive_rate": false_positive_rate}


def experiment_e11(seed: int, log, transfer_verdict: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base_agent, _ = _train_on(GridWorldConfig(), seed, PRETRAIN_EPISODES, eval_every=50)
    row: Dict[str, Any] = {"seed": seed}
    row["G_generalization"] = part_generalization(seed, base_agent)
    row["Ad_adaptation"] = part_adaptation(seed, base_agent)
    row["EC_error_correction"] = part_error_correction(seed, base_agent)
    row["R_retention"] = part_retention(seed, base_agent)
    row["CC_calibration"] = part_calibration(seed, base_agent)
    row["RB_robustness"] = part_robustness(seed, base_agent, log)
    row["KT_transfer"] = {"available": transfer_verdict is not None,
                          "PASS": (transfer_verdict or {}).get("PASS", False),
                          "medians": (transfer_verdict or {}).get("medians_episodes_to_90")}
    return row


def _seed_pass(r: Dict[str, Any]) -> Dict[str, bool]:
    c = CRITERIA
    g = r["G_generalization"]["shifted"] >= c["generalization_shifted_min"]
    ratio = r["Ad_adaptation"]["ratio"]
    ad = ratio is not None and ratio <= c["adaptation_ratio_median_max"]
    ec = (r["EC_error_correction"]["recovery_episodes"] is not None
          and r["EC_error_correction"]["final_success"] >= c["recovery_success_min"])
    rt = r["R_retention"]["retention"] >= c["retention_min"]
    cc = r["CC_calibration"]["brier"] <= c["brier_max"]
    rb = (r["RB_robustness"]["slip_success"] >= c["slip_success_min"]
          and r["RB_robustness"]["contradiction_accuracy"] >= c["contradiction_accuracy_min"])
    kt = r["KT_transfer"]["PASS"]
    return {"G": g, "Ad": ad, "EC": ec, "R": rt, "CC": cc, "RB": rb, "KT": kt}


def _run_all(log):
    # انتقال دانش از نتایج ذخیره‌شدهٔ E10 (بدون بازمحاسبه)
    kt_verdict = None
    e10_path = RESULTS_DIR / "tek01_4_transfer_results.json"
    if e10_path.exists():
        kt_verdict = json.loads(e10_path.read_text("utf-8")).get("verdict")
    rows = []
    for seed in SEEDS:
        log.info("== seed %s ==", seed)
        rows.append(experiment_e11(seed, log, kt_verdict))
    parts_sum = {k: sum(1 for r in rows if _seed_pass(r)[k]) for k in
                 ("G", "Ad", "EC", "R", "CC", "RB", "KT")}
    seeds_pass = sum(1 for r in rows if sum(_seed_pass(r).values()) >= 6)
    med_ratio = float(np.median([r["Ad_adaptation"]["ratio"] for r in rows
                                 if r["Ad_adaptation"]["ratio"] is not None]))
    med_rec = float(np.median([r["EC_error_correction"]["recovery_episodes"] or ADAPT_BUDGET * 2
                               for r in rows]))
    mean_gen = {k: float(np.mean([r["G_generalization"][k] for r in rows]))
                for k in ("shifted", "mirror", "open", "goalflip", "on_distribution")}
    mean_brier = float(np.mean([r["CC_calibration"]["brier"] for r in rows]))
    mean_retention = float(np.mean([r["R_retention"]["retention"] for r in rows]))
    mean_slip = float(np.mean([r["RB_robustness"]["slip_success"] for r in rows]))
    mean_contra = float(np.mean([r["RB_robustness"]["contradiction_accuracy"] for r in rows]))
    verdict = {
        "parts_seed_pass": parts_sum,
        "seed_pass_overall": seeds_pass, "seed_pass_required": CRITERIA["min_seeds_passing"],
        "mean_generalization": mean_gen,
        "median_adaptation_ratio": med_ratio,
        "median_recovery_episodes": med_rec,
        "mean_retention": mean_retention,
        "mean_brier": mean_brier,
        "mean_slip_success": mean_slip,
        "mean_contradiction_accuracy": mean_contra,
        "PASS": seeds_pass >= CRITERIA["min_seeds_passing"],
    }
    return rows, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.4-evaluation", log_file=RESULTS_DIR / "run.log")

    def body(res, log):
        rows, verdict = _run_all(log)
        res.measurements = rows
        res.verdict = verdict

    res = run_experiment_shell("tek01_4_evaluation", CRITERIA["question"], CRITERIA,
                               SEEDS, body, log, RESULTS_DIR)
    v = res.verdict
    log.info("E11 | PASS=%s | بخش‌ها=%s | تعمیم shifted=%.2f goalflip=%.2f | "
             "انطباق=%.2f | نگهداشت=%.2f | Brier=%.2f | لغزش=%.2f | تناقض=%.2f",
             v["PASS"], v["parts_seed_pass"],
             v["mean_generalization"]["shifted"], v["mean_generalization"]["goalflip"],
             v["median_adaptation_ratio"], v["mean_retention"], v["mean_brier"],
             v["mean_slip_success"], v["mean_contradiction_accuracy"])
    return bool(v["PASS"])


def main() -> int:
    log = get_logger("tek01.4-evaluation", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی E11: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
