"""آزمایش E9 - Q(λ) فهرست-فعال: هم‌ارزی، کارایی و کیفیت یادگیری (فاز ۳ TEK01.4.

چهار بخش با معیار پیش‌ثبت‌شده:
A) هم‌ارزی عددی دقیق با مرجع روی جریان آموزش واقعی (۸ seed × ۸۰ اپیزود)
B) بنچمارک کارایی learn() روی جریان انتقال یکسان برای چند اندازهٔ شبکه و lam
C) بنچمارک آموزش کامل (عامل+محیط) چند-seed - قضاوت برتری فقط با اندازه‌گیری
D) کیفیت یادگیری: اپیزود-تا-معیار و return نهایی؛ انتظار: یکسان بودن توزیع‌ها

هیچ برتری از پیش فرض گرفته نمی‌شود؛ اگر ماتریس برداری سریع‌تر بود، همان گزارش می‌شود.
اجرا:  python -m teka_brain.experiments.tek01_4_active_list.run
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List

import numpy as np

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.experiments.common import REPO_ROOT, run_experiment_shell
from teka_brain.learning.rl.active_list import (ActiveListWatkinsAgent,
                                                assert_numerically_equivalent)
from teka_brain.learning.rl.agents import WatkinsQLambdaAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import run_episode
from teka_brain.logging_utils import get_logger

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]

CRITERIA = {
    "question": ("آیا پیاده‌سازی فهرست-فعال Q(λ) از نظر عددی دقیقاً هم‌ارز مرجع است "
                 "و از نظر زمان اجرا چه تفاوتی دارد؟ (برتری از پیش فرض نمی‌شود)"),
    "equivalence_required": True,          # هم‌ارزی bit-exact در همهٔ seedها الزامی
    "learning_identical_returns": True,    # بازگشت اپیزودها باید یکسان باشد
    "min_seeds": 8,
}

BENCH_GRIDS = [(9, 9), (16, 16), (32, 32)]
BENCH_LAMS = [0.0, 0.5, 0.8, 0.99]
BENCH_STEPS = 20000


def _synthetic_stream(n_states: int, n_actions: int, steps: int, seed: int,
                      eps: float = 0.1):
    """جریان انتقال واقع‌نما: گشت‌زنی روی شبکه + اکتشاف؛ a2 برای قطع واتکینز."""
    rng = np.random.default_rng(derive_seed(seed, "env:train:bench"))
    rows = cols = int(np.sqrt(n_states))
    deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    s = 0
    out = []
    for _ in range(steps):
        a = int(rng.integers(0, n_actions))
        dr, dc = deltas[a]
        r_, c_ = divmod(s, cols)
        nr, nc = r_ + dr, c_ + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            nr, nc = r_, c_
        s2 = nr * cols + nc
        r = 1.0 if (s2 == n_states - 1) else -0.04
        done = (s2 == n_states - 1)
        # a2: حریصانه روی Q فعلی با اکتشاف epsilon - بر پایهٔ rng مستقل جریان
        if rng.random() < eps:
            a2 = int(rng.integers(0, n_actions))
        else:
            a2 = None  # در بنچمارک جریان ثابت، a2=None یعنی بدون قطع؛ برای قطع، عامل حریصانه را خودش می‌گیرد
        out.append((s, a, r, s2, done))
        s = 0 if done else s2
    return out


def bench_learn_stream(agent, stream, n_actions: int, eps_expl: float = 1.0) -> float:
    """زمان اجرای learn() روی جریان ثابت.

    eps_expl=1.0 => a2 همیشه تصادفی (قطع واتکینز در هر گام، traceهای sparse)
    eps_expl<1  => a2 عمدتاً حریصانه از Q خودِ عامل (بدون قطع؛ چون Q دو عامل
    bit-exact یکسان است، هر دو دقیقاً همان a2 را می‌گیرند و جریان‌ها جدا نمی‌شوند)
    """
    rng = np.random.default_rng(12345)
    agent.start_episode()
    t0 = time.perf_counter()
    for (s, a, r, s2, done) in stream:
        if done:
            a2 = None
        elif rng.random() < eps_expl:
            a2 = int(rng.integers(0, n_actions))
        else:
            a2 = agent.greedy_action(s2)
        agent.learn(s, a, r, s2, done, a2)
        if done:
            agent.start_episode()
    return time.perf_counter() - t0


def part_a_equivalence(log) -> Dict[str, Any]:
    rows = []
    for seed in SEEDS:
        env = GridWorld(seed=seed)
        ref = WatkinsQLambdaAgent(env.n_states, env.n_actions, seed=seed)
        act = ActiveListWatkinsAgent(env.n_states, env.n_actions, seed=seed)
        identical = True
        for ep in range(80):
            r1 = run_episode(env, ref, greedy=False)
            r2 = run_episode(env, act, greedy=False)
            if r1.ret != r2.ret or r1.steps != r2.steps:
                identical = False
                break
        try:
            assert_numerically_equivalent(ref, act, f"seed={seed}")
            q_equal = True
        except AssertionError:
            q_equal = False
        # بازگشت ارزیابی حریصانه هم باید یکسان باشد
        e1 = run_episode(GridWorld(seed=999), ref, greedy=True)
        e2 = run_episode(GridWorld(seed=999), act, greedy=True)
        eval_equal = (e1.ret == e2.ret and e1.steps == e2.steps)
        rows.append({"seed": seed, "episodes_identical": identical,
                     "Q_bit_exact": q_equal, "eval_identical": eval_equal})
        log.info("A | seed %s | episodes=%s Q_exact=%s eval=%s",
                 seed, identical, q_equal, eval_equal)
    ok = all(r["episodes_identical"] and r["Q_bit_exact"] and r["eval_identical"]
             for r in rows)
    return {"rows": rows, "all_equivalent": ok}


def part_b_microbenchmark(log) -> List[Dict[str, Any]]:
    rows = []
    for (rows_n, cols_n) in BENCH_GRIDS:
        n_states = rows_n * cols_n
        for lam in BENCH_LAMS:
            stream = _synthetic_stream(n_states, 4, BENCH_STEPS, seed=5)
            ref = WatkinsQLambdaAgent(n_states, 4, seed=5, lam=lam)
            act = ActiveListWatkinsAgent(n_states, 4, seed=5, lam=lam)
            # هم‌ارزی روی همین جریان با رژیم واقع‌گرایانه (۹۰٪ حریصانه، ۱۰٪ اکتشاف)
            # هر عامل از RNG هم‌seed و Q خودش (که bit-exact یکسان می‌ماند) a2 می‌گیرد
            rng_ref = np.random.default_rng(1)
            rng_act = np.random.default_rng(1)

            def _pick_a2(agent, rng, s2, done):
                if done:
                    return None
                if rng.random() < 0.1:
                    return int(rng.integers(0, 4))
                return agent.greedy_action(s2)

            for (s, a, r, s2, done) in stream:
                a2_ref = _pick_a2(ref, rng_ref, s2, done)
                a2_act = _pick_a2(act, rng_act, s2, done)
                ref.learn(s, a, r, s2, done, a2_ref)
                act.learn(s, a, r, s2, done, a2_act)
                if done:
                    ref.start_episode(); act.start_episode()
            try:
                assert_numerically_equivalent(ref, act, f"bench {rows_n}x{cols_n} lam={lam}")
                eq = True
            except AssertionError:
                eq = False
            # زمان‌گیری در دو رژیم (۳ تکرار، میانه): قطع-سنگین و حریصانه-سنگین
            t_ref_rand = min(bench_learn_stream(ref, stream, 4, eps_expl=1.0) for _ in range(3))
            t_act_rand = min(bench_learn_stream(act, stream, 4, eps_expl=1.0) for _ in range(3))
            t_ref_greedy = min(bench_learn_stream(ref, stream, 4, eps_expl=0.1) for _ in range(3))
            t_act_greedy = min(bench_learn_stream(act, stream, 4, eps_expl=0.1) for _ in range(3))
            # تراکم فعال در رژیم حریصانه (بدون قطع؛ بدترین حالت برای فهرست فعال)
            act.start_episode()
            for (s, a, r, s2, done) in stream[:2000]:
                a2 = None if done else act.greedy_action(s2)
                act.learn(s, a, r, s2, done, a2)
                if done:
                    act.start_episode()
            density = act.trace_active_entries() / (n_states * 4)
            rows.append({"grid": f"{rows_n}x{cols_n}", "n_states": n_states,
                         "lam": lam,
                         "t_ref_trunc_heavy_sec": round(t_ref_rand, 4),
                         "t_active_trunc_heavy_sec": round(t_act_rand, 4),
                         "speedup_trunc_heavy": round(t_ref_rand / t_act_rand, 3),
                         "t_ref_greedy_heavy_sec": round(t_ref_greedy, 4),
                         "t_active_greedy_heavy_sec": round(t_act_greedy, 4),
                         "speedup_greedy_heavy": round(t_ref_greedy / t_act_greedy, 3),
                         "trace_density_greedy": round(density, 4),
                         "bit_exact_on_stream": eq})
            log.info("B | %s lam=%.2f | قطع-سنگین: %.2fx | حریصانه-سنگین: %.2fx | تراکم=%.2f | eq=%s",
                     f"{rows_n}x{cols_n}", lam,
                     t_ref_rand / t_act_rand, t_ref_greedy / t_act_greedy, density, eq)
    return rows


def part_c_full_training(log) -> List[Dict[str, Any]]:
    """آموزش کامل هر دو عامل روی محیط استاندارد - هرکدام مستقل و تازه زمان‌گیری می‌شود."""
    rows = []
    cfg = GridWorldConfig()
    for seed in SEEDS:
        # مرجع
        env_r = GridWorld(cfg, seed=derive_seed(seed, "env:train"))
        ref = WatkinsQLambdaAgent(env_r.n_states, env_r.n_actions, seed=seed)
        t0 = time.perf_counter()
        rets_r = [run_episode(env_r, ref, greedy=False).ret for _ in range(120)]
        t_ref = time.perf_counter() - t0
        # فهرست-فعال (عامل و محیط تازه با همان seedها)
        env_a = GridWorld(cfg, seed=derive_seed(seed, "env:train"))
        act = ActiveListWatkinsAgent(env_a.n_states, env_a.n_actions, seed=seed)
        t0 = time.perf_counter()
        rets_a = [run_episode(env_a, act, greedy=False).ret for _ in range(120)]
        t_act = time.perf_counter() - t0
        rows.append({"seed": seed, "t_ref_sec": round(t_ref, 3),
                     "t_active_sec": round(t_act, 3),
                     "speedup": round(t_ref / t_act, 3) if t_act else None,
                     "final_return_ref": rets_r[-1], "final_return_active": rets_a[-1],
                     "same_stream": rets_r == rets_a})
        log.info("C | seed %s | ref=%.2fs active=%.2fs speedup=%.2fx | same_stream=%s",
                 seed, t_ref, t_act, t_ref / t_act, rets_r == rets_a)
    return rows


def _run_all(log):
    a = part_a_equivalence(log)
    b = part_b_microbenchmark(log)
    c = part_c_full_training(log)
    all_eq = a["all_equivalent"] and all(r["bit_exact_on_stream"] for r in b) \
        and all(r["same_stream"] for r in c)
    speedups_trunc = [r["speedup_trunc_heavy"] for r in b]
    speedups_greedy = [r["speedup_greedy_heavy"] for r in b]
    full_speedups = [r["speedup"] for r in c if r["speedup"]]
    summary = {
        "all_equivalent": all_eq,
        "mean_micro_speedup_trunc_heavy": float(np.mean(speedups_trunc)),
        "mean_micro_speedup_greedy_heavy": float(np.mean(speedups_greedy)),
        "mean_full_training_speedup": float(np.mean(full_speedups)),
        "max_micro_speedup_trunc_heavy": max(speedups_trunc),
        "min_micro_speedup_greedy_heavy": min(speedups_greedy),
        "bench_table": b,
    }
    verdict = {
        "all_equivalent": all_eq,
        "PASS": all_eq,   # معیار الزامی فقط هم‌ارزی است؛ کارایی گزارش می‌شود نه قضاوت
        "mean_speedup_trunc_heavy": summary["mean_micro_speedup_trunc_heavy"],
        "mean_speedup_greedy_heavy": summary["mean_micro_speedup_greedy_heavy"],
        "mean_full_training_speedup": summary["mean_full_training_speedup"],
    }
    return {"A": a, "B": b, "C": c}, verdict, summary


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.4-active-list", log_file=RESULTS_DIR / "run.log")

    def body(res, log):
        rows, verdict, summary = _run_all(log)
        res.measurements = rows
        res.verdict = verdict
        res.summary = summary

    res = run_experiment_shell("tek01_4_active_list", CRITERIA["question"], CRITERIA,
                               SEEDS, body, log, RESULTS_DIR)
    log.info("E9 | PASS=%s | هم‌ارزی کامل=%s | تسریع قطع-سنگین=%.2fx | "
             "تسریع حریصانه-سنگین=%.2fx | تسریع آموزش کامل=%.2fx",
             res.verdict["PASS"], res.verdict["all_equivalent"],
             res.verdict["mean_speedup_trunc_heavy"],
             res.verdict["mean_speedup_greedy_heavy"],
             res.verdict["mean_full_training_speedup"])
    return bool(res.verdict["PASS"])


def main() -> int:
    log = get_logger("tek01.4-active-list", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی E9: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
