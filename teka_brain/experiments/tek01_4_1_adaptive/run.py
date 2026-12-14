"""آزمایش E15 - مدیریت ایستا در برابر تطبیقی روتین (فاز ۸ TEK01.4.1).

پرسش: هنگام «شیفت توزیع» (روتینِ سالم ناگهان می‌شکند)، آیا مدیریت تطبیقی
(تغذیهٔ نتیجه + فروپاشی + کهنه‌شماری) از مواجههٔ مداوم با روتینِ شکسته
جلوگیری می‌کند و به‌سرعت به سیاستِ خود عامل برمی‌گردد؟

طرح: فاز ۱ - روتینِ A با ۹۰٪ موفقیت اعتبارسنجی می‌شود؛ فاز ۲ - «واقعیت
تغییر می‌کند» (همان روتین فقط ۱۰٪ موفق). بازوی ایستا: بدون به‌روزرسانی
اطمینان، به اجرا ادامه می‌دهد. بازوی تطبیقی: AdaptiveRoutineManager پس از
هر نتیجه اطمینان را به‌روزرسانی می‌کند و در فروپاشی روتین را invalid می‌کند.
معیار: سهم اجرای روتینِ شکسته در فاز ۲ (مواجههٔ مضر) و نرخ موفقیت فاز ۲.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from teka_brain.config import derive_seed
from teka_brain.experiments.common import REPO_ROOT, run_experiment_shell
from teka_brain.logging_utils import get_logger
from teka_brain.memory.routine_registry import (AdaptiveRoutineManager,
                                                RoutineRegistry, RoutineSelector)
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]
PHASE1_TRIALS = 40          # اعتبارسنجی روتین سالم
PHASE2_TRIALS = 60          # پس از شیفت توزیع
GOOD_RATE_1 = 0.9
BROKEN_RATE_2 = 0.1

CRITERIA = {
    "question": ("آیا مدیریت تطبیقی در شیفت توزیع، مواجههٔ مضر با روتینِ شکسته "
                 "را کاهش می‌دهد و موفقیت فاز ۲ را بهبود می‌بخشد؟"),
    "static_bad_exposure_min": 0.7,           # ایستا باید زیاد اجرا کند (شاهد مشکل)
    "adaptive_bad_exposure_max": 0.3,         # تطبیقی باید کم اجرا کند
    "adaptive_success_ge_static": True,
    "min_seeds_passing": 7,
}


def _run_arm(seed: int, adaptive: bool, rng: np.random.RandomState
             ) -> Dict[str, Any]:
    store = MemoryStore(db_path=":memory:")
    reg = RoutineRegistry(store)
    rec = reg.register(("up", "right", "up"))
    mgr = AdaptiveRoutineManager(reg) if adaptive else None
    selector = RoutineSelector(min_outcomes=2, min_score=0.2)
    bad2, ok2 = 0, 0
    for i in range(PHASE1_TRIALS + PHASE2_TRIALS):
        phase2 = i >= PHASE1_TRIALS
        if not phase2:
            # فاز اعتبارسنجی: روتین انتخاب و نتیجه ثبت می‌شود (هر دو بازو)
            sel = selector.select(reg, context="gridworld")
            rid = sel.routine_id or rec.routine_id
            success = rng.rand() < GOOD_RATE_1
            ok2 += int(success)
            if adaptive:
                mgr.after_episode(routine_id=rid, success=success,
                                  context="gridworld", episode_idx=i)
            else:
                reg.record_outcome(rid, success=success, context="gridworld",
                                   episode_idx=i)
            continue
        # ---------- فاز ۲: شیفت توزیع - روتین می‌شکند ----------
        if not adaptive:
            # مدیریت ایستا: بدون هیچ ارزیابی تازه، همان روتین اجرا می‌شود
            bad2 += 1
            ok2 += int(rng.rand() < BROKEN_RATE_2)
            continue
        sel = selector.select(reg, context="gridworld")
        rid = sel.routine_id
        if rid is None:
            # امتناع (روتین فروپاشیده) => بازگشت به سیاست خود عامل (~۵۰٪)
            ok2 += int(rng.rand() < 0.5)
            continue
        bad2 += 1
        success = rng.rand() < BROKEN_RATE_2
        ok2 += int(success)
        mgr.after_episode(routine_id=rid, success=success,
                          context="gridworld", episode_idx=i)
    store.close()
    return {"bad_exposure_phase2": bad2 / PHASE2_TRIALS,
            "success_phase2": ok2 / (PHASE1_TRIALS + PHASE2_TRIALS)}


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-adaptive")
    log.info("E15 | %d seed | فاز۱=%d فاز۲=%d", len(SEEDS), PHASE1_TRIALS,
             PHASE2_TRIALS)

    def body(res, log) -> None:
        for seed in SEEDS:
            log.info("== seed %d ==", seed)
            rng = np.random.RandomState(derive_seed(seed, "agent:random") % (2**31))
            m_static = _run_arm(seed, adaptive=False, rng=rng)
            rng2 = np.random.RandomState(derive_seed(seed, "agent:random") % (2**31))
            m_adaptive = _run_arm(seed, adaptive=True, rng=rng2)
            res.measurements.append({"seed": seed, "static": m_static,
                                     "adaptive": m_adaptive})

        def mean(arm, key):
            return float(np.mean([m[arm][key] for m in res.measurements]))

        s_bad = mean("static", "bad_exposure_phase2")
        a_bad = mean("adaptive", "bad_exposure_phase2")
        s_ok = mean("static", "success_phase2")
        a_ok = mean("adaptive", "success_phase2")
        c1 = s_bad >= CRITERIA["static_bad_exposure_min"]
        c2 = a_bad <= CRITERIA["adaptive_bad_exposure_max"]
        c3 = a_ok >= s_ok
        res.verdict = {
            "static_bad_exposure_phase2": round(s_bad, 3),
            "adaptive_bad_exposure_phase2": round(a_bad, 3),
            "static_success": round(s_ok, 3), "adaptive_success": round(a_ok, 3),
            "c1_static_keeps_executing_broken": bool(c1),
            "c2_adaptive_limits_exposure": bool(c2),
            "c3_adaptive_not_worse": bool(c3),
            "PASS": bool(c1 and c2 and c3),
        }
        log.info("E15 | مواجههٔ بد فاز۲: static=%.2f adaptive=%.2f | موفقیت: "
                 "%.2f در برابر %.2f | PASS=%s",
                 s_bad, a_bad, a_ok, s_ok, res.verdict["PASS"])

    shell = run_experiment_shell("tek01_4_1_adaptive", CRITERIA["question"],
                                 CRITERIA, SEEDS, body, log, RESULTS_DIR)
    return bool(shell.verdict.get("PASS", False))


def main() -> int:
    ok = run_experiment()
    print("E15:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
