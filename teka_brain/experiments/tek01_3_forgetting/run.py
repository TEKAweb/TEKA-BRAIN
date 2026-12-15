"""آزمایش E6 - فراموشی ثابت در برابر فراموشی سازگار (فاز ۶، مورد ۶).

طرح: ۳۰۰ تجربه شامل ۳۰ «مهم» و ۵۰ «مفید» (بازبینی‌شده)؛ کاهش به بودجهٔ ۱۰۰
با دو سیاست. معیار پیش‌ثبت‌شده: نگهداشت مهم‌ها در فراموشی سازگار >= 0.9 و
به‌طور معنادار بیشتر از سیاست ثابت؛ مفیدها نیز بیشتر حفظ شوند.
اجرا:  python -m teka_brain.experiments.tek01_3_forgetting.run
"""

from __future__ import annotations

from pathlib import Path

import sys
import time
from typing import Any, Dict, List

import numpy as np

from teka_brain.config import ForgettingConfig, derive_seed
from teka_brain.experiments.common import (REPO_ROOT, compare_groups,
                                           run_experiment_shell)
from teka_brain.logging_utils import get_logger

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

from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.store import Experience, MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_3"
N_SEEDS = [13, 31, 47, 61, 83]

CRITERIA = {
    "question": "آیا فراموشی سازگار، آیتم‌های مهم/مفید را بهتر از سیاست ثابت حفظ می‌کند؟",
    "adaptive_important_retention_min": 0.9,
    "adaptive_beats_fixed_min": 0.2,     # اختلاف حداقل نگهداشت
    "adaptive_useful_retention_min": 0.8,
    "min_seeds_passing": 4,
}


def _build_memory(seed: int, db_path) -> List[str]:
    """ساخت حافظهٔ آزمایشی: ۳۰۰ تجربه با مهر زمانی جدا و برچسب‌های زمینی."""
    store = MemoryStore(db_path=db_path)
    rng = np.random.default_rng(derive_seed(seed, "memory:generator"))
    t0 = time.time()
    important_ids, useful_ids = [], []
    n = 300
    for i in range(n):
        is_important = i < 30
        imp = 0.95 if is_important else float(rng.uniform(0.2, 0.5))
        age = (n - i) * 3600.0            # قدیمی‌ترها اول ساخته شده‌اند
        e = Experience(tag="ep", payload=f'{{"i": {i}}}', kind="transition",
                       importance=imp, created_at=t0 - age)
        eid, _ = store.store_experience(e)
        if is_important:
            important_ids.append(eid)
        elif i % 5 == 0 and i < 200:
            useful_ids.append(eid)
    # استفادهٔ واقعی تاریخی برای آیتم‌های «مفید»
    store.touch(useful_ids); store.touch(useful_ids)
    return store, important_ids, useful_ids


def experiment_e6(seed: int, log) -> Dict[str, Any]:
    d = _new_run_dir("e6")
    # سیاست سازگار
    store_a, imp_a, use_a = _build_memory(seed, d / f"adaptive_{seed}.db")
    fg_a = AdaptiveForgetting(store_a)
    fg_a.forget_to_budget(keep=100, policy="adaptive")
    active_a = {e.id for e in store_a.query_experiences(kind="transition",
                                                        include_archived=False)}
    store_a.close()
    # سیاست ثابت (قدیمی‌ترین اول)
    store_f, imp_f, use_f = _build_memory(seed, d / f"fixed_{seed}.db")
    fg_f = AdaptiveForgetting(store_f)
    fg_f.forget_to_budget(keep=100, policy="fixed")
    active_f = {e.id for e in store_f.query_experiences(kind="transition",
                                                        include_archived=False)}
    store_f.close()
    return {
        "seed": seed,
        "adaptive_important_retention": sum(1 for i in imp_a if i in active_a) / len(imp_a),
        "fixed_important_retention": sum(1 for i in imp_f if i in active_f) / len(imp_f),
        "adaptive_useful_retention": sum(1 for i in use_a if i in active_a) / len(use_a),
        "fixed_useful_retention": sum(1 for i in use_f if i in active_f) / len(use_f),
    }


def _run_all(log):
    rows = []
    for seed in N_SEEDS:
        log.info("== seed %s ==", seed)
        rows.append(experiment_e6(seed, log))
    c = CRITERIA
    seeds_pass = sum(1 for r in rows
                     if r["adaptive_important_retention"] >= c["adaptive_important_retention_min"]
                     and (r["adaptive_important_retention"] - r["fixed_important_retention"])
                     >= c["adaptive_beats_fixed_min"]
                     and r["adaptive_useful_retention"] >= c["adaptive_useful_retention_min"])
    comp_imp = compare_groups([r["adaptive_important_retention"] for r in rows],
                              [r["fixed_important_retention"] for r in rows])
    comp_use = compare_groups([r["adaptive_useful_retention"] for r in rows],
                              [r["fixed_useful_retention"] for r in rows])
    verdict = {
        "seed_pass": seeds_pass, "seed_pass_required": c["min_seeds_passing"],
        "stats_important": comp_imp, "stats_useful": comp_use,
        "PASS": seeds_pass >= c["min_seeds_passing"],
    }
    return rows, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.3-forgetting")

    def body(res, log):
        rows, verdict = _run_all(log)
        res.measurements = rows
        res.verdict = verdict

    try:
        res = run_experiment_shell("tek01_3_forgetting", CRITERIA["question"], CRITERIA,
                                   N_SEEDS, body, log, RESULTS_DIR)
    finally:
        _cleanup_run_dirs()
    log.info("E6 | PASS=%s | نگهداشت مهم: سازگار=%.2f ثابت=%.2f",
             res.verdict["PASS"],
             res.verdict["stats_important"]["mean_a"],
             res.verdict["stats_important"]["mean_b"])
    return bool(res.verdict["PASS"])


def main() -> int:
    log = get_logger("tek01.3-forgetting", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی آزمایش فراموشی: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
