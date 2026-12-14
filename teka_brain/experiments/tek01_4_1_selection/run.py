"""آزمایش E14 - انتخاب فراوانی‌محور در برابر اطمینان‌محور (فاز ۸ TEK01.4.1).

پرسش: آیا انتخاب بر پایهٔ اطمینان (نتیجهٔ راستی‌آزمایی‌شده) از انتخاب بر پایهٔ
فراوانی خام در برابر روتین‌های «پرب‌رخداد اما بد» مقاوم‌تر است؟

طرح: جریان مصنوعی ولی واقعی از اپیزودها:
- الگوی «فریبنده»: فراوانی بالا، نرخ موفقیت پایین (پیش‌درآمد شکست)
- الگوی «سالم»: فراوانی کمتر، نرخ موفقیت بالا
دو استراتژی، همان رجیستری، همان بودجهٔ اجرا؛ معیار: نسبت اجرای روتینِ بد
و نرخ موفقیت اجراها. اصل پروژه: فراوانی هرگز شاهد درستی نیست.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from teka_brain.config import derive_seed
from teka_brain.experiments.common import REPO_ROOT, run_experiment_shell
from teka_brain.logging_utils import get_logger
from teka_brain.memory.routine_registry import (RoutineRegistry,
                                                RoutineSelector)
from teka_brain.memory.routines import RoutineDiscovery, RoutineDiscoveryConfig
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]
TRICKY_SEQ = ("down", "down", "left")     # فراوانی بالا - عمدتاً شکست
GOOD_SEQ = ("up", "right", "up")          # فراوانی کمتر - موفق
EXECUTION_BUDGET = 100                    # تعداد اجرای آزمایشی به‌ازای هر استراتژی
                                          # (冷-start摊销؛ 两臂预算同等)

CRITERIA = {
    "question": ("آیا انتخاب اطمینان‌محور از اجرای مکررِ روتینِ پرب‌رخدادِ بد "
                 "جلوگیری می‌کند، برخلاف انتخاب فراوانی‌محور؟"),
    "frequency_bad_exposure_min": 0.5,        # فراوانی‌محور باید زیاد روتین بد را اجرا کند
    "confidence_bad_exposure_max": 0.25,      # اطمینان‌محور باید کم اجرا کند
    "confidence_success_min": 0.6,
    "min_seeds_passing": 7,
}


def _build_stream(seed: int) -> List[Dict[str, Any]]:
    """جریان آموزش با الگوی فریبندهٔ پرب‌رخداد (نتیجه از قاعدهٔ واقعی می‌آید)."""
    rng = np.random.default_rng(seed)
    stream = []
    for i in range(120):
        if rng.random() < 0.75:
            stream.append({"context": "gridworld", "actions": TRICKY_SEQ,
                           "success": rng.random() < 0.1})   # ۹۰٪ شکست
        else:
            stream.append({"context": "gridworld", "actions": GOOD_SEQ,
                           "success": rng.random() < 0.9})   # ۹۰٪ موفق
    return stream


def _expose(registry: RoutineRegistry, pick: str, rng: np.random.RandomState
            ) -> Dict[str, Any]:
    """۶۰ اجرای آزمایشی با استراتژی انتخاب داده‌شده؛ خروجی واقعی از نتایج ثبت‌شده.

    راهبرد اطمینان‌محور سهم اکتشافی «متحول‌شونده» دارد (۲۵٪ → ۳٪ خطی، همان
    سنتی به‌روزرسانی epsilon عامل‌ها) تا روتینِ بی‌شاهد ابتدا شواهد جمع کند و
    سپس بودجه به انتخابِ شواهدمحور برسد. هر دو راهبرد همان بودجه را دارند.
    """
    bad, good, ok_count, abstained = 0, 0, 0, 0
    for i in range(EXECUTION_BUDGET):
        if pick == "frequency":
            sel = _frequency_pick(registry, rng)
        else:
            # فاز اکتشاف: فقط وقتی «عدم‌قطعیت واقعی» وجود دارد (روتینِ بی‌شاهد)؛
            # در غیاب هدفِ نامطمئن، انتخابگر/امتناع تصمیم می‌گیرد - نه اکتشاف
            actives = registry.active()
            cands = [r for r in actives if r.occurrences < 4]
            explore_p = max(0.05, 0.9 - i / EXECUTION_BUDGET)
            if cands and rng.rand() < explore_p:
                # اکتشافِ کم‌اعتبارسنجی‌ترین + کم‌پشتیبان‌ترین (روح UCB؛ قطعی)
                cands.sort(key=lambda r: (r.occurrences,
                                          sum(r.contexts.values())))
                sel = cands[0].routine_id
            else:
                res = RoutineSelector(min_outcomes=2, min_score=0.1).select(
                    registry, context="gridworld")
                sel = res.routine_id
        if sel is None:
            abstained += 1
            continue
        rec = registry.load(sel)
        is_bad = rec.wildcard == TRICKY_SEQ
        if is_bad:
            bad += 1
            success = rng.rand() < 0.1      # واقعیت: روتین بد ۱۰٪ موفق
        else:
            good += 1
            success = rng.rand() < 0.9
        registry.record_outcome(sel, success=success, context="gridworld",
                                episode_idx=i)
        ok_count += int(success)
    return {"bad_exposure": bad / EXECUTION_BUDGET,
            "good_exposure": good / EXECUTION_BUDGET,
            "abstained_share": abstained / EXECUTION_BUDGET,
            "success_rate": ok_count / EXECUTION_BUDGET}


def _frequency_pick(registry: RoutineRegistry, rng) -> Optional[str]:
    """انتخاب فراوانی‌محور: بیشینهٔ occurrences (اگر هیچ، تصادفی از فعال‌ها)."""
    recs = registry.active()
    if not recs:
        return None
    max_occ = max(r.occurrences for r in recs)
    if max_occ == 0:
        # هیچ نتیجه‌ای ثبت نشده: فراوانیِ پشتیبانِ کشف به‌عنوان جایگزین
        return max(recs, key=lambda r: sum(r.contexts.values())).routine_id
    return max(recs, key=lambda r: r.occurrences).routine_id


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-selection")
    log.info("E14 | %d seed | بودجهٔ اجرا: %d به‌ازای هر استراتژی",
             len(SEEDS), EXECUTION_BUDGET)

    def body(res, log) -> None:
        for seed in SEEDS:
            log.info("== seed %d ==", seed)
            stream = _build_stream(seed)
            # ---------- فراوانی‌محور ----------
            store = MemoryStore(db_path=":memory:")
            rd = RoutineDiscovery(RoutineDiscoveryConfig(min_len=2, max_len=4,
                                                         min_support=3))
            for i, ep in enumerate(stream):
                rd.observe_episode(ep["context"], ep["actions"], ep["success"],
                                   episode_idx=i)
            reg_f = RoutineRegistry(store)
            reg_f.ingest_discovery(rd, run_label=f"e14-freq-{seed}")
            rng = np.random.RandomState(derive_seed(seed, "agent:random") % (2**31))
            m_f = _expose(reg_f, "frequency", rng)
            store.close()
            # ---------- اطمینان‌محور ----------
            store2 = MemoryStore(db_path=":memory:")
            reg_c = RoutineRegistry(store2)
            reg_c.ingest_discovery(rd, run_label=f"e14-conf-{seed}")
            m_c = _expose(reg_c, "confidence", rng)
            store2.close()
            res.measurements.append({"seed": seed, "frequency": m_f,
                                     "confidence": m_c})

        def mean(arm, key):
            return float(np.mean([m[arm][key] for m in res.measurements]))

        freq_bad = mean("frequency", "bad_exposure")
        conf_bad = mean("confidence", "bad_exposure")
        conf_succ = mean("confidence", "success_rate")
        c1 = freq_bad >= CRITERIA["frequency_bad_exposure_min"]
        c2 = conf_bad <= CRITERIA["confidence_bad_exposure_max"]
        c3 = conf_succ >= CRITERIA["confidence_success_min"]
        res.verdict = {
            "frequency_bad_exposure": round(freq_bad, 3),
            "confidence_bad_exposure": round(conf_bad, 3),
            "confidence_success_rate": round(conf_succ, 3),
            "c1_frequency_selects_bad": bool(c1),
            "c2_confidence_avoids_bad": bool(c2),
            "c3_confidence_effective": bool(c3),
            "PASS": bool(c1 and c2 and c3),
        }
        log.info("E14 | بد-مواجهه: freq=%.2f conf=%.2f | موفقیت conf=%.2f | PASS=%s",
                 freq_bad, conf_bad, conf_succ, res.verdict["PASS"])

    shell = run_experiment_shell("tek01_4_1_selection", CRITERIA["question"],
                                 CRITERIA, SEEDS, body, log, RESULTS_DIR)
    return bool(shell.verdict.get("PASS", False))


def main() -> int:
    ok = run_experiment()
    print("E14:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
