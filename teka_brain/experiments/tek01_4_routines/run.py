"""آزمایش E8 - کیفیت کشف روتین در برابر خط پایه‌های فراوانی و تصادفی (فاز ۲ TEK01.4).

طرح:
- جریان مصنوعی ۲۰۰ اپیزود در دو زمینه (ctxA/ctxB) با چهار الگوی کاشته‌شده:
  P1 (طول ۳)، P2 (طول ۴)، P3 (طول ۵، فقط ctxB - آزمون وابستگی به زمینه)،
  PRE (پیش‌درآمد شکست، اپیزودهای ناموفق‌طرح).
- لغزش عمدی: از اپیزود ۱۲۰ به بعد، نرخ موفقیت P3 از 0.55 به 0.05 می‌ریزد
  (آزمون آشکارسازی روتین بی‌اعتبار).
- الگوی زمانی کاشته‌شده: alert → (فاصلهٔ 2.0±0.3s) → respond.
- الفبای نویز از نمادهای الگو جدا است تا حقی زمینیِ دقیق برای دقت/فراخوانی داشته باشیم.

معیارهای پیش‌ثبت‌شده (در CRITERIA) و قضاوت خودکار به‌ازای هر seed.
اجرا:  python -m teka_brain.experiments.tek01_4_routines.run
"""

from __future__ import annotations

import random
import sys
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.experiments.common import (REPO_ROOT, run_experiment_shell)
from teka_brain.logging_utils import get_logger
from teka_brain.memory.routines import (FrequencyBaseline, RandomBaseline,
                                        Routine, RoutineDiscovery,
                                        RoutineDiscoveryConfig)

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4"
SEEDS = [7, 19, 31, 43, 61, 79, 97, 113, 131, 149]

# الگوهای کاشته‌شده (ثابت در همهٔ seedها برای مقایسه‌پذیری)
P1 = ("approach", "grab", "lift")
P2 = ("scan", "align", "insert", "twist")
P3 = ("dock", "charge", "hold", "test", "release")
PRE = ("skip", "rush", "force")
NOISE_ALPHABET = [f"n{i}" for i in range(12)]   # از نمادهای الگو جدا (حقی زمینی تمیز)
TIMED_BEFORE, TIMED_AFTER = "alert", "respond"

CRITERIA = {
    "question": ("آیا کشف‌گر روتین، الگوهای چندمرحله‌ای را با دقت/فراخوانی بالاتر از "
                 "خط پایهٔ فراوانی و تصادفی کشف می‌کند، اطمینان معتبر می‌زند، "
                 "وابستگی به زمینه را می‌گیرد، روتین فروریخته را بی‌اعتبار و "
                 "الگوی زمانی منظّم را می‌یابد؟"),
    "recall_min": 0.75,
    "precision_min": 0.6,
    "freq_precision_gap_min": 0.2,      # دقت ما − دقت خط پایهٔ فراوانی
    "calibration_max_abs_error": 0.15,  # |نرخ برآوردی − نرخ واقعی هر روتین| (P3 مخلوط لغزش دارد)
    "context_share_min": 0.8,           # سهم ctxB در رخدادهای P3
    "timed_min_confidence": 0.3,
    "min_seeds_passing": 8,             # از ۱۰
}

N_EPISODES = 200
DRIFT_AT = 120          # از این اپیزود، P3 فروریخته
P3_P_EARLY, P3_P_LATE = 0.85, 0.05
P1_P, P2_P, PRE_P, NONE_P = 0.85, 0.65, 0.15, 0.5


def _gen_stream(seed: int):
    """مولد جریان مصنوعی با علّیت تمیز.

    هر اپیزود حداکثر یک «روتین علتِ نتیجه» دارد تا نرخ موفقیتِ برآوردیِ هر
    روتین مستقیماً با نرخ واقعیِ همان روتین مقایسه شود (کالیبراسیون بدون خلط):
    - P1 (۴۰٪ همهٔ اپیزودها) => موفقیت با p=0.85
    - P2 (۳۰٪) => p=0.65
    - P3 (۲۵٪ فقط ctxB) => p=0.85 تا اپیزود ۱۲۰، بعد p=0.05 (لغزش عمدی)
    - PRE پیش‌درآمد شکست (۱۵٪) => p=0.15
    - بدون روتین (باقیمانده) => p=0.5
    الگوی زمانی alert→respond در ۴۰٪ اپیزودها مستقل از نتیجه تزریق می‌شود.
    خروجی: (زمینه، دنباله، موفقیت، timestampها، احتمال واقعی هر الگو)
    """
    rng = random.Random(seed)
    episodes = []
    for i in range(N_EPISODES):
        ctx = "ctxB" if i >= N_EPISODES // 2 else "ctxA"
        seq: List[str] = []
        true_p: Dict[str, float] = {"P1": NONE_P, "P2": NONE_P,
                                    "P3": NONE_P, "PRE": NONE_P}
        seq += rng.choices(NOISE_ALPHABET, k=rng.randint(2, 4))
        # انتخاب واحد روتینِ علّی (تخصیص: P1=۳۰٪ + جایگزین ctxA، P2=۲۰٪،
        # P3=۳۵٪ فقط ctxB، PRE=۱۲.۵٪، بدون روتین=باقیمانده)
        u = rng.random()
        if u < 0.30:
            seq += list(P1); true_p["P1"] = P1_P
        elif u < 0.50:
            seq += list(P2); true_p["P2"] = P2_P
        elif u < 0.80 and ctx == "ctxB":
            seq += list(P3)
            true_p["P3"] = P3_P_LATE if i >= DRIFT_AT else P3_P_EARLY
        elif u < 0.80:
            seq += list(P1); true_p["P1"] = P1_P   # ctxA: جایگزین P1
        elif u < 0.925:
            seq += list(PRE); true_p["PRE"] = PRE_P
        else:
            seq += rng.choices(NOISE_ALPHABET, k=rng.randint(2, 3))
        # الگوی زمانی مستقل (با فاصلهٔ نویزی قبل/بعد تا مرز مصنوعی نسازد)
        has_timed = rng.random() < 0.4
        if has_timed:
            seq += rng.choices(NOISE_ALPHABET, k=rng.randint(1, 2))
            seq += [TIMED_BEFORE, rng.choice(NOISE_ALPHABET), TIMED_AFTER]
            seq += rng.choices(NOISE_ALPHABET, k=1)
        # نتیجه: فقط روتینِ انتخاب‌شده علت است (کالیبراسیون بدون خلط)
        if true_p["PRE"] == PRE_P:
            p = PRE_P
        elif true_p["P3"] != NONE_P:
            p = true_p["P3"]
        elif true_p["P2"] != NONE_P:
            p = P2_P
        elif true_p["P1"] != NONE_P:
            p = P1_P
        else:
            p = NONE_P
        success = rng.random() < p
        # timestampها: گام‌ها 0.1s؛ alert→respond فاصلهٔ 2.0±0.3
        ts: List[float] = []
        t = 0.0
        pending_alert = False
        gap = 2.0 + rng.uniform(-0.3, 0.3)
        for s in seq:
            if s == TIMED_BEFORE:
                pending_alert = True
                t += 0.1
            elif s == TIMED_AFTER and pending_alert:
                t += gap
                pending_alert = False
            else:
                t += 0.1
            ts.append(t)
        episodes.append((ctx, tuple(seq), success, tuple(ts), true_p))
    return episodes


def _covers(routine: Routine, planted: Tuple[str, ...]) -> bool:
    """آیا الگوی روتین، دنبالهٔ کاشته‌شده را می‌پوشاند؟

    پوشش = هم‌طولِ منطبق روی جایگاه‌های عینی، یا زیررشتهٔ پیوستهٔ امضای عینی.
    """
    m = len(routine.wildcard)
    p = len(planted)
    if p > m:
        return False
    for off in range(m - p + 1):
        ok = True
        for j in range(p):
            w = routine.wildcard[off + j]
            if w is not None and w != planted[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _match_stats(discovered: List[Routine], planted_set: List[Tuple[str, ...]]) -> Dict[str, float]:
    """دقت/فراخوانی با قاعدهٔ پوشش: هر روتینِ پوشانندهٔ حداقل یک الگو = TP."""
    covered_planted = set()
    tp = 0
    for r in discovered:
        hit = False
        for idx, p in enumerate(planted_set):
            if _covers(r, p):
                covered_planted.add(idx)
                hit = True
        if hit:
            tp += 1
    total = len(discovered)
    precision = tp / total if total else 0.0
    recall = len(covered_planted) / len(planted_set) if planted_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "covered": sorted(covered_planted), "n_discovered": total}


def _baseline_candidates_to_routines(cands: List[Tuple[Tuple[str, ...], int]]) -> List[Routine]:
    """تبدیل کاندیدهای خط پایه به Routine برای استفاده از همان سنجهٔ پوشش."""
    out = []
    for seq, _sup in cands:
        out.append(Routine(sequence=seq, wildcard=tuple(seq), contexts={},
                           occurrences=_sup, successes=0, failures=0))
    return out


def experiment_e8(seed: int, log) -> Dict[str, Any]:
    eps = _gen_stream(seed)
    cfg = RoutineDiscoveryConfig(min_support=20, max_len=6)
    rd = RoutineDiscovery(cfg)
    fb = FrequencyBaseline(min_len=2, max_len=6, min_support=20)
    rb = RandomBaseline(min_len=2, max_len=6, min_support=20, seed=seed)
    planted = [P1, P2, P3, PRE]

    for ctx, seq, success, ts, _tp in eps:
        rd.observe_episode(ctx, seq, success, timestamps=ts)
        fb.observe_episode(ctx, seq, success)
        rb.observe_episode(ctx, seq, success)

    routines = rd.discover()
    ours = _match_stats(routines, planted)
    freq = _match_stats(_baseline_candidates_to_routines(fb.discover()), planted)
    rand = _match_stats(_baseline_candidates_to_routines(rb.discover(k=50)), planted)

    # نرخ واقعی هر روتین از حقی زمینی مولد (میانگین p اپیزودهای حاوی آن)
    def true_rate(planted_seq: Tuple[str, ...], key: str) -> float:
        vals = [tp[key] for _c, s, _ok, _t, tp in eps
                if any(tuple(s[i:i + len(planted_seq)]) == planted_seq
                       for i in range(len(s) - len(planted_seq) + 1))]
        return sum(vals) / len(vals) if vals else 0.0

    # اطمینان‌سنجی: روتینِ پوشانندهٔ هر الگو باید نرخ موفقیت نزدیک واقعی بزند
    calib = {}
    for name, seq_ in (("P1", P1), ("P2", P2), ("P3", P3)):
        match = [r for r in routines if _covers(r, seq_)]
        if match:
            est = max(match, key=lambda r: r.occurrences).success_rate
            tr = true_rate(seq_, name)
            calib[name] = {"estimated": est, "true": tr, "abs_error": abs(est - tr)}
        else:
            calib[name] = {"estimated": None, "true": None, "abs_error": 1.0}

    # وابستگی به زمینه: P3 باید در ctxB متمرکز باشد
    p3_routines = [r for r in routines if _covers(r, P3)]
    ctx_share = None
    if p3_routines:
        best = max(p3_routines, key=lambda r: r.occurrences)
        ctx_share = best.contexts.get("ctxB", 0) / best.occurrences if best.occurrences else 0.0

    # آشکارسازی فروپاشی P3
    p3_invalid = any(r.status in ("stale", "invalid") for r in p3_routines)

    # پیش‌درآمد شکست باید به‌عنوان الگوی failure-prone شناخته شود
    pre_fp = any(r.failure_prone for r in routines if _covers(r, PRE))

    # الگوی زمانی
    timed_hit = None
    for t in rd.timed_patterns():
        if t.before == TIMED_BEFORE and t.after == TIMED_AFTER and t.count >= 10:
            timed_hit = {"mean_gap": t.mean_gap, "gap_std": t.gap_std,
                         "count": t.count, "confidence": t.confidence()}
    timed_ok = (timed_hit is not None
                and timed_hit["confidence"] >= CRITERIA["timed_min_confidence"]
                and 1.5 <= timed_hit["mean_gap"] <= 2.5)

    return {
        "seed": seed,
        "ours": ours, "freq": freq, "random": rand,
        "calibration": calib,
        "p3_context_share": ctx_share,
        "p3_invalidation_detected": p3_invalid,
        "prelude_failure_prone_detected": pre_fp,
        "timed": timed_hit, "timed_ok": timed_ok,
    }


def _seed_pass(r: Dict[str, Any]) -> bool:
    c = CRITERIA
    calib_ok = all(v["abs_error"] <= c["calibration_max_abs_error"]
                   for v in r["calibration"].values())
    return (r["ours"]["recall"] >= c["recall_min"]
            and r["ours"]["precision"] >= c["precision_min"]
            and (r["ours"]["precision"] - r["freq"]["precision"]) >= c["freq_precision_gap_min"]
            and calib_ok
            and r["p3_context_share"] >= c["context_share_min"]
            and r["p3_invalidation_detected"]
            and r["prelude_failure_prone_detected"]
            and r["timed_ok"])


def _run_all(log):
    rows = []
    for seed in SEEDS:
        log.info("== seed %s ==", seed)
        rows.append(experiment_e8(seed, log))
    c = CRITERIA
    seeds_pass = sum(1 for r in rows if _seed_pass(r))
    mean_f1 = sum(r["ours"]["f1"] for r in rows) / len(rows)
    mean_prec = sum(r["ours"]["precision"] for r in rows) / len(rows)
    mean_freq_prec = sum(r["freq"]["precision"] for r in rows) / len(rows)
    mean_rand_prec = sum(r["random"]["precision"] for r in rows) / len(rows)
    mean_recall = sum(r["ours"]["recall"] for r in rows) / len(rows)
    invalid_rate = sum(1 for r in rows if r["p3_invalidation_detected"]) / len(rows)
    timed_rate = sum(1 for r in rows if r["timed_ok"]) / len(rows)
    verdict = {
        "seed_pass": seeds_pass, "seed_pass_required": c["min_seeds_passing"],
        "mean_f1": mean_f1, "mean_precision": mean_prec, "mean_recall": mean_recall,
        "mean_freq_baseline_precision": mean_freq_prec,
        "mean_random_baseline_precision": mean_rand_prec,
        "invalidation_rate": invalid_rate, "timed_detection_rate": timed_rate,
        "PASS": seeds_pass >= c["min_seeds_passing"],
    }
    return rows, verdict


def run_experiment(log=None) -> bool:
    log = log or get_logger("tek01.4-routines", log_file=RESULTS_DIR / "run.log")

    def body(res, log):
        rows, verdict = _run_all(log)
        res.measurements = rows
        res.verdict = verdict

    res = run_experiment_shell("tek01_4_routines", CRITERIA["question"], CRITERIA,
                               SEEDS, body, log, RESULTS_DIR)
    v = res.verdict
    log.info("E8 | PASS=%s | F1=%.2f دقت=%.2f فراموشی‌پایه=%.2f تصادفی=%.2f | "
             "فروپاشی=%.0f%% زمانی=%.0f%% | seedهای گذرانده=%d/%d",
             v["PASS"], v["mean_f1"], v["mean_precision"],
             v["mean_freq_baseline_precision"], v["mean_random_baseline_precision"],
             100 * v["invalidation_rate"], 100 * v["timed_detection_rate"],
             v["seed_pass"], v["seed_pass_required"])
    return bool(v["PASS"])


def main() -> int:
    log = get_logger("tek01.4-routines", log_file=RESULTS_DIR / "run.log")
    ok = run_experiment(log)
    log.info("حکم نهایی E8: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
