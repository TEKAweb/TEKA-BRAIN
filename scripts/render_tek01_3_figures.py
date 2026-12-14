"""تولید نمودارهای مقایسهٔ TEK01.3 از نتایج خام آزمایش‌ها.

خروجی‌ها (results/tek01_3/figures/):
- fig_e1_relearning.png     : اپیزود تا آستانه، cold در برابر warm (E1)
- fig_e2_e3_retrieval.png   : دقت بازیابی تداعی/tag و نشانهٔ ناقص/دقیق (E2+E3)
- fig_e5_replay_curves.png  : منحنی موفقیت بازپخش در برابر خط پایه (E5)
- fig_e5_e6_benchmarks.png  : خلاصهٔ بنچمارک E5 و E6
- fig_e4_consolidation.png  : دقت/فراخوانی/تناقض تثبیت (E4)
- fig_resources.png         : RAM اوج و CPU (منابع)
اجرا: python3 scripts/render_tek01_3_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RESULTS = REPO / "results" / "tek01_3"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def _fa(text: str) -> str:
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


def _setup_font():
    import matplotlib.font_manager as fm
    font = REPO / "assets" / "fonts" / "Vazirmatn-Regular.ttf"
    bold = REPO / "assets" / "fonts" / "Vazirmatn-Bold.ttf"
    if font.exists():
        fm.fontManager.addfont(str(font))
    if bold.exists():
        fm.fontManager.addfont(str(bold))
    fm.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ["Vazirmatn", "DejaVu Sans"]


def _load(name):
    return json.loads((RESULTS / f"{name}_results.json").read_text("utf-8"))


def _save(fig, name, log):
    fig.savefig(FIGS / name, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    log.info("شکل ذخیره شد: %s", name)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from teka_brain.logging_utils import get_logger

    log = get_logger("figures")
    plt.rcParams["font.family"] = _setup_font()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150

    BLUE, LIGHT, GRAY, ORANGE, GREEN = "#2d7ab3", "#4da8da", "#9aa5b1", "#d9822b", "#3e7a4f"

    # ---------- E1: یادگیری مجدد ----------
    m = _load("tek01_3_memory")
    e1 = m["measurements"]["E1"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    ax = axes[0]
    seeds = [r["seed"] for r in e1]
    cold = [r["cold_episodes_to_90"] or 300 for r in e1]
    warm = [r["warm_episodes_to_90"] or 300 for r in e1]
    x = np.arange(len(seeds))
    ax.bar(x - 0.2, cold, 0.38, color=GRAY, label=_fa("بدون حافظه (cold)"))
    ax.bar(x + 0.2, warm, 0.38, color=BLUE, label=_fa("با حافظهٔ پایدار (warm)"))
    ax.set_xticks(x, [str(s) for s in seeds], fontsize=9)
    ax.set_xlabel(_fa("seed"))
    ax.set_ylabel(_fa("اپیزود تا نرخ موفقیت ۹۰٪"))
    ax.set_title(_fa("E1: یادگیری مجدد با مهارت ذخیره‌شده"), fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.15, axis="y")
    ax = axes[1]
    ratios = [r["warm_ratio_of_cold"] for r in e1 if r["warm_ratio_of_cold"]]
    ax.bar([0], [float(np.mean(ratios))], 0.4, color=BLUE)
    ax.axhline(1.0, color=GRAY, lw=1.2, ls="--")
    ax.text(0.15, 1.02, _fa("بدون حافظه (مرجع)"), fontsize=9, color="#5a7a96")
    ax.text(0, float(np.mean(ratios)) + 0.04, f"{np.mean(ratios):.2f}",
            ha="center", fontsize=11, color="#1e3a5f")
    ax.set_xticks([0], [_fa("نسبت میانگین")], fontsize=10)
    ax.set_ylim(0, 1.25)
    ax.set_title(_fa("نسبت اپیزودهای warm به cold (کمتر = بهتر)"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    _save(fig, "fig_e1_relearning.png", log)

    # ---------- E2 + E3: بازیابی ----------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    ax = axes[0]
    e2 = m["measurements"]["E2"]
    tag_p = [r["tag_precision_at_5"] for r in e2]
    assoc_p = [r["assoc_precision_at_5"] for r in e2]
    seeds = [r["seed"] for r in e2]
    x = np.arange(len(seeds))
    ax.bar(x - 0.2, tag_p, 0.38, color=GRAY, label=_fa("بازیابی tag-محور"))
    ax.bar(x + 0.2, assoc_p, 0.38, color=GREEN, label=_fa("موتور تداعی"))
    ax.set_xticks(x, [str(s) for s in seeds], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("seed"))
    ax.set_ylabel(_fa("دقت@۵"))
    ax.set_title(_fa("E2: بازیابی تجربه‌های مرتبط"), fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.15, axis="y")
    ax = axes[1]
    e3 = m["measurements"]["E3"]
    exact = [r["exact_top1"] for r in e3]
    partial = [r["partial_top1"] for r in e3]
    seeds = [str(r["seed"]) for r in e3]
    x = np.arange(len(seeds))
    ax.bar(x - 0.2, exact, 0.38, color=GRAY, label=_fa("تک‌شاخص (معمولی)"))
    ax.bar(x + 0.2, partial, 0.38, color=ORANGE, label=_fa("نشانهٔ ناقص چندمیدانی"))
    ax.set_xticks(x, seeds, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("seed"))
    ax.set_ylabel(_fa("دقت top-1"))
    ax.set_title(_fa("E3: بازیابی با نشانهٔ ناقص"), fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.15, axis="y")
    _save(fig, "fig_e2_e3_retrieval.png", log)

    # ---------- E4: تثبیت ----------
    e4 = m["measurements"]["E4"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    metrics = [_fa("دقت"), _fa("فراخوانی"), _fa("تشخیص تناقض")]
    vals = [np.mean([r["fact_precision"] for r in e4]),
            np.mean([r["fact_recall"] for r in e4]),
            np.mean([r["contradiction_accuracy"] for r in e4])]
    bars = ax.bar(metrics, vals, 0.5, color=[BLUE, LIGHT, GREEN])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", fontsize=10, color="#1e3a5f")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(_fa("نسبت"))
    ax.set_title(_fa("E4: تثبیت اپیزودیک→معنایی (۵ seed، نشت بیرونی = صفر)"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    _save(fig, "fig_e4_consolidation.png", log)

    # ---------- E5: بازپخش ----------
    r5 = _load("tek01_3_replay")
    base, rep = r5["measurements"]["baseline"], r5["measurements"]["replay"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    ax = axes[0]
    seeds = [str(r["seed"]) for r in base]
    b_eps = [r["episodes_to_90"] or 700 for r in base]
    r_eps = [r["episodes_to_90"] or 700 for r in rep]
    x = np.arange(len(seeds))
    ax.bar(x - 0.2, b_eps, 0.38, color=GRAY, label=_fa("بدون بازپخش"))
    ax.bar(x + 0.2, r_eps, 0.38, color=ORANGE, label=_fa("بازپخش اولویت‌دار"))
    ax.set_xticks(x, seeds, fontsize=8, rotation=45)
    ax.set_ylabel(_fa("اپیزود تا نرخ موفقیت ۹۰٪"))
    ax.set_title(_fa("E5: سرعت رسیدن به آستانه (محیط لغزش ۱۵٪)"), fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    ax.grid(alpha=0.15, axis="y")
    ax = axes[1]
    b_auc, r_auc = r5["verdict"]["mean_auc_baseline"], r5["verdict"]["mean_auc_replay"]
    bars = ax.bar([0, 1], [b_auc, r_auc], 0.45, color=[GRAY, ORANGE])
    for b, v in zip(bars, [b_auc, r_auc]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks([0, 1], [_fa("بدون بازپخش"), _fa("بازپخش اولویت‌دار")], fontsize=10)
    ax.set_ylabel(_fa("AUC نرخ موفقیت ارزیابی (۳۰۰ اپیزود)"))
    ax.set_title(_fa(f"E5: کارایی نمونه - p = {r5['verdict']['stats_auc']['welch_p']:.2e}"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    ax.set_ylim(0, 1.0)
    _save(fig, "fig_e5_replay.png", log)

    # ---------- E6: فراموشی ----------
    r6 = _load("tek01_3_forgetting")
    rows = r6["measurements"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)
    cats = [_fa("آیتم‌های مهم"), _fa("آیتم‌های مفید")]
    adaptive = [np.mean([r["adaptive_important_retention"] for r in rows]),
                np.mean([r["adaptive_useful_retention"] for r in rows])]
    fixed = [np.mean([r["fixed_important_retention"] for r in rows]),
             np.mean([r["fixed_useful_retention"] for r in rows])]
    x = np.arange(2)
    ax.bar(x - 0.2, fixed, 0.38, color=GRAY, label=_fa("فراموشی ثابت (قدیمی‌ترین)"))
    ax.bar(x + 0.2, adaptive, 0.38, color=GREEN, label=_fa("فراموشی سازگار"))
    for i, (f, a) in enumerate(zip(fixed, adaptive)):
        ax.text(i - 0.2, f + 0.02, f"{f:.2f}", ha="center", fontsize=10)
        ax.text(i + 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=10)
    ax.set_xticks(x, cats, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(_fa("نرخ نگهداشت"))
    ax.set_title(_fa("E6: نگهداشت پس از کاهش به بودجهٔ ۱۰۰ (از ۳۰۰)"), fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(alpha=0.15, axis="y")
    _save(fig, "fig_e6_forgetting.png", log)

    # ---------- E7 + منابع ----------
    r7 = _load("tek01_3_hybrid")
    res = json.loads((RESULTS / "resources.json").read_text("utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    ax = axes[0]
    rows = r7["measurements"]
    labels = [_fa("Q آفلاین = Q با\nadapter شکست‌خورده"),
              _fa("Q آفلاین = Q پیوندی")]
    vals = [100 * np.mean([1.0 if r["offline_vs_failed_q_identical"] else 0.0 for r in rows]),
            100 * np.mean([1.0 if r["offline_vs_hybrid_q_identical"] else 0.0 for r in rows])]
    bars = ax.bar(labels, vals, 0.5, color=[BLUE, LIGHT])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel(_fa("تطابق دقیق جدول Q (٪ از seedها)"))
    ax.set_title(_fa("E7: بی‌اثری لایهٔ خارجی بر یادگیری هسته"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    ax = axes[1]
    v = res["verdict"]
    bars = ax.bar([_fa("RAM اوج (MB)"), _fa("CPU (ثانیه)")],
                  [v["peak_ram_mb"], v["cpu_sec"]], 0.45, color=[GREEN, LIGHT])
    for b, val, lim in zip(bars, [v["peak_ram_mb"], v["cpu_sec"]], [150, 60]):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.02, f"{val:.1f}", ha="center", fontsize=10)
        ax.axhline(lim, color="#d9822b" if lim == 150 else "#c97676", lw=1, ls="--", alpha=0.7)
    ax.text(1.42, 150, _fa("حد ۱۵۰MB"), fontsize=8, color="#d9822b", ha="right")
    ax.text(1.42, 60, _fa("حد ۶۰s"), fontsize=8, color="#c97676", ha="right")
    ax.set_ylim(0, 170)
    ax.set_title(_fa("منابع بار کاری استاندارد (۲۰۰ اپیزود + کل حافظه)"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    _save(fig, "fig_e7_resources.png", log)

    log.info("همهٔ نمودارها در %s", FIGS)


if __name__ == "__main__":
    main()
