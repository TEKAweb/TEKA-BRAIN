"""تولید نمودارهای مقایسهٔ TEK01.4 از نتایج خام آزمایش‌ها.

خروجی‌ها (results/tek01_4/figures/):
- fig_e8_routines.png        : دقت/فراخوانی کشف روتین در برابر دو خط پایه
- fig_e9_active_list.png     : تسریع Q(λ) فهرست-فعال در دو رژیم + آموزش کامل
- fig_e10_transfer.png       : میانهٔ اپیزود-تا-معیار چهار بازو + تعمیم goalflip
- fig_e11_evaluation.png     : هفت سنجهٔ ارزیابی شناختی
اجرا: python3 scripts/render_tek01_4_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RESULTS = REPO / "results" / "tek01_4"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def _fa(text: str) -> str:
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


def _setup_font():
    import matplotlib
    matplotlib.use("Agg")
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


def fig_e8(families):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = families
    plt.rcParams["axes.unicode_minus"] = False
    d = _load("tek01_4_routines")
    m = d["measurements"]
    ours_p = [x["ours"]["precision"] for x in m]
    ours_r = [x["ours"]["recall"] for x in m]
    freq_p = [x["freq"]["precision"] for x in m]
    freq_r = [x["freq"]["recall"] for x in m]
    rand_p = [x["random"]["precision"] for x in m]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax = axes[0]
    xs = np.arange(len(m))
    ax.bar(xs - 0.22, ours_p, 0.24, label=_fa("کشف‌گر روتین"), color="#2a6f97")
    ax.bar(xs, freq_p, 0.24, label=_fa("پایهٔ فراوانی"), color="#e09f3e")
    ax.bar(xs + 0.22, rand_p, 0.24, label=_fa("پایهٔ تصادفی"), color="#9e9a99")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("seed"))
    ax.set_title(_fa("دقت کشف (E8)"))
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(xs - 0.22, ours_r, 0.24, color="#2a6f97")
    ax.bar(xs, freq_r, 0.24, color="#e09f3e")
    ax.axhline(0.75, color="#c1121f", ls="--", lw=1,
               label=_fa("حداقل معیار ۰٫۷۵"))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("seed"))
    ax.set_title(_fa("فراخوانی کشف (E8)"))
    ax.legend(fontsize=8)
    fig.suptitle(_fa("E8 - کشف روتین: دقت و فراخوانی به‌ازای هر seed"))
    fig.savefig(FIGS / "fig_e8_routines.png", dpi=140)
    plt.close(fig)


def fig_e9(families):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = families
    plt.rcParams["axes.unicode_minus"] = False
    d = _load("tek01_4_active_list")
    b = d["measurements"]["B"]
    c = d["measurements"]["C"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax = axes[0]
    grids = [f"{r['grid']} lam={r['lam']}" for r in b]
    xs = np.arange(len(b))
    ax.bar(xs - 0.2, [r["speedup_trunc_heavy"] for r in b], 0.4,
           color="#2a6f97", label=_fa("رژیم قطع-سنگین (اکتشافی)"))
    ax.bar(xs + 0.2, [r["speedup_greedy_heavy"] for r in b], 0.4,
           color="#e09f3e", label=_fa("رژیم trace متراکم (حریصانه)"))
    ax.axhline(1.0, color="#555", lw=1, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([_fa(g) for g in grids], rotation=55, ha="right", fontsize=7)
    ax.set_ylabel(_fa("نسبت زمان مرجع/فعال"))
    ax.set_title(_fa("تسریع learn() (E9) - بالای خط یعنی فهرست-فعال سریع‌تر"))
    ax.legend(fontsize=8)
    ax = axes[1]
    seeds = [r["seed"] for r in c]
    ax.bar(np.arange(len(c)) - 0.2, [r["t_ref_sec"] for r in c], 0.4,
           color="#9e9a99", label=_fa("مرجع ماتریسی"))
    ax.bar(np.arange(len(c)) + 0.2, [r["t_active_sec"] for r in c], 0.4,
           color="#2a6f97", label=_fa("فهرست-فعال"))
    ax.set_xticks(np.arange(len(c)))
    ax.set_xticklabels([str(s) for s in seeds], fontsize=8)
    ax.set_ylabel(_fa("ثانیه (۱۲۰ اپیزود)"))
    ax.set_title(_fa("آموزش کامل: زمان دیواری (E9-C)"))
    ax.legend(fontsize=8)
    fig.suptitle(_fa("E9 - Q(λ) فهرست-فعال: هم‌ارزی bit-exact + تسریع اندازه‌گیری‌شده"))
    fig.savefig(FIGS / "fig_e9_active_list.png", dpi=140)
    plt.close(fig)


def fig_e10(families):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = families
    plt.rcParams["axes.unicode_minus"] = False
    d = _load("tek01_4_transfer")
    m = d["measurements"]
    arms = ["scratch", "q_only", "episodic", "semantic_procedural"]
    labels = [_fa("از صفر"), _fa("Q بدون حافظه"), _fa("اپیزودیک"), _fa("معنایی+رویه‌ای")]
    e2t = {a: [r[a]["episodes_to_90"] if r[a]["episodes_to_90"] is not None else 250
               for r in m] for a in arms}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax = axes[0]
    med = [float(np.median(e2t[a])) for a in arms]
    colors = ["#9e9a99", "#e09f3e", "#2a6f97", "#5f0f40"]
    bars = ax.bar(labels, med, color=colors)
    ax.set_ylabel(_fa("اپیزود تا نرخ موفقیت ۹۰٪ (میانه)"))
    ax.set_title(_fa("E10 - سرعت بازآموزی در محیط مرتبط (shifted)"))
    for b, v in zip(bars, med):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, str(int(v)),
                ha="center", fontsize=9)
    ax = axes[1]
    per_seed_succ = {a: [r[a]["final_success"] for r in m] for a in arms}
    xs = np.arange(len(m))
    for i, a in enumerate(arms):
        ax.bar(xs + (i - 1.5) * 0.2, per_seed_succ[a], 0.2, color=colors[i],
               label=labels[i])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("seed"))
    ax.set_ylabel(_fa("نرخ موفقیت نهایی ارزیابی"))
    ax.set_title(_fa("E10 - موفقیت نهایی هر بازو"))
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle(_fa("E10 - انتقال یادگیری: هر چهار بازو بودجهٔ آموزش یکسان دارند"))
    fig.savefig(FIGS / "fig_e10_transfer.png", dpi=140)
    plt.close(fig)


def fig_e11(families):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = families
    plt.rcParams["axes.unicode_minus"] = False
    d = _load("tek01_4_evaluation")
    m = d["measurements"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
    ax = axes[0]
    gens = ["on_distribution", "shifted", "mirror", "open", "goalflip"]
    glabels = [_fa("درون‌توزیع"), _fa("shifted"), _fa("mirror"), _fa("open"),
               _fa("goalflip")]
    means = [float(np.mean([r["G_generalization"][g] for r in m])) for g in gens]
    ax.bar(glabels, means, color=["#2a6f97", "#e09f3e", "#e09f3e", "#e09f3e", "#c1121f"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(_fa("نرخ موفقیت حریصانه"))
    ax.set_title(_fa("G - تعمیم به واریانت‌های دیده‌نشده"))
    ax.tick_params(axis="x", labelsize=8)
    ax = axes[1]
    # منحنی نگهداشت (میانهٔ نرخ‌ها بین seedها)
    cps = m[0]["R_retention"]["checkpoints"]
    mid = [float(np.median([r["R_retention"]["success_rates"][i] for r in m]))
           for i in range(len(cps))]
    ax.plot(cps, mid, "o-", color="#2a6f97")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(_fa("اپیزودهای خفته (بدون یادگیری)"))
    ax.set_ylabel(_fa("نرخ موفقیت"))
    ax.set_title(_fa("R - نگهداشت سیاست"))
    ax = axes[2]
    # جدول کالیبراسیون: میانگین پیش‌بینی در برابر نتیجه در هر صندوق (میانگین بین seedها)
    by_bin: dict = {}
    for r in m:
        for row in r["CC_calibration"]["calibration_table"]:
            by_bin.setdefault(row["bin"], []).append((row["mean_pred"], row["mean_outcome"]))
    bins = sorted(by_bin.keys())
    preds = [float(np.mean([p for p, _ in by_bin[b]])) for b in bins]
    outs = [float(np.mean([o for _, o in by_bin[b]])) for b in bins]
    xs = np.arange(len(bins))
    ax.bar(xs - 0.2, preds, 0.4, color="#e09f3e", label=_fa("اطمینان پیش‌بینی"))
    ax.bar(xs + 0.2, outs, 0.4, color="#2a6f97", label=_fa("نرخ واقعی موفقیت"))
    ax.set_xticks(xs)
    ax.set_xticklabels([_fa(b) for b in bins], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title(_fa("CC - کالیبراسیون اطمینان (Brier=%.2f)" %
                     float(np.mean([r["CC_calibration"]["brier"] for r in m]))))
    ax.legend(fontsize=8)
    fig.suptitle(_fa("E11 - ارزیابی شناختی هفت‌مؤلفه (انتقال دانش از E10، مقاومت و تصحیح در متن گزارش)"))
    fig.savefig(FIGS / "fig_e11_evaluation.png", dpi=140)
    plt.close(fig)


def main() -> int:
    families = _setup_font()
    fig_e8(families)
    print("fig_e8 ok")
    fig_e9(families)
    print("fig_e9 ok")
    fig_e10(families)
    print("fig_e10 ok")
    fig_e11(families)
    print("fig_e11 ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
