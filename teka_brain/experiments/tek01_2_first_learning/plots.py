"""تولید شکل‌های آزمایش TEK01.2 - منحنی یادگیری، نقشه سیاست، مقایسه نهایی.

فارسی‌سازی متن‌ها:
- matplotlib چیدمان حروف عربی/فارسی را به‌صورت بومی انجام نمی‌دهد؛ متن باید
  با arabic_reshaper شکل‌گیری (shaping) و سپس با python-bidi وارونه شود.
- قلم Vazirmatn از assets/fonts پروژه خوانده می‌شود (آفلاین، بدون CDN).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import teka_brain.experiments.tek01_2_first_learning as _exp

REPO_ROOT = Path(_exp.__file__).resolve().parents[3]
FONT_DIR = REPO_ROOT / "assets" / "fonts"


def _fa(text: str) -> str:
    """شکل‌گیری و bidi متن فارسی برای matplotlib."""
    import arabic_reshaper
    from bidi.algorithm import get_display

    return get_display(arabic_reshaper.reshape(text))


def _setup_font():
    """ثبت قلم Vazirmatn در matplotlib (در نبود آن، DejaVu استفاده می‌شود)."""
    import matplotlib.font_manager as fm

    font_path = FONT_DIR / "Vazirmatn-Regular.ttf"
    if font_path.exists():
        fm.fontManager.addfont(str(font_path))
        bold = FONT_DIR / "Vazirmatn-Bold.ttf"
        if bold.exists():
            fm.fontManager.addfont(str(bold))
        fm.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        return ["Vazirmatn", "DejaVu Sans"]
    return ["DejaVu Sans"]


def render_figures(results: dict, out_dir: Path, log) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    family = _setup_font()
    plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150

    palette = {"q_learning": "#2d7ab3", "q_lambda": "#4da8da", "random": "#9aa5b1"}
    agents = results["agents"]
    opt_len = results["optimal_path_length"]

    # ---------- شکل ۱: منحنی یادگیری ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    all_eval_returns = [v for n in agents for v in agents[n]["eval_curve"]["mean_returns"]]
    ymin = min(min(all_eval_returns) - 0.6, -1.0)
    ax = axes[0]
    for name, label in [("q_learning", "Q-learning"), ("q_lambda", "Q(λ) واتکینز"), ("random", "خط پایه تصادفی")]:
        curve = agents[name]["eval_curve"]
        ax.plot(curve["episodes"], curve["mean_returns"],
                color=palette[name], lw=2.0,
                marker="o" if name != "random" else None, ms=3.5, label=_fa(label))
    ax.axhline(0, color="#c0d0e2", lw=1, ls="--")
    ax.set_title(_fa("میانگین بازده ارزیابی در طول آموزش (سیاست حریصانه)"), fontsize=11)
    ax.set_xlabel(_fa("اپیزود آموزشی"))
    ax.set_ylabel(_fa("بازده اپیزود"))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.15)
    ax.set_ylim(ymin, 1.1)

    ax = axes[1]
    for name, label in [("q_learning", "Q-learning"), ("q_lambda", "Q(λ) واتکینز"), ("random", "خط پایه تصادفی")]:
        curve = agents[name]["eval_curve"]
        ax.plot(curve["episodes"], [100 * s for s in curve["success_rates"]],
                color=palette[name], lw=2.0,
                marker="o" if name != "random" else None, ms=3.5, label=_fa(label))
    ax.set_title(_fa("نرخ موفقیت ارزیابی در طول آموزش"), fontsize=11)
    ax.set_xlabel(_fa("اپیزود آموزشی"))
    ax.set_ylabel(_fa("نرخ موفقیت (٪)"))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.15)
    ax.set_ylim(-3, 103)
    fig.savefig(out_dir / "fig_learning_curves.png", facecolor="white")
    plt.close(fig)
    log.info("شکل ۱ ذخیره شد: fig_learning_curves.png")

    # ---------- شکل ۲: نقشه محیط + مسیر سیاست آموخته‌شده ----------
    cfg = results["config"]["grid"]
    rows, cols = cfg["rows"], cfg["cols"]
    from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig

    env = GridWorld(GridWorldConfig(rows=rows, cols=cols), seed=0)
    Q = np.asarray(agents["q_learning"]["Q"])
    path = env.greedy_shortest_path(Q)
    path_set = {p for p in path}

    fig, ax = plt.subplots(figsize=(5.4, 5.4), constrained_layout=True)
    for r in range(rows):
        for c in range(cols):
            rc = (r, c)
            if rc in env.walls:
                color, hatch = "#5a7a96", None
            elif rc == env.goal:
                color, hatch = "#f0f8e8", None
            elif rc == env.start:
                color, hatch = "#e8f0f8", None
            elif rc in path_set:
                color, hatch = "#dcecf8", None
            else:
                color, hatch = "white", None
            ax.add_patch(plt.Rectangle((c, rows - 1 - r), 1, 1, facecolor=color,
                                       edgecolor="#c0d0e2", lw=1.2))
    # فلش سیاست حریصانه در هر حالت غیردیواری
    from teka_brain.learning.rl.gridworld import ACTION_DELTAS

    for s in range(rows * cols):
        if env.state_is_wall(s):
            continue
        r, c = env._to_rc(s)
        if (r, c) == env.goal or (r, c) in path_set:
            continue
        dr, dc = ACTION_DELTAS[int(np.argmax(Q[s]))]
        ax.annotate("", xy=(c + 0.5 + 0.32 * dc, rows - 1 - r + 0.5 + 0.32 * dr),
                    xytext=(c + 0.5 - 0.32 * dc, rows - 1 - r + 0.5 - 0.32 * dr),
                    arrowprops=dict(arrowstyle="->", color="#9aa5b1", lw=1.1))
    sr, sc = env.start
    gr, gc = env.goal
    ax.text(sc + 0.5, rows - 1 - sr + 0.5, _fa("شروع"), ha="center", va="center", fontsize=10, color="#1e3a5f")
    ax.text(gc + 0.5, rows - 1 - gr + 0.5, _fa("هدف"), ha="center", va="center", fontsize=10, color="#2d4a3e")
    ax.set_title(_fa(f"نقشه محیط و مسیر سیاست آموخته‌شده (مسیر بهینه = {opt_len} گام)"), fontsize=11)
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out_dir / "fig_policy_map.png", facecolor="white")
    plt.close(fig)
    log.info("شکل ۲ ذخیره شد: fig_policy_map.png")

    # ---------- شکل ۳: مقایسه ارزیابی نهایی ----------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    names = ["random", "q_learning", "q_lambda"]
    labels = [_fa("خط پایه تصادفی"), _fa("Q-learning"), _fa("Q(λ) واتکینز")]
    colors = [palette[n] for n in names]
    means = [agents[n]["final"]["mean_return"] for n in names]
    stds = [agents[n]["final"]["std_return"] for n in names]
    ax = axes[0]
    ax.bar(range(3), means, yerr=stds, color=colors, width=0.6, capsize=5,
           error_kw=dict(ecolor="#5a7a96", lw=1.2))
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.axhline(0, color="#c0d0e2", lw=1)
    ax.set_title(_fa("بازده میانگین ارزیابی نهایی (± انحراف معیار)"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    ax.set_ylim(min(means) - 1.2, max(max(means) * 1.18, 1.2))

    ax = axes[1]
    rates = [100 * agents[n]["final"]["success_rate"] for n in names]
    ax.bar(range(3), rates, color=colors, width=0.6)
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.set_title(_fa("نرخ موفقیت ارزیابی نهایی (٪)"), fontsize=11)
    ax.grid(alpha=0.15, axis="y")
    ax.set_ylim(0, 110)
    for i, v in enumerate(rates):
        ax.text(i, v + 3, f"{v:.0f}%", ha="center", fontsize=10)
    fig.savefig(out_dir / "fig_final_comparison.png", facecolor="white")
    plt.close(fig)
    log.info("شکل ۳ ذخیره شد: fig_final_comparison.png")
