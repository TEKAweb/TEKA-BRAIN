"""تولید بخش‌های عددی گزارش‌های TEK01.5.1 از JSONهای واقعی results/tek01_5_1/.

بدون هیچ دست‌کاری دستی اعداد: هر جدول مستقیماً از JSON خوانده می‌شود.
اجرا: python scripts/make_tek01_5_1_reports.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results/tek01_5_1"
D = REPO / "docs/tek01.5.1"

ARMS_ORDER = ("legacy", "cognitive_full", "no_wm_guard", "no_assoc_prior",
              "no_fact_guidance", "no_plan_execution", "no_meta_steering",
              "no_routines", "no_planner", "no_consolidation")
ARM_FA = {
    "legacy": "legacy (مرجع بدون سیاست تصمیم)",
    "cognitive_full": "cognitive_full (همهٔ سازوکارها)",
    "no_wm_guard": "بدون نگهبان حافظهٔ کاری",
    "no_assoc_prior": "بدون پیشین تداعی",
    "no_fact_guidance": "بدون راهنمای دانش",
    "no_plan_execution": "بدون اجرای راهبرد برنامه",
    "no_meta_steering": "بدون فرمان فراشنویت",
    "no_routines": "بدون زیرسیستم روتین",
    "no_planner": "بدون برنامه‌ریز",
    "no_consolidation": "بدون تثبیت",
}


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def counts_sum(sel, field):
    counts = {}
    for m in sel:
        for k, v in (m.get(field) or {}).items():
            counts[k] = counts.get(k, 0) + v
    return " ".join("%s=%s" % (k, v) for k, v in sorted(counts.items())) or "—"


def paired_rows(data, metric, ref="legacy"):
    comp = data.get("paired_comparisons", {})
    rows = []
    for arm in ARMS_ORDER:
        if arm == ref:
            continue
        c = comp.get("%s.vs_%s.%s" % (arm, ref, metric))
        if c is not None:
            rows.append((arm, c["mean_delta"], c["std_delta"],
                         c["perm_p_two_sided"], c["cohens_d"], c["n_pairs"]))
    return rows


def mean_table(data, metrics_cols):
    ms = data["measurements"]
    arms = [a for a in ARMS_ORDER
            if any(m["arm"] == a for m in ms)] or sorted({m["arm"] for m in ms})
    head = "| بازو | " + " | ".join(label for _, label, _f in metrics_cols) + " | ترافیک سازوکار |"
    sep = "|---" * (len(metrics_cols) + 2) + "|"
    out = [head, sep]
    for arm in arms:
        sel = [m for m in ms if m["arm"] == arm]
        cells = []
        for key, label, fmt in metrics_cols:
            vals = [m[key] for m in sel if m.get(key) is not None]
            cells.append(fmt(vals) if vals else "—")
        out.append("| %s | %s | %s |" % (ARM_FA.get(arm, arm), " | ".join(cells),
                                         counts_sum(sel, "decision_counts")))
    return out


def deltas_block(data, metric, label, ref="legacy", better="high"):
    rows = paired_rows(data, metric, ref)
    if not rows:
        return []
    out = ["", "**دلتای زوجی per-seed در برابر %s — %s** (p: جایگشت علامت-قلاب "
               "دقیق دوطرفه)" % (ref, label), "",
           "| بازو | Δ میانگین | σ | p | d کوهن | n |", "|---|---|---|---|---|---|"]
    for arm, mean, sd, p, d, n in rows:
        out.append("| %s | %+.4f | %.4f | %.4f | %s | %d |" % (
            ARM_FA.get(arm, arm), mean, sd, p, d, n))
    return out


def median(vals):
    return sorted(vals)[len(vals) // 2]


def fmt_ep90(vals, cap=999):
    v = median(vals)
    return "" if v >= cap else str(v)


def component_section(scenario):
    data = load("component_%s.json" % scenario)
    if data is None:
        return None
    cols = [("train_success_rate", "موفقیت", lambda v: "%.3f" % st.mean(v)),
            ("episodes_to_90", "ep90(میانه)",
             lambda v: fmt_ep90(v, 999)),
            ("mean_steps_per_episode", "طول اپیزود", lambda v: "%.1f" % st.mean(v)),
            ("bumps_per_episode", "برخورد/اپیزود", lambda v: "%.2f" % st.mean(v)),
            ("last50_success", "succ ۵۰آخر", lambda v: "%.3f" % st.mean(v))]
    if scenario == "classic":
        cols.append(("shift_recovery_success", "بازیابی شیفت",
                     lambda v: "%.3f" % st.mean(v)))
    if scenario == "restore":
        cols += [("restore_success_rate", "موفقیت پس از پاک‌شدن Q",
                  lambda v: "%.3f" % st.mean(v)),
                 ("restore_ep90", "ep90 بازیابی",
                  lambda v: fmt_ep90(v, 999))]
    out = mean_table(data, cols)
    metrics = [("train_success_rate", "نرخ موفقیت آموزش")]
    if scenario == "classic":
        metrics += [("mean_steps_per_episode", "طول میانگین اپیزود"),
                    ("bumps_per_episode", "برخورد به‌ازای اپیزود"),
                    ("shift_recovery_success", "بازیابی شیفت")]
    if scenario == "restore":
        metrics += [("restore_success_rate", "موفقیت بازیابی"),
                    ("restore_ep90", "ep90 بازیابی")]
    for metric, label in metrics:
        out += deltas_block(data, metric, label)
    return "\n".join(out)


def labyrinth_section():
    parts = []
    inter = load("interactions.json")
    if inter is not None:
        ms = inter["measurements"]
        arms = list(inter["config"]["arms"])
        parts += ["### فکتوریل تعامل (۱۲۰ اپیزود × ۱۲ بازو × ۸ seed)", "",
                  "| بازو | موفقیت | succ۴۰آخر | طول اپیزود | ترافیک سازوکار |",
                  "|---|---|---|---|---|"]
        for arm in arms:
            sel = [m for m in ms if m["arm"] == arm]
            if not sel:
                continue
            parts.append("| %s | %.3f | %.3f | %.1f | %s |" % (
                arm, st.mean(m["train_success_rate"] for m in sel),
                st.mean(m["last40_success"] for m in sel),
                st.mean(m["mean_steps"] for m in sel),
                counts_sum(sel, "decision_counts")))
        cr = inter.get("conditional_redundancy", {})
        if cr:
            parts += ["", "اثر شرطی حذف نگهبان (حذف-نگهبان منهای کامل): با برنامه "
                          "Δsucc=%s / Δsteps=%s؛ بدون برنامه Δsucc=%s / Δsteps=%s "
                          "— افزونگی معنادار با برنامه-اعتبارسنجی دیده نشد؛ ضررِ "
                          "نگهبان در هر دو شرط هم‌اندازه است (نیاز به بازطراحی دامنه)."
                      % (cr["train_success_rate"]["wm_marginal_with_plan"],
                         cr["mean_steps"]["wm_marginal_with_plan"],
                         cr["train_success_rate"]["wm_marginal_without_plan"],
                         cr["mean_steps"]["wm_marginal_without_plan"])]
    pg = load("plan_gating.json")
    if pg is not None:
        parts += ["", "### بازطراحی دروازهٔ برنامه (۲۰۰ اپیزود × ۸ seed)", "",
                  "| چیدمان | بازو | موفقیت | succ۵۰آخر | ep90(میانه) |",
                  "|---|---|---|---|---|"]
        for k, v in pg["summary"].items():
            layout, arm = k.split(".")
            parts.append("| %s | %s | %.3f | %.3f | %s |" % (
                layout, arm, v["succ_mean"], v["last50_mean"],
                "" if v["ep90_median"] > 200 else str(v["ep90_median"])))
    ws = load("wm_scope.json")
    if ws is not None:
        parts += ["", "### بازطراحی دامنهٔ نگهبان برخورد (۲۰۰ اپیزود × ۸ seed)", "",
                  "| چیدمان | بازو | موفقیت | succ۵۰آخر | ep90(میانه) |",
                  "|---|---|---|---|---|"]
        for k, v in ws["summary"].items():
            layout, arm = k.split(".")
            parts.append("| %s | %s | %.3f | %.3f | %s |" % (
                layout, arm, v["succ_mean"], v["last50_mean"],
                "" if v["ep90_median"] > 200 else str(v["ep90_median"])))
    return "\n".join(parts) if parts else None


def main() -> int:
    comp_doc = (D / "COMPONENT_EXPERIMENTS.md").read_text(encoding="utf-8")
    classic = component_section("classic")
    if classic:
        comp_doc = comp_doc.replace("<!-- RESULTS_CLASSIC -->", classic)
    restore = component_section("restore")
    if restore:
        comp_doc = comp_doc.replace("<!-- RESULTS_RESTORE -->", restore)
    lab = labyrinth_section()
    if lab:
        comp_doc = comp_doc.replace("<!-- RESULTS_LABYRINTH -->", lab)
    (D / "COMPONENT_EXPERIMENTS.md").write_text(comp_doc, encoding="utf-8")
    print("COMPONENT_EXPERIMENTS.md updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
