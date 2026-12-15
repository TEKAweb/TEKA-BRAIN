"""زیرساخت مشترک آزمایش‌های TEK01.3 (فاز ۶).

اصول علمی اجرا شده در این زیرساخت:
- چند seed مستقل (هیچ نتیجه‌ای بر پایهٔ یک اجرای واحد اعلام نمی‌شود)
- معیارهای قضاوت «پیش از اجرا» در هر آزمایش ثبت و در خروجی بازتاب داده می‌شوند
- جداسازی دادهٔ آموزش/ارزیابی (runner.py) و جریان‌های RNG مستقل
- خروجی خام کامل (JSON) + خلاصهٔ آماری + حکم PASS/FAIL خودکار
- اندازه‌گیری RAM اوج و CPU برای هر آزمایش
"""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from teka_brain.learning.rl.metrics import cohens_d, welch_t, mann_whitney_u, wilson_ci
from teka_brain.logging_utils import get_logger

REPO_ROOT = Path(__file__).resolve().parents[2]


def peak_ram_mb() -> float:
    """اوج RAM مصرفی فرآیند (MB).

    ترمیم TD-03 (ممیزی TEK01.5): ru_maxrss روی لینوکس/macOS کیلوبایت و روی
    ویندوز «بایت» است؛ تقسیم بی‌شرط قبلی همهٔ اعداد ویندوز را ۱۰۲۴ برابر
    بزرگ‌تر گزارش می‌کرد (پلتفرم هدف پروژه ویندوز است).
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "win32":
        return peak / (1024.0 * 1024.0)      # ویندوز: بایت
    return peak / 1024.0                     # لینوکس/macOS: کیلوبایت


def environment_fingerprint() -> Dict[str, Any]:
    """اثرانگشت کامل محیط اجرا (ترمیم TD-09 - ممیزی TEK01.5).

    نسخه‌های قبلی فقط Python و platform.platform() را ثبت می‌کردند؛ ریشهٔ
    حساسیت E12 (پابان OpenBLAS DYNAMIC_ARCH) قابل‌ردیابی نبود. از این تابع
    در خروجی‌های جدید TEK01.5 استفاده می‌شود؛ JSONهای میراث دست‌نخورده می‌مانند.
    """
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu_model = platform.processor() or "<unknown>"
    blas = "unknown"
    try:
        deps = None
        if hasattr(np.__config__, "show"):            # numpy 2.x
            deps = np.__config__.show(mode="dicts").get("Build Dependencies", {})
        elif hasattr(np, "show_config"):
            deps = np.show_config(mode="dicts").get("Build Dependencies", {})
        if deps:
            blas = str(deps.get("blas", {}).get("name", "unknown"))
    except Exception:  # noqa: BLE001
        blas = "unknown"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "blas": blas,
        "cpu_model": cpu_model,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "<unset=random>"),
    }


def cpu_seconds() -> float:
    return float(time.process_time())


@dataclass
class ExperimentResult:
    """خروجی ساخت‌یافتهٔ آزمایش."""

    name: str
    question: str
    criteria: Dict[str, Any]
    seeds: List[int]
    measurements: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    verdict: Dict[str, Any] = field(default_factory=dict)
    resources: Dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    duration_sec: float = 0.0

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{self.name}_results.json"
        p.write_text(json.dumps({
            "name": self.name, "question": self.question,
            "criteria": self.criteria, "seeds": self.seeds,
            "measurements": self.measurements, "summary": self.summary,
            "verdict": self.verdict, "resources": self.resources,
            "started_at": self.started_at, "duration_sec": round(self.duration_sec, 2),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
            },
        }, ensure_ascii=False, indent=2), "utf-8")
        return p


def compare_groups(a: List[float], b: List[float]) -> Dict[str, float]:
    """خلاصهٔ آماری مقایسهٔ دو گروه مستقل: Welch t، Mann-Whitney U، Cohen's d."""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    t, p, df = welch_t(a, b)
    u, u_p = mann_whitney_u(a, b)
    return {
        "mean_a": float(a_arr.mean()), "mean_b": float(b_arr.mean()),
        "std_a": float(a_arr.std(ddof=1)) if a_arr.size > 1 else 0.0,
        "std_b": float(b_arr.std(ddof=1)) if b_arr.size > 1 else 0.0,
        "n_a": a_arr.size, "n_b": b_arr.size,
        "welch_t": t, "welch_p": p, "welch_df": df,
        "mann_whitney_u": u, "mann_whitney_p": u_p,
        "cohens_d": cohens_d(a, b),
        "ci_a": None,  # جای نسبت‌ها نیست؛ خروجی قبلی نیز None بود (عبارت مرده حذف شد)
    }


def episodes_to_threshold(eval_points: List[int], success_rates: List[float],
                          threshold: float = 0.9) -> Optional[int]:
    """نخستین نقطهٔ ارزیابی که نرخ موفقیت به آستانه رسید (معیار سرعت یادگیری S4)."""
    for ep, sr in zip(eval_points, success_rates):
        if sr >= threshold:
            return ep
    return None


def run_experiment_shell(name: str, question: str, criteria: Dict[str, Any],
                         seeds: List[int], body: Callable[[ExperimentResult, Any], None],
                         log, out_dir: Path) -> ExperimentResult:
    """پوستهٔ استاندارد اجرای آزمایش: زمان‌بندی، منابع، ذخیرهٔ خام."""
    res = ExperimentResult(name=name, question=question, criteria=criteria, seeds=seeds)
    res.started_at = time.time()
    cpu0, ram_before = cpu_seconds(), peak_ram_mb()
    try:
        body(res, log)
    finally:
        res.duration_sec = time.time() - res.started_at
        res.resources = {
            "peak_ram_mb": round(peak_ram_mb(), 1),
            "cpu_sec": round(cpu_seconds() - cpu0, 2),
            "wall_sec": round(res.duration_sec, 2),
        }
        saved = res.save(out_dir)
        log.info("نتایج خام در %s ذخیره شد | RAM اوج: %.1f MB | CPU: %.1f s",
                 saved, res.resources["peak_ram_mb"], res.resources["cpu_sec"])
    return res
