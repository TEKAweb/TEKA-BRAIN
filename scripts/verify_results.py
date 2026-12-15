"""ابزار راستی‌آزمایی مستقل نتایج ثبت‌شده — TEK01.4.1.

مقایسهٔ خروجی تازهٔ آزمایش‌ها با پایگاه ثبت‌شده در git HEAD، با حذف
کلاس‌های میدانِ «فرّار» که ذاتاً بین اجراها متغیرند:

- *_sec / duration_sec / wall_sec / cpu_sec  → زمان‌سنجی دیوار/CPU
- speedup*                                   → نسبت‌های مشتق از زمان‌سنجی
- *_bytes / db_size_kb                       → حجم فایل‌ها (وابسته به FS)
- started_at / timestamp / generated_at / run_at → مهرهای زمانی
- resources / peak_ram_mb                    → منابع لحظه‌ای اجرا

هشدار: اجرای آزمایش‌ها نتایج درختی results/ را بازنویسی می‌کند؛ پس از
ابراه، با `git checkout -- results/` بازگردانید. پایگاه مقایسه از git HEAD
خوانده می‌شود (مصون از بازنویسی).

اجرا:
    python scripts/verify_results.py <experiment-name> [more names...]
    python scripts/verify_results.py --no-run   # فقط مقایسهٔ وضعیت فعلی
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VOLATILE = {"started_at", "duration_sec", "resources", "cpu_sec", "peak_ram_mb",
            "db_size_kb", "wall_sec", "timestamp", "generated_at", "run_at"}
VOLATILE_RE = re.compile(r"(_sec$|_bytes$|_ms$|speedup)")  # +_ms: ممیزی TEK01.5 — فیلدهای زمانی مرحله باعث DIFFERS کاذب می‌شدند


def prune(obj):
    if isinstance(obj, dict):
        return {k: prune(v) for k, v in obj.items()
                if k not in VOLATILE and not VOLATILE_RE.search(k)}
    if isinstance(obj, list):
        return [prune(v) for v in obj]
    return obj


def tracked_blobs() -> dict:
    """پایگاه ثبت‌شده: همهٔ JSONهای results/ در git HEAD."""
    out = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "HEAD",
                          "--name-only", "results/"],
                         capture_output=True, text=True, check=True)
    blobs = {}
    for rel in out.stdout.splitlines():
        if not rel.endswith(".json"):
            continue
        raw = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                             capture_output=True, text=True, check=True).stdout
        blobs[rel] = prune(json.loads(raw))
    return blobs


def fresh_blobs() -> dict:
    blobs = {}
    for p in sorted((REPO / "results").rglob("*.json")):
        rel = str(p.relative_to(REPO))
        blobs[rel] = prune(json.loads(p.read_text()))
    return blobs


def main() -> int:
    argv = sys.argv[1:]
    expected = []
    names = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--no-run":
            i += 1
            continue
        if a == "--expected-diff":
            expected.append(argv[i + 1])
            i += 2
            continue
        names.append(a)
        i += 1
    run = "--no-run" not in argv
    sys.path.insert(0, str(REPO))
    from teka_brain.experiments.registry import EXPERIMENTS

    base = tracked_blobs()
    ok_all = True
    if run:
        for name in names:
            entry = EXPERIMENTS[name]
            t0 = time.monotonic()
            ok = bool(entry["run"]())
            dt = time.monotonic() - t0
            print(f"[{'PASS' if ok else 'FAIL'}] {name} ({dt:.1f}s)", flush=True)
            ok_all &= ok

    fresh = fresh_blobs()
    diffs = []
    for rel, fp in fresh.items():
        if rel not in base:
            status = "NEW_FILE"
        else:
            status = "IDENTICAL" if fp == base[rel] else "DIFFERS"
        if status != "IDENTICAL":
            diffs.append((rel, status))
    for rel in sorted(base):
        if rel not in fresh:
            diffs.append((rel, "MISSING_IN_FRESH"))

    # معقول‌سازی ممیزی TEK01.5: تفاوت‌های اعلام‌شده (مثلاً تغییرعمدی calls پس از
    # ترمیم TD-01) ثبت و شفاف می‌مانند اما مانع CI نمی‌شوند
    unexpected = [(r, s) for (r, s) in diffs if r not in expected]
    if diffs:
        print(json.dumps({r: s for r, s in diffs}, indent=1))
        for r, s in diffs:
            if r in expected:
                print(f"EXPECTED_DIFF (declared): {r} [{s}]")
    else:
        print("all result JSONs IDENTICAL vs HEAD (volatile classes pruned)")
    det = not unexpected
    print("DETERMINISTIC:", "YES" if det else "NO",
          "| RUNS:", "PASS" if ok_all else ("SKIPPED" if not run else "FAIL"))
    return 0 if (det and ok_all) else 1


if __name__ == "__main__":
    raise SystemExit(main())
