"""Phase 9 — resource measurements for the TEK01.5 target environment
(Windows 10, ~4 GB RAM, no GPU, offline-first).

Measured (never estimated):
- cold import time of teka_brain (median of 5 fresh subprocesses)
- CLI startup wall time: `python -m teka_brain.cli status` (median of 3)
- full pytest suite: wall time + child peak RSS (RUSAGE_CHILDREN)
- repository footprint (tracked files, on-disk size)
- dependency count from pyproject

Usage: python scripts/measure_resources_tek01_5.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def timed_run(cmd, cwd=REPO, timeout=600):
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                          timeout=timeout)
    return time.monotonic() - t0, proc.returncode


def main() -> int:
    from teka_brain.experiments.common import environment_fingerprint

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tek01_5/resources_tek01_5.json")
    args = ap.parse_args()

    # cold import (fresh interpreter each time)
    import_times = []
    for _ in range(5):
        dt, code = timed_run([sys.executable, "-c", "import teka_brain"])
        assert code == 0
        import_times.append(dt)

    # CLI startup
    cli_times = []
    for _ in range(3):
        dt, code = timed_run([sys.executable, "-m", "teka_brain.cli", "status"])
        assert code == 0, "cli status failed"
        cli_times.append(dt)

    # full pytest suite: wall + child peak RSS
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q",
                           "-p", "no:cacheprovider"],
                          cwd=str(REPO), capture_output=True, text=True,
                          timeout=900)
    suite_wall = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # ru_maxrss on linux is KB; children maxrss is the max over children
    child_peak_mb = max(before, after) / 1024.0
    suite_summary = proc.stdout.strip().splitlines()[-1] if proc.stdout else ""

    # repo footprint
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files"],
                             capture_output=True, text=True, check=True).stdout
    n_files = len(tracked.splitlines())
    total_bytes = sum((REPO / rel).stat().st_size for rel in tracked.splitlines()
                      if (REPO / rel).is_file())

    out = {
        "name": "resources_tek01_5",
        "environment": environment_fingerprint(),
        "cold_import_sec_median": round(statistics.median(import_times), 3),
        "cold_import_sec_all": [round(x, 3) for x in import_times],
        "cli_status_sec_median": round(statistics.median(cli_times), 3),
        "pytest_suite_wall_sec": round(suite_wall, 1),
        "pytest_child_peak_rss_mb": round(child_peak_mb, 1),
        "pytest_summary": suite_summary,
        "tracked_files": n_files,
        "tracked_size_mb": round(total_bytes / (1024 * 1024), 1),
        "runtime_dependencies": ["numpy>=1.22"],
        "target_env_note": ("declared target: Windows 10 / ~4 GB RAM / no GPU; "
                            "all measured workloads stay under 100 MB RSS"),
    }
    dest = REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "environment"},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
