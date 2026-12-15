"""E12 reproducibility matrix driver.

Runs benchmarks/reproducibility/e12_probe.py under multiple runtime configurations
(hash seed, BLAS threading, forced OpenBLAS CPU kernels, NumPy CPU-feature
disabling), then reports exactly which configuration axis changes any measurement
and the earliest W-checkpoint divergence.

Usage: python benchmarks/reproducibility/run_matrix.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).resolve().parent / "e12_probe.py"

# Each config: (label, env overrides). Unset keys inherit the parent environment.
CONFIGS = [
    ("base_run1", {}),
    ("base_run2", {}),
    ("hashseed_0", {"PYTHONHASHSEED": "0"}),
    ("hashseed_1", {"PYTHONHASHSEED": "1"}),
    ("hashseed_99", {"PYTHONHASHSEED": "99"}),
    ("blas_threads_1", {"OPENBLAS_NUM_THREADS": "1"}),
    ("blas_threads_2", {"OPENBLAS_NUM_THREADS": "2"}),
    ("coretype_haswell", {"OPENBLAS_CORETYPE": "Haswell"}),
    ("coretype_nehalem", {"OPENBLAS_CORETYPE": "NEHALEM"}),
    ("coretype_skylakex", {"OPENBLAS_CORETYPE": "SKYLAKEX"}),
    ("coretype_zen", {"OPENBLAS_CORETYPE": "ZEN"}),
    ("npy_no_avx512", {"NPY_DISABLE_CPU_FEATURES":
                       "AVX512F,AVX512CD,AVX512BW,AVX512DQ,AVX512VL,AVX512_IFMA"}),
]


def run_config(label: str, env_over: dict, seeds: str, timeout: int) -> dict:
    env = dict(os.environ)
    for k in ("PYTHONHASHSEED", "OPENBLAS_NUM_THREADS", "OPENBLAS_CORETYPE",
              "NPY_DISABLE_CPU_FEATURES"):
        env.pop(k, None)          # clean slate, then apply overrides
    env.update(env_over)
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, str(PROBE), "--seeds", seeds],
                          cwd=str(REPO), capture_output=True, text=True,
                          timeout=timeout, env=env)
    dt = time.monotonic() - t0
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    records = [json.loads(ln) for ln in lines]
    return {
        "config": label,
        "env_over": env_over,
        "exit_code": proc.returncode,
        "wall_sec": round(dt, 2),
        "stderr_tail": proc.stderr.strip().splitlines()[-1][:200] if proc.stderr.strip() else "",
        "records": records,
    }


def compare(results: list) -> dict:
    if not results:
        return {"error": "no results"}
    base = next((r for r in results if r["config"] == "base_run1"
                 and r["exit_code"] == 0), None)
    if base is None:
        return {"error": "base run failed", "statuses": [
            (r["config"], r["exit_code"], r["stderr_tail"]) for r in results]}
    base_by_seed = {rec["seed"]: rec for rec in base["records"]}
    summary = []
    for r in results:
        if r["exit_code"] != 0:
            summary.append({"config": r["config"], "status": "RUN_FAILED",
                            "stderr_tail": r["stderr_tail"]})
            continue
        diffs = []
        for rec in r["records"]:
            b = base_by_seed.get(rec["seed"])
            if b is None:
                diffs.append({"seed": rec["seed"], "what": "seed_missing_in_base"})
                continue
            if rec["w_sha256"] != b["w_sha256"]:
                first_cp = next(
                    (c["episode"] for c, bc in zip(rec["w_checkpoints"],
                                                   b["w_checkpoints"])
                     if c["w_sha256"] != bc["w_sha256"]), None)
                diffs.append({"seed": rec["seed"], "what": "W_differ",
                              "first_divergent_checkpoint_episode": first_cp})
            for layout, vals in rec["layouts"].items():
                for k, v in vals.items():
                    if b["layouts"][layout][k] != v:
                        diffs.append({"seed": rec["seed"],
                                      "what": f"{layout}.{k}",
                                      "base": b["layouts"][layout][k],
                                      "config": v})
        status = "IDENTICAL" if not diffs else "DIFFERS"
        summary.append({"config": r["config"], "status": status,
                        "diffs": diffs})
    # same-runtime determinism verdict comes from base_run1 vs base_run2
    return {"base_config": "base_run1", "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53,71,89,107,131")
    ap.add_argument("--out", default="results/tek01_5/repro_matrix.json")
    args = ap.parse_args()
    results = []
    for label, env_over in CONFIGS:
        try:
            r = run_config(label, env_over, args.seeds, timeout=1800)
        except subprocess.TimeoutExpired:
            r = {"config": label, "env_over": env_over, "exit_code": -9,
                 "wall_sec": None, "stderr_tail": "timeout", "records": []}
        results.append(r)
        print("%-18s exit=%s wall=%s" % (label, r.get("exit_code"),
                                         r.get("wall_sec")), flush=True)
    comp = compare(results)
    out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "python": sys.version.split()[0],
           "seeds": args.seeds,
           "runs": results,
           "comparison": comp}
    dest = REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("matrix ->", dest)
    for s in comp.get("summary", []):
        print("%-18s %s" % (s["config"], s["status"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
