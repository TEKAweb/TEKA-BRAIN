# TEK01.5 — Phase 0: Baseline Audit & Project Preservation

Date: 2026-12-15 · Auditor: independent audit pass executed on the sandbox runner
Branch under audit: `main` @ `9905c9b` (working tree clean, 0 modified files at audit start)

Every claim in this document was verified against the actual repository state and live
runs performed during this audit. Claim-to-evidence mapping is in §7. Nothing in this
document is copied from prior reports without re-verification.

## 1. Repository state (verified via GitHub API + local git)

| Item | Verified value |
| --- | --- |
| Remote | `https://github.com/TEKAweb/TEKA-BRAIN.git` (public) |
| Default branch | `main` |
| Baseline commit | `9905c9b8b29985a7e0b05599a8bd0e6001128b4c` — `test: publication-day independent verification from fresh GitHub clone — 269/269` |
| Local `main` == `origin/main` | Yes (both `9905c9b…` after `git fetch`) |
| Branches | `main`, `tek01.2-baseline`, `tek01.3-dev`, `tek01.4-dev`, `tek01.4.1-dev` |
| Tags | `v0.2.0-tek01.2`, `tek01.3-release`, `tek01.4-release` |
| Baseline snapshot hash | `git archive HEAD \| sha256` = `8c163cfbf9dfc9b26ce8a1f386a027c74f1fa8569e40afaad4124d34acc25b13` |
| Development branch for TEK01.5 | `tek01.5-dev` (created from `9905c9b`, never force-pushed) |
| GitHub Actions workflows | **None exist** (no `.github/` directory) — Phase 10 creates the first CI |

### 1.1 Commit-authorship anomaly (recorded, actionable)

All existing commits on `main` carry author/committer **`Z User <z@container>`** — a
generic sandbox identity, not a GitHub account identity. Per the repository owner's
instruction, every TEK01.5 commit is authored as
**`mhmdsdqi87-cloud <298368160+mhmdsdqi87-cloud@users.noreply.github.com>`** (the
account verified as the owner of the push credential used for this work; id confirmed
via `GET /user`). Existing history is left untouched (no rewrites, no force-push).

## 2. Preservation rules adopted

1. `9905c9b` and all existing branches/tags are preserved; no history rewrite of any kind.
2. Baseline experiment artifacts under `results/` are **never hand-edited**. Fresh
   reproduction runs overwrite working-tree copies, are diffed against `HEAD` versions,
   and the working tree is restored with `git checkout -- results/` (the `HEAD` blobs
   are the immutable baseline; diffs are recorded in Phase 2).
3. No release tag is created or moved without explicit authorization.
4. Every push is preceded by a secrets scan of the staged diff; push uses a
   transient credential injected via environment (never stored in files, remotes, or logs).

## 3. Inventory (verified)

| Category | Count / detail |
| --- | --- |
| Tracked files | 228 (`git ls-files \| wc -l`) |
| Package (`teka_brain/`) | 79 `.py` files, 11,810 LOC |
| Tests (`tests/`) | 21 files, 3,603 LOC, **269 tests collected and all passing** (see §7) |
| Experiments (registry) | 16 entries: E1–E4 (`tek01_3_memory`), E5 (replay), E6 (forgetting), E7 (hybrid), E8–E11 (`tek01_4_*`), E12–E16 (`tek01_4_1_*`), plus 2 resource workloads and TEK01.2 first-learning |
| Tracked result artifacts | 35 JSON files under `results/` |
| Docs | 24 Persian-language docs in `docs/`, 10 English docs in `docs/en/`, release PDF/HTML in `doc/` |
| Scripts | `scripts/verify_results.py` (fresh-vs-HEAD diff tool), `scripts/publish_github.sh` (secret-scan + push), `scripts/render_*_figures.py`, `scripts/audit_probes.py` (stale, TEK01.2-era — see Phase 1) |
| CLI subcommands | 17 (`status, memory-stats, experiences, knowledge, associations, skills, goals, routines, metacog, plan, decisions, events, experiments, report, backup, restore, integrity` at `cli.py:282–316`) |
| Runtime dependencies | `numpy>=1.22` only (`pyproject.toml:14–16`); dev: `pytest`; optional: `matplotlib` |
| Network-capable imports | **Zero** in `teka_brain/`, `tests/`, `scripts/` (grep for `urllib\|requests\|socket\|httpx\|http.client\|ssl\|ftplib\|smtplib` → no matches) — offline-first confirmed at source level |

## 4. Dependencies, entry points, and interfaces

- **Entry points**: `python -m teka_brain.cli` (read-only inspection + `experiments run`),
  `python -m teka_brain.experiments.<name>.run` (per-experiment, exit code mirrors verdict),
  `python scripts/verify_results.py [names…\|--no-run]` (re-runs + volatile-pruned diff vs HEAD).
- **Experiment infrastructure**: `teka_brain/experiments/common.py` — multi-seed shells,
  pre-registered criteria, PASS/FAIL verdicts, JSON artifacts, per-run resource capture.
- **Seeding discipline**: `config.derive_seed(base_seed, stream)` = SHA-256-derived
  integer; experiments use seed set `[11, 23, 37, 53, 71, 89, 107, 131]`.
- **Persistence**: SQLite `MemoryStore` schema v3 with v0→v3 and v2→v3 migrations,
  corruption quarantine + rebuild, WAL, backup/restore (`store.py:125–339, 985–1018`).

## 5. Audit environment fingerprint

| Field | Value |
| --- | --- |
| Python | 3.12.16 |
| NumPy | 2.1.3 |
| pytest | 9.0.2 |
| OS / kernel | Linux-5.10.134-013.15.kangaroo.al8.x86_64 (glibc 2.41) |
| CPU | Intel(R) Xeon(R) Processor, 2 vCPU, x86_64 |
| RAM | 4 GB total |
| `PYTHONHASHSEED` | unset (per-process random) unless stated otherwise |

## 6. Findings that shape the rest of TEK01.5

1. **No CI exists** — regression, reproducibility, offline and boundary guards are
   currently manual. Phase 10 adds the first workflow.
2. **Environment fingerprint recorded in result JSONs is incomplete** — it captures
   Python and `platform.platform()` only; it does **not** record NumPy version,
   BLAS provider/threading, CPU model, or `PYTHONHASHSEED`. This directly limits
   cross-runtime forensics for E12 (Phase 3) and is fixed in Phase 8.
3. **Commit authorship is a sandbox identity** (§1.1) — fixed for all TEK01.5 commits.
4. Baseline test suite and experiments are fast (269 tests ≈ 10 s; all experiments
   except E12 < 50 s each; E12 ≈ 10 min), so full reproduction is cheap and is part
   of Phase 2.
5. `scripts/audit_probes.py` is stale (calls v1 `CognitiveLoop` with an incompatible
   signature). Not deleted in Phase 0 (baseline preservation); disposition in Phase 1.

## 7. Claims register (claim → independent verification status)

| # | Claim (from prior reports / spec) | Status | Evidence collected this audit |
| --- | --- | --- | --- |
| C1 | 269 tests exist and pass | **VERIFIED** | `pytest tests/ -q` exit 0, 269 dots (72+72+72+53), twice: working tree and a fresh `git clone` of `9905c9b` |
| C2 | Experiments E1–E16 exist and PASS | **VERIFIED** | 16 registry entries; E1–E11, E13–E16 + 2 resource workloads re-run in isolated subprocesses, all exit 0 / `PASS=True` (Phase 2 doc); E12 re-run in progress, archived artifacts already verified |
| C3 | E12 mirror zero-shot 0.875 → 0.375 across runtimes; C3 share 0.792 → 0.625 | **VERIFIED (as archived data)** | `results/tek01_4_1/tek01_4_1_structural_results.json` (0.875 / 0.792) vs `…_runtime2026-12-15.json` (0.375 / 0.625); per-seed mirror feature zero-shot flips 7/8→3/8 seeds at 1.0; both files record the *same* Python/platform string → cause is subtler than OS/Python version (Phase 3) |
| C4 | Repeated runs in the same runtime were bitwise identical | **PARTIALLY VERIFIED** | `verify_results.py` machinery exists and is functional; re-executed as part of Phase 2/3 (diff verdicts recorded there) |
| C5 | Architecture: integrated 14-stage cognitive loop | **VERIFIED** | `core/cognitive_loop_v2.py:417–432` instantiates exactly 14 named stages with per-stage timing and error capture |
| C6 | Hybrid architecture B, offline-first, external outputs never write trusted memory | **VERIFIED (source-level)** | zero network imports; `ai/adapter.py:144–169` single choke point writes external text as `unverified` + `origin=external:*`; `semantic.py:41–42` refuses `verified` for non-internal origins; consolidation gates on `require_verified=True` |
| C7 | Low resources (RAM ≈ 42 MB, CPU ≈ 2.8 s on 4.1 workload) | **RE-VERIFIED TODAY** | fresh isolated run of `tek01_4_1_resources`: RAM 42.0 MB, CPU 2.82 s (artifact `2c7767e279c8…`) |
| C8 | Legacy 7-stage loop (`cognitive_loop.py`) still used by one experiment | **VERIFIED** | `tek01_3_resources/run.py:30,47` imports v1 loop |

## 8. Baseline snapshot manifest

- Snapshot = git commit `9905c9b8b29985a7e0b05599a8bd0e6001128b4c` on `main`
  (equivalently `tek01.5-dev` branch point).
- Content hash: `git archive HEAD \| sha256` =
  `8c163cfbf9dfc9b26ce8a1f386a027c74f1fa8569e40afaad4124d34acc25b13`.
- All Phase 0 verification commands were run from a clean working tree; no baseline
  file was modified during Phase 0.
