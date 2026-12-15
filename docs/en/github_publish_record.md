# GitHub Publish Record — TEK01.4.1 (Phase 11)

**Date:** 2026-12-15 · **Official repository:** `TEKAweb/TEKA-BRAIN`
**URL:** https://github.com/TEKAweb/TEKA-BRAIN (private)

## 1. State before publishing

- The full project history lived in a local repository whose root was one
  level above the project; the project subtree was under `download/tek01/`.
  Pushing it directly would also publish unrelated environment files.
- The Phase-1 audit commit (`168c936` local: FA+EN audit report) remained on
  `tek01.4.1-dev` and was never merged when Phases 2–12 continued on `main`.
- The target repository was **empty** before publishing (zero refs); therefore
  no history rewrite, no force-push, and no tag overwrite occurred.

## 2. Publishing method

1. Project-rooted history extracted with `git subtree split` for five
   reference points (each branch tip and each tag target).
2. Clean repository assembled: `main = split(Phase-12 tip)`, then the audit
   branch was merged back in to restore `docs/21_audit_tek01_4_1_fa.md` and
   `docs/en/audit_tek01_4_1.md`.
3. Repository hygiene per Phase-11 requirements: removed 21 scratch SQLite
   databases that harness snapshots had mechanically re-added; added
   `.gitignore`, `LICENSE` (MIT) and `CONTRIBUTING` (FA+EN).
4. Secret scan before push (the scanner regex false positive was fixed).
5. Full test suite executed inside the publish repository: **269/269 PASS**.
6. Branches and tags pushed with askpass-based authentication (no token in
   URL, config, or repository history), independently confirmed via the
   GitHub API.

## 3. Commit mapping (local → published)

Hashes differ because the history root moved from `download/tek01/...` to the
repository root; tree contents are identical.

| Ref | Local (outer root) | Published (project root) |
| --- | --- | --- |
| `tek01.2-baseline` | `76bc227` | `3cbf0e4` |
| `tek01.3-dev` | `c8ec3bd` | `91a1858` |
| `tek01.4-dev` | `cd52f50` | `41b0f2f1` |
| `tek01.4.1-dev` (Phase 1) | `168c936` | `72b4d49` |
| `tek01.4.1-dev` (audit merge) | — | `1720257` |
| `main` (Phase 12) | `2f09efb` (local tip `e653008` mode-only) | `a420437` |
| tag `v0.2.0-tek01.2` | `76bc227` | `3cbf0e4` |
| tag `tek01.3-release` | `cd52f50` | `41b0f2f1` |
| tag `tek01.4-release` | tag obj `94bd3ab` → commit `bd3122c` | tag obj `55ec849` → commit `d955d83` |

Note: the final `main` and `tek01.4.1-dev` tips advance by one commit with
this document itself; the final hash is visible via `git log` or the API.

## 4. Discipline observed

- Historical tags were created once, on an empty repository; they are never
  rewritten.
- No force-push; no deletion of historical branches or tags.
- The access token was only read through askpass and never stored in any
  repository file.
- The repository was published private; switching to public is the owner's
  decision.

## 5. Publication-day verification

- `pytest tests/` inside the publish repository: 269/269 PASS (9.7 s, peak
  RSS 102.9 MB).
- API confirmation: all 5 branches and all 3 tags exist on the official
  repository with the expected hashes.
