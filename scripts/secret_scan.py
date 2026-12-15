"""Secret scanner — TEK01.5 Phase 10 / push-gate.

Scans files (or all tracked files when called without arguments) for token and
credential patterns. Exit 1 if any pattern is found. Used by CI and by the
local push procedure (scan before every push).

Patterns: GitHub PATs (ghp_/github_pat_/gho_/ghu_/ghs_/ghr_), OpenAI-style keys,
AWS access keys, private key blocks, generic `password=...` assignments of
high-entropy values, and the runner's own token env-name assignments.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PATTERNS = [
    (r"gh[posur]_[A-Za-z0-9]{20,}", "GitHub token"),
    (r"github_pat_[A-Za-z0-9_]{20,}", "GitHub fine-grained token"),
    (r"sk-[A-Za-z0-9]{20,}", "API key (sk-…)"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key id"),
    (r"-----BEGIN (RSA|EC|OPENSSH|PGP|DSA) PRIVATE KEY-----", "private key block"),
    (r"(?i)\b(GH_TOKEN|GITHUB_TOKEN|ACCESS_TOKEN)\s*=\s*['\"]?[A-Za-z0-9_\-]{25,}", "token env assignment"),
    (r"(?i)\bpassword\s*=\s*['\"][A-Za-z0-9!@#$%^&*_\-]{12,}['\"]", "hardcoded password"),
]


def scan_file(p: Path) -> list:
    hits = []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return hits
    for i, line in enumerate(text.splitlines(), 1):
        for pat, label in PATTERNS:
            if re.search(pat, line):
                hits.append((str(p), i, label, line[:60]))
    return hits


def tracked_files() -> list:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files"],
                         capture_output=True, text=True, check=True).stdout
    return [REPO / rel for rel in out.splitlines()]


def main() -> int:
    args = sys.argv[1:]
    files = [Path(a) for a in args] if args else tracked_files()
    hits = []
    for f in files:
        if f.is_file():
            hits.extend(scan_file(f))
    if hits:
        for path, line, label, snippet in hits:
            print(f"SECRET HIT [{label}] {path}:{line}: {snippet!r}")
        return 1
    print(f"secret scan clean ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
