"""Boundary import rules — TEK01.5 Phase 10 guard.

Encodes the intended architecture (verified to hold on the current tree):
  teka_brain.memory.*    -> must not import teka_brain.ai.* / teka_brain.core.* /
                            teka_brain.learning.* / teka_brain.cli
  teka_brain.learning.*  -> must not import teka_brain.ai.* / teka_brain.core.* /
                            teka_brain.memory.* / teka_brain.cli
  teka_brain.ai.*        -> must not import teka_brain.core.* / teka_brain.cli
                            (ai may use memory/store as its persistence boundary)
  teka_brain.core.*      -> may import memory + learning (the integration layer)
  teka_brain.cli         -> may import everything
Experiments/benchmarks may import anything.

Usage: python scripts/check_boundaries.py   (exit 1 on violation)
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "teka_brain"

FORBIDDEN = {
    "teka_brain.memory": ("teka_brain.ai", "teka_brain.core",
                          "teka_brain.learning", "teka_brain.cli"),
    "teka_brain.learning": ("teka_brain.ai", "teka_brain.core",
                            "teka_brain.memory", "teka_brain.cli"),
    "teka_brain.ai": ("teka_brain.core", "teka_brain.cli"),
}

# Documented exceptions (intentional integration edges, audited in TEK01.5):
# - learning.rl.runner -> memory.replay: train_with_replay is the single
#   integration point between the RL layer and the prioritized replay buffer.
ALLOWED = {
    ("teka_brain.learning.rl.runner", "teka_brain.memory.replay"),
}


def module_of(path: Path) -> str:
    rel = path.relative_to(REPO).with_suffix("")
    return ".".join(rel.parts)


def imported_modules(tree: ast.AST) -> set:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def main() -> int:
    violations = []
    files = sorted(PKG.rglob("*.py"))
    for f in files:
        mod = module_of(f)
        top = ".".join(mod.split(".")[:2])
        rules = None
        for prefix, forbidden in FORBIDDEN.items():
            if mod == prefix or mod.startswith(prefix + "."):
                rules = forbidden
                break
        if not rules:
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for imp in imported_modules(tree):
            if (mod, imp) in ALLOWED:
                continue
            for banned in rules:
                if imp == banned or imp.startswith(banned + "."):
                    violations.append((mod, f, imp, banned))
    if violations:
        for mod, f, imp, banned in violations:
            print(f"VIOLATION: {mod} imports {imp} (forbidden: {banned}) [{f}]")
        return 1
    print(f"boundaries OK ({len(files)} files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
