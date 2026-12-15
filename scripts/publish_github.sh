#!/usr/bin/env bash
# انتشار امن TEKA-BRAIN به GitHub — نیازمند مجوز صریح کاربر
# Safe GitHub publishing for TEKA-BRAIN — requires explicit user authorization.
# قواعد: هیچ force-push، هیچ حذف تگ/شاخهٔ تاریخی، هیچ رمزی در مخزن
set -euo pipefail

REMOTE="${1:-}"
if [[ -z "$REMOTE" ]]; then
  echo "استفاده: bash scripts/publish_github.sh <remote-url>"
  echo "مثال:   bash scripts/publish_github.sh git@github.com:user/TEKA-BRAIN.git"
  exit 1
fi

cd "$(dirname "$0")/.."

# ۱) جست‌وجوی رمز پیش از هر push (الزام فاز ۱۱)
echo "[1/4] جست‌وجوی رمز..."
if rg -in "(api[_-]?key[[:space:]]*[=:]|password[[:space:]]*[=:]|secret_token[[:space:]]*[=:]|BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9]{20,})" \
      -g '*.py' -g '*.md' -g '*.toml' -g '*.json' \
      teka_brain/ tests/ docs/ scripts/ README.md pyproject.toml CHANGELOG.md | grep -q .; then
  echo "[x] نشانهٔ رمز یافت شد — انتشار متوقف شد."
  exit 1
fi
echo "    پاک است."

# ۲) ثبت remote (بدون بازنویسی)
echo "[2/4] ثبت remote..."
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "$REMOTE"
fi

# ۳) push شاخه‌ها (بدون force)
echo "[3/4] push شاخه‌ها..."
git push origin main
git push origin tek01.2-baseline tek01.3-dev tek01.4-dev tek01.4.1-dev

# ۴) push تگ‌های تاریخی (هرگز بازنویسی نمی‌شوند)
echo "[4/4] push تگ‌ها..."
git push origin v0.2.0-tek01.2 tek01.3-release tek01.4-release

echo "انجام شد — هش‌های commit را از git log برای گزارش بردارید."
