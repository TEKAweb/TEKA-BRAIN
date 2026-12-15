# مشارکت در TEKA BRAIN — Contributing to TEKA BRAIN

## فارسی

### قواعد طلایی

1. **هیچ نتیجهٔ آزمایش، توانایی یا عددی جعل نمی‌شود.** هر عدد منتشرشده باید به یک
   آزمایش قابل‌بازتولید در `teka_brain/experiments/` و دادهٔ خام در `results/` پیوند
   داشته باشد. نتایج منفی حذف نمی‌شوند؛ انتخاب ناعادلانهٔ seed ممنوع است.
2. **اولویت با اجرای آفلاین است.** هیچ ماژولی در `teka_brain/` وابسته به import
   شبکه‌ای نیست؛ کانکتورهای بیرونی فقط با مجوز صریح فعال می‌شوند و خروجی آن‌ها
   هرگز حافظه یا سیاستِ مورداطمینان را تغییر نمی‌دهد.
3. **«import شدن» به معنای «کار کردن» نیست.** هر قابلیت تازه باید آزمون و معیار
   اندازه‌گیری مستقل داشته باشد.
4. **امتناع صادقانه.** در نبود شواهد کافی، سیستم باید امتناع کند نه که پاسخ بسازد؛
   مستندسازی نیز همین قاعده را دارد: ندانستن را صریح بنویسید.

### انضباط شاخه‌ها و تگ‌ها

- شاخه‌ها و تگ‌های تاریخی (`tek01.2-baseline`، `tek01.3-release`،
  `tek01.4-release`، `v0.2.0-tek01.2`) **غیرقابل‌تغییر** هستند: بدون بازنویسی،
  بدون force-push، بدون حذف تاریخ.
- توسعهٔ جاری روی `tek01.4.1-dev` انجام می‌شود؛ `main` آینهٔ وضعیتِ
  راستی‌آزمایی‌شده است.

### پیام‌های commit

گروه‌بندی کارکردی با پیشوند: `feat:` / `test:` / `docs:` / `fix:` / `chore:`

### پیش از هر push

- `pytest tests/` باید کامل سبز باشد؛ شمار آزمون‌ها در `CHANGELOG.md` ثبت شده است.
- جست‌وجوی رمز مطابق `scripts/publish_github.sh`: هیچ کلید، رمز، توکن یا دادهٔ
  شخصی نباید وارد مخزن شود.
- آزمایش‌های تازه با چند seed مستقل، بودجهٔ آموزش برابر و پیکربندی ثبت‌شده
  اجرا شوند؛ پیوند نتیجه به پیکربندی الزامی است.

---

## English

### Golden rules

1. **Never fabricate experimental results, capabilities, or numbers.** Every
   published number must link to a reproducible experiment under
   `teka_brain/experiments/` with raw data under `results/`. Negative results
   are kept; cherry-picking seeds is forbidden.
2. **Offline-first.** No module in `teka_brain/` may depend on network imports;
   external connectors activate only with explicit authorization and their
   output never mutates trusted memory or internal policy.
3. **"It imports" does not mean "it works".** Every new capability needs tests
   and an independent measurable metric.
4. **Honest abstention.** With insufficient evidence the system must abstain
   rather than invent an answer; documentation follows the same rule — state
   explicitly what is not known.

### Branch & tag discipline

- Historical branches and tags (`tek01.2-baseline`, `tek01.3-release`,
  `tek01.4-release`, `v0.2.0-tek01.2`) are **immutable**: no rewrite, no
  force-push, no history deletion.
- Current development happens on `tek01.4.1-dev`; `main` mirrors the verified
  state.

### Commit messages

Functional grouping with prefixes: `feat:` / `test:` / `docs:` / `fix:` / `chore:`

### Before every push

- `pytest tests/` must be fully green; test counts are recorded in `CHANGELOG.md`.
- Secret scan per `scripts/publish_github.sh`: no keys, passwords, tokens, or
  personal data may enter the repository.
- New experiments run with multiple independent seeds, equal training budgets
  and recorded configurations; results must link to their configuration.
