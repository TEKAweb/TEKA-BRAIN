# ۲۰ — گزارش انتشار TEK01.4 (خلاصهٔ فارسی)

> **TEKA BRAIN 0.4.0** — Advanced Learning, Routine Discovery & Transfer Intelligence
> پایه: ریلیز تأییدشدهٔ TEK01.3 (تگ `tek01.3-release`) · شاخهٔ توسعه: `tek01.4-dev`

## ۱. چه چیزی اضافه شد

| فاز | قابلیت | ماژول | حکم آزمایش |
|---|---|---|---|
| ۲ | کشف روتین چندمرحله‌ای (دنباله، زمان، زمینه، اطمینان، تعمیم، بی‌اعتبارسازی) | `teka_brain/memory/routines.py` | E8: PASS |
| ۳ | Q(λ) فهرست-فعال با هم‌ارزی bit-exact | `teka_brain/learning/rl/active_list.py` | E9: PASS |
| ۴ | انتقال یادگیری (۴ بازو + ۵ واریانت محیط) | `learning/rl/environments.py`، `transfer.py` | E10: PASS |
| ۵ | ارزیابی شناختی هفت‌مؤلفه | `experiments/tek01_4_evaluation/` | E11: PASS |
| ۶ | قرارداد کانکتورهای زبان/بینایی/صوت (غیرفعال عمدی) | `teka_brain/ai/connectors.py` | آزمون عدم-انتقال |
| ۷ | سنجش منابع + ۵۵ آزمون تازه + مستندات دوزبانه | — | PASS |

## ۲. نتایج کلیدی

- **E8 کشف روتین**: دقت ۱٫۰۰ / فراخوانی ۰٫۹۷۵ / F1 ۰٫۹۸۶ در برابر پایهٔ فراوانی ۰٫۱۸
  و تصادفی ۰٫۰۰؛ فروپاشی روتین و الگوی زمانی ۱۰۰٪ آشکار (۹/۱۰ seed).
- **E9 فهرست-فعال**: هم‌ارزی عددی دقیق با مرجع (۸ seed + ۱۲ پیکربندی)؛ تسریع ×۱٫۶۸ در
  فاز اکتشافی، ×۰٫۸۷ در trace متراکمِ شبکهٔ کوچک (منفی — اندازه‌گیری‌شده)، ×۱٫۳۸ در
  آموزش کامل.
- **E10 انتقال**: میانهٔ اپیزود-تا-۹۰٪: از صفر ۷۵ ↔ Q خالص ۳۰ / اپیزودیک ۳۵ /
  معنایی+رویه‌ای ۵۰؛ کاهش برخورد دیوار ۸۱٪؛ انتقال منفی صفر (۸/۸ seed).
- **E11 ارزیابی**: انطباق ×۰٫۶۶، بازیابی خطا ۸/۸ (میانهٔ ۱۰ اپیزود)، نگهداشت ۱٫۰۰،
  Brier ۰٫۰۲۱، مقاومت لغزش ۱٫۰۰، دقت آشکارسازی تناقض ۱٫۰۰.
- **منابع**: RAM اوج ۳۸٫۴MB و CPU ۰٫۴۳s روی بار تلفیقی (سازگار ۴GB/ویندوز ۱۰).

## ۳. نتایج منفی مستندشده

1. **تعیم صفر-شات سیاست جدولی صفر است** (E11-G) — انتقال مؤثر فقط «بازآموزی سریع‌تر» است.
2. **لایه‌های حافظه‌ای سریع‌تر از Q خالص نشدند** در انتقال این دامنه.
3. **فهرست-فعال در trace متراکم کندتر است** روی شبکهٔ کوچک.

## ۴. طبقه‌بندی مؤلفه‌ها

- `IMPLEMENTED AND VERIFIED`: کشف روتین، عامل فهرست-فعال، واریانت‌های محیط، سه
  مکانیسم انتقال، ارزیابی هفت‌مؤلفه، قرارداد کانکتورها، سنجش منابع.
- `IMPLEMENTED BUT NOT FULLY VERIFIED`: بهره‌برداری عملیاتی از روتین‌ها در حلقهٔ
  شناختی؛ الگوی زمانی روی جریان واقعی عامل.
- `EXPERIMENTAL`: پیشینهٔ دیواری معنایی به‌عنوان سازوکار عمومی؛ ادغام wildcard در
  دامنه‌های پرتراکم.
- `NOT IMPLEMENTED`: فعال‌سازی کانکتورهای واقعی (عمدی، نیازمند مجوز)؛ تبدیل روتین به
  مهارت نسخه‌دار.

## ۵. راهگیری

```bash
python -m pytest tests/ -q                                # ۱۹۷ آزمون
python -m teka_brain.experiments.tek01_4_routines.run     # E8
python -m teka_brain.experiments.tek01_4_active_list.run  # E9
python -m teka_brain.experiments.tek01_4_transfer.run     # E10
python -m teka_brain.experiments.tek01_4_evaluation.run   # E11
python -m teka_brain.experiments.tek01_4_resources.run    # منابع
python3 scripts/render_tek01_4_figures.py                 # نمودارها
```

نتایج خام: `results/tek01_4/*.json` · نمودارها: `results/tek01_4/figures/` ·
گزارش کامل: `doc/TEK01_4_release_fa.pdf` · سندهای مرتبط:
`docs/17_routines_active_list_tek01_4_fa.md`، `docs/18_transfer_evaluation_tek01_4_fa.md`،
`docs/19_connectors_tek01_4_fa.md`، نسخهٔ انگلیسی: `docs/en/tek01_4_release.md`
