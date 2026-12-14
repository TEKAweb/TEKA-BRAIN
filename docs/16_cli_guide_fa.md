# راهنمای CLI مشاهده‌پذیری — TEK01.3

**اصل معماری:** هستهٔ شناختی هیچ وابستگی به CLI ندارد؛ CLI فقط از فروشگاه حافظه و زیرسیستم‌ها می‌خواند.

اجرا از ریشهٔ مخزن:
```
python -m teka_brain.cli --db data/brain.db <فرمان>
```

## فرمان‌ها

| فرمان | کار | نمونه |
|---|---|---|
| `status` | وضعیت کلی: نسخه، شمارش جدول‌ها، طرح‌واره، بازیابی خرابی | `cli status` |
| `memory-stats` | آمار حافظهٔ اپیزودیک و معنایی | `cli memory-stats` |
| `experiences` | آخرین تجربه‌ها (با `--all` شامل کمانچه) | `cli experiences --limit 20` |
| `knowledge` | واقعیت‌های معنایی + تناقض‌های باز | `cli knowledge --subject state:42` |
| `associations` | یال‌های برتر + ضعیف‌ها + میانگین وزن | `cli associations --limit 30` |
| `skills` | مهارت‌های رویه‌ای و نسخه‌هایشان | `cli skills` |
| `goals` | اهداف با وضعیت و مجوز | `cli goals` |
| `decisions` | ردهای توضیح تصمیم اخیر | `cli decisions --limit 5` |
| `events` | رویدادهای ساخت‌یافته (رد ممیزی) | `cli events --channel loop --limit 50` |
| `experiments` | فهرست/اجرای آزمایش‌های ثبت‌شده | `cli experiments` / `cli experiments --name tek01_3_memory` |
| `report` | خلاصهٔ متنی وضعیت شناختی | `cli report` |
| `backup` | پشتیبان زندهٔ امن | `cli backup --out backups/b.db` |
| `restore` | بازیابی امن با آزمون یکپارچگی | `cli restore --path backups/b.db` |
| `integrity` | `PRAGMA integrity_check` | `cli integrity` |

## جریان کار پیشنهادی پس از اجرای آزمایش

```
python -m teka_brain.cli status
python -m teka_brain.cli memory-stats
python -m teka_brain.cli knowledge            # واقعیت‌های تثبیت‌شده را ببینید
python -m teka_brain.cli associations         # گراف تداعی
python -m teka_brain.cli events --channel consolidation
python -m teka_brain.cli backup
```

## نمونهٔ خروجی status

```
TEKA BRAIN TEK01.3 (پکیج 0.3.0، نسل TEK01)
پایگاه‌داده: data/brain.db (245,760 بایت، طرح‌واره v2)
  experience               523
  association              114
  semantic_fact             18
  skill                       1
  event_log                1240
```
