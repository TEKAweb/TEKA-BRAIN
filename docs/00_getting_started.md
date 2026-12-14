# TEK01 — شروع کار (راهنمای مخزن)

## به‌روزرسانی TEK01.3

این سند برای TEK01.2 نوشته شده است. برای TEK01.3:
- مستندات تازه: `docs/11_memory_systems_fa.md`، `docs/12_associations_consolidation_fa.md`، `docs/14_audit_tek01_3_fa.md`، `docs/15_experiments_tek01_3_fa.md`، `docs/16_cli_guide_fa.md`
- راهنمای انگلیسی: `docs/en/installation.md`، `docs/en/api_reference.md`
- CLI: `python -m teka_brain.cli --db data/brain.db status`
- آزمایش‌های تازه: `python -m teka_brain.cli experiments`

---

## پیش‌نیازها

- Python 3.9+ (فقط برای زمان-اجرا: `numpy`؛ برای نمودارها: `matplotlib`؛ برای توسعه: `pytest`)
- سیستم هدف: Windows 10 / 4GB RAM / بدون GPU / آفلاین — اما روی هر OS دیگر هم اجرا می‌شود.

## نصب و اجرا

```bat
:: نصب (اختیاری - می‌توان مستقیم هم اجرا کرد)
pip install -e .[dev,plots]

:: اجرای نخستین آزمایش یادگیری واقعی (حدود 10 ثانیه)
python -m teka_brain.experiments.tek01_2_first_learning.run

:: آزمون‌ها (17 مورد)
pytest
```

خروجی آزمایش در `results/tek01_2/`:

| فایل | محتوا |
|---|---|
| `results.json` | همه اعداد: منحنی‌ها، ارزیابی نهایی، مقایسه آماری، حکم PASS/FAIL |
| `fig_learning_curves.png` | بازده ارزیابی و نرخ موفقیت در طول آموزش |
| `fig_policy_map.png` | نقشه محیط + مسیر سیاست آموخته‌شده |
| `fig_final_comparison.png` | مقایسه سه عامل در ارزیابی نهایی |
| `run.log` | لاگ کامل اجرا |

## شاخه‌های اصلی کد

- `teka_brain/config.py` — پیکربندی dataclass؛ مشتق seed جریان‌ها (`derive_seed`)
- `teka_brain/learning/rl/` — محیط، عامل‌ها، runner جداسازی‌شده، metrics
- `teka_brain/memory/store.py` — حافظه اپیزودیک SQLite (لنگرگاه TEK01.3)
- `teka_brain/core/cognitive_loop.py` — اسکلت چرخه OBSERVE→…→ADAPT
- `tests/` — ۱۷ آزمون pytest (پویایی محیط، عامل‌ها، بازتولیدپذیری، حافظه)

## فهرست اسناد

| سند | موضوع |
|---|---|
| `01_scientific_foundations.md` | مبانی علمی، نقشه الهام زیستی |
| `02_architecture.md` | معماری لایه‌ای + چرخه شناختی |
| `03_subsystems.md` | ده زیرسیستم A تا J |
| `04_dependency_map.md` | نقشه وابستگی و جریان داده |
| `05_hardware_feasibility.md` | امکان‌سنجی 4GB |
| `06_roadmap.md` | نقشه راه + تفکیک هفتگی گام ۱–۳ |
| `07_experiment_tek01_2.md` | گزارش کامل آزمایش نخست (PASS) |
| `08_success_metrics.md` | تعریف کمّی موفقیت |
| `09_limitations_ethics.md` | محدودیت‌ها و مرزهای ادعا |
| `10_references.md` | مراجع راستی‌آزمایی‌شده |

## قواعد توسعه

- هر PR/commit: کد + تست + لاگ؛ هیچ عددی بدون منبع در اسناد نمی‌آید.
- نام‌گذاری: توابع انگلیسی، کامنت‌ها فارسی (اصطلاحات فنی انگلیسی می‌مانند).
- قبل از گام بعدی roadmap، معیار خروج گام فعلی باید PASS شده باشد.
