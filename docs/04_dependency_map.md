# TEK01 — نقشه وابستگی ماژول‌ها

![نقشه وابستگی](figures/diagram_dependencies.png)

## قواعد وابستگی

1. جهت مجاز وابستگی: از بالا به پایین (کاربرد → یکپارچه‌سازی → یادگیری → پایه).
2. وابستگی حلقوی ممنوع؛ در CI با یک تست ساده چک می‌شود.
3. `numpy` تنها وابستگی زمان-اجرا؛ `matplotlib` و `pytest` فقط برای نمودار/توسعه.
4. هسته شناختی (`core/`) هیچ اطلاعی از UI یا اینترنت ندارد.

| ماژول | وابسته به | نقش |
|---|---|---|
| `experiments/tek01_2/run.py` | runner, agents, gridworld, metrics, config | اجرای آزمایش + قضاوت خودکار |
| `experiments/.../plots.py` | metrics, results.json | شکل‌ها (اختیاری) |
| `core/cognitive_loop.py` | runner, gridworld, agents | ارکستراسیون چرخه |
| `learning/rl/runner.py` | gridworld, agents, config | حلقه train/eval جداسازی‌شده |
| `learning/rl/agents.py` | numpy | عامل‌ها (Random / Q / Q(λ)) |
| `learning/rl/gridworld.py` | numpy, config | محیط مارکوف |
| `learning/rl/metrics.py` | numpy | اندازه اثر، t ولش، هموارسازی |
| `memory/store.py` | sqlite3 | حافظه اپیزودیک |
| `config.py` | stdlib | پیکربندی + مشتق seed |
| `logging_utils.py` | stdlib | لاگ |

## جریان داده در TEK01.2

```
config.json ──▶ ExperimentConfig ──▶ GridWorld(cfg, seed=env:train:*)
                                      │
                     agents(seed=agent:*) │
                                      ▼
              runner.train() ── TrainLog ──▶ runner.evaluate() ── EvalStats
                                      │                        │
                                      ▼                        ▼
                              results/tek01_2/results.json + fig_*.png
                                      │
                                      ▼
                       قضاوت خودکار بر success_criteria (PASS/FAIL)
```

نکته کلیدی: جریان‌های تصادفی با `derive_seed(base, stream)` از یک seed واحد
مشتق می‌شوند؛ به همین دلیل دو اجرای هم‌seed **دقیقاً** هم‌نتیجه‌اند (آزمون
`test_full_pipeline_reproducibility`).
