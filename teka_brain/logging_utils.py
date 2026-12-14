"""زیرساخت ثبت رویداد (logging) برای TEK01.

- Logger یکتا با خروجی همزمان کنسول + فایل.
- فایل لاگ در کنار نتایج آزمایش ذخیره می‌شود تا هر اجرا قابل ردیابی باشد.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str = "tek01", log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """ساخت یا بازیابی logger با هندلرهای کنسول و فایل."""
    logger = logging.getLogger(name)
    if logger.handlers:  # جلوگیری از هندلر تکراری
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(_FORMAT)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
