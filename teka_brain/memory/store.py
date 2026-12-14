"""فروشگاه حافظه اپیزودیک مینیمال روی SQLite - لنگرگاه «تجربه» TEK01.

این ماژول فقط اسکلت داده‌ای است (TEK01.3 به کامل‌سازی اختصاص دارد):
- ثبت تجربه‌ها (EXPERIENCE): هر تجربه = یک انتقال (s, a, r, s') + فراداده
- بازیابی مبتنی بر زمینه: ساده‌ترین شکل = پرس‌وجو برچسب/بازه زمانی
- سازگار با RAM ۴ گیگابایت: SQLite فایل‌محور و سبک است
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional


@dataclass
class Experience:
    """یک تجربه ذخیره‌شونده (کوچک‌ترین واحد حافظه اپیزودیک)."""

    tag: str                     # برچسب زمینه‌ای (مثلاً نام محیط/آزمایش)
    payload: str                 # محتوای تجربه (JSON)
    created_at: float            # زمان ثبت (epoch seconds)
    id: str                      # شناسه یکتا


class MemoryStore:
    """حافظه اپیزودیک فایل‌محور با SQLite."""

    def __init__(self, db_path: str | Path = "teka_brain/memory/tek01.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experience (
                id TEXT PRIMARY KEY,
                tag TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_experience_tag ON experience(tag);
            """
        )
        self.conn.commit()

    def store(self, tag: str, payload: str) -> str:
        """ثبت یک تجربه؛ شناسه یکتا را برمی‌گرداند."""
        exp_id = uuid.uuid4().hex
        self.conn.execute(
            "INSERT INTO experience (id, tag, payload, created_at) VALUES (?, ?, ?, ?)",
            (exp_id, tag, payload, time.time()),
        )
        self.conn.commit()
        return exp_id

    def recall_by_tag(self, tag: str, limit: int = 100) -> List[Experience]:
        """بازیابی مبتنی بر زمینه (ساده‌ترین نسخه: تطابق برچسب)."""
        cur = self.conn.execute(
            "SELECT id, tag, payload, created_at FROM experience WHERE tag = ? ORDER BY created_at DESC LIMIT ?",
            (tag, limit),
        )
        return [Experience(id=i, tag=t, payload=p, created_at=c) for i, t, p, c in cur.fetchall()]

    def forget_below_relevance(self, tag: str, keep_latest: int) -> int:
        """مکانیزم فراموشی مینیمال: نگه داشتن n تجربه اخیر هر برچسب و حذف بقیه."""
        cur = self.conn.execute(
            "SELECT id FROM experience WHERE tag = ? ORDER BY created_at DESC LIMIT -1 OFFSET ?",
            (tag, keep_latest),
        )
        ids = [row[0] for row in cur.fetchall()]
        for exp_id in ids:
            self.conn.execute("DELETE FROM experience WHERE id = ?", (exp_id,))
        self.conn.commit()
        return len(ids)

    def count(self) -> int:
        (n,) = self.conn.execute("SELECT COUNT(*) FROM experience").fetchone()
        return int(n)

    def close(self) -> None:
        self.conn.close()
