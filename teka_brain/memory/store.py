"""فروشگاه حافظهٔ TEK01 - SQLite نسخهٔ طرح‌وارهٔ ۲ (TEK01.3).

این ماژول لنگرگاه «تجربه» و زیرساخت همهٔ حافظه‌هاست:
- ثبت تجربه‌ها با منشأ، اعتبار، اهمیت، اطمینان و وضعیت زمانی
- جلوگیری از رکورد تکراری با هش محتوا (ترمیم B4)
- تراکنش صریح، WAL، بازسازی پس از فایل خراب (ترمیم B3)
- مهاجرت طرح‌واره (v1 -> v2) برای سازگاری با پایگاه TEK01.2
- پشتیبان‌گیری/بازیابی، صادرات/واردات JSONL، آزمون یکپارچگی
- دفتر رویداد ساخت‌یافته (رد ممیزی کامل - الزام فاز ۹)
- جدول‌های تخصصی: تداعی، واقعیت معنایی، مهارت، هدف، تثبیت، تصمیم

نگاشت زیستی: SQLite ~ «فایل‌بندی عصبی» سبک؛ هر جدول لایه‌ای متفاوت از
حافظه را نگه می‌دارد و منشأ هر رکورد همیشه قابل ردیابی است.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = 4

# TEK01.6 Phase 3: bounded per-memory retrieval history (ACT-R base-level
# activations need presentation times) + lifecycle watermarks.
_MEMORY_ACCESS_DDL = """
    CREATE TABLE IF NOT EXISTS memory_access (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT NOT NULL,
        ts REAL NOT NULL,
        success INTEGER NOT NULL DEFAULT 1,
        context TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL DEFAULT 'episodic'
    );
    CREATE INDEX IF NOT EXISTS idx_memaccess_node ON memory_access(node_id, ts);
"""

_LIFECYCLE_STATE_DDL = """
    CREATE TABLE IF NOT EXISTS lifecycle_state (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at REAL NOT NULL
    );
"""

VALID_TEMPORAL = ("past", "present", "expected")
VALID_VALIDATION = ("verified", "unverified", "contradicted")


class MemoryStoreError(RuntimeError):
    """خطای زیرساخت حافظه (خرابی، مهاجرت ناموفق، ورودی نامعتبر)."""


@dataclass
class Experience:
    """یک تجربهٔ ذخیره‌شونده (کوچک‌ترین واحد حافظهٔ اپیزودیک)."""

    tag: str = ""
    payload: str = ""
    created_at: float = 0.0
    id: str = ""
    payload_hash: str = ""
    state_key: Optional[str] = None
    action: Optional[int] = None
    reward: Optional[float] = None
    next_state: Optional[str] = None
    done: Optional[int] = None
    importance: float = 0.5
    confidence: float = 0.5
    temporal_state: str = "past"
    origin: str = "internal"
    source: str = "local"
    validation_status: str = "verified"
    evidence: List[str] = field(default_factory=list)
    access_count: int = 0
    last_access: float = 0.0
    occurrences: int = 1
    archived: int = 0
    kind: str = "transition"

    @staticmethod
    def hash_payload(payload: str) -> str:
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_row(self) -> Dict[str, Any]:
        return {
            "id": self.id, "tag": self.tag, "payload": self.payload,
            "payload_hash": self.payload_hash or self.hash_payload(self.payload),
            "state_key": self.state_key, "action": self.action,
            "reward": self.reward, "next_state": self.next_state, "done": self.done,
            "importance": float(self.importance), "confidence": float(self.confidence),
            "temporal_state": self.temporal_state, "origin": self.origin,
            "source": self.source, "validation_status": self.validation_status,
            "evidence": json.dumps(self.evidence, ensure_ascii=False),
            "access_count": int(self.access_count), "last_access": float(self.last_access),
            "occurrences": int(self.occurrences), "archived": int(self.archived),
            "kind": self.kind, "created_at": float(self.created_at),
        }


_EXPERIENCE_COLS = """
    id TEXT PRIMARY KEY,
    tag TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    state_key TEXT,
    action INTEGER,
    reward REAL,
    next_state TEXT,
    done INTEGER,
    importance REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.5,
    temporal_state TEXT NOT NULL DEFAULT 'past'
        CHECK (temporal_state IN ('past','present','expected')),
    origin TEXT NOT NULL DEFAULT 'internal',
    source TEXT NOT NULL DEFAULT 'local',
    validation_status TEXT NOT NULL DEFAULT 'verified'
        CHECK (validation_status IN ('verified','unverified','contradicted')),
    evidence TEXT NOT NULL DEFAULT '[]',
    access_count INTEGER NOT NULL DEFAULT 0,
    last_access REAL NOT NULL DEFAULT 0,
    occurrences INTEGER NOT NULL DEFAULT 1,
    archived INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'transition',
    created_at REAL NOT NULL
"""


class MemoryStore:
    """حافظهٔ فایل‌محور با SQLite - نسخهٔ ۲ با تراکنش، مهاجرت و بازیابی."""

    def __init__(self, db_path: str | Path = "data/brain.db", *,
                 wal_mode: bool = True, busy_timeout_ms: int = 5000,
                 allow_recovery: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.allow_recovery = allow_recovery
        # نگهداری گزینه‌ها برای restore_from (ترمیم TD-10، ممیزی TEK01.5)
        self._wal_mode = wal_mode
        self._busy_timeout_ms = busy_timeout_ms
        self.recovery_performed: Optional[str] = None
        try:
            self.conn = sqlite3.connect(str(self.db_path), timeout=busy_timeout_ms / 1000.0)
            self.conn.row_factory = sqlite3.Row
            self._apply_pragmas(wal_mode, busy_timeout_ms)
            self._migrate()
        except sqlite3.DatabaseError as exc:
            # ترمیم B3: فایل خراب => کمانچه به نام جدا و بازسازی از صفر
            if not allow_recovery or not self.db_path.exists():
                raise MemoryStoreError(f"پایگاه‌داده قابل باز شدن نیست: {exc}") from exc
            quarantine = self.db_path.with_name(
                self.db_path.name + f".corrupt-{int(time.time())}")
            shutil.move(str(self.db_path), str(quarantine))
            self.recovery_performed = str(quarantine)
            self.conn = sqlite3.connect(str(self.db_path), timeout=busy_timeout_ms / 1000.0)
            self.conn.row_factory = sqlite3.Row
            self._apply_pragmas(wal_mode, busy_timeout_ms)
            self._migrate()

    # ---------- زیرساخت ----------
    def _apply_pragmas(self, wal_mode: bool, busy_timeout_ms: int) -> None:
        cur = self.conn.execute("PRAGMA journal_mode")
        cur_mode = cur.fetchone()[0]
        if wal_mode and cur_mode.lower() != "wal":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.commit()

    def _table_names(self) -> List[str]:
        cur = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return [r["name"] for r in cur.fetchall()]

    def _schema_version(self) -> int:
        if "schema_meta" not in self._table_names():
            return 0
        row = self.conn.execute(
            "SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
        return int(row["value"]) if row else 0

    def _set_schema_version(self, v: int) -> None:
        self.conn.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(v),))

    def _migrate(self) -> None:
        """مهاجرت گام‌به‌گام طرح‌واره؛ هیچ داده‌ای در مهاجرت از بین نمی‌رود."""
        v = self._schema_version()
        tables = self._table_names()
        if v == 0 and "experience" not in tables:
            # پایگاه تازه: مستقیم نسخهٔ ۲
            self.conn.executescript(f"""
                CREATE TABLE schema_meta (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE experience ({_EXPERIENCE_COLS});
                CREATE INDEX idx_experience_tag ON experience(tag);
                CREATE INDEX idx_experience_state ON experience(state_key);
                CREATE INDEX idx_experience_created ON experience(created_at);
                CREATE UNIQUE INDEX idx_experience_dedup
                    ON experience(tag, payload_hash);
                CREATE TABLE association (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'co-occurrence',
                    weight REAL NOT NULL DEFAULT 0.0,
                    support INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(src_id, dst_id, kind)
                );
                CREATE INDEX idx_assoc_src ON association(src_id);
                CREATE INDEX idx_assoc_dst ON association(dst_id);
                CREATE TABLE semantic_fact (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    evidence_count INTEGER NOT NULL DEFAULT 0,
                    evidence TEXT NOT NULL DEFAULT '[]',
                    origin TEXT NOT NULL DEFAULT 'internal',
                    validation_status TEXT NOT NULL DEFAULT 'unverified'
                        CHECK (validation_status IN ('verified','unverified','contradicted')),
                    history TEXT NOT NULL DEFAULT '[]',
                    superseded_by TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(subject, predicate, object)
                );
                CREATE TABLE skill (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    benchmark TEXT NOT NULL DEFAULT '{{}}',
                    dependencies TEXT NOT NULL DEFAULT '[]',
                    parent_version INTEGER,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    UNIQUE(name, version)
                );
                CREATE TABLE event_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    channel TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT 'info',
                    event_type TEXT NOT NULL,
                    data TEXT NOT NULL DEFAULT '{{}}'
                );
                CREATE INDEX idx_event_ts ON event_log(ts);
                CREATE TABLE consolidation_log (
                    id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    action TEXT NOT NULL,
                    fact_ids TEXT NOT NULL DEFAULT '[]',
                    detail TEXT NOT NULL DEFAULT '{{}}'
                );
                CREATE TABLE goal (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    priority REAL NOT NULL DEFAULT 0.5,
                    parent_id TEXT,
                    progress REAL NOT NULL DEFAULT 0.0,
                    criteria TEXT NOT NULL DEFAULT '{{}}',
                    authorization TEXT NOT NULL DEFAULT 'internal',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE decision_log (
                    id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    context TEXT NOT NULL,
                    memories TEXT NOT NULL DEFAULT '[]',
                    evidence TEXT NOT NULL DEFAULT '[]',
                    strategy TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    expected TEXT NOT NULL DEFAULT '',
                    actual TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE routine (
                    routine_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    dependencies TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX idx_routine_status ON routine(status);
            """)
            self._create_phase3_tables()
            self._set_schema_version(SCHEMA_VERSION)
            self.conn.commit()
            return
        if v == 0 and "experience" in tables:
            # پایگاه TEK01.2 (نسخهٔ بدون schema_meta): مهاجرت v1 -> v2
            self.conn.executescript("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            cols = {r["name"] for r in
                    self.conn.execute("PRAGMA table_info(experience)").fetchall()}
            add_cols = {
                "payload_hash": "TEXT NOT NULL DEFAULT ''",
                "state_key": "TEXT", "action": "INTEGER", "reward": "REAL",
                "next_state": "TEXT", "done": "INTEGER",
                "importance": "REAL NOT NULL DEFAULT 0.5",
                "confidence": "REAL NOT NULL DEFAULT 0.5",
                "temporal_state": "TEXT NOT NULL DEFAULT 'past'",
                "origin": "TEXT NOT NULL DEFAULT 'internal'",
                "source": "TEXT NOT NULL DEFAULT 'local'",
                "validation_status": "TEXT NOT NULL DEFAULT 'verified'",
                "evidence": "TEXT NOT NULL DEFAULT '[]'",
                "access_count": "INTEGER NOT NULL DEFAULT 0",
                "last_access": "REAL NOT NULL DEFAULT 0",
                "occurrences": "INTEGER NOT NULL DEFAULT 1",
                "archived": "INTEGER NOT NULL DEFAULT 0",
                "kind": "TEXT NOT NULL DEFAULT 'transition'",
            }
            for name, decl in add_cols.items():
                if name not in cols:
                    self.conn.execute(f"ALTER TABLE experience ADD COLUMN {name} {decl}")
            # پرکردن هش برای رکوردهای قدیمی (شناسایی تکرارها) - هش در پایتون محاسبه می‌شود
            for row in self.conn.execute("SELECT id, payload FROM experience WHERE payload_hash=''").fetchall():
                self.conn.execute("UPDATE experience SET payload_hash=? WHERE id=?",
                                  (Experience.hash_payload(row["payload"]), row["id"]))
            self.conn.executescript("""
                CREATE INDEX IF NOT EXISTS idx_experience_tag ON experience(tag);
                CREATE INDEX IF NOT EXISTS idx_experience_state ON experience(state_key);
                CREATE INDEX IF NOT EXISTS idx_experience_created ON experience(created_at);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_experience_dedup ON experience(tag, payload_hash);
            """)
            self._create_aux_tables()
            self._set_schema_version(SCHEMA_VERSION)
            self.conn.commit()
            return
        if v == 2 and v < SCHEMA_VERSION:
            # TEK01.4.1: جدول روتین نسخه‌دار - هیچ داده‌ای حذف نمی‌شود
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS routine (
                    routine_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    dependencies TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_routine_status ON routine(status);
            """)
            self._set_schema_version(3)
            self.conn.commit()
            v = self._schema_version()
        if v == 3 and v < SCHEMA_VERSION:
            # TEK01.6 Phase 3 (schema v4): additive tables only — retrieval
            # history + lifecycle watermarks. No existing column or row is
            # touched; backup/restore compatibility is preserved.
            self._create_phase3_tables()
            self._set_schema_version(SCHEMA_VERSION)
            self.conn.commit()
            return
        if v == SCHEMA_VERSION:
            self.conn.commit()
            return
        raise MemoryStoreError(f"نسخهٔ طرح‌وارهٔ ناشناخته: {v}")

    def _create_aux_tables(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS association (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_id TEXT NOT NULL, dst_id TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'co-occurrence',
                weight REAL NOT NULL DEFAULT 0.0,
                support INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                UNIQUE(src_id, dst_id, kind)
            );
            CREATE INDEX IF NOT EXISTS idx_assoc_src ON association(src_id);
            CREATE INDEX IF NOT EXISTS idx_assoc_dst ON association(dst_id);
            CREATE TABLE IF NOT EXISTS semantic_fact (
                id TEXT PRIMARY KEY,
                subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.5,
                evidence_count INTEGER NOT NULL DEFAULT 0,
                evidence TEXT NOT NULL DEFAULT '[]',
                origin TEXT NOT NULL DEFAULT 'internal',
                validation_status TEXT NOT NULL DEFAULT 'unverified'
                    CHECK (validation_status IN ('verified','unverified','contradicted')),
                history TEXT NOT NULL DEFAULT '[]',
                superseded_by TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                UNIQUE(subject, predicate, object)
            );
            CREATE TABLE IF NOT EXISTS skill (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL,
                payload TEXT NOT NULL, benchmark TEXT NOT NULL DEFAULT '{}',
                dependencies TEXT NOT NULL DEFAULT '[]', parent_version INTEGER,
                active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL,
                UNIQUE(name, version)
            );
            CREATE TABLE IF NOT EXISTS event_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                channel TEXT NOT NULL, level TEXT NOT NULL DEFAULT 'info',
                event_type TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_event_ts ON event_log(ts);
            CREATE TABLE IF NOT EXISTS consolidation_log (
                id TEXT PRIMARY KEY, ts REAL NOT NULL, action TEXT NOT NULL,
                fact_ids TEXT NOT NULL DEFAULT '[]', detail TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS goal (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active', priority REAL NOT NULL DEFAULT 0.5,
                parent_id TEXT, progress REAL NOT NULL DEFAULT 0.0,
                criteria TEXT NOT NULL DEFAULT '{}',
                authorization TEXT NOT NULL DEFAULT 'internal',
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decision_log (
                id TEXT PRIMARY KEY, ts REAL NOT NULL, context TEXT NOT NULL,
                memories TEXT NOT NULL DEFAULT '[]', evidence TEXT NOT NULL DEFAULT '[]',
                strategy TEXT NOT NULL DEFAULT '', confidence REAL NOT NULL DEFAULT 0.0,
                expected TEXT NOT NULL DEFAULT '', actual TEXT NOT NULL DEFAULT ''
            );
        """)
        self._create_phase3_tables()

    def _create_phase3_tables(self) -> None:
        """TEK01.6 schema v4 additive tables (retrieval history, lifecycle)."""
        self.conn.executescript(_MEMORY_ACCESS_DDL)
        self.conn.executescript(_LIFECYCLE_STATE_DDL)

    @contextmanager
    def transaction(self):
        """تراکنش صریح: در خطا rollback کامل؛ در موفقیت commit."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.rollback()
            raise
        else:
            self.conn.commit()

    # ---------- تجربه‌ها (حافظهٔ اپیزودیک) ----------
    def store_experience(self, exp: Experience, *, dedup: bool = True) -> Tuple[str, bool]:
        """ثبت تجربه با تشخیص تکرار (ترمیم B4).

        خروجی: (شناسه، آیا تکراری بود). در تکرار، occurrences و access_count
        افزایش می‌یابد تا بسامد واقعی تجربه حفظ شود (ورودی تثبیت فاز ۳.۳).
        """
        now = time.time()
        if exp.created_at <= 0:
            exp.created_at = now
        if not exp.id:
            exp.id = uuid.uuid4().hex
        if not exp.last_access:
            exp.last_access = exp.created_at
        if exp.temporal_state not in VALID_TEMPORAL:
            raise MemoryStoreError(f"وضعیت زمانی نامعتبر: {exp.temporal_state}")
        if exp.validation_status not in VALID_VALIDATION:
            raise MemoryStoreError(f"وضعیت اعتبار نامعتبر: {exp.validation_status}")
        row = exp.to_row()
        row["payload_hash"] = Experience.hash_payload(row["payload"])
        if dedup:
            existing = self.conn.execute(
                "SELECT id FROM experience WHERE tag=? AND payload_hash=?",
                (row["tag"], row["payload_hash"])).fetchone()
            if existing:
                self.conn.execute(
                    "UPDATE experience SET occurrences=occurrences+1, last_access=? WHERE id=?",
                    (now, existing["id"]))
                self.conn.commit()
                return existing["id"], True
        cols = ", ".join(row.keys())
        marks = ", ".join(["?"] * len(row))
        self.conn.execute(f"INSERT INTO experience ({cols}) VALUES ({marks})", list(row.values()))
        self.conn.commit()
        return exp.id, False

    def store_many(self, exps: Iterable[Experience], *, dedup: bool = True) -> Tuple[int, int]:
        """درج دسته‌ای در یک تراکنش واحد (بهینه‌سازی fsync)."""
        inserted, duplicated = 0, 0
        now = time.time()
        with self.transaction() as cx:
            for exp in exps:
                if exp.created_at <= 0:
                    exp.created_at = now
                if not exp.id:
                    exp.id = uuid.uuid4().hex
                if not exp.last_access:
                    exp.last_access = exp.created_at
                row = exp.to_row()
                row["payload_hash"] = Experience.hash_payload(row["payload"])
                if dedup:
                    ex = cx.execute("SELECT id FROM experience WHERE tag=? AND payload_hash=?",
                                    (row["tag"], row["payload_hash"])).fetchone()
                    if ex:
                        cx.execute("UPDATE experience SET occurrences=occurrences+1, last_access=? WHERE id=?",
                                   (now, ex["id"]))
                        duplicated += 1
                        continue
                cols = ", ".join(row.keys())
                marks = ", ".join(["?"] * len(row))
                cx.execute(f"INSERT INTO experience ({cols}) VALUES ({marks})", list(row.values()))
                inserted += 1
        return inserted, duplicated

    @staticmethod
    def _exp_from_row(r: sqlite3.Row) -> Experience:
        return Experience(
            id=r["id"], tag=r["tag"], payload=r["payload"],
            payload_hash=r["payload_hash"], state_key=r["state_key"],
            action=r["action"], reward=r["reward"], next_state=r["next_state"],
            done=r["done"], importance=r["importance"], confidence=r["confidence"],
            temporal_state=r["temporal_state"], origin=r["origin"], source=r["source"],
            validation_status=r["validation_status"],
            evidence=json.loads(r["evidence"] or "[]"),
            access_count=r["access_count"], last_access=r["last_access"],
            occurrences=r["occurrences"], archived=r["archived"], kind=r["kind"],
            created_at=r["created_at"],
        )

    def get_experience(self, exp_id: str) -> Optional[Experience]:
        r = self.conn.execute("SELECT * FROM experience WHERE id=?", (exp_id,)).fetchone()
        return self._exp_from_row(r) if r else None

    def query_experiences(self, *, tag: Optional[str] = None, state_key: Optional[str] = None,
                          kind: Optional[str] = None, since: Optional[float] = None,
                          until: Optional[float] = None, min_importance: Optional[float] = None,
                          validation_status: Optional[str] = None,
                          temporal_state: Optional[str] = None,
                          include_archived: bool = False, limit: int = 100,
                          order: str = "created_at DESC") -> List[Experience]:
        q = ["SELECT * FROM experience WHERE 1=1"]
        args: List[Any] = []
        if tag is not None:
            q.append("AND tag=?"); args.append(tag)
        if state_key is not None:
            q.append("AND state_key=?"); args.append(state_key)
        if kind is not None:
            q.append("AND kind=?"); args.append(kind)
        if since is not None:
            q.append("AND created_at>=?"); args.append(since)
        if until is not None:
            q.append("AND created_at<=?"); args.append(until)
        if min_importance is not None:
            q.append("AND importance>=?"); args.append(min_importance)
        if validation_status is not None:
            q.append("AND validation_status=?"); args.append(validation_status)
        if temporal_state is not None:
            q.append("AND temporal_state=?"); args.append(temporal_state)
        if not include_archived:
            q.append("AND archived=0")
        q.append(f"ORDER BY {order} LIMIT ?")
        args.append(int(limit))
        rows = self.conn.execute(" ".join(q), args).fetchall()
        return [self._exp_from_row(r) for r in rows]

    def touch(self, exp_ids: List[str]) -> int:
        """ثبت بازیابی: افزایش access_count و به‌روزرسانی last_access (ورودی فراموشی سازگار)."""
        if not exp_ids:
            return 0
        now = time.time()
        with self.transaction() as cx:
            for eid in exp_ids:
                cx.execute("UPDATE experience SET access_count=access_count+1, last_access=? WHERE id=?",
                           (now, eid))
        # TEK01.6 Phase 3: same path also persists the bounded retrieval
        # history used by ACT-R base-level activations (success=True —
        # touch() is only called for items actually returned/used).
        for eid in exp_ids:
            self.record_access(eid, ts=now, success=True, kind="episodic")
        return len(exp_ids)

    # ---------- TEK01.6 Phase 3: bounded retrieval history ----------
    def record_access(self, node_id: str, *, ts: Optional[float] = None,
                      success: bool = True, context: str = "",
                      kind: str = "episodic", keep_last: int = 8) -> int:
        """Persist one bounded retrieval-history row for ``node_id``.

        Used by episodic retrieval (ACT-R presentation times) and by
        association retrieval tracking (kind='association'). The table is
        bounded: only the ``keep_last`` most recent rows per node survive
        (older rows are deleted in the same transaction). Returns the
        number of rows kept for this node after the trim.
        """
        t = float(ts) if ts is not None else time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO memory_access (node_id, ts, success, context, kind) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(node_id), t, 1 if success else 0, str(context), str(kind)))
            cx.execute(
                "DELETE FROM memory_access WHERE node_id=? AND id NOT IN "
                "(SELECT id FROM memory_access WHERE node_id=? "
                " ORDER BY ts DESC, id DESC LIMIT ?)",
                (str(node_id), str(node_id), int(max(1, keep_last))))
            (n,) = cx.execute("SELECT COUNT(*) FROM memory_access WHERE node_id=?",
                              (str(node_id),)).fetchone()
        return int(n)

    def access_history(self, node_id: str, k: int = 8) -> List[Tuple[float, int]]:
        """Most recent retrieval times for a node: [(ts, success)] newest first."""
        rows = self.conn.execute(
            "SELECT ts, success FROM memory_access WHERE node_id=? "
            "ORDER BY ts DESC, id DESC LIMIT ?", (str(node_id), int(k))).fetchall()
        return [(float(r["ts"]), int(r["success"])) for r in rows]

    def access_stats(self, node_id: str) -> Dict[str, int]:
        """Aggregate retrieval stats for a node (over the bounded history)."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(success),0) AS s "
            "FROM memory_access WHERE node_id=?", (str(node_id),)).fetchone()
        return {"n": int(row["n"]), "n_success": int(row["s"])}

    def set_lifecycle_state(self, key: str, value: str) -> None:
        """Persist a lifecycle watermark (e.g., consolidation progress)."""
        now = time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO lifecycle_state (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (str(key), str(value), now))

    def get_lifecycle_state(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM lifecycle_state WHERE key=?",
                                (str(key),)).fetchone()
        return row["value"] if row else None

    def trim_event_log(self, keep_recent: int = 5000) -> int:
        """Bounded telemetry: keep only the most recent event rows."""
        with self.transaction() as cx:
            cur = cx.execute(
                "DELETE FROM event_log WHERE id NOT IN "
                "(SELECT id FROM event_log ORDER BY ts DESC, id DESC LIMIT ?)",
                (int(max(0, keep_recent)),))
            return cur.rowcount

    def trim_decision_log(self, keep_recent: int = 2000) -> int:
        """Bounded telemetry: keep only the most recent decision rows."""
        with self.transaction() as cx:
            cur = cx.execute(
                "DELETE FROM decision_log WHERE id NOT IN "
                "(SELECT id FROM decision_log ORDER BY ts DESC, id DESC LIMIT ?)",
                (int(max(0, keep_recent)),))
            return cur.rowcount

    def dedup_transitions(self, *, dry_run: bool = True,
                          keep: str = "oldest") -> Dict[str, Any]:
        """Merge exact-duplicate transitions (same semantic tuple).

        Two active transitions are duplicates when they share
        (tag, state_key, action, next_state, done, reward). Duplicates are
        merged into the kept row: ``occurrences`` accumulates, and every
        other copy is soft-archived (never hard-deleted). ``dry_run=True``
        only reports what would happen. Returns a report dict.
        """
        rows = self.conn.execute(
            "SELECT id, tag, state_key, action, next_state, done, reward, occurrences, "
            "created_at FROM experience WHERE kind='transition' AND archived=0 "
            "ORDER BY created_at ASC").fetchall()
        groups: Dict[Tuple, List[sqlite3.Row]] = {}
        for r in rows:
            key = (r["tag"], r["state_key"], r["action"], r["next_state"],
                   r["done"], r["reward"])
            groups.setdefault(key, []).append(r)
        merge_plan: List[Tuple[str, List[str], int]] = []
        for key, members in groups.items():
            if len(members) < 2:
                continue
            if keep == "oldest":
                members.sort(key=lambda r: (r["created_at"], r["id"]))
            kept = members[0]
            dup_rows = members[1:]
            extra = sum(int(m["occurrences"]) for m in dup_rows)
            merge_plan.append((kept["id"],
                               [m["id"] for m in dup_rows], extra))
        if not dry_run:
            now = time.time()
            with self.transaction() as cx:
                for kept_id, dup_ids, extra in merge_plan:
                    cx.execute(
                        "UPDATE experience SET occurrences=occurrences+?, last_access=? "
                        "WHERE id=?", (int(extra), now, kept_id))
                    for did in dup_ids:
                        cx.execute("UPDATE experience SET archived=1 WHERE id=?", (did,))
            self.record_event("lifecycle", "dedup", data={
                "merged_groups": len(merge_plan),
                "archived_duplicates": sum(len(d) for _, d, _ in merge_plan)})
        return {"duplicate_groups": len(merge_plan),
                "duplicates": sum(len(d) for _, d, _ in merge_plan),
                "dry_run": bool(dry_run),
                "plan": [{"kept": k, "duplicates": d, "extra_occurrences": e}
                         for k, d, e in merge_plan[:20]]}

    def archive(self, exp_ids: List[str], unarchive: bool = False) -> int:
        """کمانچه/بازیابی نرم - فراموشی به‌صورت پیش‌فرض بازیابی‌پذیر است."""
        if not exp_ids:
            return 0
        flag = 0 if unarchive else 1
        with self.transaction() as cx:
            for eid in exp_ids:
                cx.execute("UPDATE experience SET archived=? WHERE id=?", (flag, eid))
        return len(exp_ids)

    def update_experience_importance(self, exp_id: str, importance: float) -> bool:
        """برچسب‌گذاری واقعی اهمیت (ورودی حفاظ فراموشی سازگار - TEK01.5.1 فاز ۵)."""
        if not (0.0 <= importance <= 1.0):
            raise ValueError("اهمیت باید در [0,1] باشد")
        with self.transaction() as cx:
            cur = cx.execute("UPDATE experience SET importance=? WHERE id=?",
                             (float(importance), exp_id))
            return cur.rowcount > 0

    def count_experiences(self, *, kind: Optional[str] = None,
                          include_archived: bool = True) -> int:
        """شمارش تجربه‌ها (نشانwater تثبیت افزایشی - TEK01.5.1 فاز ۵)."""
        q = ["SELECT COUNT(*) AS n FROM experience WHERE 1=1"]
        args: List[Any] = []
        if kind is not None:
            q.append("AND kind=?")
            args.append(kind)
        if not include_archived:
            q.append("AND archived=0")
        row = self.conn.execute(" ".join(q), args).fetchone()
        return int(row["n"]) if row else 0

    def hard_delete(self, exp_ids: List[str]) -> int:
        """حذف قطعی - فقط با فراخوانی صریح (فراموشی پیش‌فرض نرم است)."""
        if not exp_ids:
            return 0
        with self.transaction() as cx:
            n = 0
            for eid in exp_ids:
                cur = cx.execute("DELETE FROM experience WHERE id=?", (eid,))
                n += cur.rowcount
        return n

    # ---------- سازگاری رو به عقب (API نسخهٔ TEK01.2) ----------
    def store(self, tag: str, payload: str) -> str:
        exp_id, _ = self.store_experience(Experience(tag=tag, payload=payload))
        return exp_id

    def recall_by_tag(self, tag: str, limit: int = 100) -> List[Experience]:
        return self.query_experiences(tag=tag, limit=limit)

    def forget_below_relevance(self, tag: str, keep_latest: int) -> int:
        """مکانیزم فراموشی قدیمی TEK01.2 (حذف قطعی قدیمی‌ها) - حفظ رفتار گذشته."""
        cur = self.conn.execute(
            "SELECT id FROM experience WHERE tag=? AND archived=0 "
            "ORDER BY created_at DESC LIMIT -1 OFFSET ?", (tag, keep_latest))
        ids = [row["id"] for row in cur.fetchall()]
        return self.hard_delete(ids)

    def count(self) -> int:
        (n,) = self.conn.execute("SELECT COUNT(*) FROM experience").fetchone()
        return int(n)

    # ---------- تداعی‌ها (گراف سبک) ----------
    def add_association(self, src_id: str, dst_id: str, kind: str, weight: float,
                        support_delta: int = 0) -> None:
        if src_id == dst_id:
            return
        now = time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO association (src_id, dst_id, kind, weight, support, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(src_id, dst_id, kind) DO UPDATE SET "
                "weight=excluded.weight, support=support+excluded.support, updated_at=excluded.updated_at",
                (src_id, dst_id, kind, float(weight), int(support_delta), now, now))

    def bump_association(self, src_id: str, dst_id: str, kind: str, strengthen: float,
                         support_delta: int = 1) -> None:
        """تقویت هبیایی: w <- w + eta*(1-w) در تقویت، واپاشی در تضعیف."""
        row = self.conn.execute(
            "SELECT weight, support FROM association WHERE src_id=? AND dst_id=? AND kind=?",
            (src_id, dst_id, kind)).fetchone()
        now = time.time()
        with self.transaction() as cx:
            if row is None:
                w = max(0.0, min(1.0, strengthen))
                cx.execute(
                    "INSERT INTO association (src_id, dst_id, kind, weight, support, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (src_id, dst_id, kind, w, max(0, support_delta), now, now))
            else:
                w = row["weight"]
                w2 = max(0.0, min(1.0, w + strengthen))
                cx.execute(
                    "UPDATE association SET weight=?, support=support+?, updated_at=? "
                    "WHERE src_id=? AND dst_id=? AND kind=?",
                    (w2, max(0, support_delta), now, src_id, dst_id, kind))

    def decay_all_associations(self, rate: float) -> int:
        now = time.time()
        with self.transaction() as cx:
            cur = cx.execute(
                "UPDATE association SET weight=MAX(0.0, weight-?), updated_at=? WHERE weight>0",
                (float(rate), now))
            return cur.rowcount

    def get_associations_from(self, node_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM association WHERE src_id=? ORDER BY weight DESC", (node_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_all_associations(self, limit: int = 1000) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM association ORDER BY weight DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def prune_weak_associations(self, below_weight: float) -> int:
        with self.transaction() as cx:
            cur = cx.execute("DELETE FROM association WHERE weight < ?", (float(below_weight),))
            return cur.rowcount

    def delete_association(self, src_id: str, dst_id: str, kind: str) -> bool:
        """حذف هدفمند یک یال مشخص (برای مهار درجهٔ گره‌ها)."""
        with self.transaction() as cx:
            cur = cx.execute(
                "DELETE FROM association WHERE src_id=? AND dst_id=? AND kind=?",
                (src_id, dst_id, kind))
            return cur.rowcount > 0

    def node_degree(self, node_id: str) -> int:
        (n,) = self.conn.execute(
            "SELECT COUNT(*) FROM association WHERE src_id=? OR dst_id=?",
            (node_id, node_id)).fetchone()
        return int(n)

    # ---------- واقعیت‌های معنایی (با منشأ و تناقض) ----------
    def upsert_fact(self, subject: str, predicate: str, object_: str, confidence: float,
                    evidence_ids: List[str], origin: str = "internal",
                    validation_status: str = "unverified") -> Tuple[str, bool]:
        """ثبت واقعیت؛ تناقض‌ها حذف نمی‌شوند: هر (subject,predicate,object) یک ردیف مستقل است.

        بازگشت: (شناسه واقعیت، آیا جدید بود). اطمینان با پیشین موجود ادغام می‌شود.
        """
        now = time.time()
        fid = uuid.uuid4().hex
        ev_json = json.dumps(list(evidence_ids), ensure_ascii=False)
        with self.transaction() as cx:
            row = cx.execute(
                "SELECT id, confidence, evidence, history, evidence_count FROM semantic_fact "
                "WHERE subject=? AND predicate=? AND object=?",
                (subject, predicate, object_)).fetchone()
            if row:
                old_ev = json.loads(row["evidence"] or "[]")
                merged = list(dict.fromkeys(old_ev + list(evidence_ids)))
                # ادغام اطمینان: میانگین وزنی بر پایهٔ تعداد شواهد
                n_old, n_new = max(1, row["evidence_count"]), max(1, len(evidence_ids))
                c = (row["confidence"] * n_old + float(confidence) * n_new) / (n_old + n_new)
                hist = json.loads(row["history"] or "[]")
                hist.append({"ts": now, "action": "reinforce", "confidence_in": float(confidence)})
                cx.execute(
                    "UPDATE semantic_fact SET confidence=?, evidence_count=evidence_count+?, "
                    "evidence=?, history=?, updated_at=? WHERE id=?",
                    (float(c), len(evidence_ids), json.dumps(merged, ensure_ascii=False),
                     json.dumps(hist, ensure_ascii=False), now, row["id"]))
                return row["id"], False
            cx.execute(
                "INSERT INTO semantic_fact (id, subject, predicate, object, confidence, "
                "evidence_count, evidence, origin, validation_status, history, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (fid, subject, predicate, object_, float(confidence), len(evidence_ids),
                 ev_json, origin, validation_status, "[]", now, now))
            return fid, True

    @staticmethod
    def _fact_from_row(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["evidence"] = json.loads(d["evidence"] or "[]")
        d["history"] = json.loads(d["history"] or "[]")
        return d

    def get_facts(self, *, subject: Optional[str] = None, predicate: Optional[str] = None,
                  object_: Optional[str] = None, include_superseded: bool = False,
                  limit: int = 100) -> List[Dict[str, Any]]:
        q = ["SELECT * FROM semantic_fact WHERE 1=1"]
        args: List[Any] = []
        if subject is not None:
            q.append("AND subject=?"); args.append(subject)
        if predicate is not None:
            q.append("AND predicate=?"); args.append(predicate)
        if object_ is not None:
            q.append("AND object=?"); args.append(object_)
        if not include_superseded:
            q.append("AND superseded_by IS NULL")
        q.append("ORDER BY confidence DESC LIMIT ?")
        args.append(int(limit))
        return [self._fact_from_row(r) for r in self.conn.execute(" ".join(q), args).fetchall()]

    def get_fact(self, fact_id: str) -> Optional[Dict[str, Any]]:
        r = self.conn.execute("SELECT * FROM semantic_fact WHERE id=?", (fact_id,)).fetchone()
        return self._fact_from_row(r) if r else None

    def supersede_fact(self, fact_id: str, by_fact_id: str, rationale: str) -> None:
        """حل تناقض فقط با دلیل صریح؛ تاریخچه حفظ می‌شود - هیچ حذف خاموشی رخ نمی‌دهد."""
        now = time.time()
        with self.transaction() as cx:
            row = cx.execute("SELECT history FROM semantic_fact WHERE id=?", (fact_id,)).fetchone()
            hist = json.loads(row["history"] or "[]") if row else []
            hist.append({"ts": now, "action": "superseded", "by": by_fact_id,
                         "rationale": rationale})
            cx.execute("UPDATE semantic_fact SET superseded_by=?, history=?, updated_at=? "
                       "WHERE id=?", (by_fact_id, json.dumps(hist, ensure_ascii=False), now, fact_id))

    def mark_fact_contradicted(self, fact_id: str) -> None:
        now = time.time()
        with self.transaction() as cx:
            row = cx.execute("SELECT history FROM semantic_fact WHERE id=?", (fact_id,)).fetchone()
            hist = json.loads(row["history"] or "[]") if row else []
            hist.append({"ts": now, "action": "marked_contradicted"})
            cx.execute("UPDATE semantic_fact SET validation_status='contradicted', history=?, "
                       "updated_at=? WHERE id=?",
                       (json.dumps(hist, ensure_ascii=False), now, fact_id))

    # ---------- مهارت‌های نسخه‌دار ----------
    def save_skill(self, name: str, payload: str, benchmark: Dict[str, Any],
                   dependencies: List[str] = [], parent_version: Optional[int] = None) -> int:
        now = time.time()
        with self.transaction() as cx:
            (maxv,) = cx.execute("SELECT COALESCE(MAX(version), 0) FROM skill WHERE name=?",
                                 (name,)).fetchone()
            version = int(maxv) + 1
            cx.execute("UPDATE skill SET active=0 WHERE name=?", (name,))
            cx.execute(
                "INSERT INTO skill (id, name, version, payload, benchmark, dependencies, "
                "parent_version, active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (f"{name}#v{version}", name, version, payload,
                 json.dumps(benchmark, ensure_ascii=False),
                 json.dumps(dependencies, ensure_ascii=False), parent_version, now))
            return version

    def load_skill(self, name: str, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        if version is None:
            row = self.conn.execute(
                "SELECT * FROM skill WHERE name=? AND active=1 ORDER BY version DESC LIMIT 1",
                (name,)).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM skill WHERE name=? AND version=?", (name, version)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["benchmark"] = json.loads(d["benchmark"] or "{}")
        d["dependencies"] = json.loads(d["dependencies"] or "[]")
        return d

    def rollback_skill(self, name: str, to_version: int) -> bool:
        with self.transaction() as cx:
            row = cx.execute("SELECT id FROM skill WHERE name=? AND version=?",
                             (name, int(to_version))).fetchone()
            if not row:
                return False
            cx.execute("UPDATE skill SET active=0 WHERE name=?", (name,))
            cx.execute("UPDATE skill SET active=1 WHERE id=?", (row["id"],))
        return True

    def skill_history(self, name: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, version, benchmark, parent_version, active, created_at "
            "FROM skill WHERE name=? ORDER BY version", (name,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["benchmark"] = json.loads(d["benchmark"] or "{}")
            out.append(d)
        return out

    # ---------- اهداف ----------
    # ---------- روتین‌های نسخه‌دار (TEK01.4.1 فاز ۲) ----------
    def upsert_routine(self, routine_id: str, version: int, payload: str,
                       status: str = "active", dependencies: Optional[List[str]] = None
                       ) -> None:
        now = time.time()
        self.conn.execute(
            "INSERT INTO routine (routine_id, version, payload, status, dependencies,"
            " created_at, updated_at) VALUES (?,?,?,?,?,?,?)"
            " ON CONFLICT(routine_id) DO UPDATE SET version=excluded.version,"
            " payload=excluded.payload, status=excluded.status,"
            " dependencies=excluded.dependencies, updated_at=excluded.updated_at",
            (routine_id, int(version), payload, status,
             json.dumps(dependencies or []), now, now))
        self.conn.commit()

    def get_routine(self, routine_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM routine WHERE routine_id=?",
                                (routine_id,)).fetchone()
        return dict(row) if row else None

    def get_routines(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        if status is None:
            rows = self.conn.execute("SELECT * FROM routine ORDER BY routine_id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM routine WHERE status=? ORDER BY routine_id",
                (status,)).fetchall()
        return [dict(r) for r in rows]

    def count_routines(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM routine").fetchone()[0])

    def add_goal(self, title: str, priority: float = 0.5, parent_id: Optional[str] = None,
                 criteria: Optional[Dict[str, Any]] = None, authorization: str = "internal",
                 goal_id: Optional[str] = None) -> str:
        now = time.time()
        gid = goal_id or uuid.uuid4().hex
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO goal (id, title, status, priority, parent_id, progress, criteria, "
                "authorization, created_at, updated_at) VALUES (?, ?, 'active', ?, ?, 0.0, ?, ?, ?, ?)",
                (gid, title, float(priority), parent_id,
                 json.dumps(criteria or {}, ensure_ascii=False), authorization, now, now))
        return gid

    def update_goal(self, goal_id: str, *, progress: Optional[float] = None,
                    status: Optional[str] = None, priority: Optional[float] = None) -> bool:
        now = time.time()
        with self.transaction() as cx:
            row = cx.execute("SELECT id FROM goal WHERE id=?", (goal_id,)).fetchone()
            if not row:
                return False
            if progress is not None:
                cx.execute("UPDATE goal SET progress=?, updated_at=? WHERE id=?",
                           (float(progress), now, goal_id))
            if status is not None:
                cx.execute("UPDATE goal SET status=?, updated_at=? WHERE id=?",
                           (status, now, goal_id))
            if priority is not None:
                cx.execute("UPDATE goal SET priority=?, updated_at=? WHERE id=?",
                           (float(priority), now, goal_id))
        return True

    def get_goals(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        q = "SELECT * FROM goal WHERE (? IS NULL OR status=?) ORDER BY priority DESC, created_at"
        rows = self.conn.execute(q, (status, status)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["criteria"] = json.loads(d["criteria"] or "{}")
            out.append(d)
        return out

    # ---------- تثبیت، تصمیم، رویداد ----------
    def log_consolidation(self, action: str, fact_ids: List[str],
                          detail: Optional[Dict[str, Any]] = None) -> str:
        cid = uuid.uuid4().hex
        now = time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO consolidation_log (id, ts, action, fact_ids, detail) VALUES (?, ?, ?, ?, ?)",
                (cid, now, action, json.dumps(fact_ids, ensure_ascii=False),
                 json.dumps(detail or {}, ensure_ascii=False)))
        return cid

    def get_consolidation_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM consolidation_log ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["fact_ids"] = json.loads(d["fact_ids"] or "[]")
            d["detail"] = json.loads(d["detail"] or "{}")
            out.append(d)
        return out

    def undo_consolidation(self, cid: str, rationale: str = "consolidation undone") -> int:
        """بازگشت‌پذیری: واقعیت‌های ساخته‌شدهٔ یک تثبیت منسوخ می‌شوند (حذف نمی‌شوند)."""
        row = self.conn.execute("SELECT fact_ids FROM consolidation_log WHERE id=?", (cid,)).fetchone()
        if not row:
            return 0
        ids = json.loads(row["fact_ids"] or "[]")
        now = time.time()
        n = 0
        with self.transaction() as cx:
            for fid in ids:
                fr = cx.execute("SELECT history FROM semantic_fact WHERE id=?", (fid,)).fetchone()
                if not fr:
                    continue
                hist = json.loads(fr["history"] or "[]")
                hist.append({"ts": now, "action": "superseded",
                             "by": None, "rationale": rationale})
                cx.execute("UPDATE semantic_fact SET superseded_by='__undone__', history=?, "
                           "updated_at=? WHERE id=?",
                           (json.dumps(hist, ensure_ascii=False), now, fid))
                n += 1
        self.log_consolidation("undo", ids, {"original": cid, "rationale": rationale})
        return n

    def log_decision(self, context: str, memories: List[str], evidence: List[str],
                     strategy: str, confidence: float, expected: str, actual: str = "") -> str:
        did = uuid.uuid4().hex
        now = time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO decision_log (id, ts, context, memories, evidence, strategy, "
                "confidence, expected, actual) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (did, now, context, json.dumps(memories, ensure_ascii=False),
                 json.dumps(evidence, ensure_ascii=False), strategy, float(confidence),
                 expected, actual))
        return did

    def update_decision_actual(self, decision_id: str, actual: str) -> None:
        with self.transaction() as cx:
            cx.execute("UPDATE decision_log SET actual=? WHERE id=?", (actual, decision_id))

    def get_decisions(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM decision_log ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["memories"] = json.loads(d["memories"] or "[]")
            d["evidence"] = json.loads(d["evidence"] or "[]")
            out.append(d)
        return out

    def record_event(self, channel: str, event_type: str, level: str = "info",
                     data: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO event_log (ts, channel, level, event_type, data) VALUES (?, ?, ?, ?, ?)",
                (now, channel, level, event_type, json.dumps(data or {}, ensure_ascii=False)))

    def get_events(self, limit: int = 100, channel: Optional[str] = None,
                   level: Optional[str] = None, since: Optional[float] = None) -> List[Dict[str, Any]]:
        q = ["SELECT * FROM event_log WHERE 1=1"]
        args: List[Any] = []
        if channel:
            q.append("AND channel=?"); args.append(channel)
        if level:
            q.append("AND level=?"); args.append(level)
        if since is not None:
            q.append("AND ts>=?"); args.append(since)
        q.append("ORDER BY ts DESC LIMIT ?")
        args.append(int(limit))
        out = []
        for r in self.conn.execute(" ".join(q), args).fetchall():
            d = dict(r)
            d["data"] = json.loads(d["data"] or "{}")
            out.append(d)
        return out

    # ---------- نگهداشت، پشتیبان، یکپارچگی ----------
    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for table in ("experience", "association", "semantic_fact", "skill",
                      "event_log", "consolidation_log", "goal", "decision_log",
                      "memory_access", "lifecycle_state"):
            if table in self._table_names():
                (n,) = self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                counts[table] = int(n)
        (arch,) = self.conn.execute("SELECT COUNT(*) FROM experience WHERE archived=1").fetchone()
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {"counts": counts, "archived": int(arch), "db_bytes": db_size,
                "schema_version": self._schema_version()}

    def integrity_check(self) -> str:
        (res,) = self.conn.execute("PRAGMA integrity_check").fetchone()
        return str(res)

    def backup_to(self, path: str | Path) -> Path:
        """پشتیبان زنده با API بکاپ SQLite (امن حتی در حین کار)."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(str(dst))
        try:
            self.conn.backup(target)
            target.commit()
        finally:
            target.close()
        return dst

    def restore_from(self, path: str | Path) -> None:
        """بازیابی امن: بستن اتصال، جایگزینی فایل، بازگشایی و راستی‌آزمایی.

        هیچ اتصال بازی نباید حین جایگزینی فایل باز باشد (وگرنه checkpoint
        WAL محتوای تازه را با اسکیمای خالی بازنویسی می‌کند).
        """
        src = Path(path)
        if not src.exists():
            raise MemoryStoreError(f"فایل پشتیبان یافت نشد: {src}")
        self.conn.close()
        shutil.copy(str(src), str(self.db_path))
        # پاک‌سازی فایل‌های جانبی WAL قدیمی
        for suffix in ("-wal", "-shm"):
            side = self.db_path.with_name(self.db_path.name + suffix)
            if side.exists():
                side.unlink()
        self.conn = sqlite3.connect(
            str(self.db_path), timeout=self._busy_timeout_ms / 1000.0)
        self.conn.row_factory = sqlite3.Row
        self._apply_pragmas(self._wal_mode, self._busy_timeout_ms)
        self._migrate()
        if self.integrity_check() != "ok":
            raise MemoryStoreError("پشتیبان بازیابی‌شده از آزمون یکپارچگی نگذشت")

    def export_jsonl(self, path: str | Path) -> Path:
        """صادرات همهٔ جدول‌های اصلی به JSONL (قابل حمل بین سیستم‌ها)."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8") as fh:
            for table in ("experience", "association", "semantic_fact", "skill",
                          "consolidation_log", "goal", "decision_log", "event_log",
                          "memory_access", "lifecycle_state", "routine"):
                cur = self.conn.execute(f"SELECT * FROM {table}")
                cols = [d[0] for d in cur.description]
                for row in cur.fetchall():
                    fh.write(json.dumps({"__table": table,
                                         **{c: row[i] for i, c in enumerate(cols)}},
                                        ensure_ascii=False, default=str) + "\n")
        return dst

    def import_jsonl(self, path: str | Path, *, skip_duplicates: bool = True) -> Dict[str, int]:
        """واردات JSONL؛ رکوردهای تکراری نادیده گرفته می‌شوند."""
        src = Path(path)
        imported, skipped = 0, 0
        with src.open("r", encoding="utf-8") as fh:
            with self.transaction() as cx:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    table = rec.pop("__table")
                    cols = list(rec.keys())
                    vals = list(rec.values())
                    try:
                        marks = ", ".join(["?"] * len(cols))
                        cx.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({marks})", vals)
                        imported += 1
                    except sqlite3.IntegrityError:
                        if skip_duplicates:
                            skipped += 1
                        else:
                            raise
        return {"imported": imported, "skipped": skipped}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
