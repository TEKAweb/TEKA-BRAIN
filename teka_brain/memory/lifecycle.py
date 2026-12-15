"""TEK01.6 Phase 3.4 — Memory Lifecycle orchestrator.

One maintenance cycle coordinates the whole memory infrastructure with
explicit, reported, evidence-driven steps:

1.  **Incremental consolidation** — the Consolidator runs ``since`` a
    persisted watermark (``lifecycle_state`` key
    ``consolidation_watermark``) instead of rescanning the whole store;
    the first cycle without a watermark does one full pass and records
    it. Group statistics still accumulate through the fact upsert path,
    so incremental passes converge to the same knowledge as full passes
    (verified by test).
2.  **Association maintenance** — decay, weak-edge prune, per-node
    degree cap, and the total edge budget (bounded graph growth).
3.  **Retrieval-aware forgetting** — soft-archive lowest-retention
    experiences down to the configured budget; retention already mixes
    recency with usefulness, importance, confidence and graph relevance,
    and semantic-fact backing is protected. Useful information is never
    deleted merely because it is old (recency is one bounded factor of
    five; protection rails are tested).
4.  **Deduplication** — exact-duplicate transitions merge their
    ``occurrences`` into the oldest row; duplicates are soft-archived,
    never hard-deleted (recoverable).
5.  **Bounded telemetry** — event and decision logs are trimmed to
    configurable recency bounds so long runs cannot grow unbounded.
6.  **Quality report** — per-subsystem counts, growth, archived ratio,
    lifecycle state distribution (feeds metacognition).

Snapshot consistency: ``snapshot_and_verify`` takes a live backup and
verifies integrity plus row-count parity of the core tables, so an
interruption at any point still leaves a consistent, restorable store.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.forgetting import AdaptiveForgetting
from teka_brain.memory.semantic import SemanticMemory
from teka_brain.memory.store import MemoryStore

WATERMARK_KEY = "consolidation_watermark"

CORE_TABLES = ("experience", "association", "semantic_fact", "skill",
               "consolidation_log", "goal", "decision_log", "event_log",
               "memory_access", "lifecycle_state")


@dataclass
class LifecycleConfig:
    """Bounded-lifecycle policy (documented defaults).

    - ``experience_budget``: active-transition budget passed to
      forgetting (TEK01.5-scale default 20000; hardware target is a
      Windows-10-class 4 GB machine).
    - ``event_log_keep`` / ``decision_log_keep``: telemetry bounds.
    - ``dedup_apply``: exact-duplicate transitions are merged (soft).
    """

    experience_budget: int = 20000
    event_log_keep: int = 5000
    decision_log_keep: int = 2000
    dedup_apply: bool = True


@dataclass
class LifecycleReport:
    consolidation_facts_created: int = 0
    consolidation_facts_reinforced: int = 0
    consolidation_contradictions: int = 0
    consolidation_mode: str = "full"          # full | incremental
    assoc_maintenance: Dict[str, int] = field(default_factory=dict)
    forgetting_archived: int = 0
    forgetting_protected: int = 0
    dedup_groups: int = 0
    dedup_archived: int = 0
    trimmed_events: int = 0
    trimmed_decisions: int = 0
    quality: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "consolidation": {
                "mode": self.consolidation_mode,
                "facts_created": self.consolidation_facts_created,
                "facts_reinforced": self.consolidation_facts_reinforced,
                "contradictions": self.consolidation_contradictions,
            },
            "associations": self.assoc_maintenance,
            "forgetting": {"archived": self.forgetting_archived,
                           "protected": self.forgetting_protected},
            "dedup": {"groups": self.dedup_groups,
                      "archived": self.dedup_archived},
            "telemetry_trim": {"events": self.trimmed_events,
                               "decisions": self.trimmed_decisions},
            "quality": self.quality,
        }


class MemoryLifecycle:
    """Coordinates consolidation, associations, forgetting, dedup,
    telemetry bounds and quality reporting in one auditable cycle."""

    def __init__(self, store: MemoryStore, *,
                 episodic=None,
                 associations: Optional[AssociationEngine] = None,
                 consolidator: Optional[Consolidator] = None,
                 forgetting: Optional[AdaptiveForgetting] = None,
                 semantic: Optional[SemanticMemory] = None,
                 cfg: Optional[LifecycleConfig] = None) -> None:
        self.store = store
        self.episodic = episodic
        self.associations = associations or AssociationEngine(store)
        self.consolidator = consolidator or Consolidator(store)
        self.forgetting = forgetting or AdaptiveForgetting(store)
        self.semantic = semantic or SemanticMemory(store)
        self.cfg = cfg or LifecycleConfig()
        self.cycles_done = 0

    # ---------- cycle ----------
    def cycle(self, *, now: Optional[float] = None) -> LifecycleReport:
        t_now = float(now) if now is not None else time.time()
        rep = LifecycleReport()

        # 1. incremental consolidation (watermark-based)
        wm = self.store.get_lifecycle_state(WATERMARK_KEY)
        if wm is None:
            report = self.consolidator.consolidate_once()
            rep.consolidation_mode = "full"
        else:
            try:
                since = float(wm)
            except (TypeError, ValueError):
                since = 0.0
            report = self.consolidator.consolidate_since(since)
            rep.consolidation_mode = "incremental"
        self.store.set_lifecycle_state(WATERMARK_KEY, repr(t_now))
        rep.consolidation_facts_created = report.facts_created
        rep.consolidation_facts_reinforced = report.facts_reinforced
        rep.consolidation_contradictions = report.contradictions_flagged

        # 2. association maintenance (bounded graph)
        rep.assoc_maintenance = self.associations.maintenance_cycle()

        # 3. retrieval-aware forgetting down to the experience budget
        active = self.store.count_experiences(kind="transition",
                                              include_archived=False)
        if active > self.cfg.experience_budget:
            f_rep = self.forgetting.forget_to_budget(
                self.cfg.experience_budget, now=t_now)
            rep.forgetting_archived = f_rep.archived
            rep.forgetting_protected = f_rep.protected

        # 4. deduplication (soft archive, occurrences merged)
        if self.cfg.dedup_apply:
            d_rep = self.store.dedup_transitions(dry_run=False)
            rep.dedup_groups = d_rep["duplicate_groups"]
            rep.dedup_archived = d_rep["duplicates"]

        # 5. bounded telemetry
        rep.trimmed_events = self.store.trim_event_log(
            self.cfg.event_log_keep)
        rep.trimmed_decisions = self.store.trim_decision_log(
            self.cfg.decision_log_keep)

        # 6. quality report (feeds metacognition)
        rep.quality = self.quality_report()
        self.store.record_event("lifecycle", "cycle", data=rep.to_dict())
        self.cycles_done += 1
        return rep

    def quality_report(self) -> Dict[str, Any]:
        st = self.store.stats()
        return {
            "store": st,
            "semantic": self.semantic.knowledge_quality(),
            "associations": self.associations.stats(),
        }

    # ---------- snapshot consistency ----------
    def snapshot_and_verify(self, path) -> Dict[str, Any]:
        """Live backup + consistency verification (interruption safety).

        Verifies: integrity_check == "ok" on the backup, row-count parity
        of every core table between live store and backup. Raises
        ``MemoryStoreError`` (via the store) or ``ValueError`` on parity
        failure. Returns the verification report.
        """
        backup_path = self.store.backup_to(path)
        live_counts = {}
        for table in CORE_TABLES:
            (n,) = self.store.conn.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()
            live_counts[table] = int(n)
        import sqlite3 as _sq
        con = _sq.connect(str(backup_path))
        con.row_factory = _sq.Row
        try:
            (res,) = con.execute("PRAGMA integrity_check").fetchone()
            if str(res) != "ok":
                raise ValueError(f"backup integrity check failed: {res}")
            backup_counts = {}
            for table in CORE_TABLES:
                (n,) = con.execute(
                    f"SELECT COUNT(*) FROM {table}").fetchone()
                backup_counts[table] = int(n)
        finally:
            con.close()
        mismatch = {t: (live_counts[t], backup_counts[t])
                    for t in CORE_TABLES
                    if live_counts[t] != backup_counts[t]}
        if mismatch:
            raise ValueError(f"snapshot row-count mismatch: {mismatch}")
        self.store.record_event("lifecycle", "snapshot_verified", data={
            "tables": len(CORE_TABLES)})
        return {"backup": str(backup_path), "integrity": "ok",
                "tables_verified": len(CORE_TABLES),
                "row_counts": live_counts}
