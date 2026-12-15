"""حافظهٔ معنایی (Semantic Memory) - واقعیت‌ها با منشأ، اطمینان و تناقض.

هر واقعیت (subject, predicate, object) دارای:
- اطمینان برآوردی از شواهد (نه «احساس»، بلکه اندازه‌گیری)
- فهرست شناسهٔ تجربه‌های پشتیبان (منشأ دانش - فاز ۵.A)
- وضعیت اعتبار: verified / unverified / contradicted
- تاریخچهٔ کامل تغییرات و رقابت ادعاها (حل تناقض - فاز ۵.B)

اصل طراحی: تناقض هرگز خاموش بازنویسی نمی‌شود؛ ادعاهای رقیب کنار هم نگه
داشته می‌شوند تا شواهد کافی برای حل صریح فراهم شود. (الزام فاز ۵.B)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.memory.store import MemoryStore


class SemanticMemory:
    """حافظهٔ معنایی روی جدول semantic_fact."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # ---------- ثبت و تقویت ----------
    def assert_fact(self, subject: str, predicate: str, object_: str, confidence: float,
                    evidence_ids: List[str], origin: str = "internal",
                    validation_status: str = "unverified") -> Tuple[str, bool]:
        """ادعای یک واقعیت. اطمینان باید در [0,1] باشد؛ خلاف آن خطا می‌دهد.

        ادعاهای بیرونی باید با validation_status='unverified' وارد شوند
        (دروازهٔ فاز ۴) و هرگز مستقیماً verified نمی‌شوند.
        """
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(f"اطمینان خارج از [0,1]: {confidence}")
        if not subject or not predicate:
            raise ValueError("subject و predicate باید غیرخالی باشند")
        if validation_status == "verified" and origin != "internal":
            raise ValueError("دانش بیرونی هرگز مستقیماً verified ثبت نمی‌شود")
        return self.store.upsert_fact(subject, predicate, object_, confidence,
                                      evidence_ids, origin, validation_status)

    def reinforce(self, fact_id: str, evidence_delta: int = 1, confidence: float = 0.0) -> None:
        """تقویت با شواهد تازه؛ اطمینان تجمعی و سقف‌دار (هرگز ۱ قطعی نمی‌شود)."""
        fact = self.store.get_fact(fact_id)
        if not fact:
            return
        self.store.upsert_fact(fact["subject"], fact["predicate"], fact["object"],
                               max(fact["confidence"], confidence) if confidence else fact["confidence"],
                               [], "internal", fact["validation_status"])

    # ---------- پرس‌وجو ----------
    def query(self, *, subject: Optional[str] = None, predicate: Optional[str] = None,
              object_: Optional[str] = None, include_superseded: bool = False,
              limit: int = 100) -> List[Dict[str, Any]]:
        return self.store.get_facts(subject=subject, predicate=predicate, object_=object_,
                                    include_superseded=include_superseded, limit=limit)

    def lookup(self, subject: str, predicate: str) -> List[Dict[str, Any]]:
        """همهٔ ادعاهای رقیب یک (subject, predicate) - تناقض پنهان نمی‌ماند."""
        return self.query(subject=subject, predicate=predicate, include_superseded=True)

    def facts_for_state(self, state: int, limit: int = 20) -> List[Dict[str, Any]]:
        """واقعیت‌های تجمیع‌شدهٔ یک وضعیت (ترمیم TEK01.5.1-A3).

        ریشهٔ بی‌اثری (ممیزی فاز ۰): KnowledgeStage با subject زمینه
        (``gridworld:classic``) می‌پرسید در حالی‌که تثبیت با subject
        ``state:<s>`` می‌نویسد — خروجی همیشه تهی بود. این متد پرسشِ
        هم‌فرمت با تثبیت را استاندارد می‌کند.
        """
        return self.query(subject=f"state:{int(state)}", limit=limit)

    # ---------- تناقض ----------
    def detect_contradictions(self) -> List[Dict[str, Any]]:
        """فهرست جفت‌ادعاهای متناقض (همان subject+predicate، object متفاوت)."""
        facts = self.query(limit=10000, include_superseded=False)
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for f in facts:
            groups.setdefault((f["subject"], f["predicate"]), []).append(f)
        out = []
        for (subj, pred), items in groups.items():
            if len(items) > 1:
                out.append({"subject": subj, "predicate": pred, "claims": items})
        return out

    def resolve_contradiction(self, winner_id: str, rationale: str) -> bool:
        """حل صریح تناقض: ادعای برنده فعال می‌ماند، بقیه superseded (حفظ تاریخچه)."""
        winner = self.store.get_fact(winner_id)
        if not winner:
            return False
        rivals = [f for f in self.lookup(winner["subject"], winner["predicate"])
                  if f["id"] != winner_id]
        for r in rivals:
            self.store.supersede_fact(r["id"], winner_id, rationale)
        return True

    # ---------- آمار و شکاف دانش ----------
    def stats(self) -> Dict[str, Any]:
        facts = self.query(limit=100000, include_superseded=True)
        active = [f for f in facts if not f.get("superseded_by")]
        n = len(active)
        mean_conf = (sum(f["confidence"] for f in active) / n) if n else 0.0
        low_conf = sum(1 for f in active if f["confidence"] < 0.4)
        return {
            "total": len(facts), "active": n,
            "contradicted": sum(1 for f in active if f["validation_status"] == "contradicted"),
            "unverified": sum(1 for f in active if f["validation_status"] == "unverified"),
            "contradiction_groups": len(self.detect_contradictions()),
            "mean_confidence": mean_conf,
            "low_confidence": low_conf,
        }

    def knowledge_gaps(self, min_confidence: float = 0.4) -> List[Dict[str, Any]]:
        """واقعیت‌های با اطمینان کم - ورودی «شکاف دانش» فراشناخت."""
        return [f for f in self.query(limit=10000) if f["confidence"] < min_confidence]
