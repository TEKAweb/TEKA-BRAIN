"""حافظهٔ معنایی (Semantic Memory) - واقعیت‌ها با منشأ، اطمینان و تناقض.

هر واقعیت (subject, predicate, object) دارای:
- اطمینان برآوردی از شواهد (نه «احساس»، بلکه اندازه‌گیری)
- فهرست شناسهٔ تجربه‌های پشتیبان (منشأ دانش - فاز ۵.A)
- وضعیت اعتبار: verified / unverified / contradicted
- تاریخچهٔ کامل تغییرات و رقابت ادعاها (حل تناقض - فاز ۵.B)

اصل طراحی: تناقض هرگز خاموش بازنویسی نمی‌شود؛ ادعاهای رقیب کنار هم نگه
داشته می‌شوند تا شواهد کافی برای حل صریح فراهم شود. (الزام فاز ۵.B)

TEK01.6 Phase 3.3 — knowledge lifecycle (explicit, auditable):
- verified | unverified | contradicted | superseded are the four states.
- Evidence updates are explicit records (``record_evidence``), never a
  silent overwrite; every transition is appended to the fact history.
- Promotion of unverified knowledge to verified is an explicit,
  rationale-recorded act (``promote_to_verified``) that is *forbidden*
  for external-origin facts — the Phase 1.1 trust boundary is preserved
  at the memory layer, not only at the decision layer.
- Contradiction resolution stays explicit and reportable; a
  report-only proposal (``contradiction_resolution_proposal``) can be
  inspected without mutating anything.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.memory.store import MemoryStore

VALIDATION_BASE = {"verified": 1.0, "unverified": 0.5, "contradicted": 0.0}


class SemanticConfig:
    """Phase 3.3 lifecycle thresholds (documented defaults).

    - ``min_verification_confidence``: floor for promoting unverified
      knowledge to verified — identical to the Consolidator's
      ``min_confidence`` so both lifecycle gates share one operating
      point (0.60, established in TEK01.3 and unchanged since).
    """

    def __init__(self, min_verification_confidence: float = 0.60) -> None:
        if not (0.0 <= min_verification_confidence <= 1.0):
            raise ValueError("min_verification_confidence must be in [0,1]")
        self.min_verification_confidence = min_verification_confidence


class SemanticMemory:
    """حافظهٔ معنایی روی جدول semantic_fact."""

    def __init__(self, store: MemoryStore,
                 cfg: Optional[SemanticConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or SemanticConfig()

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

    def record_evidence(self, fact_id: str, evidence_ids: List[str],
                        confidence: Optional[float] = None
                        ) -> Optional[Dict[str, Any]]:
        """Explicit evidence update (Phase 3.3).

        Appends ``evidence_ids`` to the fact's evidence list, increments
        ``evidence_count`` by their number, merges an optional new
        confidence observation via the same evidence-weighted aggregation
        the store uses on upsert, and records a history entry with full
        provenance. Contradicted/superseded facts can be observed but do
        not change their lifecycle state here (explicit transitions
        only). Returns the updated fact, or None if unknown.
        """
        fact = self.store.get_fact(fact_id)
        if not fact:
            return None
        n_new = len(evidence_ids)
        if confidence is not None and not (0.0 <= confidence <= 1.0):
            raise ValueError(f"اطمینان خارج از [0,1]: {confidence}")
        n_old = max(1, int(fact["evidence_count"]))
        if confidence is None or n_new == 0:
            new_conf = fact["confidence"]
        else:
            new_conf = ((fact["confidence"] * n_old
                         + float(confidence) * n_new)
                        / (n_old + n_new))
        merged = list(dict.fromkeys(
            list(fact.get("evidence", [])) + list(evidence_ids)))
        # Rewrite through upsert_fact would merge again (double count);
        # update the row directly with an explicit history entry instead.
        import time as _time
        import uuid as _uuid
        now = _time.time()
        hist = list(fact.get("history", []))
        hist.append({"ts": now, "action": "evidence_update",
                     "added": int(n_new), "confidence_in": confidence,
                     "total_evidence": len(merged)})
        with self.store.transaction() as cx:
            cx.execute(
                "UPDATE semantic_fact SET confidence=?, evidence_count=?, "
                "evidence=?, history=?, updated_at=? WHERE id=?",
                (float(new_conf), int(fact["evidence_count"]) + n_new,
                 json.dumps(merged, ensure_ascii=False),
                 json.dumps(hist, ensure_ascii=False), now, fact_id))
        updated = self.store.get_fact(fact_id)
        return updated

    def reinforce(self, fact_id: str, evidence_delta: int = 1, confidence: float = 0.0) -> None:
        """Legacy compatibility wrapper around ``record_evidence``.

        The legacy signature carried no evidence ids; it now maps to an
        explicit evidence update with ``evidence_delta`` synthetic
        provenance slots recorded honestly as legacy reinforcement.
        """
        fact = self.store.get_fact(fact_id)
        if not fact:
            return
        n = max(0, int(evidence_delta))
        self.record_evidence(
            fact_id,
            [f"legacy-reinforce:{fact_id}:{i}" for i in range(n)],
            confidence if confidence > 0 else None)

    # ---------- چرخهٔ دانش (فاز ۳.۳) ----------
    def promote_to_verified(self, fact_id: str, rationale: str) -> bool:
        """Explicit promotion unverified → verified (auditable transition).

        Guards (all must hold, else ValueError):
        - fact exists, is active (not superseded) and currently unverified;
        - confidence >= cfg.min_verification_confidence;
        - origin is internal/consolidation. **External-origin facts can
          never be promoted** — the Phase 1.1 trust boundary is enforced
          at the memory layer itself, not only at decision time.
        The transition is recorded in the fact history with the rationale.
        """
        fact = self.store.get_fact(fact_id)
        if not fact:
            raise ValueError(f"fact not found: {fact_id}")
        origin = str(fact.get("origin", "internal"))
        if origin not in ("internal", "consolidation"):
            raise ValueError(
                f"external-origin knowledge can never be promoted: {origin}")
        if fact.get("superseded_by"):
            raise ValueError("superseded facts cannot be promoted")
        if fact.get("validation_status") != "unverified":
            raise ValueError(
                f"only unverified facts can be promoted (state: "
                f"{fact.get('validation_status')})")
        if fact["confidence"] < self.cfg.min_verification_confidence:
            raise ValueError(
                f"confidence below verification floor: "
                f"{fact['confidence']:.3f} < "
                f"{self.cfg.min_verification_confidence:.3f}")
        import time as _time
        now = _time.time()
        hist = list(fact.get("history", []))
        hist.append({"ts": now, "action": "promoted_verified",
                     "rationale": str(rationale)})
        with self.store.transaction() as cx:
            cx.execute(
                "UPDATE semantic_fact SET validation_status='verified', "
                "history=?, updated_at=? WHERE id=?",
                (json.dumps(hist, ensure_ascii=False), now, fact_id))
        return True

    def lifecycle_state(self, fact: Dict[str, Any]) -> str:
        """Canonical lifecycle state of one fact record.

        verified | unverified | contradicted | superseded — ``superseded``
        takes precedence over the stored validation_status.
        """
        if fact.get("superseded_by"):
            return "superseded"
        return str(fact.get("validation_status", "unverified"))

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

    def trusted_actions_for_state(self, state: int, context: str,
                                  limit: int = 20) -> List[Dict[str, Any]]:
        """Context-sensitive retrieval of TRUSTED action knowledge (3.3).

        Returns only active (non-superseded), verified facts of the exact
        context. Contradicted and unverified facts are excluded here at
        the memory layer; the decision layer keeps its own independent
        split (defence in depth).
        """
        out = []
        for f in self.facts_for_state(state, limit=limit):
            if self.lifecycle_state(f) != "verified":
                continue
            pred = str(f.get("predicate", ""))
            if not pred.startswith("action:"):
                continue
            rest = pred[len("action:"):]
            if "@ctx:" in rest:
                a_part, ctx_part = rest.split("@ctx:", 1)
                if ctx_part != context:
                    continue
            else:
                a_part = rest
            try:
                a = int(a_part)
            except ValueError:
                continue
            out.append(dict(f, action=a))
        return out

    def hypotheses_for_state(self, state: int, limit: int = 20) -> List[Dict[str, Any]]:
        """Active unverified hypotheses for a state — observability only.

        Hypotheses may be inspected, reported, and tested, but by
        construction (see ``trusted_actions_for_state`` and the decision
        layer's trust split) can never directly control actions.
        """
        out = []
        for f in self.facts_for_state(state, limit=limit):
            if self.lifecycle_state(f) != "unverified":
                continue
            pred = str(f.get("predicate", ""))
            if pred.startswith("action:"):
                out.append(f)
        return out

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

    def contradiction_resolution_proposal(self, subject: str,
                                          predicate: str
                                          ) -> Optional[Dict[str, Any]]:
        """Report-only resolution proposal (Phase 3.3, never mutates).

        Winner selection rule (documented, deterministic):
        1. verified beats unverified beats contradicted;
        2. then higher evidence_count;
        3. then higher confidence;
        4. then lexicographically smaller fact id (deterministic tie).
        """
        claims = [c for c in self.lookup(subject, predicate)
                  if not c.get("superseded_by")]
        if len(claims) <= 1:
            return None
        rank = {"verified": 0, "unverified": 1, "contradicted": 2}
        claims.sort(key=lambda c: (rank.get(c.get("validation_status"), 3),
                                   -int(c.get("evidence_count", 0) or 0),
                                   -float(c.get("confidence", 0.0)),
                                   str(c.get("id"))))
        winner = claims[0]
        return {"winner_id": winner["id"], "winner_object": winner["object"],
                "rationale_basis": {
                    "validation_status": winner.get("validation_status"),
                    "evidence_count": int(winner.get("evidence_count", 0) or 0),
                    "confidence": winner.get("confidence")},
                "losers": [c["id"] for c in claims[1:]],
                "note": "report-only: apply via resolve_contradiction "
                        "with an explicit rationale"}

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
    def knowledge_quality(self) -> Dict[str, Any]:
        """Lifecycle-quality report (Phase 3.3, feeds metacognition).

        Counts every knowledge record by its canonical lifecycle state
        and reports mean confidence over active records.
        """
        facts = self.query(limit=100000, include_superseded=True)
        states = {"verified": 0, "unverified": 0, "contradicted": 0,
                  "superseded": 0}
        active_conf = []
        external_active = 0
        for f in facts:
            st = self.lifecycle_state(f)
            states[st] = states.get(st, 0) + 1
            if st != "superseded":
                active_conf.append(float(f.get("confidence", 0.0)))
                if str(f.get("origin", "internal")).startswith("external"):
                    external_active += 1
        n_active = len(active_conf)
        return {
            "total": len(facts),
            "states": states,
            "active": n_active,
            "mean_confidence_active": (sum(active_conf) / n_active) if n_active else 0.0,
            "external_origin_active": external_active,
        }

    def stats(self) -> Dict[str, Any]:
        facts = self.query(limit=100000, include_superseded=True)
        active = [f for f in facts if not f.get("superseded_by")]
        n = len(active)
        mean_conf = (sum(f["confidence"] for f in active) / n) if n else 0.0
        low_conf = sum(1 for f in active if f["confidence"] < 0.4)
        q = self.knowledge_quality()
        return {
            "total": len(facts), "active": n,
            "contradicted": q["states"]["contradicted"],
            "unverified": q["states"]["unverified"],
            "superseded": q["states"]["superseded"],
            "contradiction_groups": len(self.detect_contradictions()),
            "mean_confidence": mean_conf,
            "low_confidence": low_conf,
        }

    def knowledge_gaps(self, min_confidence: float = 0.4) -> List[Dict[str, Any]]:
        """واقعیت‌های با اطمینان کم - ورودی «شکاف دانش» فراشناخت."""
        return [f for f in self.query(limit=10000) if f["confidence"] < min_confidence]
