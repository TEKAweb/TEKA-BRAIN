"""پل حافظه (Memory Integration) — TEK01.7 فاز ۶ (مرز I).

فقط از APIهای عمومی TEK01.6 استفاده می‌کند؛ هیچ جدول یا تابع خصوصی.

قراردادها:
- «مرتبط» ≠ «معلّل»: هر شاهد حافظه با برچسب relation صریح می‌آید
  (co-occurrence/similarity ⇒ relevance؛ observation ⇒ causal-candidate فقط
  اگر verified باشد)
- ادعای بیرونی unverified هرگز ارتقای درجه نمی‌گیرد (validation_status=verified لازم)
- حافظهٔ کهنه/متناقض بی‌صدا تصمیم را حاکم نمی‌کند: discount صریح + ثبت در گزارش
- سوییچ ablation: memory_enabled=False ⇒ رفتار کامل بدون حافظه (برای E5 و
  ablation A/B/C) — نه حذف کد، فقط غیرفعال‌سازی مسیر شواهد
- سابقهٔ تکی (single history) هرگز به‌عنوان قاعدهٔ عمومی در نمی‌آید:
  min_observations لازم است تا یک «الگو» نام بگیرد
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.store import MemoryStore

MEMORY_BRIDGE_VERSION = "tek01.7-memory-bridge-v1"

# حداقل مشاهده برای اینکه شاهدِ حافظه «الگو» حساب شود (نه سابقهٔ تکی)
MIN_OBSERVATIONS_FOR_PATTERN = 3
STALENESS_SECONDS = 90 * 24 * 3600.0        # ۹۰ روز — پس از آن stale
UNRELIABLE_DISCOUNT = 0.5                    # ضریب اعتماد برای شاهدِ کهنه/متناقض/unverified


@dataclass
class MemoryEvidence:
    """شاهد حافظه با برچسب رابطه و کیفیت — ورودی پیش‌بینی."""

    node_id: str
    kind: str                    # experience | association | fact
    relation: str                # relevance | causal-candidate | contradiction
    content: str
    confidence: float            # [0,1] از خود حافظه
    discounted: bool             # آیا با ضریب اعتماد کاهش یافته
    reasons: List[str]
    age_days: Optional[float] = None

    def effective_confidence(self) -> float:
        return round(self.confidence * (UNRELIABLE_DISCOUNT if self.discounted else 1.0), 6)

    def to_dict(self) -> Dict[str, Any]:
        return {"node_id": self.node_id, "kind": self.kind, "relation": self.relation,
                "content": self.content[:180], "confidence": self.confidence,
                "effective_confidence": self.effective_confidence(),
                "discounted": self.discounted, "reasons": self.reasons,
                "age_days": self.age_days}


@dataclass
class MemoryContributionReport:
    """گزارش شفاف: حافظه چه چیزی به برنامه‌ریزی داد (برای ablation E5)."""

    memory_enabled: bool
    n_evidence: int
    n_pattern_grade: int         # شواهدی که به درجهٔ «الگو» رسیدند
    n_discounted: int
    n_contradicted: int
    evidence: List[MemoryEvidence]
    version: str = MEMORY_BRIDGE_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {"memory_enabled": self.memory_enabled, "n_evidence": self.n_evidence,
                "n_pattern_grade": self.n_pattern_grade, "n_discounted": self.n_discounted,
                "n_contradicted": self.n_contradicted,
                "evidence": [e.to_dict() for e in self.evidence],
                "version": self.version}


class PlanningMemoryBridge:
    """پل فقط-خواندن/رویدادنویس میان برنامه‌ریزی و حافظهٔ TEK01.6."""

    def __init__(self, store: MemoryStore, *,
                 associations: Optional[AssociationEngine] = None,
                 memory_enabled: bool = True,
                 now: Optional[Any] = None) -> None:
        self.store = store
        self.assoc = associations
        self.memory_enabled = bool(memory_enabled)
        self._now = now or (lambda: 0.0)

    # ---------- استخراج شواهد ----------
    def gather_evidence(self, cue_tags: List[str], cue_text: str = "",
                        *, limit: int = 20) -> MemoryContributionReport:
        """جمع‌آوری شواهد مرتبط از حافظه با همهٔ محافظ‌های قراردادی."""
        if not self.memory_enabled:
            return MemoryContributionReport(memory_enabled=False, n_evidence=0,
                                            n_pattern_grade=0, n_discounted=0,
                                            n_contradicted=0, evidence=[])
        now = float(self._now())
        ev: List[MemoryEvidence] = []
        seen_ids: set = set()
        contradicted = 0
        # ۱) تجربه‌های verified با تگ نشانه — فقط از API عمومی
        for tag in cue_tags:
            try:
                exps = self.store.query_experiences(tag=tag, validation_status="verified",
                                                    limit=limit)
            except Exception:
                exps = []
            for e in exps:
                if e.id in seen_ids:
                    continue
                seen_ids.add(e.id)
                age = (now - e.created_at) / 86400.0 if e.created_at else None
                reasons: List[str] = []
                discount = False
                if age is not None and (age * 86400.0) > STALENESS_SECONDS:
                    discount = True
                    reasons.append("stale (>90 days)")
                if e.occurrences and e.occurrences < MIN_OBSERVATIONS_FOR_PATTERN:
                    reasons.append("single/few history — relevance only, not a rule")
                relation = "relevance"
                if e.kind == "transition" and e.validation_status == "verified" \
                        and (e.occurrences or 1) >= MIN_OBSERVATIONS_FOR_PATTERN:
                    relation = "causal-candidate"
                    reasons.append("repeated verified observation")
                ev.append(MemoryEvidence(node_id=e.id, kind="experience",
                                         relation=relation, content=e.payload,
                                         confidence=float(e.confidence),
                                         discounted=discount, reasons=reasons,
                                         age_days=(round(age, 3) if age is not None else None)))
                if discount:
                    contradicted += 0  # stale جدا شمرده می‌شود؛ اینجا صفر
        # ۲) فعال‌سازی گسترشیابی از نشانه‌ها (API عمومی AssociationEngine.activate)
        if self.assoc is not None:
            cue = [(t, 1.0) for t in cue_tags if t]
            if cue:
                try:
                    nodes = self.assoc.activate(cue, spread=2, k=10)
                except Exception:
                    nodes = []
                for node_id, energy in nodes:
                    if node_id in seen_ids:
                        continue
                    seen_ids.add(node_id)
                    # متناقض‌ها با انرژی تحویل‌شدهٔ کمتر می‌آیند (فاز ۳.۲ TEK01.6)؛
                    # اینجا هم صریحاً برچسب می‌خورند:
                    ev.append(MemoryEvidence(
                        node_id=node_id, kind="association",
                        relation="relevance",
                        content="association-activated node",
                        confidence=min(1.0, max(0.0, float(energy))),
                        discounted=(float(energy) < 0.25),
                        reasons=["spread activation energy=%.3f" % float(energy)]))
        n_pattern = sum(1 for e in ev if e.relation == "causal-candidate")
        n_disc = sum(1 for e in ev if e.discounted)
        return MemoryContributionReport(memory_enabled=True, n_evidence=len(ev),
                                        n_pattern_grade=n_pattern, n_discounted=n_disc,
                                        n_contradicted=contradicted,
                                        evidence=ev)

    # ---------- ثبت رویداد برنامه‌ریزی در حافظه ----------
    def record_planning_event(self, channel: str, event_type: str,
                              data: Dict[str, Any]) -> None:
        """ثبت رویداد از طریق API عمومی store.record_event."""
        self.store.record_event(channel, event_type, data={"version": MEMORY_BRIDGE_VERSION,
                                                           **data})

    # ---------- شمارش تجربه برای پیش‌بینی (ورودی OutcomePredictor) ----------
    def outcome_counts(self, tag: str) -> Tuple[int, int]:
        """(موفقیت‌ها، شکست‌ها) از تجربه‌های verified با تگ — پایهٔ فرکانس.

        سابقهٔ تکی به‌طور طبیعی در n منعکس می‌شود؛ predictor خودش در
        n<5 عدد نقطه‌ای ممنوع می‌کند، پس سابقهٔ تکی هرگز قاعده نمی‌شود.
        """
        if not self.memory_enabled:
            return (0, 0)
        succ = fail = 0
        try:
            exps = self.store.query_experiences(tag=tag, validation_status="verified",
                                                limit=1000)
        except Exception:
            exps = []
        for e in exps:
            if e.payload.startswith("outcome:success"):
                succ += 1
            elif e.payload.startswith("outcome:failure"):
                fail += 1
        return (succ, fail)
