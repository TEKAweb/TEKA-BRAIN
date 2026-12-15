"""TEK01.6 فاز ۲ — شواهد ساختاریافته (Evidence).

هر شواهد یک رکورد قابل‌ردیابی است با وضعیت اعتبار و زمینه — الگوی
استخراج‌شده از AtomSpace OpenCog (اتم‌های نوع‌دار با TruthValue) و
الگوی «chunk» ACT-R (شواهد پیوندی به chunk). فقط الگوی نمایه‌گذاری
شواهد پیوندی به تصمیم گرفته شده؛ نه نمای hypergraph و نه موتور
استدلال OpenCog (لایسنس AGPL — کد کپی نمی‌شود، ایدهٔ «شواهد نوع‌دار
با وضعیت اعتبار» مستقل پیاده‌سازی شده است).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

EVIDENCE_KINDS = ("fact", "association", "routine_outcome", "q_value",
                  "metacog", "probe", "episodic")


@dataclass
class Evidence:
    """یک شواهد نوع‌دار پیوندی به کاندیدا.

    - validation_status: verified | unverified | contradicted (از منبع واقعی)
    - origin: internal | external (منشأ — مرز اعتماد فاز ۱.۱)
    - value: مقدار عددی شواهد (اطمینان فکت/انرژی تداعی/Q/...)
    """

    id: str
    kind: str
    source_ref: str
    value: float
    confidence: float
    validation_status: str = "unverified"
    origin: str = "internal"
    context: str = ""
    created_step: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "source_ref": self.source_ref,
                "value": round(self.value, 4),
                "confidence": round(self.confidence, 4),
                "validation_status": self.validation_status,
                "origin": self.origin, "context": self.context,
                "created_step": int(self.created_step)}


def _new_id(prefix: str) -> str:
    return f"{prefix}:{uuid.uuid4().hex[:12]}"


def evidence_from_fact(fact: Dict[str, Any], *, context: str = "",
                       step: int = 0) -> Evidence:
    """ساخت شواهد از فکت حافظهٔ معنایی - وضعیت اعتبار از خود فکت."""
    return Evidence(
        id=str(fact.get("id") or _new_id("ev-fact")),
        kind="fact", source_ref=str(fact.get("id", "")),
        value=float(fact.get("confidence", 0.0)),
        confidence=float(fact.get("confidence", 0.0)),
        validation_status=str(fact.get("validation_status", "unverified")),
        origin=str(fact.get("origin", "internal")),
        context=context, created_step=int(step),
        meta={"object": str(fact.get("object", "")),
              "evidence_count": int(fact.get("evidence_count", 0) or 0)})


def evidence_from_association(exp_id: str, energy: float, reward: float,
                              *, context: str = "", step: int = 0) -> Evidence:
    """شواهد تداعی - انرژی فعال‌سازی و پاداش مشاهده‌شدهٔ تجربه."""
    return Evidence(
        id=f"ev-assoc:{exp_id}", kind="association", source_ref=str(exp_id),
        value=float(energy), confidence=min(1.0, max(0.0, float(energy))),
        validation_status="unverified", origin="internal",
        context=context, created_step=int(step),
        meta={"observed_reward": round(float(reward), 4)})


def evidence_from_q(state: int, action: int, q_value: float, n_backups: int,
                    *, context: str = "", step: int = 0) -> Evidence:
    """شواهد Q — مقدار واقعی جدول + شمار به‌روزرسانی (عدم‌قطعیت مشتق می‌شود)."""
    return Evidence(
        id=f"ev-q:{state}:{action}", kind="q_value", source_ref=f"Q[{state},{action}]",
        value=float(q_value), confidence=min(1.0, float(n_backups) / 50.0),
        validation_status="verified", origin="internal",
        context=context, created_step=int(step),
        meta={"n_backups": int(n_backups)})


def evidence_from_episodic(exp_id: str, activation: float, reward: float,
                           validation_status: str = "verified",
                           origin: str = "internal",
                           retrieval_confidence: float = 0.5,
                           *, context: str = "", step: int = 0) -> Evidence:
    """TEK01.6 فاز ۳ — شواهد بازیابی اپیزودیک (فعال‌سازی ACT-R).

    value = activation (nats، واقعی از مدل فعال‌سازی)؛ confidence از
    لایهٔ اعتماد فکت + نسبت موفقیت بازیابی (Phase 3.1) می‌آید؛ وضعیت
    اعتبار از خود تجربه گرفته می‌شود — هرگز از فعال‌سازی ساخته نمی‌شود
    (اطمینان ≠ اعتبار؛ فعال‌سازی فقط ترتیب بازیابی را می‌سازد).
    """
    return Evidence(
        id=f"ev-episodic:{exp_id}", kind="episodic", source_ref=str(exp_id),
        value=float(activation),
        confidence=max(0.0, min(1.0, float(retrieval_confidence))),
        validation_status=str(validation_status), origin=str(origin),
        context=context, created_step=int(step),
        meta={"activation": round(float(activation), 4),
              "observed_reward": round(float(reward), 4)})


def evidence_from_routine(routine_id: str, confidence: float, outcomes: int,
                          *, context: str = "", step: int = 0) -> Evidence:
    """شواهد روتین — اطمینان تحویل واقعی (قرارداد E15)."""
    return Evidence(
        id=f"ev-routine:{routine_id}", kind="routine_outcome",
        source_ref=str(routine_id), value=float(confidence),
        confidence=float(confidence), validation_status="verified",
        origin="internal", context=context, created_step=int(step),
        meta={"recorded_outcomes": int(outcomes)})
