"""مشاهدهٔ نتیجه (Outcome Observation) — TEK01.7 فاز ۷ (بخش G).

چرخهٔ عمر: پیش‌بینی → مشاهده → راستی‌آزمایی → ارزیابی → به‌روزرسانی کالیبراسیون.

قراردادها:
- محافظت در برابر مشاهدهٔ تکراری (duplicate protection) با observation_id
  قطعی (hash از plan_id+step+outcome_key) — تکرار «دو بار حساب» نمی‌شود
- نتیجهٔ تأخیری و نتیجهٔ مفقود مدل می‌شوند؛ هیچ‌کدام بی‌صدا نتیجهٔ موفق فرض
  نمی‌شوند
- نتایج نامعتبر/تکراری/راستی‌آزمایی‌نشده هرگز پارامترها را به‌روزرسانی نمی‌کنند
  (این سیاست در CalibrationTracker هم اجبار می‌شود)
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

OBSERVATION_VERSION = "tek01.7-observation-v1"

VALID_VERDICTS = ("success", "failure", "delayed", "missing", "invalid")


class ObservationError(RuntimeError):
    """خطای کنترل‌شدهٔ مشاهده."""


@dataclass
class Observation:
    """یک مشاهدهٔ نتیجه با provenance کامل."""

    observation_id: str          # قطعی (hash) — محافظت تکرار
    plan_id: str
    goal_id: str
    verdict: str                 # success | failure | delayed | missing | invalid
    observed_at: float
    step_id: Optional[str] = None
    note: str = ""
    verified: bool = False       # راستی‌آزمایی انسانی/برنامه‌ای
    delay_days: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"observation_id": self.observation_id, "plan_id": self.plan_id,
                "goal_id": self.goal_id, "verdict": self.verdict,
                "observed_at": float(self.observed_at), "step_id": self.step_id,
                "note": self.note, "verified": bool(self.verified),
                "delay_days": self.delay_days, "metadata": self.metadata}


def deterministic_observation_id(plan_id: str, goal_id: str, verdict: str,
                                 step_id: Optional[str], payload: str = "") -> str:
    """شناسهٔ قطعی: همان مشاهدهٔ دوباره ⇒ همان id ⇒ رد به‌عنوان تکراری."""
    raw = "|".join([plan_id, goal_id, verdict, step_id or "", payload])
    return "obs-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ObservationLedger:
    """دفتر مشاهده‌ها با محافظت تکرار و مدیریت نتیجهٔ تأخیری/مفقود."""

    def __init__(self, *, now: Optional[Any] = None) -> None:
        self._records: Dict[str, Observation] = {}
        self._now = now or (lambda: 0.0)
        self.rejected_duplicates: List[str] = []

    def record(self, plan_id: str, goal_id: str, verdict: str, *,
               step_id: Optional[str] = None, note: str = "",
               verified: bool = False, delay_days: Optional[float] = None,
               payload: str = "", metadata: Optional[Dict[str, Any]] = None) -> Observation:
        if verdict not in VALID_VERDICTS:
            raise ObservationError(f"نتیجهٔ ناشناخته: {verdict}")
        oid = deterministic_observation_id(plan_id, goal_id, verdict, step_id, payload)
        if oid in self._records:
            self.rejected_duplicates.append(oid)
            raise ObservationError(f"مشاهدهٔ تکراری رد شد: {oid} (duplicate protection)")
        obs = Observation(
            observation_id=oid, plan_id=plan_id, goal_id=goal_id, verdict=verdict,
            observed_at=float(self._now()), step_id=step_id, note=note,
            verified=bool(verified), delay_days=delay_days,
            metadata=dict(metadata or {}))
        self._records[oid] = obs
        return obs

    def register_pending(self, plan_id: str, goal_id: str, *, step_id: Optional[str] = None,
                         expected_within_days: float = 7.0) -> Observation:
        """نتیجهٔ هنوز نرسیده: صریحاً 'delayed' ثبت می‌شود، نه موفقِ فرضی."""
        return self.record(plan_id, goal_id, "delayed", step_id=step_id,
                           note="pending outcome registered; no success assumed",
                           delay_days=float(expected_within_days),
                           payload="pending:%s" % step_id)

    def mark_missing(self, plan_id: str, goal_id: str, *, step_id: Optional[str] = None,
                     reason: str = "") -> Observation:
        return self.record(plan_id, goal_id, "missing", step_id=step_id,
                           note="outcome missing: " + reason, payload="missing:%s" % step_id)

    def get(self, observation_id: str) -> Optional[Observation]:
        return self._records.get(observation_id)

    def for_plan(self, plan_id: str) -> List[Observation]:
        return [o for o in self._records.values() if o.plan_id == plan_id]

    def verified_binary_outcomes(self) -> List[Observation]:
        """فقط نتایج باینری راستی‌آزمایی‌شده — ورودی مجاز کالیبراسیون."""
        return [o for o in self._records.values()
                if o.verdict in ("success", "failure") and o.verified]

    def snapshot(self) -> List[Dict[str, Any]]:
        return [self._records[k].to_dict() for k in sorted(self._records)]
