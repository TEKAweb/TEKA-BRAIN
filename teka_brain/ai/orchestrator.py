"""ارکستراتور هیبریدی اختیاری - TEK01.4.1 فاز ۷.

قراردادهای فاز ۶ TEK01.4 حفظ و تکمیل می‌شود:
- هیچ کانکتور بیرونی فعال نیست؛ هیچ داده‌ای منتقل نمی‌شود؛
  هر فراخوانی بیرونی AuthorizationToken صریح می‌خواهد (پیش‌فرض: ردِ شفاف).
- خروجی بیرونی هرگز مستقیم به دانشِ مورداطمینان یا سیاست درونی نمی‌رود:
  قرنطینه (origin=external, validation_status=unverified) و فقط پس از
  گیتِ اعتبارسنجی با برچسب origin/نسخهٔ مدل ثبت می‌شود.
- یادگیری درونی هرگز به کانکتور وابسته نیست (هستهٔ آفلاین کامل می‌ماند).
- منشأ و نسخهٔ مدل هر خروجی بیرونی در دفتر منشأ ثبت می‌شود.

مدل بیرونی «مکملِ» سازوکار شناختی درونی است، نه جایگزین آن.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.ai.adapter import AdapterResponse
from teka_brain.ai.connectors import (AuthorizationDenied, AuthorizationToken,
                                      BaseConnector, ConnectorRegistry)
from teka_brain.memory.store import MemoryStore


class ValidationGateError(RuntimeError):
    """خروجی بیرونی معیار گیت اعتبارسنجی را رد کرد."""


@dataclass
class ProvenanceEntry:
    """یک مدخل دفتر منشأ - کامل، بدون میان‌بر."""

    ts: float
    capability: str
    model_id: str
    model_version: str
    payload_hash: str
    accepted: bool
    reason: str


class ValidationGate:
    """گیت اعتبارسنجی خروجی بیرونی - هیچ خروجی بدون گیت پذیرفته نمی‌شود."""

    def __init__(self, *, max_length: int = 100_000,
                 required_fields: Optional[List[str]] = None,
                 validator: Optional[Callable[[AdapterResponse], bool]] = None
                 ) -> None:
        self.max_length = max_length
        self.required_fields = required_fields or []
        self.validator = validator

    def check(self, response: AdapterResponse) -> Tuple[bool, str]:
        # خطای ساخت‌یافتهٔ کانکتور (مثل ردِ آفلاین) عیناً حفظ می‌شود
        if response.error:
            return False, response.error
        if not response.ok:
            return False, "external_call_reported_failure"
        content = response.content
        if content is None:
            return False, "empty_content"
        text = content if isinstance(content, str) else json.dumps(content)
        if len(text) > self.max_length:
            return False, "content_too_large"
        if isinstance(content, dict):
            for f in self.required_fields:
                if f not in content:
                    return False, f"missing_field:{f}"
        if self.validator is not None and not self.validator(response):
            return False, "custom_validator_rejected"
        return True, "accepted"


class HybridOrchestrator:
    """ترکیب اختیاری سازوکار درونی با مدل‌های بیرونی - قرنطینه + منشأ + گیت."""

    def __init__(self, connectors: Optional[ConnectorRegistry] = None,
                 store: Optional[MemoryStore] = None) -> None:
        self.connectors = connectors or ConnectorRegistry()
        self.store = store
        self.gate = ValidationGate()
        self.provenance: List[ProvenanceEntry] = []
        self.quarantine: List[Dict[str, Any]] = []   # خروجی‌های بی‌گیت یا ردشده

    # ---------- فراخوانی بیرونی ----------
    def invoke_external(self, capability: str, payload: str,
                        auth: AuthorizationToken) -> Dict[str, Any]:
        """تنها مسیر مجاز تماس بیرونی: مجوز صریح + گیت + قرنطینه + منشأ."""
        if not auth.granted:
            return {"accepted": False, "reason": "authorization_denied"}
        response = self.connectors.invoke(capability, payload, auth)
        ok, reason = self.gate.check(response)
        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        entry = ProvenanceEntry(
            ts=time.time(), capability=capability,
            model_id=response.model_id, model_version=response.model_version,
            payload_hash=payload_hash, accepted=ok, reason=reason)
        self.provenance.append(entry)
        if self.store:
            self.store.record_event("hybrid", "external_invocation", data={
                "capability": capability, "accepted": ok, "reason": reason,
                "model_id": response.model_id,
                "model_version": response.model_version,
                "payload_hash": payload_hash, "origin": "external"})
        if not ok:
            self.quarantine.append({
                "capability": capability, "reason": reason,
                "model_id": response.model_id,
                "content": response.content, "ts": entry.ts})
            return {"accepted": False, "reason": reason}
        return {"accepted": True, "reason": reason,
                "content": response.content,
                "model_id": response.model_id,
                "model_version": response.model_version,
                "origin": "external",
                "validation_status": "unverified"}   # تا پذیرش صریح انسان

    def promote_quarantined(self, index: int, *, reviewer: str) -> Optional[Dict]:
        """ارتقای دستی خروجی قرنطینه به «بررسی‌شده» - هرگز خودکار نیست."""
        if not (0 <= index < len(self.quarantine)):
            return None
        item = self.quarantine[index]
        item["validation_status"] = "human_reviewed"
        item["reviewer"] = reviewer
        if self.store:
            self.store.record_event("hybrid", "quarantine_promoted", data={
                "index": index, "reviewer": reviewer})
        return item

    # ---------- ترکیب درونی/بیرونی ----------
    def answer(self, question_payload: str, *,
               internal_answer_fn: Callable[[], Dict[str, Any]],
               auth: Optional[AuthorizationToken] = None,
               capability: str = "language") -> Dict[str, Any]:
        """ترکیب شفاف: پاسخ درونی اول است؛ بیرونی فقط با مجوز صریح مکمل می‌شود.

        پاسخ درونی همیشه محاسبه می‌شود (هستهٔ آفلاین)؛ خروجی بیرونی اگر پذیرفته
        شود با origin=external برچسب می‌خورد و هرگز سیاست/دانشِ مورداطمینان را
        تغییر نمی‌دهد.
        """
        internal = internal_answer_fn()
        result = {"internal": internal, "external": None,
                  "hybrid_used": False}
        if auth is not None and auth.granted:
            ext = self.invoke_external(capability, question_payload, auth)
            result["external"] = ext
            result["hybrid_used"] = bool(ext.get("accepted"))
        return result

    def describe(self) -> Dict[str, Any]:
        return {
            "connectors": self.connectors.describe(),
            "provenance_entries": len(self.provenance),
            "quarantined": len(self.quarantine),
            "offline_core_intact": True,
        }
