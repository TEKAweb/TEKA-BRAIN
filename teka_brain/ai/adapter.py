"""لایهٔ سازگار AI بیرونی (External AI Adapter Layer) - فاز ۴ TEK01.3.

قواعد سخت معماری (هیچ استثنایی):
1. مدل‌های بیرونی «اختیاری»اند؛ هستهٔ یادگیری بدون آن‌ها کامل کار می‌کند.
2. هیچ API بیرونی جای یادگیری داخلی را نمی‌گیرد (نمی‌تواند Q یا سیاست بنویسد).
3. خروجی بیرونی باید اعتبارسنجی شود؛ سپس فقط با منشأ و وضعیت
   'unverified' وارد حافظه می‌شود و فقط از مسیر تثبیتِ مبتنی بر شواهد
   ممکن است دانش معنایی تأییدشده شود.
4. هویت و نسخهٔ مدل همیشه ثبت می‌شود.
5. شکست شبکه هرگز هستهٔ شناختی را نمی‌اندازد (AdapterResponse.status).
6. لایهٔ سازگار هیچ وابستگی به learning.rl ندارد (مرز معماری، آزمون static).

ماژول‌های این بسته نباید teka_brain.learning را import کنند.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from teka_brain.config import AdapterConfig
from teka_brain.memory.store import Experience, MemoryStore


@dataclass
class AdapterResponse:
    """پاسخ ساخت‌یافتهٔ adapter - هرگز استثنا به هسته نمی‌رسد."""

    ok: bool
    content: Optional[str] = None
    model_id: str = "unknown"
    model_version: str = "unknown"
    capability: str = "text"
    latency_ms: float = 0.0
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Capability:
    """قابلیت ثبت‌شده در رجیستری با محدودیت‌های شفاف."""

    name: str
    description: str
    limitations: str
    adapter_id: Optional[str] = None
    requires_network: bool = False
    cost_hint: str = "unknown"


class ExternalModelAdapter(Protocol):
    """قرارداد هر adapter بیرونی (قابل جایگزینی)."""

    adapter_id: str
    model_name: str
    model_version: str
    capabilities: List[str]

    def query_text(self, prompt: str) -> AdapterResponse: ...
    def query_image(self, image_ref: str, prompt: str) -> AdapterResponse: ...
    def query_audio(self, audio_ref: str, prompt: str) -> AdapterResponse: ...
    def compute_tool(self, tool: str, args: Dict[str, Any]) -> AdapterResponse: ...


class CapabilityRegistry:
    """رجیستری قابلیت‌ها: ابزارهای موجود و محدودیت‌هایشان."""

    def __init__(self, offline_mode: bool = True) -> None:
        self.offline_mode = offline_mode
        self._caps: Dict[str, Capability] = {}
        self._adapters: Dict[str, ExternalModelAdapter] = {}

    def register_adapter(self, adapter: ExternalModelAdapter) -> None:
        self._adapters[adapter.adapter_id] = adapter

    def register_capability(self, cap: Capability) -> None:
        self._caps[cap.name] = cap

    def available(self, network_ok: bool = False) -> List[Capability]:
        """قابلیت‌های در دسترس؛ در حالت آفلاین فقط ابزارهای محلی."""
        out = []
        for cap in self._caps.values():
            if cap.requires_network and (self.offline_mode or not network_ok):
                continue
            if cap.adapter_id and cap.adapter_id not in self._adapters:
                continue
            out.append(cap)
        return out

    def describe(self) -> List[Dict[str, Any]]:
        return [{
            "name": c.name, "description": c.description,
            "limitations": c.limitations, "requires_network": c.requires_network,
            "available": c in self.available(),
        } for c in self._caps.values()]


class ValidationGate:
    """دروازهٔ اعتبارسنجی خروجی بیرونی (الزام ۴) - فیلتر ساختار و سلامت."""

    def __init__(self, max_len: int = 20000) -> None:
        self.max_len = max_len

    def validate(self, resp: AdapterResponse) -> Tuple[bool, str]:
        if not resp.ok:
            return False, f"پاسخ ناموفق adapter: {resp.error}"
        if resp.content is None:
            return False, "محتوای خالی"
        if len(resp.content) > self.max_len:
            return False, "محتوا از حد مجاز بلندتر است"
        stripped = resp.content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                json.loads(stripped)
            except json.JSONDecodeError as exc:
                return False, f"JSON نامعتبر: {exc}"
        return True, "ok"


class ExternalKnowledgeBroker:
    """واسط رسمی بین هستهٔ شناختی و مدل‌های بیرونی.

    تنها مسیر قانونی ورود خروجی بیرونی به حافظه: با منشأ کامل و
    validation_status='unverified'. این کلاس هیچ ارجاعی به عامل/سیاست
    ندارد و نمی‌تواند جدول Q یا حافظهٔ دائمی را مستقیم بنویسد.
    """

    def __init__(self, store: MemoryStore, registry: CapabilityRegistry,
                 gate: Optional[ValidationGate] = None,
                 cfg: Optional[AdapterConfig] = None) -> None:
        self.store = store
        self.registry = registry
        self.gate = gate or ValidationGate()
        self.cfg = cfg or AdapterConfig()
        self.brokered: List[Dict[str, Any]] = []

    def bring_in_text(self, adapter: ExternalModelAdapter, prompt: str,
                      tag: str = "external") -> Dict[str, Any]:
        """پرس‌وجو + اعتبارسنجی + ثبت در حافظه با منشأ (هرگز verified)."""
        if not self.cfg.enabled:
            return {"accepted": False, "reason": "لایهٔ خارجی غیرفعال است (پیش‌فرض آفلاین)"}
        resp = adapter.query_text(prompt)  # adapter خودش خطاها را می‌بلعد
        ok, reason = self.gate.validate(resp)
        entry: Dict[str, Any] = {
            "adapter_id": adapter.adapter_id, "model": adapter.model_name,
            "model_version": adapter.model_version, "request_id": resp.request_id,
            "validated": ok, "validation_reason": reason,
            "latency_ms": resp.latency_ms, "ts": resp.timestamp,
        }
        if ok:
            exp_id, _ = self.store.store_experience(
                Experience(tag=f"{tag}:{adapter.adapter_id}", payload=resp.content or "",
                           origin=f"external:{adapter.model_name}@{adapter.model_version}",
                           source="external", validation_status="unverified",
                           importance=0.3, confidence=0.3, kind="external_text"))
            entry["experience_id"] = exp_id
            entry["accepted"] = True
        else:
            entry["accepted"] = False
        self.store.record_event("adapter", "bring_in_text", data=entry)
        self.brokered.append(entry)
        return entry


class LocalHintModel:
    """ماک محلی و قطعیِ یک مدل بیرونی برای آزمون لایهٔ سازگار.

    صادقانه مستند می‌شود: این «مدل واقعی زبانی» نیست؛ شبیه‌ساز deterministic
    برای آزمون جریان دروازه/منشأ/شکست شبکه است.
    """

    def __init__(self, hint: str = "", *, fail: bool = False, timeout: bool = False,
                 invalid_json: bool = False) -> None:
        self.adapter_id = "local-hint-mock"
        self.model_name = "LocalHintModel (test double)"
        self.model_version = "0.0.1"
        self.capabilities = ["text"]
        self.hint = hint
        self.fail = fail
        self.timeout = timeout
        self.invalid_json = invalid_json
        self.calls = 0

    def _respond(self, capability: str) -> AdapterResponse:
        self.calls += 1
        if self.timeout:
            return AdapterResponse(ok=False, error="timeout simulated",
                                   model_id=self.model_name,
                                   model_version=self.model_version,
                                   capability=capability, latency_ms=50.0)
        if self.fail:
            return AdapterResponse(ok=False, error="network error simulated",
                                   model_id=self.model_name,
                                   model_version=self.model_version,
                                   capability=capability, latency_ms=1.0)
        content = self.hint
        if self.invalid_json:
            content = '{"broken": '  # JSON خراب برای آزمون دروازه
        return AdapterResponse(ok=True, content=content, model_id=self.model_name,
                               model_version=self.model_version, capability=capability,
                               latency_ms=0.5)

    def query_text(self, prompt: str) -> AdapterResponse:
        return self._respond("text")

    def query_image(self, image_ref: str, prompt: str) -> AdapterResponse:
        return self._respond("image")

    def query_audio(self, audio_ref: str, prompt: str) -> AdapterResponse:
        return self._respond("audio")

    def compute_tool(self, tool: str, args: Dict[str, Any]) -> AdapterResponse:
        return self._respond("tool")
