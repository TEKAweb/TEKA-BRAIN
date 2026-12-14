"""رابط کانکتورهای بیرونی (زبان/بینایی/صوت) - TEK01.4 فاز ۶.

«آماده‌سازی معماری، بدون فعال‌سازی»: قراردادهای پایدار برای اتصال آیندهٔ
مدل‌های زبانی/بینایی/صوتی. هیچ کانکتور واقعی فعال نیست، هیچ داده‌ای منتقل
نمی‌شود و بدون مجوز صریح هیچ فراخوانی بیرونی مجاز نیست.

مرزهای معماری (تداوم قواعد TEK01.3):
۱) خروجی کانکتور هرگز مستقیماً وارد سیاست یا دانشِ مورد اطمینان نمی‌شود؛
   فقط پس از دروازهٔ اعتبارسنجی و با برچسب origin/validation_status ثبت می‌شود.
۲) یادگیری درونی هرگز به کانکتور وابسته نیست (هستهٔ آفلاین کامل).
۳) هر فراخوانی نیاز به AuthorizationToken صریح دارد؛ پیش‌فرض ردِ شفاف است.
۴) failure شبکه هرگز هسته را نمی‌اندازد؛ پاسخِ ردِ ساخت‌یافته برمی‌گردد.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from teka_brain.ai.adapter import AdapterResponse


# ---------------------------------------------------------------------------
# مجوز صریح
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuthorizationToken:
    """مجوز صریح برای یک قابلیت مشخص؛ بدون پیش‌فرض، بدون اجازهٔ ضمنی."""

    capability: str          # "language" | "vision" | "audio" | "tool"
    granted: bool = False    # False = فقط ردِ ساخت‌یافته
    scope: str = "read"      # read | write-external (هرگز write-internal)
    reason: str = ""


class AuthorizationDenied(Exception):
    """تلاش برای فراخوانی بیرونی بدون مجوز صریح."""


# ---------------------------------------------------------------------------
# قرارداد کانکتور
# ---------------------------------------------------------------------------

class ConnectorContract(Protocol):
    """قرارداد مشترک کانکتورهای زبان/بینایی/صوت.

    هر کانکتور باید:
    - describe() با فرادادهٔ کامل بدهد (نام، قابلیت، نسخه، وضعیت فعال بودن)
    - invoke() فقط AdapterResponse برگرداند (بدون افکت جانبی در هسته)
    - در حالت offline یا بدون مجوز، پاسخِ ردِ ساخت‌یافته بدهد و «هیچ» تماسی بزند
    """

    def describe(self) -> Dict[str, Any]: ...

    def invoke(self, payload: str, auth: AuthorizationToken) -> AdapterResponse: ...


class BaseConnector:
    """پیاده‌سازی پایهٔ قرارداد - همهٔ کانکتورهای آینده از این ارث می‌برند."""

    capability = "unknown"
    version = "0.1.0"

    def __init__(self, name: str, offline_mode: bool = True) -> None:
        self.name = name
        self.offline_mode = offline_mode
        self.invocation_log: List[Dict[str, Any]] = []   # فقط فراخوانی‌های مجاز ثبت می‌شوند

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name, "capability": self.capability,
            "version": self.version, "active": not self.offline_mode,
            "requires_authorization": True,
        }

    def _refuse(self, reason: str) -> AdapterResponse:
        # پاسخ ردِ ساخت‌یافته؛ content خالی و error روشن - هیچ تماس بیرونی رخ نداده
        return AdapterResponse(
            capability=self.capability, content=None, ok=False,
            model_id="offline", model_version=self.version, error=reason,
        )

    def invoke(self, payload: str, auth: AuthorizationToken) -> AdapterResponse:
        """نقطهٔ ورود یکسان: مجوز => تماس => پاسخ ساخت‌یافته."""
        if not auth.granted or auth.capability != self.capability:
            # هیچ تماس بیرونی رخ نمی‌دهد - فقط ردِ شفاف
            return self._refuse("authorization_denied")
        if self.offline_mode:
            return self._refuse("offline_mode_no_network")
        # کانکتور واقعی اینجا متد انتقال خود را صدا می‌زند (در TEK01.4 پیاده نشده)
        self.invocation_log.append({"t": time.time(), "len": len(payload),
                                    "scope": auth.scope})
        return AdapterResponse(
            capability=self.capability, content=None, ok=False,
            model_id="stub", model_version=self.version,
            error="not_implemented_in_tek01_4",
        )


class LanguageConnector(BaseConnector):
    """قرارداد اتصال مدل زبانی (پیش‌فرض: غیرفعال)."""

    capability = "language"


class VisionConnector(BaseConnector):
    """قرارداد اتصال مدل بینایی (پیش‌فرض: غیرفعال)."""

    capability = "vision"


class AudioConnector(BaseConnector):
    """قرارداد اتصال مدل صوتی (پیش‌فرض: غیرفعال)."""

    capability = "audio"


# ---------------------------------------------------------------------------
# رجیستری کانکتورها
# ---------------------------------------------------------------------------

class ConnectorRegistry:
    """رجیستری کانکتورها - نقطهٔ واحد مشاهدهٔ قابلیت‌های بیرونی.

    هیچ کانکتوری به‌صورت پیش‌فرض ثبت نمی‌شود؛ ثبتِ کانکتور یعنی «قابل توصیف»،
    نه «مجاز» - مجوز فقط با AuthorizationToken صریح می‌آید.
    """

    def __init__(self) -> None:
        self._connectors: Dict[str, BaseConnector] = {}
        self._grants: Dict[str, AuthorizationToken] = {}

    def register(self, connector: BaseConnector) -> None:
        self._connectors[connector.capability] = connector

    def grant(self, auth: AuthorizationToken) -> None:
        if not auth.granted:
            raise AuthorizationDenied("توکن granted=False قابل ثبت نیست")
        self._grants[auth.capability] = auth

    def revoke(self, capability: str) -> None:
        self._grants.pop(capability, None)

    def has_grant(self, capability: str) -> bool:
        return capability in self._grants and self._grants[capability].granted

    def invoke(self, capability: str, payload: str,
               auth: Optional[AuthorizationToken] = None) -> AdapterResponse:
        conn = self._connectors.get(capability)
        if conn is None:
            return AdapterResponse(capability=capability, ok=False,
                                   error="connector_not_registered")
        token = auth or self._grants.get(capability)
        if token is None:
            return AdapterResponse(capability=capability, ok=False,
                                   error="no_authorization")
        return conn.invoke(payload, token)

    def describe(self) -> List[Dict[str, Any]]:
        return [c.describe() for c in self._connectors.values()]
