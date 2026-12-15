"""TEK01.6 فاز ۲ — کاندیدای داوری (ActionCandidate).

الگوی معماری (استخراج از Soar - پیشنهاد عملگر):
در Soar، هر قاعدهٔ تولیدی «عملگر» را در حافظهٔ کاری «پیشنهاد» می‌کند و
انتخاب نهایی توسط ترجیحات و فرایند تصمیم مرکزی انجام می‌شود - هیچ قاعده‌ای
کنترل اکشن را مستقیماً نمی‌گیرد. TEKA همین الگو را در سطح زیرسیستم‌ها
پیاده می‌کند: هر زیرسیستم شناختی یک «پیشنهاد ساختاریافته» تولید می‌کند و
موتور داوری (arbitration.py) انتخاب توجیه‌شده را انجام می‌دهد.

هیچ کد Soar کپی نمی‌شود؛ فقط الگوی معماری (proposal → arbitration) با
فیلدهای خودِ TEKA. (Soar تحت لایسنس BSD است؛ صفر وابستگی کد.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


class CandidateError(ValueError):
    """کاندیدای ناقص/نامعتبر - قرارداد پیشنهاد نقض شده است."""


REQUIRED_SOURCES = ("rl_policy", "association", "semantic_fact", "planner",
                    "routine", "metacognition", "external", "episodic")

# اولویت منبع برای تای‌بریک قطعی (سندِ ترتیب: درون‌زای مبتنی بر شواهد بالاتر)
SOURCE_PRIORITY = {
    "routine": 0,          # شواهد روتین اندازه‌گیری‌شده (تحویل واقعی)
    "rl_policy": 1,        # سیاست یادگرفته از تعامل واقعی
    "semantic_fact": 2,    # دانش verified با منشأ
    "planner": 3,          # برنامهٔ شبیه‌سازی‌شده (بدون تعامل واقعی)
    "association": 4,      # پیشین تداعی (کم‌شاهد)
    "episodic": 5,         # TEK01.6 فاز ۳: بازیابی اپیزودیک با فعال‌سازی ACT-R
    "metacognition": 6,
    "external": 7,         # کم‌اعتمادترین - فقط با دروازهٔ اعتماد
}


@dataclass
class ActionCandidate:
    """یک پیشنهاد ساختاریافتهٔ اکشن از یک زیرسیستم شناختی.

    قرارداد فیلدها (الزام SPEC فاز ۲):
    - candidate_id        : شناسهٔ یکتا (source:action:step:seq)
    - source              : زیرسیستم پیشنهاددهنده (کلید SOURCE_PRIORITY)
    - action              : اکشن پیشنهادی (اندیس صحیح)
    - goal_relevance      : [0,1] ارتباط با هدف فعال - از دادهٔ واقعی زیرسیستم
    - evidence_ids        : شناسهٔ شواهد پشتیبان (فکت/تجربه/روتین)
    - expected_utility    : برآورد فایده (Q، اطمینان روتین، بازگشت پیشین)
    - estimated_risk      : [0,1] شواهد شکست/جریمهٔ شناخته‌شده
    - confidence          : اطمینان زیرسیستم (≠ اعتبار، ≠ اعتماد)
    - uncertainty         : [0,1] عدم‌قطعیت برآورد (مثلاً 1/sqrt(n))
    - context             : زمینهٔ تولید پیشنهاد (سازگاری زمینه اجباری)
    - model_version       : نسخهٔ مدل امتیازدهی (ردپای تکرارپذیری)
    - created_step        : گام تولید (برای freshness)
    - freshness_steps     : عمر مجاز بر حسب گام (TTL)
    - avoid_actions       : ترجیح منفی سبک Soar - اکشن‌هایی که این منبع
                            به‌طور صریح با شواهد خود «نمی‌خواهد»
    - trust_tier          : verified | hypothesis | untrusted (توسط TrustPolicy)
    - trust_weight        : [0,1] (توسط TrustPolicy)
    - provenance          : منشأ کامل (فکت‌ها/شناسه‌ها) - حفظ زنجیرهٔ شواهد
    """

    candidate_id: str
    source: str
    action: int
    goal_relevance: float = 0.0
    evidence_ids: Tuple[str, ...] = ()
    evidence_count: int = 0
    expected_utility: float = 0.0
    estimated_risk: float = 0.0
    confidence: float = 0.0
    uncertainty: float = 1.0
    context: str = ""
    model_version: str = "arbitration-v1"
    created_step: int = 0
    freshness_steps: int = 1
    avoid_actions: Tuple[int, ...] = ()
    trust_tier: str = "hypothesis"
    trust_weight: float = 0.0
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """هم‌سازی شمار شواهد: اگر evidence_count ثبت نشده ولی شناسهٔ شواهد
        پیوندی موجود است، شمار واقعی شناسه‌ها مبنای قرار می‌گیرد (بدون
        اختراع — فقط هم‌سازی دو نمایهٔ یک دارایی)."""
        if int(self.evidence_count) <= 0 and self.evidence_ids:
            self.evidence_count = len(self.evidence_ids)

    def validate(self, n_actions: int) -> None:
        """اعتبارسنجی قرارداد - کاندیدای ناقص هرگز وارد داوری نمی‌شود."""
        if not self.candidate_id:
            raise CandidateError("candidate_id خالی است")
        if self.source not in SOURCE_PRIORITY:
            raise CandidateError(f"منبع ناشناخته: {self.source!r}")
        if not (0 <= int(self.action) < n_actions):
            raise CandidateError(
                f"اکشن خارج از بازه: {self.action} (n_actions={n_actions})")
        for name in ("goal_relevance", "estimated_risk", "confidence",
                     "uncertainty"):
            v = float(getattr(self, name))
            if not (0.0 <= v <= 1.0):
                raise CandidateError(f"{name} خارج از [0,1]: {v}")
        if self.freshness_steps < 0:
            raise CandidateError("freshness_steps منفی است")

    def is_fresh(self, current_step: int) -> bool:
        """TTL بر حسب گام - پیشنهادهای کهنه منقضی می‌شوند (بدون ساعت دیواری)."""
        return (int(current_step) - int(self.created_step)) <= int(self.freshness_steps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "source": self.source,
            "action": int(self.action),
            "goal_relevance": round(self.goal_relevance, 4),
            "evidence_ids": list(self.evidence_ids)[:8],
            "evidence_count": int(self.evidence_count),
            "expected_utility": round(self.expected_utility, 4),
            "estimated_risk": round(self.estimated_risk, 4),
            "confidence": round(self.confidence, 4),
            "uncertainty": round(self.uncertainty, 4),
            "context": self.context, "model_version": self.model_version,
            "created_step": int(self.created_step),
            "freshness_steps": int(self.freshness_steps),
            "avoid_actions": [int(a) for a in self.avoid_actions],
            "trust_tier": self.trust_tier,
            "trust_weight": round(self.trust_weight, 4),
            "provenance": {k: v for k, v in list(self.provenance.items())[:8]},
        }
