"""TEK01.6 فاز ۲ — موتور داوری شناختی TEKA BRAIN.

بستهٔ داوری: پیشنهاد ساختاریافته (candidate) + شواهد نوع‌دار (evidence)
+ سیاست اعتماد (trust) + امتیازدهی مستند (scoring) + تعارض (conflict)
+ امتناع (abstention) + رد کامل (trace) + موتور مرکزی (arbitration).

قرارداد معماری: هیچ زیرسیستم شناختی کنترل اکشن را مستقیماً نمی‌گیرد.
الگوهای استخراجی از Soar (پیشنهاد عملگر/ترجیح/امپاس)، ACT-R (شواهد
پیوندی با عدم‌قطعیت) و OpenCog (شواهد نوع‌دار با وضعیت اعتبار) — همه
پیاده‌سازی مستقل، بدون کپی کد، سازگار با لایسنس‌ها (BSD/MIT-family برای
الگوها؛ AGPL AtomSpace: صفر کد کپی‌شده).
"""

from .abstention import Abstention, AbstentionPolicy
from .arbitration import ArbitrationEngine, ArbitrationResult
from .candidate import (ActionCandidate, CandidateError, REQUIRED_SOURCES,
                        SOURCE_PRIORITY)
from .conflict import ConflictDetector, ConflictSet
from .evidence import (Evidence, evidence_from_association, evidence_from_episodic,
                       evidence_from_fact, evidence_from_q, evidence_from_routine)
from .scoring import MODEL_VERSION, ScoringConfig, ScoringModel
from .trace import ArbitrationTrace
from .trust import TrustPolicy

__all__ = [
    "Abstention", "AbstentionPolicy",
    "ArbitrationEngine", "ArbitrationResult",
    "ActionCandidate", "CandidateError", "REQUIRED_SOURCES", "SOURCE_PRIORITY",
    "ConflictDetector", "ConflictSet",
    "Evidence", "evidence_from_association", "evidence_from_episodic",
    "evidence_from_fact", "evidence_from_q", "evidence_from_routine",
    "MODEL_VERSION", "ScoringConfig", "ScoringModel",
    "ArbitrationTrace", "TrustPolicy",
]
