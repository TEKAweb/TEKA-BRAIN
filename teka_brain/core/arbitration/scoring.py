"""TEK01.6 فاز ۲ — مدل امتیازدهی داوری (ScoringModel).

قرارداد ضد-جادویی (الزام SPEC): هیچ وزن هاردکد بی‌تعریف — هر جملهٔ
امتیاز تعریف روشن دارد و می‌بایست با بنچمارک قابل‌سنجش باشد:

  final(c) = w_utility×expected_utility
           − w_risk×estimated_risk
           − w_uncertainty×uncertainty
           + w_trust×trust_weight
           + w_goal×goal_relevance

تعریف جمله‌ها (تفسیر عملیاتی):
- expected_utility : فایدهٔ موردانتظار از دادهٔ واقعی منبع (Q جدول،
  اطمینان تحویل روتین، بازگشت پیشین تداعی). مقیاس: همان مقیاس منبع،
  کلیپ به [−1,1] پیش از ترکیب.
- estimated_risk   : احتمال نتیجهٔ بد شناخته‌شده (فکت شکست verified،
  جریمهٔ برخورد وزنی). [0,1].
- uncertainty      : نبود شواهد — 1/sqrt(1+n) نرمال‌شده (n = شمار شواهد
  مستقل). کاندیدای بی‌شواهد بیشینهٔ عدم‌قطعیت را دارد.
- trust_weight     : خروجی TrustPolicy (0..1) — سقف اعتمادِ منشأ.
- goal_relevance   : ارتباط با هدف فعال از منبع واقعی (فاصلهٔ هدف،
  برچسب زیرهدف). [0,1].

کالیبراسیون: ``calibrate`` در v1 فقط نسخهٔ کالیبراسیون و آمار تطبیق
رتبه‌ای را ثبت می‌کند (بدون تغییر وزن‌ها) — تغییر وزن بر پایهٔ داده
held-out نیازمند بنچمارک فاز ۷ است؛ هر تغییر آینده باید با نسخهٔ جدید
model_version ثبت شود.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .candidate import ActionCandidate
from .evidence import Evidence

MODEL_VERSION = "arbitration-v1"


@dataclass
class ScoringConfig:
    """وزن‌های مستند — هر تغییر باید با بنچمارک و bump نسخه همراه باشد."""

    w_utility: float = 1.0
    w_risk: float = 0.5
    w_uncertainty: float = 0.3
    w_trust: float = 0.4
    w_goal: float = 0.3
    utility_clip: float = 1.0

    def to_dict(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in (
            "w_utility", "w_risk", "w_uncertainty", "w_trust", "w_goal",
            "utility_clip")}


@dataclass
class ScoreBreakdown:
    """گزارش تجزیهٔ امتیاز — شفافیت کامل هر جمله."""

    candidate_id: str
    final: float
    terms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"candidate_id": self.candidate_id,
                "final": round(self.final, 6),
                "terms": {k: round(v, 6) for k, v in self.terms.items()}}


class ScoringModel:
    """امتیازدهی قطعی کاندیداها - هر جمله با تفسیر مستند."""

    def __init__(self, cfg: ScoringConfig | None = None) -> None:
        self.cfg = cfg or ScoringConfig()
        self.calibration_version = "none-v1"

    def uncertainty_from_evidence(self, n_evidence: int) -> float:
        """عدم‌قطعیت = 1/sqrt(1+n) — کاندیدای بی‌شواهد بیشینه."""
        n = max(0, int(n_evidence))
        return 1.0 / (1.0 + n) ** 0.5

    def score(self, cand: ActionCandidate, evidences: List[Evidence]) -> ScoreBreakdown:
        c = self.cfg
        utility = max(-c.utility_clip, min(c.utility_clip,
                                           float(cand.expected_utility)))
        risk = float(cand.estimated_risk)
        uncertainty = float(cand.uncertainty) if cand.uncertainty is not None \
            else self.uncertainty_from_evidence(len(evidences))
        trust = float(cand.trust_weight)
        goal = float(cand.goal_relevance)
        terms = {
            "utility": c.w_utility * utility,
            "risk": -c.w_risk * risk,
            "uncertainty": -c.w_uncertainty * uncertainty,
            "trust": c.w_trust * trust,
            "goal": c.w_goal * goal,
        }
        final = sum(terms.values())
        return ScoreBreakdown(candidate_id=cand.candidate_id, final=final,
                              terms=terms)

    def rank(self, scored: List[Tuple[ActionCandidate, ScoreBreakdown]]
             ) -> List[Tuple[ActionCandidate, ScoreBreakdown]]:
        """مرتب‌سازی قطعی: امتیاز نزولی؛ تای‌بریک (اولویت منبع، id واژگانی)."""
        from .candidate import SOURCE_PRIORITY

        def key(t: Tuple[ActionCandidate, ScoreBreakdown]):
            cand, sb = t
            return (-sb.final,
                    SOURCE_PRIORITY.get(cand.source, 99),
                    cand.candidate_id)

        return sorted(scored, key=key)

    def calibrate(self, ranked_pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
        """ثبت آمار تطبیق رتبه‌ای (v1: فقط ثبت — بدون تغییر وزن).

        ranked_pairs: فهرست (rank_model، rank_outcome) جفت‌های held-out؛
        همبستگی رتبه‌ای اسپیرمن ساده برای گزارش.
        """
        n = len(ranked_pairs)
        if n < 2:
            self.calibration_version = "insufficient-v1"
            return {"n": n, "spearman": None,
                    "version": self.calibration_version}
        rx = [p[0] for p in ranked_pairs]
        ry = [p[1] for p in ranked_pairs]
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in ranked_pairs)
        dx = (sum((a - mx) ** 2 for a in rx)) ** 0.5
        dy = (sum((b - my) ** 2 for b in ry)) ** 0.5
        rho = num / (dx * dy) if dx > 0 and dy > 0 else 0.0
        self.calibration_version = "reported-v1"
        return {"n": n, "spearman": round(rho, 4),
                "version": self.calibration_version}
