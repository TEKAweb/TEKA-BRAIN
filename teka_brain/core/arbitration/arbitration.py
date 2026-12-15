"""TEK01.6 فاز ۲ — موتور داوری شناختی (ArbitrationEngine).

قرارداد معماری: هیچ زیرسیستم شناختی کنترل اکشن را مستقیماً نمی‌گیرد؛
همه «پیشنهاد ساختاریافته» تولید می‌کنند و این موتور انتخاب توجیه‌شده
را انجام می‌دهد (یا صریحاً امتناع می‌کند). خط لوله (قطعی):

  ۱. دریافت پیشنهادها (ActionCandidate از زیرسیستم‌ها)
  ۲. اعتبارسنجی قرارداد + تازگی (TTL بر حسب گام)
  ۳. ارزیابی اعتماد (TrustPolicy روی شواهد پیوندی)
  ۴. اعمال قیود اکشن محیط (legal_action_fn) — اکشن غیرمجاز فیلتر می‌شود
  ۵. امتیازدهی (ScoringModel — هر جمله با تفسیر مستند)
  ۶. تشخیص/حل تعارض (ConflictDetector — ترجیح سبک Soar)
  ۷. امتناع در صورت نبود شواهد/اعتماد کافی (AbstentionPolicy)
  ۸. انتخاب قطعی + رد کامل (ArbitrationTrace)

حالت قطعی: هیچ RNG در خط لوله نیست؛ مرتب‌سازی پایدار و تای‌بریک
(امتیاز، اولویت منبع، id واژگانی) — ورودی یکسان → خروجی یکسان.

هیچ ادعای هوشمندی از وزن‌ها نیست: هر جملهٔ امتیاز تعریف و بنچمارک
مستقل دارد (فاز ۷) و کالیبراسیون نسخه‌دار است.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .abstention import Abstention, AbstentionPolicy
from .candidate import ActionCandidate, CandidateError, SOURCE_PRIORITY
from .conflict import ConflictDetector, ConflictSet
from .evidence import Evidence
from .scoring import MODEL_VERSION, ScoreBreakdown, ScoringModel
from .trace import ArbitrationTrace
from .trust import TrustPolicy


@dataclass
class ArbitrationResult:
    """خروجی داوری: انتخاب توجیه‌شده یا امتناع + رد کامل."""

    selected: Optional[ActionCandidate]
    selected_score: Optional[ScoreBreakdown]
    abstention: Optional[Abstention]
    trace: ArbitrationTrace = field(default_factory=ArbitrationTrace)

    def to_dict(self) -> Dict[str, Any]:
        return {"selected": (self.selected.to_dict() if self.selected else None),
                "score": (self.selected_score.to_dict()
                          if self.selected_score else None),
                "abstention": (self.abstention.to_dict()
                               if self.abstention else None),
                "trace": self.trace.to_dict()}


class ArbitrationEngine:
    """داوری مرکزی پیشنهادهای اکشن — قطعی، قابل‌ردیابی، امتناع‌پذیر."""

    def __init__(self, *, trust: Optional[TrustPolicy] = None,
                 scoring: Optional[ScoringModel] = None,
                 conflicts: Optional[ConflictDetector] = None,
                 abstention: Optional[AbstentionPolicy] = None,
                 legal_action_fn: Optional[Callable[[int], bool]] = None,
                 n_actions: int = 4,
                 deterministic: bool = True) -> None:
        self.trust = trust or TrustPolicy()
        self.scoring = scoring or ScoringModel()
        self.conflicts = conflicts or ConflictDetector()
        self.abstention_policy = abstention or AbstentionPolicy(
            trust=self.trust)
        self.legal_action_fn = legal_action_fn
        self.n_actions = int(n_actions)
        self.deterministic = bool(deterministic)
        self.last_trace: Optional[ArbitrationTrace] = None

    # ---------- خط لوله اصلی ----------
    def arbitrate(self, proposals: List[Tuple[ActionCandidate, List[Evidence]]],
                  *, current_step: int = 0, context: str = ""
                  ) -> ArbitrationResult:
        """دریافت (کاندیدا، شواهدش)ها → انتخاب یا امتناع + رد کامل."""
        t0 = time.perf_counter()
        tr = ArbitrationTrace(cycle_step=int(current_step), context=context,
                              model_version=MODEL_VERSION,
                              deterministic=self.deterministic)
        tr.add_received([c for c, _e in proposals])

        # ۲) اعتبارسنجی + تازگی
        valid: List[Tuple[ActionCandidate, List[Evidence]]] = []
        for cand, evs in proposals:
            try:
                cand.validate(self.n_actions)
            except CandidateError as exc:
                tr.invalid_ids.append(f"{cand.candidate_id}:{exc}")
                continue
            if not cand.is_fresh(int(current_step)):
                tr.expired_ids.append(cand.candidate_id)
                continue
            valid.append((cand, evs))

        # ۳) اعتماد
        for cand, evs in valid:
            w, tier = self.trust.evaluate(cand, evs, current_context=context)
            cand.trust_weight, cand.trust_tier = w, tier
            tr.trust_evaluations.append({
                "candidate_id": cand.candidate_id, "trust": round(w, 4),
                "tier": tier,
                "evidence": [e.to_dict() for e in evs[:4]]})

        # ۴) قیود اکشن محیط
        legal: List[Tuple[ActionCandidate, List[Evidence]]] = []
        for cand, evs in valid:
            if self.legal_action_fn is not None and not self.legal_action_fn(int(cand.action)):
                tr.legality_filtered.append({
                    "candidate_id": cand.candidate_id,
                    "action": int(cand.action), "reason": "not_env_legal"})
                continue
            legal.append((cand, evs))

        # ۵) امتیازدهی
        scored: List[Tuple[ActionCandidate, ScoreBreakdown]] = []
        for cand, evs in legal:
            sb = self.scoring.score(cand, evs)
            scored.append((cand, sb))
            tr.scores.append(sb.to_dict())

        # ۶) تعارض (فقط میان کاندیداهای قانونیِ امتیاز گرفته)
        conflicts: List[ConflictSet] = []
        if scored:
            cands = [c for c, _s in scored]
            sc_map = {c.candidate_id: sb.final for c, sb in scored}
            trust_map = {c.candidate_id: c.trust_weight for c, _s in scored}
            conflicts = self.conflicts.detect(cands, sc_map, trust_map)
            if conflicts:
                tr.conflicts = [c.to_dict() for c in conflicts]
                surviving_ids = {c.candidate_id for c in
                                 ConflictDetector.apply_conflicts(cands, conflicts)}
                scored = [(c, sb) for c, sb in scored
                          if c.candidate_id in surviving_ids]

        # ۷) امتناع
        ab = self.abstention_policy.check([c for c, _s in scored])
        if ab is not None:
            tr.abstention = ab.to_dict()
            self.last_trace = tr
            tr.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ArbitrationResult(selected=None, selected_score=None,
                                     abstention=ab, trace=tr)

        # ۸) انتخاب قطعی
        ranked = self.scoring.rank(scored)
        best_cand, best_sb = ranked[0]
        tr.selected_id = best_cand.candidate_id
        tr.selected_action = int(best_cand.action)
        tr.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_trace = tr
        return ArbitrationResult(selected=best_cand, selected_score=best_sb,
                                 abstention=None, trace=tr)
