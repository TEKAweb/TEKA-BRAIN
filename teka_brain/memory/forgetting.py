"""فراموشی سازگار (Adaptive Forgetting) - حذف هوشمند با حفاظ و بازیابی.

اصل: اطلاعات مهم به‌خاطر کهنه‌بودن حذف نمی‌شود. امتیاز نگهداشت هر تجربه
ترکیب وزنی پنج عامل است (فاز ۳.۴):
- تازگی (recency)          : نزدیکی آخرین استفاده/ثبت
- فایده (usefulness)       : بسامد بازیابی واقعی + اثر تاریخی (access_count)
- اهمیت (importance)       : برچسب صریح (مثلاً پاداش هدف، تجربهٔ کلیدی)
- اطمینان (confidence)     : اعتبار محتوا
- مربوط بودن (relevance)   : درجهٔ اتصال در گراف تداعی

سیاست‌ها:
- adaptive : امتیاز ترکیبی؛ پایین‌ترین‌ها فراموش می‌شوند
- fixed    : قدیمی‌ترین‌ها (خط پایهٔ مقایسه - فاز ۶ E6)
- importance-protect: اهمیت >= حد، هرگز حذف نمی‌شود (فقط کمانچه)

فراموشی پیش‌فرض «نرم» است: تجربه به کمانچهٔ بازیابی‌پذیر می‌رود
(archived=1) و با unarchive بازمی‌گردد. حذف قطعی فقط صریح است.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from teka_brain.config import ForgettingConfig
from teka_brain.memory.store import Experience, MemoryStore


@dataclass
class ForgettingReport:
    policy: str = "adaptive"
    considered: int = 0
    archived: int = 0
    deleted: int = 0
    protected: int = 0
    recovered_from_archive: int = 0
    sample_scores: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"policy": self.policy, "considered": self.considered,
                "archived": self.archived, "deleted": self.deleted,
                "protected": self.protected,
                "recovered": self.recovered_from_archive}


class AdaptiveForgetting:
    """موتور فراموشی با سیاست‌های قابل‌پیکربندی و بازیابی."""

    def __init__(self, store: MemoryStore, cfg: Optional[ForgettingConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or ForgettingConfig()

    # ---------- امتیاز نگهداشت ----------
    def retention_score(self, exp: Experience, now: Optional[float] = None) -> float:
        """امتیاز نگهداشت در [0,1]؛ بالاتر = ارزشمندتر."""
        now = now or time.time()
        w = self.cfg.weights  # (recency, usefulness, importance, confidence, relevance)
        # تازگی: بر پایهٔ آخرین دسترسی (نه صرفاً ثبت) - نیم‌عمر ۳۰ روز پیش‌فرض
        ref_t = exp.last_access if exp.last_access else exp.created_at
        age_days = max(0.0, (now - ref_t) / 86400.0)
        recency = math_exp_decay(age_days, half_life_days=30.0)
        # فایده: لگاریتم بسامد بازیابی واقعی
        usefulness = min(1.0, (exp.access_count / 5.0) if exp.access_count else 0.0)
        # TEK01.6 Phase 3.4 — retrieval-aware usefulness: the bounded
        # access history modulates usefulness by its success ratio.
        # Failed retrievals reduce usefulness up to 50%; unknown history
        # leaves it untouched. Age alone can never delete an item:
        # recency is one bounded factor of five and the protection rails
        # (importance floor, semantic-fact backing) pull the other way.
        stats = self.store.access_stats(exp.id)
        if stats["n"] > 0:
            success_ratio = stats["n_success"] / stats["n"]
            usefulness *= (0.5 + 0.5 * success_ratio)
        # اهمیت و اطمینان مستقیم از فراداده
        importance = exp.importance
        confidence = exp.confidence
        # مربوط بودن: درجهٔ گره در گراف تداعی
        degree = self.store.node_degree(exp.id)
        relevance = min(1.0, degree / 8.0)
        score = (w[0] * recency + w[1] * usefulness + w[2] * importance
                 + w[3] * confidence + w[4] * relevance)
        # حفاظ معنایی: تجربه‌ای که پشتیبان واقعیت معنایی است، حفظ می‌شود
        if self._backs_semantic_fact(exp.id):
            score = max(score, 0.95)
        return score

    def _backs_semantic_fact(self, exp_id: str) -> bool:
        row = self.store.conn.execute(
            "SELECT 1 FROM semantic_fact WHERE evidence LIKE ? LIMIT 1",
            (f'%"{exp_id}"%',)).fetchone()
        return row is not None

    # ---------- اجرای فراموشی ----------
    def forget_to_budget(self, keep: int, policy: str = "adaptive",
                         hard_delete: bool = False,
                         now: Optional[float] = None) -> ForgettingReport:
        """کاهش حافظه تا بودجه؛ پیش‌فرض کمانچهٔ بازیابی‌پذیر.

        ``now`` can be injected for deterministic benchmarks (Phase 3.4).
        """
        report = ForgettingReport(policy=policy)
        now = now or time.time()
        exps = self.store.query_experiences(kind="transition", limit=100000,
                                            include_archived=False)
        report.considered = len(exps)
        if len(exps) <= keep:
            return report
        if policy == "fixed":
            ordered = sorted(exps, key=lambda e: e.created_at)  # قدیمی‌ترین اول
        else:
            scored = [(self.retention_score(e, now), e) for e in exps]
            ordered = [e for _, e in sorted(scored, key=lambda t: t[0])]
        to_forget = ordered[: len(exps) - keep]
        for e in to_forget:
            if e.importance >= self.cfg.protect_importance or self._backs_semantic_fact(e.id):
                report.protected += 1
                continue
            if hard_delete and self.cfg.archive_policy == "delete":
                self.store.hard_delete([e.id])
                report.deleted += 1
            else:
                self.store.archive([e.id])
                report.archived += 1
            if len(report.sample_scores) < 10:
                report.sample_scores.append({
                    "id": e.id, "state_key": e.state_key,
                    "importance": e.importance, "access_count": e.access_count})
        return report

    def forget_below_score(self, threshold: float, hard_delete: bool = False) -> ForgettingReport:
        """فراموشی همهٔ تجربه‌های زیر آستانهٔ امتیاز (سیاست پیوسته)."""
        report = ForgettingReport(policy=f"score<{threshold}")
        now = time.time()
        exps = self.store.query_experiences(kind="transition", limit=100000,
                                            include_archived=False)
        report.considered = len(exps)
        for e in exps:
            if self.retention_score(e, now) < threshold:
                if e.importance >= self.cfg.protect_importance or self._backs_semantic_fact(e.id):
                    report.protected += 1
                    continue
                if hard_delete and self.cfg.archive_policy == "delete":
                    self.store.hard_delete([e.id])
                    report.deleted += 1
                else:
                    self.store.archive([e.id])
                    report.archived += 1
        return report

    # ---------- بازیابی ----------
    def recover(self, exp_ids: Optional[List[str]] = None, limit: int = 1000) -> int:
        """بازگرداندن تجربه‌های کمانچه‌شده (همه یا فهرست مشخص)."""
        if exp_ids is None:
            rows = self.store.query_experiences(kind="transition", limit=limit,
                                                include_archived=True)
            exp_ids = [e.id for e in rows if e.archived]
        n = self.store.archive(exp_ids, unarchive=True)
        self.store.record_event("forgetting", "recover", data={"count": n})
        return n

    def stats(self) -> Dict[str, Any]:
        all_exps = self.store.query_experiences(kind="transition", limit=100000,
                                                include_archived=True)
        active = [e for e in all_exps if not e.archived]
        return {
            "active": len(active), "archived": len(all_exps) - len(active),
            "protected_importance": sum(1 for e in active
                                        if e.importance >= self.cfg.protect_importance),
        }


def math_exp_decay(age_days: float, half_life_days: float) -> float:
    """واپاشی نمایی با نیم‌عمر مشخص - در [0,1]."""
    if age_days <= 0:
        return 1.0
    return 0.5 ** (age_days / max(1e-9, half_life_days))
