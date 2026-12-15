"""تثبیت حافظه (Memory Consolidation) - تبدیل اپیزود تکراری به دانش معنایی.

فرآیند دو-سیستمی الهام‌گرفته از McClelland, McNaughton & O'Reilly (1995):
هیپوکامپ سریع و خام یاد می‌گیرد (حافظهٔ اپیزودیک)؛ قشر به‌تدریج آمار
ساختار محیط را استخراج می‌کند (حافظهٔ معنایی). این ماژول قرینهٔ محاسباتی
آن «استخراج آماری با دروازهٔ شواهد» است:

۱) تشخیص تجربهٔ تکرارشده: گروه‌بندی تجربه‌های verified بر کلید الگو
   (زمینه، حالت، اکشن)؛ گروه با تکرار >= min_repeats کاندیداست.
۲) تجمیع شواهد: توزیع پاداش‌های دیده‌شده برای همان کلید.
۳) برآورد اطمینان: پسین بتا با پیشین Config؛ گزارش کران پایین (سخت‌گیرانه).
۴) تشخیص تناقض: اگر توزیع نتیجه‌ها دودشده باشد (اختلاف میانگین‌ها > حد)،
   به‌جای یک واقعیت، دو ادعای رقیب ثبت می‌شود و تناقض علامت می‌خورد.
۵) به‌روزرسانی دانش معنایی با منشأ کامل (شناسهٔ تجربه‌های شاهد).
۶) تاریخچهٔ تثبیت و بازگشت‌پذیری (undo => supersede، نه حذف).

هیچ‌گاه پاسخ AI بیرونی تأییدنشده مستقیماً دانش معنایی نمی‌شود:
دروازهٔ require_verified فقط تجربه‌های validation_status='verified'
را تثبیت می‌کند (الزام صریح فاز ۳.۳).
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from teka_brain.config import ConsolidationConfig
from teka_brain.memory.store import Experience, MemoryStore


@dataclass
class ConsolidationReport:
    """خروجی ساخت‌یافتهٔ یک چرخهٔ تثبیت."""

    cycles_scanned: int = 0
    candidate_patterns: int = 0
    facts_created: int = 0
    facts_reinforced: int = 0
    contradictions_flagged: int = 0
    skipped_unverified: int = 0
    consolidation_id: str = ""
    fact_ids: List[str] = field(default_factory=list)
    details: List[Dict[str, Any]] = field(default_factory=list)


def _beta_lower_bound(successes: int, trials: int, prior_a: float, prior_b: float) -> float:
    """کران پایین محافظه‌کارانهٔ میانگین پسین بتا (بدون scipy).

    mean = (a + s) / (a + b + n)؛ سپس جریمهٔ عدم‌قطعیت: منهای σ پسین.
    """
    a = prior_a + successes
    b = prior_b + trials - successes
    n = a + b
    mean = a / n
    # واریانس تقریبی بتا
    var = a * b / (n * n * (n + 1.0))
    return max(0.0, min(1.0, mean - math.sqrt(var)))


class Consolidator:
    """موتور تثبیت اپیزودیک→معنایی."""

    def __init__(self, store: MemoryStore, cfg: Optional[ConsolidationConfig] = None) -> None:
        self.store = store
        self.cfg = cfg or ConsolidationConfig()

    @staticmethod
    def pattern_key(exp: Experience) -> Optional[Tuple[str, ...]]:
        """کلید الگو: (زمینه، حالت، اکشن) - نتیجه (پاداش) در کلید نیست."""
        try:
            pl = json.loads(exp.payload)
        except Exception:
            return None
        if pl.get("type") != "transition":
            return None
        return (str(pl.get("context", "")), str(pl.get("state")), str(pl.get("action")))

    def consolidate_once(self, *, min_repeats: Optional[int] = None) -> ConsolidationReport:
        """یک چرخهٔ کامل تثبیت روی همهٔ تجربه‌های eligible."""
        min_rep = min_repeats if min_repeats is not None else self.cfg.min_repeats
        exps = self.store.query_experiences(kind="transition", limit=100000)
        return self._consolidate_exps(exps, min_rep)

    def consolidate_since(self, since: float, *,
                          min_repeats: Optional[int] = None) -> ConsolidationReport:
        """تثبیت افزایشی: فقط تجربه‌های تازه‌تر از نشانwater (TEK01.5.1 فاز ۵).

        هم‌ارزی با consolidate_once: گروه‌بندی روی اعضای تازه؛ پشتوانهٔ
        الگوهای قدیمی از طریق occurrences همان کلید در جدول واقعیت تقویت
        می‌شود؛ هزینهٔ اسکن به تجربه‌های تازه محدود می‌شود.
        """
        min_rep = min_repeats if min_repeats is not None else self.cfg.min_repeats
        exps = self.store.query_experiences(kind="transition", since=since,
                                            limit=100000)
        return self._consolidate_exps(exps, min_rep)

    def _consolidate_exps(self, exps, min_rep: int) -> ConsolidationReport:
        report = ConsolidationReport()
        report.cycles_scanned += 1

        groups: Dict[Tuple[str, ...], List[Experience]] = defaultdict(list)
        for e in exps:
            if self.cfg.require_verified and e.validation_status != "verified":
                report.skipped_unverified += 1
                continue
            key = self.pattern_key(e)
            if key is not None:
                groups[key].append(e)

        fact_ids: List[str] = []
        for key, members in groups.items():
            # تشخیص تجربهٔ تکرارشده: هر تجربه ممکن است به‌خاطر dedup با
            # «occurrences» ذخیره شده باشد - هر تکرار یک مشاهدهٔ مستقل است.
            total_occurrences = sum(max(1, e.occurrences) for e in members)
            if total_occurrences < min_rep:
                continue
            report.candidate_patterns += 1
            ctx, state, action = key
            rewards: List[float] = []
            for e in members:
                r = e.reward if e.reward is not None else 0.0
                rewards.extend([r] * max(1, e.occurrences))
            mean_r = sum(rewards) / len(rewards)
            # تشخیص تناقض: دو زیرگروه با نتیجهٔ متفاوت (اختلاف > حد)
            pos = [r for r in rewards if r > 0]
            neg = [r for r in rewards if r <= 0]
            evidence_ids = [e.id for e in members]
            subject = f"state:{state}"
            predicate = f"action:{action}@ctx:{ctx}"
            details = {"pattern": list(key), "n": len(members), "mean_reward": mean_r}

            if pos and neg:
                # تشخیص تناقض: اقلیتِ معنادار (>= margin) در توزیع نتیجه‌ها
                # => دو ادعای رقیب ثبت می‌شود؛ هیچ ادغام خاموشی رخ نمی‌دهد
                minority = min(len(pos), len(neg)) / len(rewards)
                if minority >= self.cfg.conflict_margin:
                    p_success = len(pos) / len(rewards)
                    conf = _beta_lower_bound(len(pos), len(rewards), *self.cfg.beta_prior)
                    fid1, new1 = self.store.upsert_fact(
                        subject, predicate, "outcome:reward", conf, evidence_ids,
                        origin="consolidation", validation_status="unverified")
                    fid2, new2 = self.store.upsert_fact(
                        subject, predicate, f"outcome:failure(p={1 - p_success:.2f})",
                        1 - conf if conf < 0.5 else conf, evidence_ids,
                        origin="consolidation", validation_status="unverified")
                    self.store.mark_fact_contradicted(fid1)
                    report.contradictions_flagged += 1
                    details["contradiction"] = True
                    report.details.append(details)
                    if new1:
                        fact_ids.append(fid1); report.facts_created += 1
                    else:
                        report.facts_reinforced += 1
                    continue
                # اختلاف جزئی و جهت‌دار: ادغام به‌سمت اکثریت با اطمینان متناسب
                mean_r = sum(rewards) / len(rewards)

            # مسیر عادی: یک واقعیت از نتایج همگرا
            conf = _beta_lower_bound(len(pos), len(rewards), *self.cfg.beta_prior)
            if conf < self.cfg.min_confidence:
                details["skipped_low_confidence"] = conf
                report.details.append(details)
                continue
            outcome = "outcome:reward" if mean_r > 0 else "outcome:neutral"
            fid, is_new = self.store.upsert_fact(
                subject, predicate, outcome, conf, evidence_ids,
                origin="consolidation",
                validation_status="verified" if conf >= self.cfg.min_confidence else "unverified")
            details["fact_id"] = fid
            details["confidence"] = conf
            report.details.append(details)
            if is_new:
                fact_ids.append(fid); report.facts_created += 1
            else:
                report.facts_reinforced += 1

        report.fact_ids = fact_ids
        report.consolidation_id = self.store.log_consolidation(
            "consolidate", fact_ids,
            {"candidates": report.candidate_patterns,
             "contradictions": report.contradictions_flagged,
             "skipped_unverified": report.skipped_unverified})
        self.store.record_event("consolidation", "cycle", data={
            "facts_created": report.facts_created, "contradictions": report.contradictions_flagged})
        return report

    def consolidate_repeated_sequences(self, streams: List[List[str]], min_support: int = 3
                                       ) -> List[Dict[str, Any]]:
        """تثبیت دنباله‌های اکشن تکرارشونده به واقعیت «روتین» معنایی."""
        from teka_brain.memory.associations import AssociationEngine
        eng = AssociationEngine(self.store)
        seqs = eng.recurring_sequences(streams, n=2, min_support=min_support)
        facts = []
        for seq, support in seqs[:20]:
            fid, _ = self.store.upsert_fact(
                "routine", "sequence", "->".join(seq), min(1.0, support / (support + 2.0)),
                [], origin="consolidation", validation_status="unverified")
            facts.append({"id": fid, "sequence": list(seq), "support": support})
        return facts

    def undo(self, consolidation_id: str, rationale: str = "manual undo") -> int:
        return self.store.undo_consolidation(consolidation_id, rationale)
