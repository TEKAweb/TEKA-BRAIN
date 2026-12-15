"""رجیستری روتین (Routine Registry) - TEK01.4.1 فاز ۲.

اتصال زیرسیستم کشف روتین (TEK01.4 - تابعی و فرار) به هستهٔ عملیاتی:
روتین‌های کشف‌شده اینجا «نسخه‌دار، پایدار، منشأ-دار» می‌شوند و از نتیجهٔ
راستی‌آزمایی‌شدهٔ واقعی تغذیهٔ بازمی‌گیرند.

اصول ثابت پروژه:
- روتینِ پرب‌رخداد هرگز «خودکار درست» نیست؛ اطمینان فقط از نتیجهٔ راستی‌آزمایی‌شده
  می‌آید (کران پایین ویلسون × ضریب پشتیبان) و روتینِ کم‌شاهد هرگز اطمینان کامل نمی‌گیرد.
- نسخه‌های تاریخی هرگز حذف نمی‌شوند؛ بازگشت (rollback) همیشه ممکن است.
- تناقض بین روتین‌ها آشکار می‌شود اما هرگز بی‌سروصدا حذف نمی‌شود.
- انتخاب زمینه‌آگاه: با شواهد ناکافی، امتناع می‌کند (هیچ روتینی تحمیل نمی‌شود).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from teka_brain.memory.routines import RoutineDiscovery, wilson_lower_bound
from teka_brain.memory.store import MemoryStore

STATUS_ACTIVE = "active"
STATUS_STALE = "stale"
STATUS_INVALID = "invalid"
STATUS_CONFLICT = "conflict"      # تناقض آشکارشده - انتخاب‌گر دوری می‌کند
VALID_STATUSES = (STATUS_ACTIVE, STATUS_STALE, STATUS_INVALID, STATUS_CONFLICT)


@dataclass
class RoutineRecord:
    """یک روتین نسخه‌دار با منشأ، تاریخچه و نتیجه‌سنجی راستی‌آزمایی‌شده."""

    routine_id: str
    sequence: Tuple[str, ...]              # نمونهٔ عینی نماینده
    wildcard: Tuple[Optional[str], ...]    # الگوی تعمیم‌یافته (None = جایگاه عام)
    version: int = 1
    contexts: Dict[str, int] = field(default_factory=dict)   # پشتیبان کشف به‌ازای زمینه
    usage_contexts: Dict[str, int] = field(default_factory=dict)  # شمارش اجرای راستی‌آزمایی‌شده
    outcome_log: List[bool] = field(default_factory=list)  # ترتیب نتایج (سقف ۵۰)
    occurrences: int = 0                   # رخدادهای اجرا/تطبیق در عملیات (پس از ثبت)
    successes: int = 0                     # نتیجهٔ موفق راستی‌آزمایی‌شده
    failures: int = 0                      # نتیجهٔ شکست راستی‌آزمایی‌شده
    expected_reward: float = 0.0           # میانگین بازده مشاهده‌شدهٔ اجراها
    status: str = STATUS_ACTIVE
    status_reason: str = ""
    dependencies: List[str] = field(default_factory=list)    # routine_id های پیش‌نیاز
    provenance: Dict[str, Any] = field(default_factory=dict)  # منشأ: discovery/seed/config
    history: List[Dict[str, Any]] = field(default_factory=list)  # نسخه‌های پیشین
    first_registered: float = 0.0
    updated_at: float = 0.0
    last_used_episode: int = -1

    # ---------- آمار ----------
    @property
    def support(self) -> int:
        return self.occurrences

    @property
    def success_rate(self) -> float:
        return self.successes / self.occurrences if self.occurrences else 0.0

    def confidence(self, z: float = 1.959963984540054) -> float:
        """اطمینان = کران پایین ویلسون نرخ موفقیت × ضریب پشتیبان (سقف < ۱).

        روتینِ بدون شاهدِ اجرا اطمینان صفر دارد - هرگز از فراوانیِ کشف اطمینان نمی‌سازد.
        """
        wl = wilson_lower_bound(self.successes, self.occurrences, z)
        support_factor = self.occurrences / (self.occurrences + 3.0)
        return wl * support_factor

    def evidence_ready(self, min_outcomes: int) -> bool:
        return self.occurrences >= min_outcomes

    @property
    def failure_prone(self) -> bool:
        return self.occurrences >= 5 and self.success_rate <= 0.35

    def matches(self, seq: Sequence[str]) -> bool:
        if len(seq) != len(self.wildcard):
            return False
        return all(w is None or w == s for w, s in zip(self.wildcard, seq))

    # ---------- سریال‌سازی ----------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "routine_id": self.routine_id, "version": self.version,
            "sequence": list(self.sequence),
            "wildcard": ["*" if w is None else w for w in self.wildcard],
            "contexts": dict(self.contexts),
            "usage_contexts": dict(self.usage_contexts),
            "outcome_log": list(self.outcome_log),
            "occurrences": self.occurrences, "successes": self.successes,
            "failures": self.failures, "success_rate": self.success_rate,
            "confidence": self.confidence(),
            "expected_reward": self.expected_reward,
            "status": self.status, "status_reason": self.status_reason,
            "dependencies": list(self.dependencies),
            "provenance": dict(self.provenance),
            "history": list(self.history),
            "last_used_episode": self.last_used_episode,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RoutineRecord":
        return cls(
            routine_id=d["routine_id"], version=int(d.get("version", 1)),
            sequence=tuple(d["sequence"]),
            wildcard=tuple(None if w == "*" else w for w in d["wildcard"]),
            contexts=dict(d.get("contexts", {})),
            usage_contexts=dict(d.get("usage_contexts", {})),
            outcome_log=list(d.get("outcome_log", [])),
            occurrences=int(d.get("occurrences", 0)),
            successes=int(d.get("successes", 0)),
            failures=int(d.get("failures", 0)),
            expected_reward=float(d.get("expected_reward", 0.0)),
            status=d.get("status", STATUS_ACTIVE),
            status_reason=d.get("status_reason", ""),
            dependencies=list(d.get("dependencies", [])),
            provenance=dict(d.get("provenance", {})),
            history=list(d.get("history", [])),
            first_registered=float(d.get("first_registered", 0.0)),
            updated_at=float(d.get("updated_at", 0.0)),
            last_used_episode=int(d.get("last_used_episode", -1)),
        )

    def _snapshot(self, action: str) -> Dict[str, Any]:
        """نسخهٔ تاریخی کامل از تعریف و وضعیت فعلی (قبل از تغییر)."""
        return {"action": action, "version": self.version,
                "sequence": list(self.sequence),
                "wildcard": ["*" if w is None else w for w in self.wildcard],
                "status": self.status, "occurrences": self.occurrences,
                "successes": self.successes, "failures": self.failures,
                "ts": time.time()}


class RoutineRegistry:
    """رجیستری پایدار روتین‌ها روی جدول routine در MemoryStore."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # ---------- ثبت ----------
    def register(self, sequence: Sequence[str],
                 wildcard: Optional[Sequence[Optional[str]]] = None,
                 *, contexts: Optional[Dict[str, int]] = None,
                 dependencies: Optional[List[str]] = None,
                 provenance: Optional[Dict[str, Any]] = None) -> RoutineRecord:
        """ثبت روتین؛ اگر routine_id موجود باشد، نسخهٔ تازه ساخته و تاریخچه حفظ می‌شود.

        wildcard نداده شود، همان دنبالهٔ عینی الگو گرفته می‌شود.
        """
        wildcard = tuple(wildcard) if wildcard is not None else tuple(sequence)
        rid = self._make_id(wildcard)
        prev = self.load(rid)
        now = time.time()
        if prev is None:
            rec = RoutineRecord(
                routine_id=rid, sequence=tuple(sequence), wildcard=wildcard,
                contexts=dict(contexts or {}), dependencies=list(dependencies or []),
                provenance=dict(provenance or {}),
                first_registered=now, updated_at=now)
            rec.history = []
        else:
            rec = prev
            rec.history.append(rec._snapshot("re-register"))
            rec.version += 1
            rec.sequence = tuple(sequence)
            rec.wildcard = wildcard
            if contexts:
                for c, n in contexts.items():
                    rec.contexts[c] = rec.contexts.get(c, 0) + n
            if dependencies:
                rec.dependencies = sorted(set(rec.dependencies) | set(dependencies))
            if provenance:
                rec.provenance.update(provenance)
            rec.updated_at = now
        self._save(rec)
        self.store.record_event("routine_registry", "registered", data={
            "routine_id": rid, "version": rec.version, "status": rec.status})
        return rec

    def ingest_discovery(self, discovery: RoutineDiscovery, *,
                         run_label: str = "unlabeled",
                         config_snapshot: Optional[Dict[str, Any]] = None) -> List[str]:
        """خروجی کشف روتین را به رکوردهای نسخه‌دار تبدیل می‌کند (منشأ ثبت می‌شود).

        توجه طراحی (درسِ E14/seed53): وضعیتِ کشف (stale/invalid) «قضاوتِ نسبیِ
        پنجرهٔ کشف» است، نه حکمِ عملیاتی؛ اگر به رجیستری منتقل شود، روتینِ
        سالم هرگز به `active()` نمی‌رسد و اعتبارسنجی عملیاتی قفل می‌شود.
        بنابراین همهٔ روتین‌های کشف‌شده به‌صورت active وارد می‌شوند؛ وضعیتِ
        کشف در provenance حفظ می‌شود و چرخهٔ عمر عملیاتی (کهنه‌شماری/فروپاشی/
        تناقض) توسط AdaptiveRoutineManager از نتایجِ واقعی بازساخته می‌شود.
        """
        ids = []
        prov = {"source": "routine_discovery", "run_label": run_label,
                "config": config_snapshot or {}, "registered_at": time.time()}
        for r in discovery.discover():
            prov_r = dict(prov)
            prov_r["discovery_status"] = r.status
            if r.status_reason:
                prov_r["discovery_status_reason"] = r.status_reason
            rec = self.register(r.sequence, r.wildcard, contexts=r.contexts,
                                provenance=prov_r)
            rec.status = STATUS_ACTIVE
            rec.status_reason = ""
            self._save(rec)
            ids.append(rec.routine_id)
        return ids

    # ---------- خواندن ----------
    def load(self, routine_id: str) -> Optional[RoutineRecord]:
        row = self.store.get_routine(routine_id)
        if row is None:
            return None
        return RoutineRecord.from_dict(json.loads(row["payload"]))

    def all(self, status: Optional[str] = None) -> List[RoutineRecord]:
        out = []
        for row in self.store.get_routines(status):
            out.append(RoutineRecord.from_dict(json.loads(row["payload"])))
        return out

    def active(self) -> List[RoutineRecord]:
        return [r for r in self.all() if r.status == STATUS_ACTIVE]

    @staticmethod
    def _make_id(wildcard: Sequence[Optional[str]]) -> str:
        return "R(" + "|".join(w if w is not None else "*" for w in wildcard) + ")"

    # ---------- نوشتن ----------
    def _save(self, rec: RoutineRecord) -> None:
        self.store.upsert_routine(rec.routine_id, rec.version,
                                  json.dumps(rec.to_dict(), ensure_ascii=False),
                                  status=rec.status, dependencies=rec.dependencies)

    def record_outcome(self, routine_id: str, *, success: bool, context: str,
                       episode_idx: int, reward: Optional[float] = None) -> Optional[RoutineRecord]:
        """ثبت نتیجهٔ راستی‌آزمایی‌شدهٔ اجرا - تنها مسیرِ تغذیهٔ اطمینان."""
        rec = self.load(routine_id)
        if rec is None:
            return None
        rec.history.append(rec._snapshot("outcome"))
        if len(rec.history) > 200:
            rec.history = rec.history[-200:]
        rec.occurrences += 1
        rec.usage_contexts[context] = rec.usage_contexts.get(context, 0) + 1
        rec.outcome_log.append(bool(success))
        if len(rec.outcome_log) > 50:
            rec.outcome_log = rec.outcome_log[-50:]
        if success:
            rec.successes += 1
        else:
            rec.failures += 1
        if reward is not None:
            n = rec.occurrences
            rec.expected_reward = ((n - 1) * rec.expected_reward + float(reward)) / n
        rec.last_used_episode = int(episode_idx)
        rec.updated_at = time.time()
        # فروپاشی: «قبلاً کار می‌کرد و حالا نه» - پنجرهٔ اولیه در برابر پنجرهٔ اخیر
        # (درسِ E8: روتینِ همیشه‌شکست‌خورده پیش‌بینِ شکست است و invalid نمی‌شود)
        log = rec.outcome_log
        if len(log) >= 10:
            early = log[:5]
            recent = log[-5:]
            early_rate = sum(early) / len(early)
            recent_rate = sum(recent) / len(recent)
            if early_rate >= 0.6 and recent_rate <= 0.15:
                rec.status = STATUS_INVALID
                rec.status_reason = (f"collapse: early={early_rate:.2f} "
                                     f"recent={recent_rate:.2f} "
                                     f"over {rec.occurrences} validated outcomes")
        self._save(rec)
        return rec

    # ---------- مدیریت تطبیقی ----------
    def detect_outdated(self, current_episode: int, gap: int = 20) -> List[str]:
        """روتین‌هایی که مدت‌ها در عملیات استفاده نشده‌اند => stale(outdated)."""
        out = []
        for rec in self.active():
            if (rec.last_used_episode >= 0
                    and current_episode - rec.last_used_episode > gap):
                rec.history.append(rec._snapshot("outdated"))
                rec.status = STATUS_STALE
                rec.status_reason = (f"outdated: last_used={rec.last_used_episode} "
                                     f"now={current_episode}")
                rec.updated_at = time.time()
                self._save(rec)
                out.append(rec.routine_id)
        return out

    @staticmethod
    def _overlap(a: Tuple[Optional[str], ...],
                 b: Tuple[Optional[str], ...]) -> Optional[int]:
        """قدرت هم‌پوشانی دو الگو روی مجموعهٔ تطبیق.

        - جایگاه با هر دو عینیِ متفاوت => مجموعهٔ تطبیق ناهم‌پوشان => None
        - در غیر این صورت: تعداد جایگاه‌های عینیِ مشترک (قدرت قید مشترک)
        """
        if len(a) != len(b):
            return None
        strength = 0
        for wa, wb in zip(a, b):
            if wa is not None and wb is not None:
                if wa != wb:
                    return None          # قید متضاد => ناهم‌پوشان
                strength += 1
        return strength

    def detect_contradictory(self) -> List[Tuple[str, str, str]]:
        """جفت‌روتین‌های ناسازگار: هم‌پوشانی بالا + نتیجهٔ مخالف در همان زمینه.

        خروجی: (id_برتر, id_ضعیف‌تر, دلیل) - ضعیف‌تر علامت conflict می‌خورد اما
        هرگز حذف نمی‌شود؛ تاریخچه و بازگشت حفظ می‌شود.
        """
        conflicts = []
        recs = [r for r in self.all() if r.status == STATUS_ACTIVE]
        for i, a in enumerate(recs):
            for b in recs[i + 1:]:
                ov = self._overlap(a.wildcard, b.wildcard)
                if ov is None:
                    continue
                n = len(a.wildcard)
                if ov < n - 1:      # هم‌پوشانی کم => دو روتین مستقل‌اند
                    continue
                shared = (set(a.usage_contexts or a.contexts)
                          & set(b.usage_contexts or b.contexts))
                if not shared:
                    continue
                if a.occurrences < 3 or b.occurrences < 3:
                    continue        # شاهدِ نتیجه کافی نیست - قضاوت نمی‌کنیم
                ra, rb = a.success_rate, b.success_rate
                if abs(ra - rb) <= 0.5:
                    continue
                strong, weak = (a, b) if ra > rb else (b, a)
                weak.history.append(weak._snapshot("conflict"))
                weak.status = STATUS_CONFLICT
                weak.status_reason = (f"conflict with {strong.routine_id}: "
                                      f"rates {ra:.2f} vs {rb:.2f} on {sorted(shared)}")
                weak.updated_at = time.time()
                self._save(weak)
                conflicts.append((strong.routine_id, weak.routine_id,
                                  weak.status_reason))
        return conflicts

    def rollback(self, routine_id: str, to_version: int) -> bool:
        """بازگشت تعریف روتین به نسخهٔ تاریخی.

        تعریف (دنباله/الگو/وضعیت) و آمارِ ثبت‌شدهٔ همان لحظه از نخستین
        اسنپ‌شاتِ آن نسخه بازگردانده می‌شود؛ نسخهٔ فعلی هم در تاریخچه می‌ماند
        و ترتیب نتایج (outcome_log) دست‌نخورده می‌ماند (راستی‌آزماییِ گذشته پاک نمی‌شود).
        """
        rec = self.load(routine_id)
        if rec is None:
            return False
        snap = next((h for h in rec.history
                     if h.get("version") == to_version and "sequence" in h), None)
        if snap is None:
            return False
        rec.history.append(rec._snapshot(f"rollback->v{to_version}"))
        rec.version = int(to_version)
        rec.sequence = tuple(snap["sequence"])
        rec.wildcard = tuple(None if w == "*" else w
                             for w in snap.get("wildcard", snap["sequence"]))
        rec.occurrences = int(snap.get("occurrences", 0))
        rec.successes = int(snap.get("successes", 0))
        rec.failures = int(snap.get("failures", 0))
        rec.status = snap.get("status", STATUS_ACTIVE)
        rec.status_reason = ""
        rec.updated_at = time.time()
        self._save(rec)
        return True

    def stats(self) -> Dict[str, Any]:
        recs = self.all()
        by_status: Dict[str, int] = {}
        for r in recs:
            by_status[r.status] = by_status.get(r.status, 0) + 1
        return {"total": len(recs), "by_status": by_status,
                "validated_outcomes": sum(r.occurrences for r in recs),
                "high_confidence": sum(1 for r in recs if r.confidence() >= 0.6)}


# ---------------------------------------------------------------------------
# انتخاب زمینه‌آگاه
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    """خروجی انتخاب روتین - یا روتین با امتیاز، یا امتناعِ مستدل."""

    routine_id: Optional[str]
    score: float
    reason: str          # "selected" | "abstained:<دلیل>"
    components: Dict[str, float] = field(default_factory=dict)


class RoutineSelector:
    """انتخاب زمینه‌آگاه روتین - هیچ‌گاه از فراوانیِ خام اطمینان نمی‌سازد.

    امتیاز = اطمینان × تناسب‌زمینه × شدت شواهد × (۱ - هزینهٔ منابع)
    با شواهدِ ناکافی یا امتیازِ زیر آستانه: امتناع (بدون تحمیل روتین).
    """

    def __init__(self, *, min_outcomes: int = 3, min_score: float = 0.25,
                 w_context: float = 1.0, resource_cost: Optional[
                     Any] = None) -> None:
        self.min_outcomes = min_outcomes
        self.min_score = min_score
        self.w_context = w_context
        self.resource_cost = resource_cost   # callable(routine) => [0,1]

    def select(self, registry: RoutineRegistry, *, context: str,
               max_len: Optional[int] = None) -> SelectionResult:
        candidates = registry.active()
        best: Optional[Tuple[float, RoutineRecord, Dict[str, float]]] = None
        for rec in candidates:
            if max_len is not None and len(rec.wildcard) > max_len:
                continue
            conf = rec.confidence()
            if not rec.evidence_ready(self.min_outcomes):
                continue                      # شاهد نتیجه کافی نیست => کاندید نیست
            # تناسب زمینه: اولویت با اجرای راستی‌آزمایی‌شده؛ بی‌اجراکرفت با پشتیبان کشف؛
            # بدون هیچ سیگنالی، خنثی (۰٫۵) - نه مجازات کاذب
            usage = rec.usage_contexts
            if usage:
                total_ctx = sum(usage.values())
                ctx_fit = usage.get(context, 0) / total_ctx
            elif rec.contexts:
                total_ctx = sum(rec.contexts.values())
                ctx_fit = rec.contexts.get(context, 0) / total_ctx
            else:
                ctx_fit = 0.5
            evidence = min(1.0, rec.occurrences / 10.0)
            cost = self.resource_cost(rec) if self.resource_cost else 0.0
            score = conf * (0.4 + 0.6 * ctx_fit) * (0.5 + 0.5 * evidence) * (1.0 - 0.5 * cost)
            comps = {"confidence": conf, "context_fit": ctx_fit,
                     "evidence": evidence, "resource_penalty": cost}
            if best is None or score > best[0]:
                best = (score, rec, comps)
        if best is None:
            return SelectionResult(None, 0.0,
                                   "abstained:no_candidate_with_validated_evidence")
        score, rec, comps = best
        if score < self.min_score:
            return SelectionResult(None, score,
                                   "abstained:below_score_threshold", comps)
        return SelectionResult(rec.routine_id, score, "selected", comps)


class AdaptiveRoutineManager:
    """مدیریت تطبیقی روتین: تغذیه از نتیجه، کهنه‌شماری، تناقض‌یابی، بازگشت.

    TEK01.5.1 (اصلاح E15 - فاز ۴): ``after_episode`` حالت اصلاح‌شده دارد —
    وقتی ``routine_completed``/``routine_failed`` صریح داده شوند، نتیجه از
    سطح روتین ساخته می‌شود نه سطح اپیزود: تحویل+موفقیت اپیزود → success؛
    شکست پیش‌شرط → failure؛ «کامل ولی اپیزود ناکام» → خنثی (بدون ثبت نتیجه،
    رویداد قابل‌ردیابی). با بدون‌آن‌ها، رفتار legacy حفظ می‌شود.
    """

    def __init__(self, registry: RoutineRegistry) -> None:
        self.registry = registry

    def after_episode(self, *, routine_id: Optional[str], success: bool,
                      context: str, episode_idx: int,
                      reward: Optional[float] = None,
                      routine_completed: Optional[bool] = None,
                      routine_failed: Optional[bool] = None) -> Optional[str]:
        """ثبت نتیجهٔ اپیزود؛ در حالت اصلاح‌شده معناشناسی سطح-روتین اعمال می‌شود.

        خروجی: معناشناسی اعمال‌شده ("success" | "failure" | "neutral" | None)
        """
        if routine_id is None:
            return None
        if routine_completed is None and routine_failed is None:
            self.registry.record_outcome(routine_id, success=success,
                                         context=context, episode_idx=episode_idx,
                                         reward=reward)
            return "success" if success else "failure"
        delivered = bool(routine_completed) and not bool(routine_failed) and bool(success)
        failed = bool(routine_failed)
        if failed:
            self.registry.record_outcome(routine_id, success=False, context=context,
                                         episode_idx=episode_idx, reward=reward)
            return "failure"
        if delivered:
            self.registry.record_outcome(routine_id, success=True, context=context,
                                         episode_idx=episode_idx, reward=reward)
            return "success"
        return "neutral"

    def cycle(self, current_episode: int, *, staleness_gap: int = 20
              ) -> Dict[str, Any]:
        outdated = self.registry.detect_outdated(current_episode, gap=staleness_gap)
        conflicts = self.registry.detect_contradictory()
        return {"outdated": outdated, "conflicts": conflicts}

    def rollback(self, routine_id: str, to_version: int) -> bool:
        return self.registry.rollback(routine_id, to_version)
