"""نمایندهٔ هدف (Goal Representation) — TEK01.7 فاز ۲.

مرز A معماری (docs/tek01.7/ARCHITECTURE.md).

الزامات قراردادی این فاز:
- شناسهٔ یکتا، توصیف، وضعیت مطلوب، اولویت، مهلت، محدودیت منابع،
  پیش‌شرط‌ها، وابستگی‌ها، معیار تکمیل، provenance، مُهر زمانی
- ماشین حالت صریح: proposed → active → blocked → completed | failed | cancelled
- ممنوعیت دائمی حلقهٔ وابستگی (reject با خطای صریح)
- عمق تودرتو محدود (پیش‌فرض ۶)؛ هیچ بازگشت بی‌کرانی مجاز نیست
- سریال‌سازی پایدار (کلیدهای مرتب‌شده؛ قابل هش برای رگرسیون)
- ابهام باید صریح نمایان شود (explicitly_ambiguous) — هرگز پنهان نمی‌شود

این ماژول «هدف» را مدل می‌کند، نه «اجرا»؛ هیچ مسیر اجرایی ندارد.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

VALID_STATUSES = ("proposed", "active", "blocked", "completed", "failed", "cancelled")

# گذارهای مجاز ماشین حالت — هر گذار خارج از این جدول رد می‌شود
ALLOWED_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "proposed": ("active", "cancelled"),
    "active": ("blocked", "completed", "failed", "cancelled"),
    "blocked": ("active", "failed", "cancelled"),
    "completed": (),
    "failed": ("proposed", "cancelled"),
    "cancelled": (),
}

MAX_DEPTH_DEFAULT = 6


class GoalError(RuntimeError):
    """خطای کنترل‌شدهٔ هدف."""


class DependencyCycleError(GoalError):
    """حلقهٔ وابستگی — همیشه رد صریح."""


class InvalidTransitionError(GoalError):
    """گذار غیرمجاز ماشین حالت."""


@dataclass
class Goal:
    """هدف صریح با تمام قراردادهای فاز ۲ TEK01.7."""

    id: str
    description: str
    desired_state: Dict[str, Any]
    priority: float                      # [0,1]
    deadline: Optional[float]            # epoch seconds؛ None = بی‌مهلت
    resource_constraints: Dict[str, float]
    preconditions: List[str]             # id هدف‌های پیش‌شرط
    dependencies: List[str]              # id وابستگی‌ها (باید پیش از activation کامل باشند)
    completion_criteria: Dict[str, Any]  # مثال {"metric": "progress", ">=": 1.0}
    provenance: Dict[str, Any]           # source, author, justification, refs
    created_at: float
    updated_at: float
    status: str = "proposed"
    explicitly_ambiguous: bool = False
    ambiguity_notes: List[str] = field(default_factory=list)
    version: int = 1

    # ---------- سریال‌سازی پایدار ----------
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "description": self.description,
            "desired_state": self.desired_state,
            "priority": round(float(self.priority), 6),
            "deadline": self.deadline,
            "resource_constraints": {k: float(v) for k, v in sorted(self.resource_constraints.items())},
            "preconditions": sorted(self.preconditions),
            "dependencies": sorted(self.dependencies),
            "completion_criteria": self.completion_criteria,
            "provenance": self.provenance,
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
            "status": self.status,
            "explicitly_ambiguous": bool(self.explicitly_ambiguous),
            "ambiguity_notes": list(self.ambiguity_notes),
            "version": int(self.version),
        }
        return d

    def canonical_json(self) -> str:
        """سریال‌سازی پایدار: مرتب، قطعی، قابل‌هش برای رگرسیون."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True, separators=(",", ":"))


class GoalGraph:
    """گراف اهداف با ماشین حالت، تشخیص حلقه و عمق محدود.

    مستقل از MemoryStore کار می‌کند (اصل استقلال زیرسیستم‌ها) و
    state در حافظهٔ فرایند نگه داشته می‌شود؛ ماندگاری اختیاری است.
    """

    def __init__(self, *, max_depth: int = MAX_DEPTH_DEFAULT, now: Optional[Any] = None) -> None:
        self._goals: Dict[str, Goal] = {}
        self.max_depth = int(max_depth)
        self._now = now or (lambda: 0.0)

    # ---------- ساخت ----------
    def add_goal(self, *, description: str,
                 desired_state: Optional[Dict[str, Any]] = None,
                 priority: float = 0.5,
                 deadline: Optional[float] = None,
                 resource_constraints: Optional[Dict[str, float]] = None,
                 preconditions: Optional[List[str]] = None,
                 dependencies: Optional[List[str]] = None,
                 completion_criteria: Optional[Dict[str, Any]] = None,
                 provenance: Optional[Dict[str, Any]] = None,
                 explicitly_ambiguous: bool = False,
                 ambiguity_notes: Optional[List[str]] = None,
                 goal_id: Optional[str] = None,
                 now: Optional[float] = None) -> Goal:
        """ساخت هدف جدید (وضعیت اولیه: proposed).

        - اولویت باید در [0,1] باشد
        - محدودیت منابع باید اعداد نامنفی باشند
        - وابستگی به هدف ناشناخته رد می‌شود
        - ابهام باید صریح ثبت شود، نه پنهان
        """
        ts = float(now) if now is not None else float(self._now())
        gid = goal_id or ("goal-" + uuid.uuid4().hex[:12])
        if gid in self._goals:
            raise GoalError(f"شناسهٔ هدف تکراری است: {gid}")
        if not (0.0 <= float(priority) <= 1.0):
            raise ValueError("اولویت باید در [0,1] باشد")
        rc = {k: float(v) for k, v in (resource_constraints or {}).items()}
        for k, v in rc.items():
            if v < 0:
                raise ValueError(f"محدودیت منابع نامنفی مجاز نیست: {k}")
        deps = list(dependencies or [])
        for d in deps:
            if d not in self._goals:
                raise GoalError(f"وابستگی به هدف ناشناخته: {d}")
        g = Goal(
            id=gid,
            description=str(description),
            desired_state=dict(desired_state or {}),
            priority=float(priority),
            deadline=None if deadline is None else float(deadline),
            resource_constraints=rc,
            preconditions=list(preconditions or []),
            dependencies=deps,
            completion_criteria=dict(completion_criteria or {}),
            provenance=dict(provenance or {"source": "internal"}),
            created_at=ts,
            updated_at=ts,
            status="proposed",
            explicitly_ambiguous=bool(explicitly_ambiguous),
            ambiguity_notes=list(ambiguity_notes or []),
        )
        if explicitly_ambiguous and not g.ambiguity_notes:
            raise ValueError("هدف مبهم باید یادداشت ابهام صریح داشته باشد")
        self._goals[gid] = g
        return g

    # ---------- وابستگی‌ها ----------
    def add_dependency(self, goal_id: str, depends_on: str) -> None:
        """افزودن وابستگی؛ حلقه بی‌درنگ رد می‌شود و یال هم اضافه نمی‌شود."""
        if goal_id not in self._goals or depends_on not in self._goals:
            raise GoalError("هدف ناشناخته در افزودن وابستگی")
        if goal_id == depends_on:
            raise DependencyCycleError("خودوابستگی مجاز نیست")
        # بررسی قبل از جهش: یال موقت فقط در بررسی استفاده می‌شود
        self._goals[goal_id].dependencies.append(depends_on)
        try:
            self._assert_acyclic(goal_id)
        except DependencyCycleError:
            self._goals[goal_id].dependencies.remove(depends_on)   # rollback صریح
            raise

    def _assert_acyclic(self, start: str) -> None:
        """پیمایش DFS از start؛ اگر به start برگردیم حلقه است."""
        seen: set = set()
        stack = [d for d in self._goals[start].dependencies]
        while stack:
            n = stack.pop()
            if n == start:
                raise DependencyCycleError(f"حلقهٔ وابستگی شامل '{start}' رد شد")
            if n in seen:
                continue
            seen.add(n)
            g = self._goals.get(n)
            if g is None:
                raise GoalError(f"وابستگی به هدف ناشناخته: {n}")
            stack.extend(g.dependencies)

    def depth_of(self, goal_id: str) -> int:
        """عمق تودرتویی از ریشه‌ها (بیشینهٔ مسیر بدون حلقه)."""
        memo: Dict[str, int] = {}

        def _d(gid: str) -> int:
            if gid in memo:
                return memo[gid]
            g = self._goals[gid]
            if not g.dependencies:
                memo[gid] = 0
                return 0
            memo[gid] = 1 + max(_d(d) for d in g.dependencies)  # acyclic تضمین‌شده
            return memo[gid]

        v = _d(goal_id)
        if v > self.max_depth:
            raise GoalError(f"عمق تودرتویی {v} از سقف {self.max_depth} فراتر رفت")
        return v

    # ---------- ماشین حالت ----------
    def transition(self, goal_id: str, new_status: str, *, reason: str = "") -> Goal:
        """گذار ماشین حالت با ثبت دلیل (provenance گذار)."""
        g = self._goals.get(goal_id)
        if g is None:
            raise KeyError(f"هدف یافت نشد: {goal_id}")
        if new_status not in VALID_STATUSES:
            raise InvalidTransitionError(f"وضعیت ناشناخته: {new_status}")
        if new_status not in ALLOWED_TRANSITIONS[g.status]:
            raise InvalidTransitionError(
                f"گذار {g.status} → {new_status} مجاز نیست (الزام قرارداد فاز ۲)")
        if new_status == "active":
            for d in g.dependencies:
                if self._goals[d].status != "completed":
                    raise InvalidTransitionError(
                        f"فعال‌سازی '{goal_id}' پیش از تکمیل وابستگی '{d}' رد شد")
        g.status = new_status
        g.version += 1
        g.updated_at = float(self._now())
        g.provenance = dict(g.provenance)
        g.provenance["last_transition"] = {"to": new_status, "reason": reason}
        return g

    def unblock_if_ready(self, goal_id: str) -> str:
        """اگر هدف blocked و همهٔ وابستگی‌ها کامل‌اند، به active برمی‌گردد."""
        g = self._goals[goal_id]
        if g.status != "blocked":
            return g.status
        if all(self._goals[d].status == "completed" for d in g.dependencies):
            self.transition(goal_id, "active", reason="all dependencies completed")
        return self._goals[goal_id].status

    # ---------- ارزیابی تکمیل ----------
    def evaluate_completion(self, goal_id: str, metric_value: Optional[float] = None) -> Optional[bool]:
        """ارزیابی تکمیل فقط با معیار ثبت‌شده؛ بدون معیار ⇒ None (هرگز حدس نمی‌زنیم)."""
        g = self._goals[goal_id]
        crit = g.completion_criteria or {}
        metric, thr = crit.get("metric"), crit.get(">=")
        if metric is None or thr is None:
            return None
        if metric != "custom" and metric_value is None:
            return None
        value = float(metric_value) if metric == "custom" else None
        if metric != "custom":
            return None  # معیارهای غیرسفارشی در این نسخه قابل ارزیابی خودکار نیستند — صادقانه None
        if value >= float(thr) and g.status == "active":
            self.transition(goal_id, "completed", reason=f"metric {metric}={value} >= {thr}")
            return True
        return False

    # ---------- دسترسی ----------
    def get(self, goal_id: str) -> Goal:
        if goal_id not in self._goals:
            raise KeyError(f"هدف یافت نشد: {goal_id}")
        return self._goals[goal_id]

    def all(self) -> List[Goal]:
        return [self._goals[k] for k in sorted(self._goals)]

    def by_status(self, status: str) -> List[Goal]:
        return [g for g in self.all() if g.status == status]

    def snapshot(self) -> Dict[str, Any]:
        """اسنپ‌شات قطعی کل گراف (برای تست و رگرسیون)."""
        return {"max_depth": self.max_depth,
                "goals": [g.to_dict() for g in self.all()]}
