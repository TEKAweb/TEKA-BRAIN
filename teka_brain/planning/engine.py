"""موتور برنامه‌ریزی (Planning Engine) — TEK01.7 فاز ۳.

مرزهای B و C معماری (docs/tek01.7/ARCHITECTURE.md).

قراردادهای این فاز:
- تجزیهٔ هدف فقط با قواعد صریح (rule-based) و ثبت provenance هر قاعده
- تولید «چند» برنامهٔ جایگزین با متادیتای کامل:
  اکشن‌ها، وابستگی‌ها، منابع، نتیجهٔ انتظار، متادیتای عدم قطعیت
- اعتبارسنجی محدودیت‌ها در ۶ کلاس: منابع، پیش‌شرط، وابستگی، زمان،
  ایمنی، محدودیت‌های اجرا — هر ردّ، دلیل صریح دارد
- بازبینی برنامه (revision) تابع خالص است؛ «بازبرنامه‌ریزی خودکار در
  حین اجرا» ادعا و پیاده‌سازی *نمی‌شود* (نابرنامه‌ریزی حین اجرا وجود ندارد)

هیچ مسیر اجرا در این ماژول نیست؛ خروجی فقط داده است.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from teka_brain.planning.goals import Goal, GoalGraph

DECOMPOSITION_RULE_VERSION = "tek01.7-decomp-v1"
VALIDATION_VERSION = "tek01.7-validate-v1"


class PlanValidationError(RuntimeError):
    """برنامهٔ نامعتبر؛ همیشه با دلیل صریح."""


@dataclass
class Action:
    """یک گام صریح برنامه."""

    id: str
    description: str
    depends_on: List[str] = field(default_factory=list)
    resources: Dict[str, float] = field(default_factory=dict)
    estimated_duration: Optional[float] = None
    external_effect: bool = False        # اثر بیرونی ⇒ نیازمند مجوز صریح
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "description": self.description,
                "depends_on": sorted(self.depends_on),
                "resources": {k: float(v) for k, v in sorted(self.resources.items())},
                "estimated_duration": self.estimated_duration,
                "external_effect": bool(self.external_effect),
                "metadata": self.metadata}


@dataclass
class PlanCandidate:
    """برنامهٔ جایگزین با متادیتای کامل (قرارداد فاز ۳)."""

    id: str
    goal_id: str
    name: str
    strategy: str                        # routine | rule-derived | resource-aware | minimal
    actions: List[Action]
    expected_outcome: Dict[str, Any]     # {"success_probability": float|None, ...} فقط از شواهد
    uncertainty_metadata: Dict[str, Any]  # {"kind": "epistemic"|"aleatory", "basis": str, ...}
    resources_total: Dict[str, float]
    makespan_estimate: Optional[float]
    provenance: Dict[str, Any]
    created_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "goal_id": self.goal_id, "name": self.name,
                "strategy": self.strategy,
                "actions": [a.to_dict() for a in self.actions],
                "expected_outcome": self.expected_outcome,
                "uncertainty_metadata": self.uncertainty_metadata,
                "resources_total": {k: float(v) for k, v in sorted(self.resources_total.items())},
                "makespan_estimate": self.makespan_estimate,
                "provenance": self.provenance,
                "created_at": float(self.created_at)}


@dataclass
class ValidationIssue:
    """یک ردّ/هشدار صریح اعتبارسنجی."""

    constraint_class: str                # resource|precondition|dependency|temporal|safety|execution
    severity: str                        # reject | warning
    reason: str
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """نتیجهٔ اعتبارسنجی با دلایل صریح ردّ."""

    plan_id: str
    valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)
    version: str = VALIDATION_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {"plan_id": self.plan_id, "valid": self.valid, "version": self.version,
                "issues": [{"constraint_class": i.constraint_class, "severity": i.severity,
                            "reason": i.reason, "detail": i.detail} for i in self.issues]}


@dataclass
class DecompositionRule:
    """قاعدهٔ تجزیهٔ صریح: شرط + زیرهدف‌ها؛ provenance اجباری."""

    name: str
    condition: Callable[[Goal], bool]
    subgoal_descriptions: Callable[[Goal], List[str]]
    justification: str


class PlanningEngine:
    """موتور برنامه‌ریزی: تجزیهٔ قاعده‌مند، تولید چندکاندید، اعتبارسنجی، بازبینی."""

    def __init__(self, graph: GoalGraph, *, now: Optional[Callable[[], float]] = None,
                 resource_budgets: Optional[Dict[str, float]] = None,
                 allow_external_effects: bool = False,
                 max_actions_per_plan: int = 64) -> None:
        self.graph = graph
        self._now = now or (lambda: 0.0)
        self.resource_budgets = dict(resource_budgets or {})
        self.allow_external_effects = bool(allow_external_effects)
        self.max_actions_per_plan = int(max_actions_per_plan)
        self.rules: List[DecompositionRule] = [
            DecompositionRule(
                name="sequence-split",
                condition=lambda g: ("steps" in g.desired_state
                                     and isinstance(g.desired_state["steps"], list)
                                     and len(g.desired_state["steps"]) > 1),
                subgoal_descriptions=lambda g: [f"step {i+1}: {s}"
                                                for i, s in enumerate(g.desired_state["steps"])],
                justification="desired_state.steps یک دنبالهٔ صریح است؛ هر گام یک زیرهدف"),
            DecompositionRule(
                name="capability-prereq",
                condition=lambda g: bool(g.preconditions),
                subgoal_descriptions=lambda g: [f"satisfy precondition: {p}" for p in sorted(g.preconditions)],
                justification="پیش‌شرط‌های اعلام‌شده باید پیش از بدنهٔ هدف برآورده شوند"),
        ]

    # ---------- تجزیه (B) ----------
    def decompose(self, goal_id: str) -> List[str]:
        """تجزیهٔ قاعده‌مند؛ قاعدهٔ اعمال‌شده در provenance ثبت می‌شود."""
        g = self.graph.get(goal_id)
        applied: List[str] = []
        subgoals: List[str] = []
        for rule in self.rules:
            try:
                if not rule.condition(g):
                    continue
            except Exception as exc:                     # قاعدهٔ خراب = رد صریح، نه سکوت
                raise PlanValidationError(f"قاعدهٔ تجزیهٔ '{rule.name}' خطا داد: {exc}") from exc
            subs = rule.subgoal_descriptions(g)
            if not subs:
                continue
            applied.append(rule.name)
            subgoals.extend(subs)
            if len(subgoals) > 128:
                raise PlanValidationError("تعداد زیرهدف‌ها از سقف ۱۲۸ گذشت (سقف ضدمفارش)")
        if applied:
            g.provenance = dict(g.provenance)
            g.provenance["decomposition"] = {
                "rules": applied, "rule_version": DECOMPOSITION_RULE_VERSION,
                "n_subgoal_descriptions": len(subgoals)}
        return subgoals

    # ---------- تولید کاندید (C) ----------
    def generate_candidates(self, goal_id: str, *,
                            knowledge_base: Optional[Dict[str, Any]] = None) -> List[PlanCandidate]:
        """تولید ≥۱ برنامهٔ جایگزین با متادیتای کامل؛ بدون احتمال‌سازی."""
        g = self.graph.get(goal_id)
        kb = knowledge_base or {}
        ts = float(self._now())
        subs = self.decompose(goal_id)
        if not subs:
            subs = [g.description]
        n = len(subs)
        cands: List[PlanCandidate] = []
        strategies = [
            ("minimal", 1.0),          # همهٔ زیرهدف‌ها در یک گام پیوسته
            ("resource-aware", 1.15),  # گام‌بندی با وابستگی‌های صریح
        ]
        if kb.get("known_sequences"):
            strategies.append(("routine", 0.9))
        for si, (strategy, scale) in enumerate(strategies):
            actions: List[Action] = []
            for i, sub in enumerate(subs):
                prev = actions[-1].id if actions and strategy != "minimal" else None
                actions.append(Action(
                    id=f"{goal_id}-{strategy}-{i:02d}",
                    description=str(sub),
                    depends_on=[prev] if prev else [],
                    resources={k: round(v * scale / max(n, 1), 6)
                               for k, v in g.resource_constraints.items()},
                    estimated_duration=(None if g.deadline is None
                                        else round(max(1e-6, (max(g.deadline - ts, 1e-6)) / max(n, 1)) * scale, 6)),
                    external_effect=bool(kb.get("external_effect", False)),
                    metadata={"subgoal_index": i}))
            total_res: Dict[str, float] = {}
            for a in actions:
                for k, v in a.resources.items():
                    total_res[k] = total_res.get(k, 0.0) + v
            makespan = None
            if any(a.estimated_duration is not None for a in actions):
                makespan = round(sum(a.estimated_duration or 0.0 for a in actions), 6)
            cands.append(PlanCandidate(
                id=f"plan-{uuid.uuid4().hex[:10]}",
                goal_id=goal_id,
                name=f"{strategy} plan for '{g.description[:48]}'",
                strategy=strategy,
                actions=actions,
                expected_outcome={
                    # قرارداد فاز ۴: تا وقتی شواهد هست، عددی ادعا نمی‌شود
                    "success_probability": None,
                    "basis": "no calibration evidence yet — see prediction module",
                },
                uncertainty_metadata={
                    "kind": "epistemic",
                    "basis": "candidate generated without outcome observations",
                    "reducible_by": "observation + calibration (Phase 7 lifecycle)"},
                resources_total={k: round(v, 6) for k, v in total_res.items()},
                makespan_estimate=makespan,
                provenance={"engine": "PlanningEngine", "rule_version": DECOMPOSITION_RULE_VERSION,
                            "n_subgoals": n, "strategy_scale": scale},
                created_at=ts))
        return cands

    # ---------- اعتبارسنجی (B) ----------
    def validate(self, plan: PlanCandidate) -> ValidationResult:
        """شش کلاس محدودیت؛ هر ردّ با دلیل صریح."""
        issues: List[ValidationIssue] = []
        g = self.graph.get(plan.goal_id)
        # ۱) منابع
        for k, v in plan.resources_total.items():
            budget = self.resource_budgets.get(k)
            if budget is not None and v > budget:
                issues.append(ValidationIssue(
                    "resource", "reject",
                    f"منبع '{k}' نیاز {v:.3f} از بودجه {budget:.3f} فراتر است",
                    {"needed": v, "budget": budget}))
        # ۲) پیش‌شرط
        for p in g.preconditions:
            if p not in {d.id for d in plan.actions}:
                issues.append(ValidationIssue(
                    "precondition", "reject",
                    f"پیش‌شرط '{p}' در برنامه پوشش داده نشد", {"missing": p}))
        # ۳) وابستگی اکشن‌ها (DAG گام‌ها)
        ids = [a.id for a in plan.actions]
        for a in plan.actions:
            for d in a.depends_on:
                if d not in ids:
                    issues.append(ValidationIssue(
                        "dependency", "reject",
                        f"اکشن '{a.id}' به گام ناشناخته '{d}' وابسته است", {"missing": d}))
        if self._action_cycle(plan):
            issues.append(ValidationIssue(
                "dependency", "reject", "حلقهٔ وابستگی میان گام‌های برنامه", {}))
        # ۴) زمان
        if g.deadline is not None and plan.makespan_estimate is not None:
            ts = float(self._now())
            if ts + plan.makespan_estimate > g.deadline:
                issues.append(ValidationIssue(
                    "temporal", "reject",
                    f"برنامه تا {plan.makespan_estimate:.3f}s از مهلت هدف فراتر می‌رود",
                    {"makespan": plan.makespan_estimate, "deadline": g.deadline}))
        # ۵) ایمنی: اثر بیرونی بدون مجوز
        if any(a.external_effect for a in plan.actions) and not self.allow_external_effects:
            issues.append(ValidationIssue(
                "safety", "reject",
                "برنامه اثر بیرونی دارد بدون مجوز صریح (الزام ایمنی)", {}))
        # ۶) اجرا: سقف گام
        if len(plan.actions) > self.max_actions_per_plan:
            issues.append(ValidationIssue(
                "execution", "reject",
                f"تعداد گام‌ها {len(plan.actions)} از سقف {self.max_actions_per_plan} گذشت", {}))
        valid = not any(i.severity == "reject" for i in issues)
        return ValidationResult(plan_id=plan.id, valid=valid, issues=issues)

    @staticmethod
    def _action_cycle(plan: PlanCandidate) -> bool:
        ids = {a.id for a in plan.actions}
        for a in plan.actions:
            seen: set = set()
            stack = list(a.depends_on)
            while stack:
                n = stack.pop()
                if n == a.id and n in ids:
                    return True
                if n in seen:
                    continue
                seen.add(n)
                na = next((x for x in plan.actions if x.id == n), None)
                if na is not None:
                    stack.extend(na.depends_on)
        return False

    # ---------- بازبینی (B) — تابع خالص ----------
    def revise(self, plan: PlanCandidate, *, remove_action_ids: Optional[List[str]] = None,
               new_budgets: Optional[Dict[str, float]] = None) -> PlanCandidate:
        """بازبینی صریح برنامه؛ خروجی کاندید *جدید* است (نسخهٔ اصلی دست‌نخورده)."""
        drop = set(remove_action_ids or [])
        if new_budgets is not None:
            self.resource_budgets = dict(new_budgets)
        actions = [a for a in plan.actions if a.id not in drop]
        kept = {a.id for a in actions}
        actions = [Action(id=a.id, description=a.description,
                          depends_on=[d for d in a.depends_on if d in kept],
                          resources=dict(a.resources),
                          estimated_duration=a.estimated_duration,
                          external_effect=a.external_effect,
                          metadata=dict(a.metadata)) for a in actions]
        total: Dict[str, float] = {}
        for a in actions:
            for k, v in a.resources.items():
                total[k] = total.get(k, 0.0) + v
        ts = float(self._now())
        return PlanCandidate(
            id=f"plan-{uuid.uuid4().hex[:10]}", goal_id=plan.goal_id,
            name=plan.name + " [revised]", strategy=plan.strategy,
            actions=actions,
            expected_outcome=dict(plan.expected_outcome),
            uncertainty_metadata=dict(plan.uncertainty_metadata),
            resources_total={k: round(v, 6) for k, v in total.items()},
            makespan_estimate=(None if any(a.estimated_duration is None for a in actions)
                               else round(sum(a.estimated_duration or 0.0 for a in actions), 6)),
            provenance={"engine": "PlanningEngine", "revised_from": plan.id,
                        "removed": sorted(drop)},
            created_at=ts)
