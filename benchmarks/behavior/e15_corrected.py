"""TEK01.5.1 فاز ۴ — اصلاح E15: تفکیک «اتمام روتین» از «موفقیت اپیزود».

ریشهٔ مشکل (E15_ROOT_CAUSE_ANALYSIS.md + ممیزی TEK01.5): تغذیهٔ مدیریت تطبیقی
با نتیجهٔ اپیزود باعث می‌شد روتینی که اجرایش تمیز است اما اپیزود به دلایل
دیگر شکست می‌خورد (تغییر هدف / سیاست ضعیف) «شکست روتین» ثبت شود و فروپاشی،
دانشِ سالم را نابود کند. این بنچمارک همان طرح ۵-بازو × ۸-seed را با معناشناسی
اصلاح‌شدهٔ سطح-روتین بازمی‌گرداند و سناریوی سوم «بازگشت هدف» را می‌افزاید تا
«بازیابی بدون نابودی دانش سالم» مستقیماً اندازه‌گیری شود.

معناشناسی اصلاح‌شدهٔ نتیجهٔ روتین (قرارداد library در
AdaptiveRoutineManager.after_episode و CognitiveDecisionPolicy.after_episode):
  delivered  : اتمام کامل + بدون شکست پیش‌شرط + موفقیت اپیزود → success
  broken     : شکست پیش‌شرط در هر گام اجرا → failure (تنها مسیر فروپاشی)
  neutral    : اتمام کامل + بدون شکست پیش‌شرط + اپیزود ناکام → بدون ثبت نتیجه؛
               رویداد قابل‌ردیابی (هستهٔ اصلاح: نه جریمه، نه پاداش کاذب)

سناریوها:
  shifted        : پیش‌شرط گام آخر می‌شکند — فروپاشی واقعی است و باید رخ دهد
  goalflip       : روتین تمیز اجرا می‌شود اما هدف عوض شده — legacy نابودش می‌کند،
                   اصلاح‌شده خنثی ثبت می‌کند (شکست اپیزود صادقانه گزارش می‌شود)
  goalflip_return: هدف برمی‌گردد — روتینِ زندهٔ جدید باید فوراً بازهم‌مواجهه
                   شود؛ نابودیِ legacy = بازیابی کندتر (سنجهٔ اصلی اصلاح)

بازوها: static / adaptive_legacy (معناشناسی اپیزود-محورِ قدیم برای سنجش
کژطبقه‌بندی) / adaptive_corrected / conservative_corrected /
confidence_gated_corrected / rollback_corrected (با بودجهٔ بازاعتبارسنجی صریح).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.memory.routine_registry import (
    STATUS_ACTIVE, STATUS_INVALID, RoutineRegistry, RoutineSelector)
from teka_brain.memory.store import MemoryStore

ARMS = ("static", "adaptive_legacy", "adaptive_corrected",
        "conservative_corrected", "confidence_gated_corrected",
        "rollback_corrected")
PHASES = {"shifted": [("classic", 60), ("shifted", 80)],
          "goalflip": [("classic", 60), ("goalflip", 80)],
          "goalflip_return": [("classic", 60), ("goalflip", 40),
                              ("classic", 40)]}
ROUTINE = ("down", "down", "down", "right", "right")
REVAL_BUDGET = 5


class ConservativeRegistry(RoutineRegistry):
    """فروپاشی با شواهد قوی‌تر (>=16 نتیجه، recent-8<=0.20، early-5>=0.60)."""

    def record_outcome(self, routine_id, *, success, context, episode_idx,
                       reward=None):
        rec = self.load(routine_id)
        if rec is None:
            return None
        rec.history.append({"action": "outcome", "version": rec.version,
                            "occurrences": rec.occurrences,
                            "successes": rec.successes,
                            "failures": rec.failures})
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
            rec.expected_reward = ((n - 1) * rec.expected_reward
                                   + float(reward)) / n
        rec.last_used_episode = int(episode_idx)
        log = rec.outcome_log
        if rec.occurrences >= 16 and len(log) >= 13:
            early, recent = log[:5], log[-8:]
            if (sum(early) / len(early) >= 0.6
                    and sum(recent) / len(recent) <= 0.2):
                rec.status = STATUS_INVALID
                rec.status_reason = ("conservative collapse: recent8<=0.2 "
                                     f"after {rec.occurrences} outcomes")
        self._save(rec)
        return rec


def _best_snapshot_version(rec) -> int | None:
    best = None
    for h in rec.history:
        occ, succ = h.get("occurrences", 0), h.get("successes", 0)
        if occ >= 20 and occ and succ / occ >= 0.6:
            best = h.get("version")
    return best


def run_arm(seed: int, arm: str, scenario: str) -> dict:
    corrected = arm not in ("static", "adaptive_legacy")
    store = MemoryStore(db_path=":memory:")
    registry = (ConservativeRegistry(store) if arm == "conservative_corrected"
                else RoutineRegistry(store))
    rid = registry.register(ROUTINE,
                            provenance={"source": "e15_corrected",
                                        "scenario": scenario}).routine_id
    min_score = 0.5 if arm == "confidence_gated_corrected" else 0.2
    min_outcomes = 5 if arm == "confidence_gated_corrected" else 3
    executor = RoutineExecutor(registry,
                               RoutineSelector(min_outcomes=min_outcomes,
                                               min_score=min_score))
    agent = QLearningAgent(81, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.97)
    goal = None
    ban: set = set()
    events: list = []
    episodes: list = []
    prev_status = STATUS_ACTIVE
    reval_active = False
    reval_results: list = []

    ep_global = 0
    for phase_idx, (layout, n_eps) in enumerate(PHASES[scenario]):
        env = GridWorld(GridWorldConfig(wall_layout=layout),
                        seed=derive_seed(seed, "env:train" if layout == "classic"
                                         else "eval-" + layout))
        goal_idx = env._to_idx(env.goal)
        for ep_local in range(n_eps):
            ep = ep_global
            ep_global += 1
            s = env.reset()
            agent.start_episode()
            expected = None
            selected = False
            bumps, executed = 0, 0
            completed, broken = False, False
            rec_now = registry.load(rid)
            if arm == "static" or phase_idx == 0:
                # فاز ۱: پروتکل اعتبارسنجی اجباری (بوت‌استرپ انتخاب‌گر) —
                # همان قرارداد بنچمارک اصلی E15؛ انتخاب واقعی از فاز ۲
                selected = True
            else:
                sel = executor.select_routine(context="gridworld")
                selected = (sel.routine_id is not None
                            and sel.routine_id not in ban)
            episode_success = False
            total = 0.0
            if selected and rec_now is not None:
                expected = rec_now.confidence()
                rep, s, total, done = executor.execute(env, agent, s, rec_now)
                bumps, executed = rep.bumps, rep.actions_taken
                completed = bool(rep.completed and not rep.fallback_used)
                broken = bool(rep.fallback_used)
                if not done:
                    total, done, _s = executor.continue_with_policy(env, agent,
                                                                    s, rep)
                episode_success = env._to_idx(env.pos) == goal_idx
                # ---------- ثبت نتیجه: legacy در برابر اصلاح‌شده ----------
                if arm in ("static", "adaptive_legacy"):
                    # معناشناسی اپیزود-محور قدیمی: routine_ok = اتمام+بدون‌شکست+موفقیت
                    routine_ok = bool(completed and not broken
                                      and episode_success)
                    if arm != "static":
                        registry.record_outcome(rid, success=routine_ok,
                                                context="gridworld",
                                                episode_idx=ep,
                                                reward=total)
                else:
                    semantics = ("failure" if broken
                                 else "success" if (completed
                                                    and episode_success)
                                 else "neutral")
                    if semantics == "failure":
                        registry.record_outcome(rid, success=False,
                                                context="gridworld",
                                                episode_idx=ep, reward=total)
                    elif semantics == "success":
                        registry.record_outcome(rid, success=True,
                                                context="gridworld",
                                                episode_idx=ep, reward=total)
                    if semantics == "neutral":
                        events.append({"episode": ep, "event": "neutral",
                                       "detail": "completed_but_episode_failed"})
                    if arm == "rollback_corrected" and reval_active:
                        reval_results.append(semantics)
                now = registry.load(rid)
                if now is not None and prev_status == STATUS_ACTIVE \
                        and now.status == STATUS_INVALID:
                    events.append({"episode": ep, "event": "collapse",
                                   "reason": now.status_reason})
                    prev_status = now.status
                    if arm == "rollback_corrected":
                        v = _best_snapshot_version(now)
                        ok = registry.rollback(rid, to_version=v) if v else False
                        events.append({"episode": ep, "event": "rollback",
                                       "to_version": v, "ok": bool(ok),
                                       "reval_budget": REVAL_BUDGET})
                        if ok:
                            prev_status = STATUS_ACTIVE
                            reval_active = True
                            reval_results = []
                        else:
                            ban.add(rid)
            else:
                a = agent.act(s, greedy=False)
                while env.steps < env.cfg.max_steps:
                    step = env.step(a)
                    total += step.reward
                    if step.done:
                        agent.learn(s, a, step.reward, step.obs, True, None)
                        break
                    a2 = agent.act(step.obs, greedy=False)
                    agent.learn(s, a, step.reward, step.obs, False, a2)
                    s, a = step.obs, a2
                episode_success = env._to_idx(env.pos) == goal_idx
            # داوری بودجهٔ بازاعتبارسنجی: شمارش نتایج واقعیِ روتین (نه اپیزودها)
            if (arm == "rollback_corrected" and reval_active
                    and len(reval_results) >= REVAL_BUDGET):
                good = sum(1 for r in reval_results if r == "success")
                bad = sum(1 for r in reval_results if r == "failure")
                rate = good / max(1, good + bad)
                if rate < 0.5:
                    rec = registry.load(rid)
                    rec.status = STATUS_INVALID
                    rec.status_reason = ("revalidation_failed: "
                                         f"rate={rate:.2f} in budget")
                    registry._save(rec)
                    prev_status = STATUS_INVALID
                    ban.add(rid)
                    events.append({"episode": ep, "event": "reval_failed",
                                   "rate": round(rate, 3)})
                else:
                    events.append({"episode": ep, "event": "reval_ok",
                                   "rate": round(rate, 3)})
                reval_active = False
                reval_results = []
            agent.end_episode()
            episodes.append({"phase_layout": layout, "episode": ep,
                             "selected": selected, "success": episode_success,
                             "return": round(total, 3), "bumps": int(bumps),
                             "routine_actions": int(executed),
                             "routine_completed": bool(completed),
                             "routine_broken": bool(broken),
                             "expected_confidence": (round(expected, 4)
                                                     if expected is not None
                                                     else None)})

    # ---------- خلاصه به‌ازای هر فاز ----------
    phases_summary = []
    idx = 0
    for layout, n_eps in PHASES[scenario]:
        seg = episodes[idx:idx + n_eps]
        idx += n_eps
        sel = [e for e in seg if e["selected"]]
        phases_summary.append({
            "layout": layout, "episodes": n_eps,
            "exposure_rate": round(len(sel) / len(seg), 4),
            "episode_success_rate": round(sum(e["success"] for e in seg)
                                          / len(seg), 4),
            "routine_completed_rate": (round(sum(e["routine_completed"]
                                                 for e in sel) / len(sel), 4)
                                       if sel else None),
            "routine_broken_rate": (round(sum(e["routine_broken"] for e in sel)
                                          / len(sel), 4) if sel else None),
            "completed_but_episode_failed": round(
                sum(1 for e in sel if e["routine_completed"]
                    and not e["success"]) / len(sel), 4) if sel else None,
            "mean_return": round(sum(e["return"] for e in seg) / len(seg), 3),
        })
    final_rec = registry.load(rid)
    # بازیابی فاز بازگشت: نخستین پنجرهٔ ۱۰-اپیزودی با موفقیت >= 0.9*فاز۱
    p1 = episodes[:PHASES[scenario][0][1]]
    base = sum(e["success"] for e in p1[-20:]) / 20.0
    recovery = None
    if scenario == "goalflip_return":
        p3 = episodes[PHASES[scenario][0][1] + PHASES[scenario][1][1]:]
        for i in range(9, len(p3)):
            if sum(e["success"] for e in p3[i - 9:i + 1]) / 10 >= max(0.3, base - 0.1):
                recovery = i + 1
                break
    predicted = [e["expected_confidence"] for e in episodes if e["selected"]
                 and e["expected_confidence"] is not None]
    realized = [1.0 if (e["routine_completed"] and not e["routine_broken"])
                else 0.0
                for e in episodes if e["selected"]]
    out = {
        "seed": seed, "arm": arm, "scenario": scenario,
        "phases": phases_summary,
        "recovery_episode_after_return": recovery,
        "collapse_events": sum(1 for e in events if e["event"] == "collapse"),
        "rollback_events": sum(1 for e in events if e["event"] == "rollback"),
        "reval_events": [e for e in events
                         if e["event"] in ("reval_ok", "reval_failed")],
        "events": events,
        "final_status": final_rec.status,
        "final_confidence": round(final_rec.confidence(), 4),
        "routine_execution_calibration_error": (
            round(abs(sum(predicted) / len(predicted)
                      - sum(1.0 if r else 0.0 for r in realized)
                      / max(1, len(realized))), 4)
            if predicted and realized else None),
    }
    store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53,71,89,107,131")
    ap.add_argument("--out",
                    default="results/tek01_5_1/e15_corrected.json")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    measurements = []
    for scenario in PHASES:
        for seed in seeds:
            for arm in ARMS:
                measurements.append(run_arm(seed, arm, scenario))
                m = measurements[-1]
                ph = "; ".join("%s: exp=%.2f succ=%.2f done=%s brk=%s"
                               % (p["layout"][:9], p["exposure_rate"],
                                  p["episode_success_rate"],
                                  p["routine_completed_rate"],
                                  p["routine_broken_rate"])
                               for p in m["phases"])
                print("%-15s seed %3d %-24s %s recov=%s"
                      % (scenario, seed, arm, ph,
                         m["recovery_episode_after_return"]), flush=True)

    def mean(arm, scenario, path):
        vals = []
        for m in measurements:
            if m["arm"] != arm or m["scenario"] != scenario:
                continue
            v = m
            for k in path:
                v = v[k] if v is not None else None
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    verdict = {}
    for scenario in PHASES:
        ms = [m for m in measurements if m["scenario"] == scenario]
        by_arm = lambda arm: [m for m in ms if m["arm"] == arm]  # noqa: E731
        corr = by_arm("adaptive_corrected")
        verdict[scenario] = {
            "c1_corrected_preserves_clean_routines": {
                "active_final_fraction": round(
                    sum(1 for m in corr if m["final_status"] == STATUS_ACTIVE)
                    / max(1, len(corr)), 3),
                "expected_active_in_goalflip": scenario in ("goalflip",
                                                            "goalflip_return"),
            },
            "c2_shifted_still_collapses_broken": {
                "corrected_collapse_mean": round(
                    sum(m["collapse_events"] for m in corr)
                    / max(1, len(corr)), 3),
            } if scenario == "shifted" else None,
            "c3_return_recovery_corrected_mean": (
                round(sum(m["recovery_episode_after_return"]
                          for m in corr if m["recovery_episode_after_return"]
                          is not None)
                      / max(1, sum(1 for m in corr
                                   if m["recovery_episode_after_return"]
                                   is not None)), 2)
                if scenario == "goalflip_return" else None),
            "c4_return_recovery_legacy_mean": (
                round(sum(m["recovery_episode_after_return"]
                          for m in by_arm("adaptive_legacy")
                          if m["recovery_episode_after_return"] is not None)
                      / max(1, sum(1 for m in by_arm("adaptive_legacy")
                                   if m["recovery_episode_after_return"]
                                   is not None)), 2)
                if scenario == "goalflip_return" else None),
        }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        "name": "e15_corrected_benchmark",
        "semantics": ("delivered=success; precondition-broken=failure; "
                      "completed-but-episode-failed=neutral(traceable)"),
        "phases": {k: v for k, v in PHASES.items()},
        "routine": list(ROUTINE), "arms": list(ARMS), "seeds": seeds,
        "revalidation_budget": REVAL_BUDGET,
        "measurements": measurements,
        "verdict": verdict,
    }, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
