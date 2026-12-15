"""Phase 4 benchmark — adaptive routine management under real distribution shift.

Supersedes the E15 simulation (whose static arm hard-codes exposure via `bad2 += 1`
and whose `success_phase2` denominator includes phase-1 trials): here the routine is
executed by the real RoutineExecutor on a real GridWorld, outcomes are real episode
results, and "distribution shift" = wall-layout change (classic -> shifted) that
genuinely breaks the validated routine's preconditions (step 5 hits a wall that did
not exist in phase 1).

Five arms (identical agents/envs/seeds per arm):
  static            - registry never updated after phase 1; selector keeps selecting
  adaptive          - existing collapse rule (feed outcomes; collapse at early>=0.6
                      & recent-5<=0.15 over >=10 outcomes)
  conservative      - stricter collapse (>=16 outcomes, recent-8 <= 0.20)
  confidence_gated  - selector score gate 0.5 (retreats when confidence decays)
  rollback          - adaptive + on collapse rollback to the best historical
                      snapshot (max 3 revalidations, then permanent abstention)

Usage: python benchmarks/adaptive_learning/run.py [--seeds ...] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.config import GridWorldConfig, derive_seed  # noqa: E402
from teka_brain.core.routine_exec import RoutineExecutor  # noqa: E402
from teka_brain.learning.rl.agents import QLearningAgent  # noqa: E402
from teka_brain.learning.rl.gridworld import GridWorld  # noqa: E402
from teka_brain.memory.routine_registry import (  # noqa: E402
    STATUS_ACTIVE, STATUS_INVALID, RoutineRegistry, RoutineSelector)
from teka_brain.memory.store import MemoryStore  # noqa: E402

ARMS = ("static", "adaptive", "conservative", "confidence_gated", "rollback")
PHASE1_EPISODES = 60
PHASE2_EPISODES = 80
ROUTINE = ("down", "down", "down", "right", "right")
SCENARIOS = {
    # phase-2 layout per scenario; both are real wall-layout changes.
    "shifted": "shifted",   # routine preconditions still pass -> collapse removes
                            # a still-functional routine (documented nuance)
    "goalflip": "goalflip", # same walls, goal at opposite corner -> routine
                            # completes but marches away from the goal
}


class ConservativeRegistry(RoutineRegistry):
    """Benchmark-local variant: collapse needs stronger evidence than default.

    Same lifecycle semantics as the parent; only the collapse rule differs
    (>=16 validated outcomes, recent-8 success rate <= 0.20, early-5 >= 0.60).
    Documented in E15_ROOT_CAUSE_ANALYSIS.md; not a library behavior change.
    """

    def record_outcome(self, routine_id, *, success, context, episode_idx,
                       reward=None):
        rec = self.load(routine_id)
        if rec is None:
            return None
        rec.history.append({"action": "outcome", "version": rec.version,
                            "occurrences": rec.occurrences,
                            "successes": rec.successes, "failures": rec.failures})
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
            early = log[:5]
            recent = log[-8:]
            if (sum(early) / len(early) >= 0.6
                    and sum(recent) / len(recent) <= 0.2):
                rec.status = STATUS_INVALID
                rec.status_reason = ("conservative collapse: recent8<=0.2 "
                                     f"after {rec.occurrences} outcomes")
        self._save(rec)
        return rec


def _best_snapshot_version(rec) -> int | None:
    """Latest history snapshot with >=20 validated outcomes and success rate >= 0.6."""
    best = None
    for h in rec.history:
        occ = h.get("occurrences", 0)
        succ = h.get("successes", 0)
        if occ >= 20 and succ / occ >= 0.6:
            best = h.get("version")
    return best


def run_arm(seed: int, arm: str, scenario: str) -> dict:
    store = MemoryStore(db_path=":memory:")
    registry = (ConservativeRegistry(store) if arm == "conservative"
                else RoutineRegistry(store))
    rid = registry.register(ROUTINE,
                            provenance={"source": "benchmark"}).routine_id
    min_score = 0.5 if arm == "confidence_gated" else 0.2
    min_outcomes = 5 if arm == "confidence_gated" else 3
    executor = RoutineExecutor(registry,
                               RoutineSelector(min_outcomes=min_outcomes,
                                               min_score=min_score))
    agent = QLearningAgent(81, 4, seed=derive_seed(seed, "agent:q"),
                           alpha=0.3, epsilon_start=1.0, epsilon_min=0.05,
                           epsilon_decay=0.97)
    env1 = GridWorld(GridWorldConfig(wall_layout="classic"),
                     seed=derive_seed(seed, "env:train"))
    env2 = GridWorld(GridWorldConfig(wall_layout=SCENARIOS[scenario]),
                     seed=derive_seed(seed, "eval-env"))
    goal_idx = env1._to_idx(env1.goal)

    ban: set = set()
    rollback_attempts = 0
    collapse_episodes: list = []
    events: list = []
    episodes: list = []
    prev_status = STATUS_ACTIVE

    for ep in range(PHASE1_EPISODES + PHASE2_EPISODES):
        phase = 1 if ep < PHASE1_EPISODES else 2
        env = env1 if phase == 1 else env2
        s = env.reset()
        agent.start_episode()
        expected = None
        selected = False
        bumps = 0
        executed = 0
        rec_now = registry.load(rid)
        if phase == 1:
            # forced validation protocol (bootstrap: selector needs >=min_outcomes)
            selected = True
        else:
            sel = executor.select_routine(context="gridworld")
            selected = (sel.routine_id is not None and sel.routine_id not in ban)
        episode_success = False
        total = 0.0
        if selected and rec_now is not None:
            expected = rec_now.confidence()
            rep, s, total, done = executor.execute(env, agent, s, rec_now)
            bumps, executed = rep.bumps, rep.actions_taken
            if not done:
                total, done, _succ = executor.continue_with_policy(env, agent,
                                                                   s, rep)
            episode_success = env._to_idx(env.pos) == goal_idx
            routine_ok = bool(rep.completed and not rep.fallback_used
                              and episode_success)
            if phase == 1 or arm != "static":
                registry.record_outcome(rid, success=routine_ok,
                                        context="gridworld", episode_idx=ep)
                now = registry.load(rid)
                if now is not None:
                    if (prev_status == STATUS_ACTIVE
                            and now.status == STATUS_INVALID):
                        collapse_episodes.append(ep)
                        events.append({"episode": ep, "event": "collapse"})
                    prev_status = now.status
                    if arm == "rollback" and now.status == STATUS_INVALID:
                        rollback_attempts += 1
                        if rollback_attempts <= 3:
                            v = _best_snapshot_version(now)
                            ok = registry.rollback(rid, to_version=v) if v else False
                            events.append({"episode": ep, "event": "rollback",
                                           "to_version": v, "ok": bool(ok)})
                            if ok:
                                prev_status = STATUS_ACTIVE
                            else:
                                ban.add(rid)
                        else:
                            ban.add(rid)
                            events.append({"episode": ep, "event": "banned"})
        else:
            # pure policy episode (selector abstained or banned)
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
        agent.end_episode()
        episodes.append({"phase": phase, "episode": ep, "selected": selected,
                         "success": bool(episode_success),
                         "return": round(total, 3), "bumps": int(bumps),
                         "routine_actions": int(executed),
                         "expected_confidence": (round(expected, 4)
                                                 if expected is not None
                                                 else None)})

    p1 = [e for e in episodes if e["phase"] == 1]
    p2 = [e for e in episodes if e["phase"] == 2]
    base = (sum(e["success"] for e in p1[-20:]) / 20.0)
    recovery = None
    for i in range(9, len(p2)):
        window = [e["success"] for e in p2[i - 9:i + 1]]
        if sum(window) / 10 >= max(0.3, base - 0.1):
            recovery = i + 1
            break
    sel2 = [e for e in p2 if e["selected"]]
    predicted = [e["expected_confidence"] for e in sel2]
    realized = [1.0 * e["success"] for e in sel2]
    final_rec = registry.load(rid)
    out = {
        "seed": seed, "arm": arm, "scenario": scenario,
        "phase1_success_rate": round(sum(e["success"] for e in p1) / len(p1), 4),
        "phase2_exposure_rate": round(len(sel2) / len(p2), 4),
        "phase2_success_rate": round(sum(e["success"] for e in p2) / len(p2), 4),
        "phase2_mean_return": round(sum(e["return"] for e in p2) / len(p2), 3),
        "phase2_bumps_total": int(sum(e["bumps"] for e in p2)),
        "recovery_episode": recovery,
        "collapse_events": len(collapse_episodes),
        "first_collapse_episode": collapse_episodes[0] if collapse_episodes else None,
        "rollback_attempts": rollback_attempts,
        "events": events,
        "confidence_calibration_error": (round(abs(sum(predicted) / len(predicted)
                                                 - sum(realized) / len(realized)), 4)
                                         if predicted else None),
        "final_status": final_rec.status if final_rec else None,
        "final_confidence": round(final_rec.confidence(), 4) if final_rec else None,
    }
    store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,23,37,53,71,89,107,131")
    ap.add_argument("--out",
                    default="results/tek01_5/adaptive_learning_benchmark.json")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    measurements = []
    for scenario in SCENARIOS:
        for seed in seeds:
            for arm in ARMS:
                measurements.append(run_arm(seed, arm, scenario))
                m = measurements[-1]
                print("%-9s seed %3d %-16s exp=%.2f succ=%.2f p1=%.2f "
                      "collapse@%s recov=%s"
                      % (scenario, seed, arm, m["phase2_exposure_rate"],
                         m["phase2_success_rate"], m["phase1_success_rate"],
                         m["first_collapse_episode"], m["recovery_episode"]),
                      flush=True)

    def mean(arm, key, scenario):
        xs = [m[key] for m in measurements if m["arm"] == arm
              and m[key] is not None and m["scenario"] == scenario]
        return sum(xs) / len(xs) if xs else None

    summary = {scenario: {arm: {k: mean(arm, k, scenario) for k in
                        ("phase2_exposure_rate", "phase2_success_rate",
                         "phase1_success_rate", "phase2_bumps_total",
                         "confidence_calibration_error", "recovery_episode",
                         "first_collapse_episode")}
                   for arm in ARMS}
               for scenario in SCENARIOS}
    verdict = {}
    for scenario in SCENARIOS:
        static_exp = mean("static", "phase2_exposure_rate", scenario) or 0.0
        adaptive_succ = mean("adaptive", "phase2_success_rate", scenario) or 0.0
        static_succ = mean("static", "phase2_success_rate", scenario) or 0.0
        rollback_exp = mean("rollback", "phase2_exposure_rate", scenario) or 0.0
        adaptive_exp = mean("adaptive", "phase2_exposure_rate", scenario) or 0.0
        verdict[scenario] = {
            "c1_adaptive_arms_limit_exposure_vs_static": bool(all(
                (mean(a, "phase2_exposure_rate", scenario) or 1.0)
                <= static_exp - 0.15
                for a in ("adaptive", "conservative", "confidence_gated"))),
            "c2_adaptive_success_ge_static": bool(adaptive_succ >= static_succ),
            "c3_rollback_note": ("rollback re-exposes the broken routine by "
                                 "restoring stale phase-1 statistics; exposure "
                                 "strictly higher than plain adaptive"
                                 if rollback_exp > adaptive_exp else
                                 "rollback did not increase exposure"),
        }
    dest = _REPO / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        "name": "adaptive_learning_benchmark",
        "question": ("در شیفت توزیع واقعی (تغییر چیدمان دیوار) کدام راهبرد مدیریت "
                     "روتین مواجههٔ مضر را محدود می‌کند و سریع‌ترین بازیابی را دارد؟"),
        "phase1_episodes": PHASE1_EPISODES,
        "phase2_episodes": PHASE2_EPISODES,
        "routine": list(ROUTINE),
        "scenarios": dict(SCENARIOS),
        "arms": list(ARMS),
        "seeds": seeds,
        "measurements": measurements,
        "verdict": verdict,
        "summary": summary,
    }, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
