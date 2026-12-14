"""آزمایش E13 - عملکرد بدون‌روتین در برابر روتین‌فعال (فاز ۸ TEK01.4.1).

پرسش: آیا اتصال روتین‌های کشف‌شده به حلقهٔ عملیاتی، سرعت یادگیری و
کیفیت کنش را بهبود می‌دهد؟

طرح عادلانه:
- هر دو بازو «همان بودجهٔ تعامل» دارند (۲۰۰ اپیزود) و همان seed.
- بازوی روتین‌فعال: ۴۰ اپیزود گرم‌کردن (یادگیری عادی) => کشف روتین از
  همان جریان تجربه => ثبت در رجیستری => ادامه با راهنمای روتین +
  تغذیهٔ نتیجهٔ راستی‌آزمایی‌شده به رجیستری.
- بازوی بدون‌روتین: همان ۲۰۰ اپیزود با سیاست epsilon-greedy عادی.

معیارهای پیش‌ثبت‌شده در CRITERIA؛ اجرای منفی صادقانه گزارش می‌شود.
اجرا: python -m teka_brain.experiments.tek01_4_1_routines.run
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from teka_brain.config import EvalConfig, GridWorldConfig, derive_seed
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.experiments.common import (REPO_ROOT, episodes_to_threshold,
                                           run_experiment_shell)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.runner import evaluate, train
from teka_brain.logging_utils import get_logger
from teka_brain.memory.routine_registry import (AdaptiveRoutineManager,
                                                RoutineRegistry, RoutineSelector)
from teka_brain.memory.routines import RoutineDiscovery, RoutineDiscoveryConfig
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]
TOTAL_EPISODES = 200
WARMUP_EPISODES = 40
EVAL_EPISODES = 30

CRITERIA = {
    "question": ("آیا روتین‌های کشف‌شده از تجربه، هنگام اتصال به حلقهٔ عملیاتی "
                 "(انتخاب زمینه‌آگاه + اجرای کنترل‌شده + تغذیهٔ نتیجه)، سرعت "
                 "یادگیری را بهتر می‌کنند و بدون مضرشدن امن می‌مانند؟"),
    "routine_median_ep90_le_scratch_median": True,
    "routine_never_worse_seed_share": 0.6,
    "min_seeds_passing": 6,
    "budgets": {"total": TOTAL_EPISODES, "warmup": WARMUP_EPISODES},
}


def _record_stream(env: GridWorld, agent: QLearningAgent, episodes: int
                   ) -> List[Dict[str, Any]]:
    """اجرای اپیزودها + ثبت جریان (دنبالهٔ نماد اکشن، نتیجه) برای کشف روتین."""
    stream = []
    for i in range(episodes):
        agent.start_episode()
        s = env.reset()
        syms: List[str] = []
        success = False
        a = agent.act(s, greedy=False)
        for _ in range(env.cfg.max_steps):
            step = env.step(a)
            syms.append({0: "up", 1: "down", 2: "left", 3: "right"}[a])
            s2 = step.obs
            if step.done:
                agent.learn(s, a, step.reward, s2, True, None)
                success = step.success
                break
            a2 = agent.act(s2, greedy=False)
            agent.learn(s, a, step.reward, s2, False, a2)
            s, a = s2, a2
        agent.end_episode()
        stream.append({"context": "gridworld", "actions": syms,
                       "success": success})
    return stream


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-routine-integration")
    log.info("E13 | %d seed | بودجهٔ برابر %d اپیزود", len(SEEDS), TOTAL_EPISODES)

    def body(res, log) -> None:
        for seed in SEEDS:
            log.info("== seed %d ==", seed)
            # ---------- بازوی بدون‌روتین ----------
            env_a = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
            agent_a = QLearningAgent(env_a.n_states, 4, seed=derive_seed(seed, "agent:q"))
            log_a = train(env_a, agent_a, TOTAL_EPISODES,
                          EvalConfig(eval_every=10, eval_episodes=EVAL_EPISODES), seed)
            ep90_a = episodes_to_threshold(log_a.eval_points,
                                           log_a.eval_success_rates, 0.9)
            # برخورد دیوار: هر دو بازو با «پروبِ پس‌آموزش» یکسان سنجیده می‌شوند
            # (۳۰ اپیزود اکتشاف از سیاست نهایی؛ همان قرارداد برای هر دو بازو)
            def _probe_bumps(agent_src) -> int:
                env_probe = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
                probe = QLearningAgent(env_probe.n_states, 4,
                                       seed=derive_seed(seed, "agent:q"))
                probe.restore(agent_src.snapshot())
                bumps = 0
                for _ in range(30):
                    probe.start_episode()
                    s = env_probe.reset()
                    a = probe.act(s, greedy=False)
                    for _s in range(env_probe.cfg.max_steps):
                        st = env_probe.step(a)
                        if st.obs == s and not st.done:
                            bumps += 1
                        if st.done:
                            break
                        a = probe.act(st.obs, greedy=False)
                    probe.end_episode()
                return bumps

            bumps_a = _probe_bumps(agent_a)

            # ---------- بازوی روتین‌فعال ----------
            store = MemoryStore(db_path=":memory:")
            env_b = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
            agent_b = QLearningAgent(env_b.n_states, 4, seed=derive_seed(seed, "agent:q"))
            # گرم‌کردن: همان شرایط بازوی A در ۴۰ اپیزود نخست
            stream = _record_stream(env_b, agent_b, WARMUP_EPISODES)
            # کشف از جریان واقعی + ثبت نسخه‌دار
            rd = RoutineDiscovery(RoutineDiscoveryConfig())
            for i, ep in enumerate(stream):
                rd.observe_episode(ep["context"], ep["actions"], ep["success"],
                                   episode_idx=i)
            reg = RoutineRegistry(store)
            reg.ingest_discovery(rd, run_label=f"e13-seed{seed}-warmup")
            exec_b = RoutineExecutor(reg, RoutineSelector(min_outcomes=2,
                                                          min_score=0.2))
            mgr = AdaptiveRoutineManager(reg)
            # ادامه: ۱۶۰ اپیزود با راهنمای روتین (اجرای کنترل‌شده + تغذیهٔ نتیجه)
            ep90_b_log = {"points": [], "rates": []}
            for ep in range(WARMUP_EPISODES, TOTAL_EPISODES):
                sel = exec_b.select_routine(context="gridworld")
                rec = reg.load(sel.routine_id) if sel.routine_id else None
                agent_b.start_episode()
                s0 = env_b.reset()
                total_r, success, done = 0.0, False, False
                if rec is not None and sel.routine_id:
                    rep, s_end, total_r, done = exec_b.execute(env_b, agent_b,
                                                               s0, rec)
                    if not done:
                        t2, done2, succ2 = exec_b.continue_with_policy(
                            env_b, agent_b, s_end, rep)
                        total_r += t2
                        done, success = done2, succ2
                    else:
                        success = done and total_r > 0.5
                    if done:
                        mgr.after_episode(routine_id=sel.routine_id,
                                          success=success,
                                          context="gridworld", episode_idx=ep,
                                          reward=total_r)
                if not done:
                    # بدون روتین قابل‌انتخاب یا اجرای ناتمام: سیاست عادی
                    a = agent_b.act(s0 if rec is None else s_end, greedy=False)
                    s = s0 if rec is None else s_end
                    for _s in range(env_b.cfg.max_steps):
                        st = env_b.step(a)
                        total_r += st.reward
                        if st.done:
                            agent_b.learn(s, a, st.reward, st.obs, True, None)
                            success = st.success
                            break
                        a2 = agent_b.act(st.obs, greedy=False)
                        agent_b.learn(s, a, st.reward, st.obs, False, a2)
                        s, a = st.obs, a2
                agent_b.end_episode()
                if (ep - WARMUP_EPISODES + 1) % 10 == 0:
                    ev = evaluate(env_b, agent_b, EVAL_EPISODES,
                                  derive_seed(seed, "eval-env"))
                    ep90_b_log["points"].append(ep + 1)
                    ep90_b_log["rates"].append(ev.success_rate)
                if ep % 40 == 0:
                    mgr.cycle(ep, staleness_gap=60)
            ep90_b = episodes_to_threshold(ep90_b_log["points"],
                                           ep90_b_log["rates"], 0.9)
            bumps_b = _probe_bumps(agent_b)
            res.measurements.append({
                "seed": seed,
                "scratch": {"episodes_to_90": ep90_a,
                            "final_success": (log_a.eval_success_rates[-1]
                                              if log_a.eval_success_rates else 0.0),
                            "probe_bumps_30ep": bumps_a},
                "routine_enabled": {"episodes_to_90": ep90_b,
                                    "final_success": (ep90_b_log["rates"][-1]
                                                      if ep90_b_log["rates"] else 0.0),
                                    "probe_bumps_30ep": bumps_b,
                                    "routines_registered": store.count_routines()},
            })
            store.close()

        # ---------- خلاصه و حکم ----------
        def med(arm):
            vals = [m[arm]["episodes_to_90"] if m[arm]["episodes_to_90"] is not None
                    else TOTAL_EPISODES + 1 for m in res.measurements]
            return float(np.median(vals))

        med_a, med_b = med("scratch"), med("routine_enabled")
        not_worse = sum(
            1 for m in res.measurements
            if (m["routine_enabled"]["episodes_to_90"]
                or TOTAL_EPISODES + 1) <= (m["scratch"]["episodes_to_90"]
                                           or TOTAL_EPISODES + 1))
        share = not_worse / len(res.measurements)
        bump_ratio = (float(np.mean([m["routine_enabled"]["probe_bumps_30ep"]
                                     for m in res.measurements]))
                      / max(1.0, float(np.mean([m["scratch"]["probe_bumps_30ep"]
                                                for m in res.measurements]))))
        c1 = med_b <= med_a
        c2 = share >= CRITERIA["routine_never_worse_seed_share"]
        res.verdict = {
            "median_ep90_scratch": med_a, "median_ep90_routine": med_b,
            "c1_routine_not_slower": bool(c1),
            "not_worse_share": round(share, 3),
            "c2_share_pass": bool(c2),
            "bump_ratio_routine_over_scratch": round(bump_ratio, 3),
            "PASS": bool(c1 and c2),
        }
        log.info("E13 | میانه ep90: scratch=%.0f routine=%.0f | سهم=%s | PASS=%s",
                 med_a, med_b, round(share, 2), res.verdict["PASS"])

    shell = run_experiment_shell("tek01_4_1_routine_integration",
                                 CRITERIA["question"], CRITERIA, SEEDS,
                                 body, log, RESULTS_DIR)
    return bool(shell.verdict.get("PASS", False))


def main() -> int:
    ok = run_experiment()
    print("E13:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
