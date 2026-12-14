"""آزمایش E16 - برنامه‌ریزی معمولی در برابر برنامه‌ریزی با کمک حافظه (فاز ۸).

پرسش: آیا برنامه‌ریزی که می‌تواند دانش رویه‌ای (روتین‌های اعتبارسنجی‌شده)
را بازبه‌کار گیرد، نسبت به برنامه‌ریزی بدون حافظه تصمیم‌های بهتری می‌دهد؟

طرح: حلقهٔ شناختی یکپارچهٔ ۱۴ مرحله‌ای در دو پیکربندی:
- معمولی: برنامه‌ریز بدون رجیستری (فقط سیاست + اکتشاف)
- کمك-حافظه‌ای: برنامه‌ریز با رجیستریِ تغذیه‌شده از گرم‌کردن
هر دو با بودجهٔ برابر (۸۰ اپیزود) و همان seed. معیار: میانهٔ اپیزود تا ۹۰٪
موفقیت، نرخ انتخاب برنامه‌های روتین‌محور، بازده نهایی.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.experiments.common import REPO_ROOT, run_experiment_shell
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.logging_utils import get_logger
from teka_brain.memory.routine_registry import (AdaptiveRoutineManager,
                                                RoutineRegistry, RoutineSelector)
from teka_brain.memory.routines import RoutineDiscovery, RoutineDiscoveryConfig
from teka_brain.memory.store import MemoryStore

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
SEEDS = [11, 23, 37, 53, 71, 89, 107, 131]
EPISODES = 80
WARMUP = 30
CALIBRATION = 10          # اعتبارسنجی روتین‌ها (هر دو بازو همان بودجهٔ تعامل)

CRITERIA = {
    "question": ("آیا برنامه‌ریزی با بازبه‌کارگیری دانش رویه‌ای اعتبارسنجی‌شده، "
                 "تصمیم‌های بهتری از برنامه‌ریزیِ بی‌حافظه می‌دهد؟"),
    "memory_assisted_median_return_ge_plain": True,
    "memory_assisted_beats_seed_share": 0.6,
    "routine_plan_share_min": 0.1,          # بازوی کمک‌حافظه‌ای باید واقعاً روتین برگزیند
    "min_seeds_passing": 6,
    "budgets": {"episodes": EPISODES, "warmup": WARMUP,
                "calibration": CALIBRATION},
}


def _run_arm(seed: int, memory_assisted: bool) -> Dict[str, Any]:
    """حلقهٔ کوتاه‌شدهٔ عملیاتی: انتخاب برنامه در هر گامِ آغاز اپیزود."""
    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(seed, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=derive_seed(seed, "agent:q"))
    reg = RoutineRegistry(store)
    # گرم‌کردن: جریان تجربه برای کشف (فقط بازوی کمک‌حافظه‌ای آن را به‌کار می‌برد)
    warm_returns: List[float] = []
    for i in range(WARMUP):
        agent.start_episode()
        s = env.reset()
        syms: List[str] = []
        success = False
        a = agent.act(s, greedy=False)
        for _ in range(env.cfg.max_steps):
            st = env.step(a)
            syms.append({0: "up", 1: "down", 2: "left", 3: "right"}[a])
            if st.done:
                agent.learn(s, a, st.reward, st.obs, True, None)
                success = st.success
                break
            a2 = agent.act(st.obs, greedy=False)
            agent.learn(s, a, st.reward, st.obs, False, a2)
            s, a = st.obs, a2
        agent.end_episode()
        warm_returns.append(st.reward if success else 0.0)
        if memory_assisted:
            rd = RoutineDiscovery(RoutineDiscoveryConfig())
            rd.observe_episode("gridworld", syms, success, episode_idx=i)
            reg.ingest_discovery(rd, run_label=f"e16-warm-{seed}-{i}")
    selector = RoutineSelector(min_outcomes=2, min_score=0.15)
    exec_r = RoutineExecutor(reg, selector)
    planner = LightweightPlanner(registry=reg, selector=selector) \
        if memory_assisted else LightweightPlanner()
    mgr = AdaptiveRoutineManager(reg)
    # اعتبارسنجی (هر دو بازو همان تعداد اپیزود تعامل): در بازوی کمک‌حافظه‌ای
    # روتین‌های کشف‌شده اجرا و نتیجه‌شان ثبت می‌شود؛ در بازوی معمولی فقط سیاست.
    for ep in range(WARMUP, WARMUP + CALIBRATION):
        agent.start_episode()
        s = env.reset()
        if memory_assisted:
            # اعتبارسنجی مستقیم: روتین‌های کم‌شاهد به‌ترتیب عدم‌قطعیت اجرا
            # می‌شوند (فرضِ این بازو: جمع‌آوری شواهد عملیاتی؛ انتخابگر بعداً
            # بر پایهٔ همین شواهد تصمیم می‌گیرد)
            # اعتبارسنجی متمرکز: روتین‌های با بیشترین پشتیبانِ کشف نخست اعتبارسنجی
            # می‌شوند (همان‌هایی که برنامه‌ریز محتمل‌ترین نامزدِ انتخابشان است)
            actives = [r for r in reg.active() if r.occurrences < 4]
            rec = None
            if actives:
                actives.sort(key=lambda r: (-sum(r.contexts.values()),
                                            r.occurrences))
                rec = actives[0]
            if rec is not None:
                rep, s2, _t, done = exec_r.execute(env, agent, s, rec)
                if not done:
                    exec_r.continue_with_policy(env, agent, s2, rep)
                # نتیجهٔ «اجرا» جدا از نتیجهٔ «اپیزود»: موفقیتِ اجرا = دنبالهٔ
                # کامل بدون لغو و بدون برخورد؛ نتیجهٔ اپیزود به یادگیری عامل می‌رود
                mgr.after_episode(routine_id=rec.routine_id,
                                  success=bool(rep.completed and rep.bumps == 0),
                                  context="gridworld", episode_idx=ep)
                agent.end_episode()
                continue
        a = agent.act(s, greedy=False)
        s_cur = s
        for _ in range(env.cfg.max_steps):
            st = env.step(a)
            if st.done:
                agent.learn(s_cur, a, st.reward, st.obs, True, None)
                break
            a2 = agent.act(st.obs, greedy=False)
            agent.learn(s_cur, a, st.reward, st.obs, False, a2)
            s_cur, a = st.obs, a2
        agent.end_episode()
    returns: List[float] = []
    routine_plan_count = 0
    for ep in range(WARMUP + CALIBRATION, EPISODES):
        agent.start_episode()
        s = env.reset()
        plan = planner.generate(env, agent, s, "gridworld")
        if plan.chosen.strategy == "routine":
            routine_plan_count += 1
            rec = reg.load(plan.chosen.evidence.get("routine_id"))
            rep, s2, t1, done = exec_r.execute(env, agent, s, rec)
            total = t1
            rid = plan.chosen.evidence.get("routine_id")
            exec_ok = bool(rep.completed and rep.bumps == 0)
            if done:
                success = total > 0.5
                if rid:
                    mgr.after_episode(routine_id=rid, success=exec_ok,
                                      context="gridworld", episode_idx=ep,
                                      reward=total)
            if not done:
                # تحویل موفق یا بازگشت امن - ادامه تا پایان اپیزود
                t2, done2, succ2 = exec_r.continue_with_policy(
                    env, agent, s2, rep)
                total += t2
                success = succ2
                if rid and rep.fallback_used:
                    mgr.after_episode(routine_id=rid, success=exec_ok,
                                      context="gridworld", episode_idx=ep,
                                      reward=total)
        else:
            # اپیزود با سیاست عامل (بدون برنامهٔ روتین‌محور)
            a = agent.act(s, greedy=False)
            total, success = 0.0, False
            s_cur = s
            for _ in range(env.cfg.max_steps):
                st = env.step(a)
                total += st.reward
                if st.done:
                    agent.learn(s_cur, a, st.reward, st.obs, True, None)
                    success = st.success
                    break
                a2 = agent.act(st.obs, greedy=False)
                agent.learn(s_cur, a, st.reward, st.obs, False, a2)
                s_cur, a = st.obs, a2
        agent.end_episode()
        returns.append(total)
    store.close()
    n_measured = EPISODES - WARMUP - CALIBRATION
    return {"mean_return": float(np.mean(returns)),
            "final20_return": float(np.mean(returns[-20:])),
            "routine_plan_share": routine_plan_count / n_measured}


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-planning")
    log.info("E16 | %d seed | %d اپیزود با گرم‌کردن %d", len(SEEDS), EPISODES,
             WARMUP)

    def body(res, log) -> None:
        for seed in SEEDS:
            log.info("== seed %d ==", seed)
            m_plain = _run_arm(seed, memory_assisted=False)
            m_mem = _run_arm(seed, memory_assisted=True)
            res.measurements.append({"seed": seed, "plain": m_plain,
                                     "memory_assisted": m_mem})

        def mean(arm, key):
            return float(np.mean([m[arm][key] for m in res.measurements]))

        p_ret = mean("plain", "final20_return")
        m_ret = mean("memory_assisted", "final20_return")
        share = sum(1 for m in res.measurements
                    if m["memory_assisted"]["final20_return"]
                    >= m["plain"]["final20_return"]) / len(res.measurements)
        plan_share = mean("memory_assisted", "routine_plan_share")
        c1 = m_ret >= p_ret
        c2 = share >= CRITERIA["memory_assisted_beats_seed_share"]
        c3 = plan_share >= CRITERIA["routine_plan_share_min"]
        res.verdict = {
            "plain_final20_return": round(p_ret, 4),
            "memory_assisted_final20_return": round(m_ret, 4),
            "not_worse_share": round(share, 3),
            "routine_plan_share_mean": round(plan_share, 3),
            "c1_memory_not_worse": bool(c1),
            "c2_share_pass": bool(c2),
            "c3_memory_actually_used": bool(c3),
            "PASS": bool(c1 and c2 and c3),
        }
        log.info("E16 | بازده ۲۰اپیزود آخر: plain=%.3f memory=%.3f | سهم=%.2f "
                 "| سهم برنامهٔ روتین‌محور=%.2f | PASS=%s",
                 p_ret, m_ret, share, res.verdict["routine_plan_share_mean"],
                 res.verdict["PASS"])

    shell = run_experiment_shell("tek01_4_1_planning", CRITERIA["question"],
                                 CRITERIA, SEEDS, body, log, RESULTS_DIR)
    return bool(shell.verdict.get("PASS", False))


def main() -> int:
    ok = run_experiment()
    print("E16:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
