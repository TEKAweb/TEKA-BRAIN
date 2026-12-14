"""سنجش منابع TEK01.4.1 - فاز ۸ (الزام پذیرش: RAM/CPU اندازه‌گیری شود).

بار ترکیبی تازه: رجیستری روتین + انتخاب + اجرای کنترل‌شده + حلقهٔ
۱۴ مرحله‌ای + برنامه‌ریز + فراشنویت گسترش‌یافته + ارکستراتور آفلاین.
هیچ شبکه‌ای در هیچ بخشی فراخوانی نمی‌شود.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from teka_brain.config import GridWorldConfig, derive_seed
from teka_brain.core.cognitive_loop_v2 import IntegratedCognitiveLoop
from teka_brain.core.planning import LightweightPlanner
from teka_brain.core.routine_exec import RoutineExecutor
from teka_brain.experiments.common import (REPO_ROOT, cpu_seconds,
                                           peak_ram_mb)
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.learning.rl.gridworld import GridWorld
from teka_brain.learning.rl.structural import (FeatureExtractor,
                                               FeatureQLearningAgent,
                                               SimilarityRetrievalAgent)
from teka_brain.ai.orchestrator import HybridOrchestrator
from teka_brain.ai.connectors import AuthorizationToken, LanguageConnector
from teka_brain.logging_utils import get_logger
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.metacog_v2 import ExtendedMetacognition
from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.working import WorkingMemory

RESULTS_DIR = REPO_ROOT / "results" / "tek01_4_1"
RAM_LIMIT_MB = 150.0
CPU_LIMIT_SEC = 60.0
EPISODES = 40


def run_experiment() -> bool:
    log = get_logger("tek01.4.1-resources")
    log.info("سنجش منابع TEK01.4.1 روی بار ترکیبی (%d اپیزود)", EPISODES)
    cpu0, ram0 = cpu_seconds(), peak_ram_mb()

    store = MemoryStore(db_path=":memory:")
    env = GridWorld(GridWorldConfig(), seed=derive_seed(11, "env:train"))
    agent = QLearningAgent(env.n_states, 4, seed=11)
    working = WorkingMemory()
    episodic = EpisodicMemory(store, tag="res41")
    metacog = ExtendedMetacognition(store)
    assoc = AssociationEngine(store)
    reg = RoutineRegistry(store)
    for i, seq in enumerate([("right", "right", "down"), ("down", "down", "right"),
                             ("right", "down", "down")]):
        r = reg.register(seq)
        for k in range(4):
            reg.record_outcome(r.routine_id, success=(k < 3),
                               context="gridworld:classic", episode_idx=k)
    executor = RoutineExecutor(reg, RoutineSelector(min_outcomes=2, min_score=0.1))
    planner = LightweightPlanner(registry=reg, selector=RoutineSelector(
        min_outcomes=2, min_score=0.1))
    loop = IntegratedCognitiveLoop(
        env, agent, working=working, episodic=episodic, metacog=metacog,
        associations=assoc, executor=executor, planner=planner, store=store)
    # بار ۱: حلقهٔ ۱۴ مرحله‌ای
    for _ in range(EPISODES):
        loop.run_episode()
    # بار ۲: عامل ساختاری (ویژگی) روی محیط تازه
    env2 = GridWorld(GridWorldConfig(wall_layout="shifted"), seed=22)
    feat = FeatureQLearningAgent(env2.n_states, 4, seed=22)
    feat.bind_extractor(FeatureExtractor(env2))
    for ep in range(20):
        feat.start_episode()
        s = env2.reset()
        a = feat.act(s, greedy=False)
        for _ in range(env2.cfg.max_steps):
            st = env2.step(a)
            if st.done:
                feat.learn(s, a, st.reward, st.obs, True, None)
                break
            a2 = feat.act(st.obs, greedy=False)
            feat.learn(s, a, st.reward, st.obs, False, a2)
            s, a = st.obs, a2
        feat.end_episode()
    sim = SimilarityRetrievalAgent(env2.n_states, 4, seed=22)
    sim.bind_extractor(FeatureExtractor(env2))
    for ep in range(10):
        sim.start_episode()
        s = env2.reset()
        a = sim.act(s, greedy=False)
        for _ in range(env2.cfg.max_steps):
            st = env2.step(a)
            if st.done:
                sim.learn(s, a, st.reward, st.obs, True, None)
                break
            a2 = sim.act(st.obs, greedy=False)
            sim.learn(s, a, st.reward, st.obs, False, a2)
            s, a = st.obs, a2
        sim.end_episode()
    # بار ۳: ارکستراتور آفلاین (هیچ تماس بیرونی)
    orch = HybridOrchestrator(store=store)
    orch.connectors.register(LanguageConnector("lang-stub"))
    tok = AuthorizationToken(capability="language", granted=True,
                             reason="offline-test")
    for _ in range(20):
        orch.invoke_external("language", "پرسش آزمایشی", tok)
    orch.answer("پرسش", internal_answer_fn=lambda: {"answer": "درونی"},
                auth=tok)

    peak = peak_ram_mb()
    cpu = cpu_seconds() - cpu0
    verdict_pass = peak <= RAM_LIMIT_MB and cpu <= CPU_LIMIT_SEC
    out = {"name": "tek01_4_1_resources",
           "criteria": {"ram_limit_mb": RAM_LIMIT_MB, "cpu_limit_sec": CPU_LIMIT_SEC},
           "measurements": {
               "episodes_14stage": EPISODES,
               "structural_episodes": 30,
               "routines_registered": store.count_routines(),
               "routine_outcomes": sum(r.occurrences for r in reg.all()),
               "orchestrator_provenance": len(orch.provenance),
               "orchestrator_quarantined": len(orch.quarantine),
               "metacog_predictions": len(metacog.predictions),
               "stage_stats": loop.stage_stats.to_dict()},
           "verdict": {"PASS": verdict_pass},
           "peak_ram_mb": round(peak, 1),
           "cpu_sec": round(cpu, 2)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tek01_4_1_resources_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    log.info("منابع TEK01.4.1 | RAM اوج=%.1f MB | CPU=%.2f s | PASS=%s",
             peak, cpu, verdict_pass)
    store.close()
    return verdict_pass


def main() -> int:
    ok = run_experiment()
    print("RES41:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
