"""Audit probes for TEK01.2 - reproduce suspected bugs (run from repo root)."""
import sys, sqlite3, tempfile, json
sys.path.insert(0, "/home/z/my-project/download/tek01")
import numpy as np
from teka_brain.learning.rl.agents import WatkinsQLambdaAgent

print("=== PROBE 1: Watkins cut vs act tie-breaking inconsistency ===")
ag = WatkinsQLambdaAgent(n_states=2, n_actions=2, seed=0, lam=0.8, alpha=0.5, epsilon_start=0.0, epsilon_min=0.0)
ag.Q[1] = [1.0, 1.0]  # exact tie at s2=1
ag.act(1, greedy=True)  # act: ties=[0,1] -> random choice; may pick 1
chosen = ag.act(1, greedy=True)
is_greedy_by_learn = (chosen == int(np.argmax(ag.Q[1])))
print(f"Q[s2]=[1,1] tie; act(greedy) chose a2={chosen}; argmax={int(np.argmax(ag.Q[1]))}")
print(f"learn() would treat a2 as greedy: {is_greedy_by_learn} -> traces {'PRESERVED' if is_greedy_by_learn else 'CUT'} even though act() considers a tied action greedy")
ag.start_episode()
ag.learn(0, 0, 0.0, 1, False, a2=chosen)
print(f"trace e[0,0] after learn with a2={chosen} (tie): {ag.e[0,0]:.4f}  (cut={ag.e[0,0]==0.0})")

print()
print("=== PROBE 2: greedy act consumes agent RNG (eval/training stream coupling) ===")
from teka_brain.learning.rl.agents import QLearningAgent
a1 = QLearningAgent(4, 4, seed=9)
state_rng_before = a1.rng.bit_generator.state
a1.act(0, greedy=True)
rng_changed = a1.rng.bit_generator.state != state_rng_before
print(f"greedy act changed agent RNG state: {rng_changed}")

print()
print("=== PROBE 3: MemoryStore corruption handling ===")
with tempfile.TemporaryDirectory() as td:
    p = td + "/corrupt.db"
    open(p, "wb").write(b"not a sqlite file at all" * 10)
    try:
        from teka_brain.memory.store import MemoryStore
        ms = MemoryStore(db_path=p)
        print("opened OK (no corruption handling needed?)")
    except Exception as e:
        print(f"MemoryStore on corrupted file raises: {type(e).__name__}: {str(e)[:80]}")

print()
print("=== PROBE 4: duplicate experience prevention ===")
with tempfile.TemporaryDirectory() as td:
    from teka_brain.memory.store import MemoryStore
    ms = MemoryStore(db_path=td + "/m.db")
    payload = '{"episode": 1, "return": -3.2}'
    ms.store("t", payload); ms.store("t", payload)
    print(f"same payload stored twice -> count={ms.count()} (no dedup)")
    ms.close()

print()
print("=== PROBE 5: cognitive loop placeholders ===")
from teka_brain.core.cognitive_loop import CognitiveLoop
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.agents import QLearningAgent
env = GridWorld(GridWorldConfig(), seed=0)
ag = QLearningAgent(env.n_states, env.n_actions, seed=0)
loop = CognitiveLoop(env, ag)
recs = loop.run(episodes=1)
r = recs[0]
print(f"prediction_error={r.prediction_error}, action={r.action}, adapted={r.adapted} (placeholders)")

print()
print("=== PROBE 6: metrics.welch_t annotation vs return ===")
import inspect
from teka_brain.learning.rl.metrics import welch_t
print("annotation:", inspect.signature(welch_t).return_annotation, "| actual return:", type(welch_t([1,2,3],[4,5,6])).__name__)

print()
print("=== PROBE 7: config validation missing ===")
from teka_brain.config import QLearningConfig, ExperimentConfig, GridWorldConfig
bad = QLearningConfig(alpha=-0.5)
print(f"QLearningConfig(alpha=-0.5) accepted without error: {bad.alpha}")
d = json.loads(open("/home/z/my-project/download/tek01/teka_brain/experiments/tek01_2_first_learning/config.json").read())
d.pop("q_lambda")
try:
    ExperimentConfig.from_dict(d)
    print("from_dict without q_lambda: OK")
except Exception as e:
    print(f"from_dict without q_lambda raises: {type(e).__name__}")
