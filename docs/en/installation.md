# TEKA BRAIN TEK01.3 — Installation & Execution Guide (English)

Persian guide: `docs/00_getting_started.md` (updated for TEK01.3 commands below).

## Requirements

- Python 3.9+ (tested on 3.12), Windows 10 / Linux / macOS
- ~50 MB free disk, no GPU, no internet connection required
- Dependencies: `numpy>=1.22` (only). Dev extras: `pytest>=7`. Plots extras: `matplotlib`, `arabic-reshaper`, `python-bidi`.

## Install

```bash
cd tek01
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,plots]"
```

## Run the verification suite

```bash
pytest                    # 142 tests, ~4 s
```

## Run all experiments

```bash
python -m teka_brain.experiments.tek01_2_first_learning.run    # TEK01.2 baseline (preserved)
python -m teka_brain.experiments.tek01_3_memory.run            # E1-E4
python -m teka_brain.experiments.tek01_3_replay.run            # E5
python -m teka_brain.experiments.tek01_3_forgetting.run        # E6
python -m teka_brain.experiments.tek01_3_hybrid.run            # E7
python -m teka_brain.experiments.tek01_3_resources.run         # RAM/CPU
```

Each writes raw JSON to `results/tek01_3/` and logs to `results/tek01_3/run.log`. Exit code 0 = all pre-registered criteria PASS.

## Use the cognitive system programmatically

```python
from teka_brain.config import TEKConfig
from teka_brain.learning.rl.gridworld import GridWorld, GridWorldConfig
from teka_brain.learning.rl.agents import QLearningAgent
from teka_brain.memory.store import MemoryStore
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.working import WorkingMemory
from teka_brain.memory.metacog import MetacognitiveMonitor
from teka_brain.core.cognitive_loop import CognitiveLoop

cfg = TEKConfig()
store = MemoryStore(cfg.memory.db_path)
loop = CognitiveLoop(
    GridWorld(GridWorldConfig(), seed=1), QLearningAgent(81, 4, seed=1),
    episodic=EpisodicMemory(store), working=WorkingMemory(cfg.working.capacity),
    metacog=MetacognitiveMonitor(store), store=store)
records = loop.run(episodes=100)
store.backup_to("backups/daily.db"); store.close()
```

## Offline guarantee

The core never performs network I/O. Adapters are disabled by default (`AdapterConfig.enabled=False`); enabling them with a real model requires an explicit code change by the operator. Setting `offline_mode=True` keeps network-dependent capabilities unlisted in the registry.

## Windows 10 / 4 GB RAM notes

Measured workload peak: ~43 MB RAM. SQLite runs in WAL mode; keep the data directory on a local disk (not network shares) for WAL reliability.
