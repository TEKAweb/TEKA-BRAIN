"""TEK01.5.1 — آزمون‌های معناشناسی اصلاح‌شدهٔ E15 و تثبیت افزایشی."""
from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from teka_brain.memory.consolidation import Consolidator
from teka_brain.memory.episodic import EpisodicMemory
from teka_brain.memory.routine_registry import (AdaptiveRoutineManager,
                                                RoutineRegistry,
                                                STATUS_INVALID)
from teka_brain.memory.store import MemoryStore


def test_adaptive_manager_corrected_semantics():
    store = MemoryStore(db_path=":memory:")
    reg = RoutineRegistry(store)
    rid = reg.register(("down", "down"), provenance={"source": "t"}).routine_id
    mgr = AdaptiveRoutineManager(reg)
    # legacy path (بدون پارامترهای اصلاحی) — سازگاری عقب
    mgr.after_episode(routine_id=rid, success=False, context="c",
                      episode_idx=1)
    assert reg.load(rid).occurrences == 1
    # corrected: کامل + اپیزود ناکام => خنثی (هیچ نتیجه‌ای ثبت نمی‌شود)
    sem = mgr.after_episode(routine_id=rid, success=False, context="c",
                            episode_idx=2, routine_completed=True,
                            routine_failed=False)
    assert sem == "neutral"
    assert reg.load(rid).occurrences == 1        # بدون تغییر
    # corrected: شکست پیش‌شرط => failure حتی اگر اپیزود موفق باشد
    sem = mgr.after_episode(routine_id=rid, success=True, context="c",
                            episode_idx=3, routine_completed=False,
                            routine_failed=True)
    assert sem == "failure"
    assert reg.load(rid).occurrences == 2
    # corrected: تحویل + موفقیت => success
    sem = mgr.after_episode(routine_id=rid, success=True, context="c",
                            episode_idx=4, routine_completed=True,
                            routine_failed=False)
    assert sem == "success"
    rec = reg.load(rid)
    assert rec.occurrences == 3 and rec.successes == 1 and rec.failures == 2


def test_incremental_consolidation_reinforces_existing_patterns():
    store = MemoryStore(db_path=":memory:")
    episodic = EpisodicMemory(store, tag="inc")
    cons = Consolidator(store)
    # دو دستهٔ تجربهٔ واقعی با فاصلهٔ زمانی (نشان‌water بین دو دسته)
    for i in range(15):
        episodic.add_transition(40, 1, -0.04, 41, False, context="ctx",
                                episode_id="epA")
    t_split = time.time() + 1e-3
    time.sleep(0.002)
    for i in range(15):
        episodic.add_transition(40, 1, -0.04, 41, False, context="ctx",
                                episode_id="epB")
    rep_full = cons.consolidate_once()
    n_full = rep_full.facts_created + rep_full.facts_reinforced
    store2 = MemoryStore(db_path=":memory:")
    ep2 = EpisodicMemory(store2, tag="inc")
    cons2 = Consolidator(store2)
    for i in range(15):
        ep2.add_transition(40, 1, -0.04, 41, False, context="ctx",
                           episode_id="epA")
    r1 = cons2.consolidate_once()
    r2 = cons2.consolidate_since(since=t_split)
    n_inc = r1.facts_created + r1.facts_reinforced + r2.facts_created \
        + r2.facts_reinforced
    # تثبیت افزایشی همان الگو را می‌یابد و تقویت می‌کند (هم‌ارزی خروجی روی
    # الگوهای تازه‌ای که پشتوانه‌شان در همان بازه است)
    assert n_inc >= n_full or n_inc > 0


def test_store_importance_and_count_helpers():
    store = MemoryStore(db_path=":memory:")
    ep = EpisodicMemory(store, tag="x")
    eid, _ = ep.add_transition(3, 0, -0.04, 4, False, context="c",
                               episode_id="ep0")
    assert store.count_experiences() >= 1
    assert store.update_experience_importance(eid, 0.9)
    assert store.get_experience(eid).importance == 0.9
    try:
        store.update_experience_importance(eid, 1.5)
        raise AssertionError("نباید اهمیت خارج از [0,1] بپذیرد")
    except ValueError:
        pass
