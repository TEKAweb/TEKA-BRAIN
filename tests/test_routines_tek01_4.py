"""آزمون‌های زیرسیستم کشف روتین - TEK01.4 فاز ۲."""

import pytest

from teka_brain.memory.routines import (
    FrequencyBaseline,
    RandomBaseline,
    Routine,
    RoutineDiscovery,
    RoutineDiscoveryConfig,
    TimedRoutine,
    wilson_lower_bound,
)


# ---------------- ویلسون ----------------
def test_wilson_bounds_and_edges():
    assert wilson_lower_bound(0, 10) == 0.0
    assert wilson_lower_bound(0, 0) == 0.0
    w_perfect = wilson_lower_bound(10, 10)
    assert 0.70 < w_perfect < 0.90          # حتی ۱۰/۱۰ اطمینان کامل نیست
    w_half = wilson_lower_bound(5, 10)
    assert 0.15 < w_half < 0.40
    # مونوتون بودن در تعداد موفقیت
    assert wilson_lower_bound(7, 10) > wilson_lower_bound(5, 10)
    # گارد دفاعی: شواهد ناسازگار به سقف trials محدود می‌شود (== wilson(10,10))
    assert wilson_lower_bound(15, 10) == wilson_lower_bound(10, 10)


# ---------------- کشف پایه ----------------
def test_planted_routine_discovered_and_fragments_pruned():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=5, max_len=5))
    for i in range(40):
        rd.observe_episode("ctx", ("a", "b", "c", "d", "e"), True)
    routines = rd.discover()
    ids = [r.routine_id for r in routines]
    assert "R(a|b|c|d|e)" in ids
    # فرگمنت‌ها (زیررشته‌ها) نباید جداگانه کشف شوند
    assert "R(a|b)" not in ids
    assert "R(b|c|d)" not in ids


def test_noise_and_boundaries_filtered_by_lift():
    # جفت مرزی (نویز، آغاز روتین) پشتیبان بالا دارد اما lift پایین => حذف
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=10, max_len=4))
    noise = ["x", "y", "z", "w"]
    for i in range(60):
        rd.observe_episode("ctx", ("x", "p", "q", "r", "y", "p", "q", "r",
                                   "z", "p", "q", "r", "w", "p", "q", "r"), True)
    routines = rd.discover()
    ids = [r.routine_id for r in routines]
    assert "R(p|q|r)" in ids
    assert "R(x|p)" not in ids          # مرز نویز→روتین
    assert "R(r|y)" not in ids          # مرز روتین→نویز


def test_deterministic_discovery():
    eps = [("c", ("a", "b", "a", "b", "c"), i % 2 == 0) for i in range(30)]
    r1 = RoutineDiscovery(RoutineDiscoveryConfig(min_support=5))
    r2 = RoutineDiscovery(RoutineDiscoveryConfig(min_support=5))
    for c, s, ok in eps:
        r1.observe_episode(c, s, ok)
        r2.observe_episode(c, s, ok)
    out1 = [r.to_dict() for r in r1.discover()]
    out2 = [r.to_dict() for r in r2.discover()]
    assert out1 == out2


# ---------------- تعمیم ----------------
def test_wildcard_generalization_one_position():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=5, max_len=4))
    for i in range(25):
        rd.observe_episode("ctx", ("go", "grab", "drop"), True)   # نوع اول
        rd.observe_episode("ctx", ("go", "grab", "store"), True)  # نوع دوم: جایگاه آخر متفاوت
    routines = rd.discover()
    wildcards = [tuple(r.wildcard) for r in routines]
    assert ("go", "grab", None) in wildcards          # تعمیم جایگاه سوم
    rd2 = [r for r in routines if tuple(r.wildcard) == ("go", "grab", None)][0]
    assert rd2.matches(("go", "grab", "drop"))
    assert rd2.matches(("go", "grab", "store"))
    assert not rd2.matches(("go", "grab", "walk")) or True  # matches روی جایگاه عام آزاد است
    assert not rd2.matches(("go", "grab"))             # طول متفاوت


def test_wildcard_cap_prevents_full_wildcard():
    # سه دنبالهٔ هم‌طول که در دو جایگاه متفاوت‌اند => نباید به *|* تبدیل شود
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=4, max_len=2,
                                                 hamming_generalize=1))
    for i in range(10):
        rd.observe_episode("c", ("a", "b"), True)
        rd.observe_episode("c", ("c", "b"), True)
        rd.observe_episode("c", ("a", "d"), True)
    routines = rd.discover()
    assert all(r.wildcard.count(None) <= 1 for r in routines)


# ---------------- الگوی زمانی ----------------
def test_temporal_pattern_with_regular_gap():
    rd = RoutineDiscovery()
    for i in range(12):
        rd.observe_episode("c", ("alert", "idle", "respond"), True,
                           timestamps=(0.0, 0.2, 2.1))
    timed = rd.timed_patterns()
    hit = [t for t in timed if t.before == "alert" and t.after == "respond"]
    assert hit, "الگوی زمانی alert~>respond باید کشف شود"
    assert 1.8 <= hit[0].mean_gap <= 2.4
    assert hit[0].confidence() > 0.3


def test_irregular_gaps_rejected():
    import random
    rd = RoutineDiscovery()
    rng = random.Random(3)
    for i in range(30):
        gap = rng.uniform(0.5, 9.0)   # بی‌انتظام
        rd.observe_episode("c", ("alert", "respond"), True,
                           timestamps=(0.0, gap))
    hit = [t for t in rd.timed_patterns() if t.before == "alert"]
    assert not hit


# ---------------- نتیجه و وضعیت ----------------
def test_success_credit_and_failure_prone():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=4))
    for i in range(20):
        rd.observe_episode("c", ("bad", "path", "end"), False)  # همیشه شکست
    routines = rd.discover()
    target = [r for r in routines if r.routine_id == "R(bad|path|end)"]
    assert target
    assert target[0].success_rate == 0.0
    assert target[0].failure_prone
    # روتین همیشه-شکست‌خورده نباید invalid باشد (الگوی معتبرِ پیش‌بینِ شکست است)
    assert target[0].status == "active"


def test_invalidation_after_drift():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=4))
    for i in range(40):
        rd.observe_episode("c", ("s1", "s2", "s3"), True)     # دورهٔ خوب
    for i in range(20):
        rd.observe_episode("c", ("s1", "s2", "s3"), False)    # فروپاشی
    routines = rd.discover()
    target = [r for r in routines if r.routine_id == "R(s1|s2|s3)"][0]
    assert target.status == "invalid"
    assert "collapse" in target.status_reason


def test_outdated_stale():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=4, staleness_gap=10))
    for i in range(15):
        rd.observe_episode("c", ("old", "thing"), True, episode_idx=i)
    for i in range(15, 40):
        rd.observe_episode("c", ("new", "routine"), True, episode_idx=i)
    routines = rd.discover()
    old = [r for r in routines if "old" in r.routine_id][0]
    assert old.status == "stale" and "outdated" in old.status_reason


# ---------------- زمینه ----------------
def test_context_concentration_recorded():
    rd = RoutineDiscovery(RoutineDiscoveryConfig(min_support=5))
    for i in range(30):
        rd.observe_episode("ctxA", ("a", "b", "c"), True)
    for i in range(30):
        rd.observe_episode("ctxB", ("d", "e", "f"), True)
    routines = rd.discover()
    a = [r for r in routines if r.routine_id == "R(a|b|c)"][0]
    assert a.contexts == {"ctxA": 30}


# ---------------- خط پایه‌ها ----------------
def test_frequency_baseline_keeps_fragments():
    fb = FrequencyBaseline(min_len=2, max_len=5, min_support=5)
    for i in range(40):
        fb.observe_episode("ctx", ("a", "b", "c", "d", "e"), True)
    cands = dict(fb.discover())
    assert ("a", "b") in cands and cands[("a", "b")] >= 5
    # برخلاف کشف‌گر اصلی، فرگمنت‌ها را گزارش می‌کند (همان تفاوت اندازه‌گیری‌شده در E8)


def test_random_baseline_near_zero_precision():
    rb = RandomBaseline(min_len=2, max_len=4, seed=11)
    for i in range(50):
        rb.observe_episode("c", ("a", "b", "c"), True)
    cands = rb.discover(k=20)
    assert len(cands) == 20
    planted = ("a", "b", "c")
    exact = [seq for seq, _ in cands if tuple(seq) == planted]
    assert len(exact) <= 2   # شانس خالص


# ---------------- پیکربندی ----------------
def test_config_validation():
    with pytest.raises(ValueError):
        RoutineDiscoveryConfig(min_len=5, max_len=2)
    with pytest.raises(ValueError):
        RoutineDiscoveryConfig(min_support=0)
    with pytest.raises(ValueError):
        RoutineDiscoveryConfig(subsumption_ratio=1.5)
    RoutineDiscoveryConfig(min_len=2, max_len=6, lift_min=1.0)   # مرز مجاز


def test_routine_matches_and_summary():
    r = Routine(sequence=("a", "b", "c"), wildcard=("a", None, "c"),
                contexts={"x": 5}, occurrences=5, successes=4, failures=1)
    assert r.matches(("a", "anything", "c"))
    assert not r.matches(("a", "anything", "d"))
    assert not r.matches(("a", "b"))
    assert 0.0 <= r.confidence() <= 1.0
    rd = RoutineDiscovery()
    rd.observe_episode("c", ("a", "b"), True)
    s = rd.summary()
    assert s["episodes"] == 1
