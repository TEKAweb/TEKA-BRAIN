"""آزمون موتور تداعی: تقویت هبیایی، بازیابی با نشانهٔ ناقص، الگویابی، واپاشی."""

import pytest

from teka_brain.config import AssociationsConfig
from teka_brain.memory.associations import AssociationEngine
from teka_brain.memory.store import MemoryStore, Experience


@pytest.fixture
def eng(tmp_path):
    store = MemoryStore(db_path=tmp_path / "a.db")
    engine = AssociationEngine(store)
    yield engine
    store.close()


def _add_experiences(eng, n):
    ids = []
    for i in range(n):
        e = Experience(tag="ep", payload=f"experience-{i}")
        eid, _ = eng.store.store_experience(e)
        ids.append(eid)
    return ids


def test_co_occurrence_creates_window_edges(eng):
    ids = _add_experiences(eng, 5)
    n_edges = eng.associate_co_occurrence(ids)
    assert n_edges > 0
    # در پنجرهٔ ۳: هر تجربه با دو بعدی‌اش یال دارد
    assert eng.stats()["edges"] == n_edges


def test_hebbian_strengthen_bounded_at_one(eng):
    ids = _add_experiences(eng, 2)
    a, b = ids
    for _ in range(50):
        eng.strengthen(a, b)                      # w += eta*(1-w) سقف‌دار
    rows = eng.store.get_associations_from(a)
    assert rows[0]["weight"] < 1.0 and rows[0]["weight"] > 0.9
    assert rows[0]["support"] == 50


def test_weaken_and_decay(eng):
    ids = _add_experiences(eng, 2)
    a, b = ids
    eng.strengthen(a, b)
    eng.strengthen(a, b)
    w0 = eng.store.get_associations_from(a)[0]["weight"]
    eng.weaken(a, b)
    w1 = eng.store.get_associations_from(a)[0]["weight"]
    assert w1 < w0
    eng.decay_cycle()
    w2 = eng.store.get_associations_from(a)[0]["weight"]
    assert w2 < w1                                # کهنه‌شدن = واپاشی


def test_weak_associations_identified(eng):
    ids = _add_experiences(eng, 2)
    eng.store.bump_association(ids[0], ids[1], "co-occurrence", 0.01)  # تقریباً صفر
    weak = eng.weak_associations()
    assert len(weak) == 1 and weak[0]["weight"] < eng.cfg.min_weight


def test_prune_removes_weak_only(eng):
    ids = _add_experiences(eng, 3)
    eng.store.bump_association(ids[0], ids[1], "co-occurrence", 0.01)
    eng.strengthen(ids[1], ids[2], amount=0.8)
    removed = eng.prune()
    assert removed == 1
    remaining = eng.store.get_all_associations()
    assert all(a["weight"] > 0.02 for a in remaining)


def test_max_degree_enforcement(eng):
    ids = _add_experiences(eng, 10)
    hub = ids[0]
    for other in ids[1:]:
        eng.store.bump_association(hub, other, "co-occurrence", 0.9)
    eng.cfg = AssociationsConfig(max_degree=5)
    eng.enforce_max_degree()
    assert len(eng.store.get_associations_from(hub)) <= 5


def test_spreading_activation_retrieves_related(eng):
    """بازیابی با نشانهٔ ناقص: از بذر، همسایه‌ها انرژی می‌گیرند."""
    ids = _add_experiences(eng, 6)
    # زنجیره: 0-1, 1-2, 2-3 (نه 0-3 مستقیم)
    eng.strengthen(ids[0], ids[1], amount=0.9)
    eng.strengthen(ids[1], ids[2], amount=0.9)
    eng.strengthen(ids[2], ids[3], amount=0.9)
    results = eng.retrieve_with_cue([ids[0]], spread=3, k=10)
    found = {r[0] for r in results}
    assert ids[1] in found and ids[2] in found and ids[3] in found
    assert ids[4] not in found and ids[5] not in found
    # انرژی با فاصله واپاشی می‌شود
    energy = dict(results)
    assert energy[ids[1]] > energy[ids[2]] > energy[ids[3]]


def test_retrieve_from_state_key(eng):
    e = Experience(tag="ep", payload='{"state": 42}', state_key="ctx|s42")
    eid, _ = eng.store.store_experience(e)
    e2 = Experience(tag="ep", payload='{"state": 43}', state_key="ctx|s43")
    eid2, _ = eng.store.store_experience(e2)
    eng.strengthen(eid, eid2, amount=0.8)
    res = eng.retrieve_from_state_key("ctx|s42", spread=1)
    assert any(r[0] == eid2 for r in res)


def test_stimulus_response_edges(eng):
    ids = _add_experiences(eng, 1)
    eng.associate_stimulus_response("ctx|s10:wall-left", ids[0])
    res = eng.activate([("stim:ctx|s10:wall-left", 1.0)], spread=1)
    assert res and res[0][0] == ids[0]


def test_frequent_pairs_min_support(eng):
    ids = _add_experiences(eng, 2)
    for _ in range(5):
        eng.store.bump_association(ids[0], ids[1], "co-occurrence", 0.1)
    pats = eng.frequent_pairs(min_support=3)
    assert len(pats) == 1 and pats[0]["support"] == 5


def test_recurring_sequences_ngram(eng):
    eng.recurring_sequences([["u", "r", "u", "r", "u", "r"]], n=2, min_support=2)
    seqs = eng.recurring_sequences([["u", "r", "u", "r", "u", "r"]], n=2, min_support=2)
    assert (("u", "r"), 3) in seqs


def test_similarity_edges_and_cue(eng):
    ids = _add_experiences(eng, 4)
    eng.associate_similarity(ids[0], ids[1], 0.9)
    eng.associate_similarity(ids[1], ids[2], 0.9)
    res = eng.activate([(ids[0], 1.0)], spread=2)
    found = {r[0] for r in res}
    assert ids[1] in found
