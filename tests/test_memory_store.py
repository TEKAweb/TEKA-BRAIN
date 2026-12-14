"""آزمون فروشگاه حافظه SQLite: ثبت، بازیابی زمینه‌ای، فراموشی."""

from teka_brain.memory.store import MemoryStore


def test_store_and_recall(tmp_path):
    ms = MemoryStore(db_path=tmp_path / "mem.db")
    id1 = ms.store("tek01_2", '{"episode": 1, "return": -3.2}')
    id2 = ms.store("tek01_2", '{"episode": 2, "return": -1.1}')
    ms.store("other", '{"x": 1}')

    got = ms.recall_by_tag("tek01_2")
    assert [e.id for e in got] == [id2, id1]  # جدیدترین اول
    assert ms.count() == 3
    ms.close()


def test_forgetting_keeps_latest(tmp_path):
    ms = MemoryStore(db_path=tmp_path / "mem.db")
    for i in range(10):
        ms.store("tag", f'{{"i": {i}}}')
    removed = ms.forget_below_relevance("tag", keep_latest=3)
    assert removed == 7
    assert ms.recall_by_tag("tag", limit=100) and len(ms.recall_by_tag("tag", limit=100)) == 3
    ms.close()
