"""رابط خط فرمان TEK01.3 - مشاهده‌پذیری سبک (فاز ۸).

هیچ منطق شناختی در این فایل نیست؛ CLI فقط از store و زیرسیستم‌ها می‌خواند
(جداسازی کامل هسته/رابط). اجرا:  python -m teka_brain.cli <فرمان>

فرمان‌ها:
  status        وضعیت کلی سیستم (نسخه، شمارش جدول‌ها، یکپارچگی)
  memory-stats  آمار تفصیلی چهار حافظه
  experiences   آخرین تجربه‌های اپیزودیک
  knowledge     واقعیت‌های معنایی (+ تناقض‌ها)
  associations  یال‌های تداعی برتر / ضعیف
  skills        مهارت‌های رویه‌ای و نسخه‌ها
  goals         اهداف فعال
  decisions     ردهای توضیح تصمیم اخیر
  events        رویدادهای ساخت‌یافتهٔ اخیر
  experiments   فهرست آزمایش‌های قابل اجرا
  report        گزارش متنی خلاصه از وضعیت شناختی
  backup        پشتیبان‌گیری zندهٔ پایگاه‌داده
  restore       بازیابی از فایل پشتیبان
  integrity     آزمون یکپارچگی SQLite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from teka_brain import GENERATION, PROJECT, RELEASE, __version__
from teka_brain.memory.store import MemoryStore

DEFAULT_DB = "data/brain.db"


def _fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ---------------------------------------------------------------- فرمان‌ها

def cmd_status(store: MemoryStore, args) -> int:
    s = store.stats()
    print(f"{PROJECT} {RELEASE} (پکیج {__version__}، نسل {GENERATION})")
    print(f"پایگاه‌داده: {store.db_path} ({s['db_bytes']:,} بایت، طرح‌واره v{s['schema_version']})")
    for table, n in s["counts"].items():
        print(f"  {table:<20} {n:>8}")
    if store.recovery_performed:
        print(f"  [!] بازیابی از فایل خراب: کمانچه در {store.recovery_performed}")
    return 0


def cmd_memory_stats(store: MemoryStore, args) -> int:
    from teka_brain.memory.semantic import SemanticMemory
    from teka_brain.memory.episodic import EpisodicMemory

    epi = EpisodicMemory(store)
    sem = SemanticMemory(store)
    s = store.stats()
    print("== حافظهٔ اپیزودیک ==")
    print(json.dumps(epi.stats(), ensure_ascii=False, indent=2))
    print("== حافظهٔ معنایی ==")
    print(json.dumps(sem.stats(), ensure_ascii=False, indent=2))
    print(f"کمانچه (بازیابی‌پذیر): {s['archived']}")
    return 0


def cmd_experiences(store: MemoryStore, args) -> int:
    rows = store.query_experiences(limit=args.limit, include_archived=args.all)
    for e in rows:
        print(f"[{e.id[:8]}] {_fmt_ts(e.created_at)} | {e.tag} | s={e.state_key} "
              f"a={e.action} r={e.reward} | imp={e.importance:.2f} acc={e.access_count} "
              f"occ={e.occurrences} {'ARCHIVED' if e.archived else ''}")


def cmd_knowledge(store: MemoryStore, args) -> int:
    from teka_brain.memory.semantic import SemanticMemory

    sem = SemanticMemory(store)
    facts = sem.query(subject=args.subject, predicate=args.predicate,
                      include_superseded=args.all, limit=args.limit)
    for f in facts:
        sup = " (منسوخ)" if f.get("superseded_by") else ""
        print(f"[{f['id'][:8]}] {f['subject']} --{f['predicate']}--> {f['object']} "
              f"| conf={f['confidence']:.2f} | evidence={f['evidence_count']} "
              f"| {f['validation_status']}{sup} | منشأ: {f['origin']}")
    contras = sem.detect_contradictions()
    if contras:
        print(f"\n== {len(contras)} گروه تناقض باز ==")
        for c in contras[:10]:
            claims = ", ".join(f"{x['object']}(conf={x['confidence']:.2f})" for x in c["claims"])
            print(f"  {c['subject']} --{c['predicate']}--> {claims}")


def cmd_associations(store: MemoryStore, args) -> int:
    from teka_brain.memory.associations import AssociationEngine

    eng = AssociationEngine(store)
    edges = eng.store.get_all_associations(limit=args.limit)
    for a in edges:
        print(f"{a['src_id'][:12]} -> {a['dst_id'][:12]} [{a['kind']}] "
              f"w={a['weight']:.3f} support={a['support']}")
    weak = eng.weak_associations(limit=10)
    if weak:
        print(f"\n{len(weak)} تداعی ضعیف/غیرقابل‌اعتماد (نمونه):")
        for a in weak[:5]:
            print(f"  {a['src_id'][:12]} -> {a['dst_id'][:12]} w={a['weight']:.3f}")
    st = eng.stats()
    print(f"\nمجموع یال‌ها: {st['edges']} | میانگین وزن: {st['mean_weight']:.3f}")


def cmd_skills(store: MemoryStore, args) -> int:
    rows = store.conn.execute("SELECT DISTINCT name FROM skill").fetchall()
    if not rows:
        print("مهارتی ثبت نشده است.")
        return 0
    for (name,) in rows:
        hist = store.skill_history(name)
        cur = store.load_skill(name)
        print(f"== {name} ==")
        for h in hist:
            mark = " *فعال*" if cur and h["version"] == cur["version"] else ""
            print(f"  v{h['version']} | benchmark={h['benchmark']} | "
                  f"{_fmt_ts(h['created_at'])}{mark}")


def cmd_goals(store: MemoryStore, args) -> int:
    from teka_brain.core.goals import GoalManager

    gm = GoalManager(store)
    for g in store.get_goals():
        print(f"[{g['id'][:8]}] {g['title']} | status={g['status']} "
              f"progress={g['progress']:.2f} priority={g['priority']:.2f} "
              f"auth={g['authorization']}")


def cmd_decisions(store: MemoryStore, args) -> int:
    from teka_brain.core.explain import Explainer

    ex = Explainer(store)
    for d in ex.recent(limit=args.limit):
        print(f"[{d['id'][:8]}] {_fmt_ts(d['ts'])} | {d['context']} | {d['strategy']} "
              f"conf={d['confidence']:.2f} | انتظار={d['expected']} واقعی={d['actual'] or '-'}")


def cmd_events(store: MemoryStore, args) -> int:
    rows = store.get_events(limit=args.limit, channel=args.channel)
    for e in rows:
        print(f"{_fmt_ts(e['ts'])} | {e['level']:<5} | {e['channel']} | {e['event_type']} "
              f"| {json.dumps(e['data'], ensure_ascii=False)[:100]}")


def cmd_experiments(store: MemoryStore, args) -> int:
    from teka_brain.experiments.registry import EXPERIMENTS

    if args.name:
        ok = EXPERIMENTS[args.name]["run"]()
        print(f"آزمایش {args.name}: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    print("آزمایش‌های ثبت‌شده:")
    for name, meta in EXPERIMENTS.items():
        print(f"  {name:<28} {meta['description']}")
    return 0


def cmd_report(store: MemoryStore, args) -> int:
    s = store.stats()
    from teka_brain.memory.semantic import SemanticMemory

    sem = SemanticMemory(store)
    print("== گزارش خلاصهٔ وضعیت شناختی ==")
    print(f"تجربه‌های فعال: {s['counts'].get('experience', 0) - s['archived']} "
          f"(کمانچه: {s['archived']})")
    print(f"واقعیت‌های معنایی: {sem.stats()}")
    print(f"تداعی‌ها: {s['counts'].get('association', 0)}")
    print(f"مهارت‌ها: {s['counts'].get('skill', 0)} نسخه")
    print(f"اهداف: {s['counts'].get('goal', 0)}")
    print(f"رویدادهای ثبت‌شده: {s['counts'].get('event_log', 0)}")


def cmd_backup(store: MemoryStore, args) -> int:
    dst = store.backup_to(args.out)
    print(f"پشتیبان در {dst} ذخیره شد ({dst.stat().st_size:,} بایت)")
    return 0


def cmd_restore(store: MemoryStore, args) -> int:
    src = Path(args.path)
    if not src.exists():
        print(f"فایل پشتیبان یافت نشد: {src}")
        return 1
    store.restore_from(src)      # اتصال بسته، فایل جایگزین، اتصال باز می‌شود
    print(f"بازیابی انجام شد: {src} -> {store.db_path} (یکپارچگی تأیید شد)")
    return 0


def cmd_integrity(store: MemoryStore, args) -> int:
    res = store.integrity_check()
    print(f"نتیجهٔ PRAGMA integrity_check: {res}")
    return 0 if res == "ok" else 1


def cmd_routines(store: MemoryStore, args) -> int:
    """بازرسی رجیستری روتین (TEK01.4.1) - بدون منطق شناختی، فقط خواندن."""
    from teka_brain.memory.routine_registry import RoutineRegistry
    reg = RoutineRegistry(store)
    recs = reg.all(status=args.status)
    if not recs:
        print("هیچ روتینی در رجیستری نیست.")
        return 0
    st = reg.stats()
    print(f"روتین‌ها: {st['total']} | بر اساس وضعیت: {st['by_status']} | "
          f"نتایج اعتبارسنجی‌شده: {st['validated_outcomes']} | "
          f"اطمینان بالا: {st['high_confidence']}")
    for r in recs[:args.limit]:
        d = r.to_dict()
        print(f"  {d['routine_id']:<28} v{d['version']} [{d['status']}] "
              f"occ={d['occurrences']} rate={d['success_rate']:.2f} "
              f"conf={d['confidence']:.2f} deps={d['dependencies']}")
    return 0


def cmd_metacog(store: MemoryStore, args) -> int:
    """گزارش فراشنویت گسترش‌یافته (TEK01.4.1) - همهٔ کمیت‌ها آماری."""
    from teka_brain.memory.metacog_v2 import ExtendedMetacognition
    m = ExtendedMetacognition(store)
    rep = m.extended_report()
    cal = rep["calibration"]
    print("فراشنویت گسترش‌یافته (همهٔ کمیت‌ها آماری، نه احساس):")
    print(f"  پیش‌بینی‌ها: {rep['history']['n']} | موفقیت: {rep['history']['successes']} "
          f"| Brier: {cal['brier_score'] if cal['brier_score'] is not None else '—'}")
    print(f"  شکست بازیابی: {rep['retrieval_failure_rate']:.2%}")
    print(f"  شکست روتین: {rep['routine_failures']['by_reason'] or '—'}")
    for strat, s in (rep["strategy_effectiveness"] or {}).items():
        print(f"  راهبرد {strat:<10} n={s['n']} نرخ={s['success_rate']:.2f}")
    print(f"  بهترین راهبرد: {rep['best_strategy'] or '—'}")
    lp = rep["learning_progress"]
    print(f"  پیشرفت یادگیری: {lp['trend']} (Δ={lp.get('delta', 0):.3f})")
    print(f"  امتناع = سیاستِ شواهدمحور، نه احساس: "
          f"{rep['abstention_is_policy_not_feeling']}")
    return 0


def cmd_plan(store: MemoryStore, args) -> int:
    """نمایش‌نامهٔ برنامه‌ریزی روی محیط آزمایشی - خروجی شفاف با شواهد."""
    from teka_brain.config import GridWorldConfig
    from teka_brain.core.planning import LightweightPlanner
    from teka_brain.learning.rl.agents import QLearningAgent
    from teka_brain.learning.rl.gridworld import GridWorld
    from teka_brain.memory.routine_registry import RoutineRegistry, RoutineSelector
    env = GridWorld(GridWorldConfig(wall_layout=args.layout), seed=args.seed)
    agent = QLearningAgent(env.n_states, 4, seed=args.seed)
    reg = RoutineRegistry(store)
    planner = LightweightPlanner(registry=reg,
                                 selector=RoutineSelector(min_outcomes=2,
                                                          min_score=0.15))
    s = env.reset()
    plan = planner.generate(env, agent, s, f"gridworld:{args.layout}")
    d = plan.to_dict()
    print(json.dumps(d, ensure_ascii=False, indent=1))
    print("زیرهدف‌ها:")
    for sg in plan.subgoals:
        print(f"  {sg.id}: {sg.description} (پیشرفت {sg.progress:.2f})")
    return 0


# ---------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="teka_brain.cli",
                                description="مشاهده‌پذیری TEK01.3 - بدون منطق شناختی")
    p.add_argument("--db", default=DEFAULT_DB, help="مسیر پایگاه‌دادهٔ حافظه")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        sp = sub.add_parser(name, **kw)
        sp.set_defaults(fn=fn)
        return sp

    add("status", cmd_status, help="وضعیت کلی")
    add("memory-stats", cmd_memory_stats, help="آمار حافظه‌ها")
    sp = add("experiences", cmd_experiences, help="تجربه‌های اخیر")
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--all", action="store_true", help="شامل کمانچه‌شده‌ها")
    sp = add("knowledge", cmd_knowledge, help="واقعیت‌های معنایی")
    sp.add_argument("--subject"); sp.add_argument("--predicate")
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--all", action="store_true")
    sp = add("associations", cmd_associations, help="گراف تداعی")
    sp.add_argument("--limit", type=int, default=20)
    add("skills", cmd_skills, help="مهارت‌های رویه‌ای")
    add("goals", cmd_goals, help="اهداف")
    sp = add("routines", cmd_routines, help="رجیستری روتین (TEK01.4.1)")
    sp.add_argument("--status", default=None,
                    choices=[None, "active", "stale", "invalid", "conflict"])
    sp.add_argument("--limit", type=int, default=20)
    add("metacog", cmd_metacog, help="گزارش فراشنویت گسترش‌یافته")
    sp = add("plan", cmd_plan, help="نمایش‌نامهٔ برنامه‌ریزی با شواهد")
    sp.add_argument("--layout", default="classic")
    sp.add_argument("--seed", type=int, default=20260314)
    sp = add("decisions", cmd_decisions, help="ردهای تصمیم")
    sp.add_argument("--limit", type=int, default=10)
    sp = add("events", cmd_events, help="رویدادهای ساخت‌یافته")
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--channel", default=None)
    sp = add("experiments", cmd_experiments, help="آزمایش‌ها")
    sp.add_argument("--name", default=None, help="اجرای یک آزمایش مشخص")
    add("report", cmd_report, help="گزارش خلاصه")
    sp = add("backup", cmd_backup, help="پشتیبان‌گیری")
    sp.add_argument("--out", default=f"backups/brain-{int(time.time())}.db")
    sp = add("restore", cmd_restore, help="بازیابی")
    sp.add_argument("--path", required=True)
    add("integrity", cmd_integrity, help="آزمون یکپارچگی")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    store = MemoryStore(db_path=args.db)
    try:
        return args.fn(store, args) or 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
