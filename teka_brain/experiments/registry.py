"""رجیستری آزمایش‌های TEK01 - نقطهٔ واحد اجرا از CLI و مستندات."""

from __future__ import annotations

from typing import Any, Callable, Dict


def _run_tek01_2() -> bool:
    from teka_brain.experiments.tek01_2_first_learning.run import main as m
    return m() == 0


def _run_memory() -> bool:
    from teka_brain.experiments.tek01_3_memory.run import run_experiment
    return run_experiment()


def _run_replay() -> bool:
    from teka_brain.experiments.tek01_3_replay.run import run_experiment
    return run_experiment()


def _run_forgetting() -> bool:
    from teka_brain.experiments.tek01_3_forgetting.run import run_experiment
    return run_experiment()


def _run_hybrid() -> bool:
    from teka_brain.experiments.tek01_3_hybrid.run import run_experiment
    return run_experiment()


def _run_resources() -> bool:
    from teka_brain.experiments.tek01_3_resources.run import run_experiment
    return run_experiment()


def _run_tek01_4_routines() -> bool:
    from teka_brain.experiments.tek01_4_routines.run import run_experiment
    return run_experiment()


def _run_tek01_4_active_list() -> bool:
    from teka_brain.experiments.tek01_4_active_list.run import run_experiment
    return run_experiment()


def _run_tek01_4_transfer() -> bool:
    from teka_brain.experiments.tek01_4_transfer.run import run_experiment
    return run_experiment()


def _run_tek01_4_evaluation() -> bool:
    from teka_brain.experiments.tek01_4_evaluation.run import run_experiment
    return run_experiment()


def _run_tek01_4_resources() -> bool:
    from teka_brain.experiments.tek01_4_resources.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_structural() -> bool:
    from teka_brain.experiments.tek01_4_1_structural.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_routines() -> bool:
    from teka_brain.experiments.tek01_4_1_routines.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_selection() -> bool:
    from teka_brain.experiments.tek01_4_1_selection.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_adaptive() -> bool:
    from teka_brain.experiments.tek01_4_1_adaptive.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_planning() -> bool:
    from teka_brain.experiments.tek01_4_1_planning.run import run_experiment
    return run_experiment()


def _run_tek01_4_1_resources() -> bool:
    from teka_brain.experiments.tek01_4_1_resources.run import run_experiment
    return run_experiment()


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "tek01_2_first_learning": {
        "description": "نخستین یادگیری واقعی: Q-learning/Q(λ) در برابر خط پایه تصادفی",
        "run": _run_tek01_2,
    },
    "tek01_3_memory": {
        "description": "حافظه: E1 پایداری، E2 تداعی، E3 نشانهٔ ناقص، E4 تثبیت",
        "run": _run_memory,
    },
    "tek01_3_replay": {
        "description": "E5: بازپخش اولویت‌دار در برابر بدون بازپخش (محیط تصادفی)",
        "run": _run_replay,
    },
    "tek01_3_forgetting": {
        "description": "E6: فراموشی سازگار در برابر فراموشی ثابت",
        "run": _run_forgetting,
    },
    "tek01_3_hybrid": {
        "description": "E7: هستهٔ آفلاین در برابر عملکرد پیوندی + دروازهٔ دانش بیرونی",
        "run": _run_hybrid,
    },
    "tek01_3_resources": {
        "description": "اندازه‌گیری RAM اوج و CPU روی بار کاری استاندارد",
        "run": _run_resources,
    },
    "tek01_4_routines": {
        "description": "E8: کشف روتین چندمرحله‌ای در برابر خط پایهٔ فراوانی و تصادفی",
        "run": _run_tek01_4_routines,
    },
    "tek01_4_active_list": {
        "description": "E9: هم‌ارزی عددی و کارایی Q(λ) فهرست-فعال در برابر مرجع",
        "run": _run_tek01_4_active_list,
    },
    "tek01_4_transfer": {
        "description": "E10: انتقال یادگیری به محیط مرتبط - چهار بازو با بودجهٔ یکسان",
        "run": _run_tek01_4_transfer,
    },
    "tek01_4_evaluation": {
        "description": "E11: ارزیابی شناختی هفت‌مؤلفه (تعمیم/انطباق/تصحیح/نگهداشت/کالیبراسیون/انتقال/مقاومت)",
        "run": _run_tek01_4_evaluation,
    },
    "tek01_4_resources": {
        "description": "اندازه‌گیری RAM اوج و CPU روی بار کاری قابلیت‌های تازه",
        "run": _run_tek01_4_resources,
    },
    "tek01_4_1_structural": {
        "description": "E12: تعمیم ساختاری (ویژگی/شباهت) در برابر انتقال جدولی - صفر-شات/کم-شات/تنظیم‌مجدد جدا",
        "run": _run_tek01_4_1_structural,
    },
    "tek01_4_1_routines": {
        "description": "E13: عملکرد بدون‌روتین در برابر روتین‌فعال با بودجهٔ برابر",
        "run": _run_tek01_4_1_routines,
    },
    "tek01_4_1_selection": {
        "description": "E14: انتخاب فراوانی‌محور در برابر اطمینان‌محور با روتینِ فریبنده",
        "run": _run_tek01_4_1_selection,
    },
    "tek01_4_1_adaptive": {
        "description": "E15: مدیریت ایستا در برابر تطبیقی در شیفت توزیع",
        "run": _run_tek01_4_1_adaptive,
    },
    "tek01_4_1_planning": {
        "description": "E16: برنامه‌ریزی معمولی در برابر کمک‌حافظه‌ای",
        "run": _run_tek01_4_1_planning,
    },
    "tek01_4_1_resources": {
        "description": "سنجش منابع بار ترکیبی قابلیت‌های TEK01.4.1",
        "run": _run_tek01_4_1_resources,
    },
}
