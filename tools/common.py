"""Общее для скриптов tools/: папка данных, процессы."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

DATA_ROOT = Path(r"D:\DocProgs\testdata")      # raw\, sets\, runs\ — вне репозитория (п. 1 docs/TEST_PLAN.md)


def add_data_root(ap) -> None:
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT, help=f"папка данных (по умолчанию {DATA_ROOT})")


def init_worker() -> None:
    """Процесс расчёта: один поток OpenCV и пониженный приоритет, чтобы за компьютером можно было работать."""
    cv2.setNumThreads(1)
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)      # BELOW_NORMAL
