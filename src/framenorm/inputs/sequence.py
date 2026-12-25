"""Потоковая обработка последовательности: источник кадров → оценщик углов → вывод."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ..core.distortion import UndistortMaps, undistort
from .estimator import AhrsEstimator, FrameResult, ImageEstimator
from .frames import FrameSource, FrameSourceError
from .report import SequenceWriter


def process_sequence(source: FrameSource, make_estimator: Callable[[tuple[int, int]], AhrsEstimator | ImageEstimator],
                     writer: SequenceWriter, maps: Callable[[tuple[int, int]], UndistortMaps] | None = None,
                     progress: Callable[[FrameResult, float], None] | None = None) -> tuple[object, float]:
    """Обрабатывает кадры по одному. Возвращает оценщик и среднее время на кадр без чтения и записи, с.

    make_estimator и maps получают размер кадра (ширина, высота): он известен только после первого кадра.
    """
    estimator, size, table = None, None, None
    spent, n = 0.0, 0
    for frame in source:
        h, w = frame.image.shape[:2]
        if size is None:
            size = (w, h)
            table = maps(size) if maps else None
            estimator = make_estimator(size)
        elif size != (w, h):
            raise FrameSourceError(f"кадр {frame.name}: размер {w}x{h}, а у первого кадра {size[0]}x{size[1]}")
        t0 = time.perf_counter()
        if table is not None:
            frame.image = undistort(frame.image, table)
        result = estimator.process(frame)
        spent += time.perf_counter() - t0
        n += 1
        writer.add(result, size)
        if progress:
            progress(result, spent / n)
    if estimator is None:
        raise FrameSourceError("в источнике нет ни одного кадра")
    return estimator, spent / n


def frame_rate(times: np.ndarray) -> float | None:
    """Частота кадров по меткам времени (медиана интервала)."""
    return float(1.0 / np.median(np.diff(times))) if len(times) > 1 else None
