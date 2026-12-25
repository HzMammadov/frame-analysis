"""Устранение дисторсии объектива: допущение F5 (Д5 в MD), модель Брауна, п. 1.3."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class UndistortMaps:
    """Таблицы пересчёта пикселей. Для одной камеры считаются один раз."""
    map_u: np.ndarray
    map_v: np.ndarray
    mask: np.ndarray      # достоверные пиксели кадра после устранения дисторсии, 255/0


def undistort_maps(K: np.ndarray, dist, size: tuple[int, int]) -> UndistortMaps:
    """П. 1.3. dist — коэффициенты OpenCV (k1, k2, p1, p2[, k3 …]), size — (ширина, высота).

    Матрица K у исправленного кадра та же, поэтому дальше геометрия не меняется.
    """
    w, h = size
    mu, mv = cv2.initUndistortRectifyMap(K, np.asarray(dist, float), None, K, (w, h), cv2.CV_32FC1)
    ok = (mu >= 0) & (mu <= w - 1) & (mv >= 0) & (mv <= h - 1)
    return UndistortMaps(mu, mv, ok.astype(np.uint8) * 255)


def undistort(img: np.ndarray, maps: UndistortMaps) -> np.ndarray:
    """П. 1.3. Кадр без дисторсии; пиксели вне исходного кадра чёрные (см. maps.mask)."""
    return cv2.remap(img, maps.map_u, maps.map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
