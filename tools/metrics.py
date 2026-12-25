"""Метрики прогона, п. 6 docs/TEST_PLAN.md. Чистые функции: числа на входе, числа на выходе.

Углы — в градусах, строки и смещения — в пикселях кадра. Пары — (крен, дифферент).
"""
from __future__ import annotations

import cv2
import numpy as np

from framenorm.core.ecc import corrections_from_ecc, ecc_euclidean
from framenorm.core.geometry import apply_h, homography
from framenorm.core.horizon import detect_horizon, to_gray

RESIDUAL_BAND_DEG = 3.0      # полоса поиска горизонта при измерении остатка: ±(Δ_z + 3°), одна для всех режимов
STABILITY_WIDTH = 480        # ширина уменьшенного кадра для межкадрового ECC


def _round(x, digits: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def rms(x) -> float | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return _round(np.sqrt((x ** 2).mean())) if x.size else None


def largest(x) -> float | None:
    x = np.abs(np.asarray(x, float))
    return _round(np.nanmax(x)) if np.isfinite(x).any() else None


def mean_std(x) -> tuple[float | None, float | None]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (_round(x.mean()), _round(x.std())) if x.size else (None, None)


def corner_error_px(K, R_bc, size, used_deg, true_deg) -> np.ndarray:
    """Наибольшее по углам кадра смещение пикселя из-за ошибки углов: |H(использ.)·p − H(ист.)·p|, для каждого кадра."""
    w, h = size
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    out = np.full(len(used_deg), np.nan)
    for k, (used, true) in enumerate(zip(np.radians(used_deg), np.radians(true_deg))):
        if np.isfinite(used).all():
            d = apply_h(homography(*used, K, R_bc), corners) - apply_h(homography(*true, K, R_bc), corners)
            out[k] = np.hypot(*d.T).max()
    return out


def convergence_time(t, bias, true_bias, jump_s: float, jump: float, share: float = 0.1, settle_s: float = 3.0) -> float | None:
    """Через сколько секунд после скачка смещения b̂ впервые отличается от нового уровня не больше чем на share·|jump|.

    Новый уровень — среднее b̂ − b за последние settle_s секунд записи: детектор горизонта смещён на сотые
    доли градуса, и сходится b̂ к истинному смещению с этой добавкой.
    """
    t, e = np.asarray(t, float), np.asarray(bias, float) - np.asarray(true_bias, float)
    e = e - np.nanmean(e[t >= t[-1] - settle_s])
    after = (t >= jump_s) & (np.abs(e) <= share * abs(jump))
    return _round(t[after][0] - jump_s, 3) if after.any() else None


def residual_horizon(image, mask, K, v0: float, params, delta_z: float) -> tuple[float, float]:
    """Остаток горизонта на нормализованном кадре: (v_ü − v₀, px; γ_ü, градусы); NaN, если горизонт не принят."""
    band = delta_z + K[1, 1] * np.tan(np.radians(RESIDUAL_BAND_DEG))
    hz = detect_horizon(to_gray(image), K, (v0 - band, v0 + band), mask, params)
    return (hz.v_center - v0, float(np.degrees(hz.gamma))) if hz.valid else (np.nan, np.nan)


def horizon_gt_error(H, v0: float, K, width: int, v_gt: float, gamma_gt_deg: float) -> tuple[float, float, float]:
    """Где нормализация помещает горизонт в исходном кадре и где он размечен: разность строк, px.

    Прообраз строки v₀ — прямая. Возвращает отклонения в столбцах c_x, 0 и ширина − 1.
    """
    a, b = apply_h(np.linalg.inv(H), [(0.0, v0), (width - 1.0, v0)])
    slope = (b[1] - a[1]) / (b[0] - a[0])
    return tuple(float(a[1] + slope * (u - a[0]) - (v_gt + np.tan(np.radians(gamma_gt_deg)) * (u - K[0, 2])))
                 for u in (K[0, 2], 0.0, width - 1.0))


class Stability:
    """Остаточное движение между соседними кадрами: поворот (градусы) и вертикальный сдвиг (px полного кадра).

    ECC в евклидовом классе на уменьшенных кадрах. Пропущенный кадр (failed) рвёт цепочку.
    """

    def __init__(self, K, width: int):
        self.scale = min(1.0, STABILITY_WIDTH / width)
        self.K = np.diag([self.scale, self.scale, 1.0]) @ K
        self._prev = None
        self.values: list[tuple[float, float]] = []

    def add(self, image, mask=None) -> None:
        if image is None:
            self._prev = None
            self.values.append((np.nan, np.nan))
            return
        small = cv2.resize(to_gray(image), None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        m = (np.full(small.shape, 255, np.uint8) if mask is None
             else cv2.resize(mask, small.shape[::-1], interpolation=cv2.INTER_NEAREST))
        value = (np.nan, np.nan)
        if self._prev is not None:
            e = ecc_euclidean(self._prev[0], small, cv2.bitwise_and(self._prev[1], m), (0.25, 0.5, 1.0), 50, 1e-5, 4)
            if e.ok and e.cc > 0.5:
                _, _, gamma, t_v = corrections_from_ecc(e.warp, self.K)
                value = (float(np.degrees(gamma)), t_v / self.scale)
        self.values.append(value)
        self._prev = (small, m)


__all__ = ["Stability", "convergence_time", "corner_error_px", "horizon_gt_error", "largest", "mean_std",
           "residual_horizon", "rms"]
