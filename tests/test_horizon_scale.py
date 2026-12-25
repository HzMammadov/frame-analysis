"""Критерий достоверности горизонта на двух разрешениях (п. 5.2): окна заданы углом, а не пикселями."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from framenorm.core.geometry import camera_matrix, homography
from framenorm.core.horizon import corrections_from_horizon, detect_horizon, to_gray
from framenorm.core.warp import normalize_frame
from framenorm.synth.scene import render_scene

BIAS_DEG = 0.3                   # смещение AHRS из примера 7: ≈ 5 px при f = 1000 px
BAND_PX = 25.0                   # Δ_z при f = 1000 px
SIZES = [(640, 360, 20), (1920, 1080, 10)]


def _normalized(width, height, fog, n):
    """Кадр n, нормализованный с ошибкой ±0.3° по обоим углам. Качка, волны и облака у кадров разные."""
    K = camera_matrix(width, height)
    rng = np.random.default_rng(n)
    phi, theta = np.radians([rng.uniform(-8, 8), rng.uniform(-3, 3)])
    e_phi, e_theta = np.radians([BIAS_DEG * (-1) ** n, BIAS_DEG * (-1) ** (n // 2)])
    img = render_scene(width, height, K, phi, theta, fog=fog, seed=7 + n % 5, noise_seed=n, wave_gain=1 + 2 * (n % 2),
                       wave_t=1.7 * n, supersample=2 if width < 1000 else 1)
    norm, mask = normalize_frame(img, homography(phi + e_phi, theta + e_theta, K))
    return K, to_gray(norm), mask, np.array([-e_phi, -e_theta])


def _detect(size, fog, whole_frame=False):
    """[(результат, ошибка поправок в градусах)] по кадрам."""
    width, height, count = size

    def one(n):
        K, gray, mask, truth = _normalized(width, height, fog, n)
        half = BAND_PX * K[1, 1] / 1000.0
        out = []
        for band in [(K[1, 2] - half, K[1, 2] + half)] + ([None] if whole_frame else []):
            hz = detect_horizon(gray, K, band, mask)
            out.append((hz, np.degrees(np.array(corrections_from_horizon(hz, K[1, 2], 0.0, K[1, 1])) - truth)))
        return out

    with ThreadPoolExecutor(4) as pool:
        return [r for rs in pool.map(one, range(count)) for r in rs]


@pytest.mark.parametrize("size", SIZES, ids=["640x360", "1920x1080"])
def test_hidden_horizon_is_never_accepted(size):
    """Дымка 1.5 закрывает горизонт полностью: ни в стробе, ни по всему кадру линия не принимается."""
    assert not [hz.sharpness for hz, _ in _detect(size, 1.5, whole_frame=True) if hz.valid]


@pytest.mark.parametrize("size", SIZES, ids=["640x360", "1920x1080"])
def test_weakened_horizon_is_accepted(size):
    """Дымка 1.0 ослабляет горизонт, кадр построен со смещением AHRS 0.3°: приём не реже 90 %."""
    found = _detect(size, 1.0)
    good = [err for hz, err in found if hz.valid]
    assert len(good) >= 0.9 * len(found), sorted({hz.reason for hz, _ in found if not hz.valid})
    assert np.abs(good).max() < 0.15
