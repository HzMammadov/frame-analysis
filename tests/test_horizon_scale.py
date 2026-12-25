"""Критерий достоверности горизонта на двух разрешениях (п. 5.2): окна заданы углом, а не пикселями."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from framenorm.core.geometry import camera_matrix, homography
from framenorm.core.horizon import HorizonParams, corrections_from_horizon, detect_horizon, to_gray
from framenorm.core.warp import normalize_frame
from framenorm.synth.scene import render_scene

BIAS_DEG = 0.3                   # смещение AHRS из примера 7: ≈ 5 px при f = 1000 px
BAND_PX = 25.0                   # Δ_z при f = 1000 px
SIZES = [(640, 360, 20), (1920, 1080, 10)]


def _frame(width, height, fog, n, supersample=None):
    """Кадр n и истинные углы. Качка, волны и облака у кадров разные."""
    K = camera_matrix(width, height)
    rng = np.random.default_rng(n)
    phi, theta = np.radians([rng.uniform(-8, 8), rng.uniform(-3, 3)])
    img = render_scene(width, height, K, phi, theta, fog=fog, seed=7 + n % 5, noise_seed=n, wave_gain=1 + 2 * (n % 2),
                       wave_t=1.7 * n, supersample=supersample or (2 if width < 1000 else 1))
    return K, img, phi, theta


def _normalized(width, height, fog, n):
    """Кадр n, нормализованный с ошибкой ±0.3° по обоим углам."""
    K, img, phi, theta = _frame(width, height, fog, n)
    e_phi, e_theta = np.radians([BIAS_DEG * (-1) ** n, BIAS_DEG * (-1) ** (n // 2)])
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


def test_whole_frame_search_ignores_black_border():
    """Поиск по всему кадру на нормализованном кадре: край кадра не отбирает точки у горизонта.

    При отступе от края 4 px размытие и Собель выносили перепад на границе за отступ, и линия
    уходила на край кадра на 4 кадрах из 16. Порог доли точек снижен: проверяется не он, а место линии.
    """
    def one(n):
        K, gray, mask, truth = _normalized(1920, 1080, 1.0, n)
        hz = detect_horizon(gray, K, None, mask, HorizonParams(min_inlier_ratio_full=0.4))
        return hz, np.degrees(np.array(corrections_from_horizon(hz, K[1, 2], 0.0, K[1, 1])) - truth)

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(one, range(100, 108)))
    assert all(hz.valid for hz, _ in found), [hz.reason for hz, _ in found]
    assert np.abs([err for _, err in found]).max() < 0.15


def test_inlier_ratio_has_separate_whole_frame_threshold():
    """min_inlier_ratio_full действует только при поиске по всему кадру, в стробе — min_inlier_ratio.

    Кадры в дымке 1.0 подобраны так, что доля согласных точек лежит между 0.4 и 0.5.
    """
    low = HorizonParams(min_inlier_ratio_full=0.4)
    for n in (5, 11, 21):
        K, img, phi, theta = _frame(640, 360, 1.0, n)
        gray = to_gray(img)
        full, band = detect_horizon(gray, K, params=low), detect_horizon(gray, K, (0, 359), params=low)
        assert full.valid and 0.4 <= full.inlier_ratio < 0.5
        assert not band.valid and "доля внутренних точек" in band.reason
        assert abs(full.v_center - (K[1, 2] + K[1, 1] * np.tan(theta) / np.cos(phi))) < 1.0


def test_wave_crests_are_not_taken_for_hidden_horizon():
    """Горизонт закрыт, волны сильные и резкие: ряд гребней в 85 px от горизонта не принимается.

    Резкость у этой линии 3.6, выше порога 3.0. Её отсекает только доля согласных точек: 0.46.
    """
    K, img, phi, theta = _frame(1920, 1080, 1.5, 337, supersample=2)
    gray = to_gray(img)
    assert not detect_horizon(gray, K).valid
    false = detect_horizon(gray, K, params=HorizonParams(min_inlier_ratio_full=0.4))
    assert false.valid and abs(false.v_center - (K[1, 2] + K[1, 1] * np.tan(theta) / np.cos(phi))) > 50
