"""Операции над одним кадром: нормализация по углам и измерение поправок по изображению.

Функции не знают о последовательности кадров: всё, что нужно, приходит аргументами.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ecc import corrections_from_ecc, ecc_euclidean
from .geometry import homography
from .horizon import HorizonParams, HorizonResult, corrections_from_horizon, detect_horizon, to_gray
from .warp import normalize_frame

ECC_FINE_WIDTH = 960      # ширина кадра на самом точном масштабе ECC, px
ECC_MASK_MARGIN = 4       # сужение маски на каждом масштабе, px
ECC_MAX_ITER = 30         # соседние кадры почти совмещены; больше итераций точность не улучшает
ECC_EPS = 1e-5


@dataclass
class NormalizedFrame:
    image: np.ndarray
    mask: np.ndarray             # 255 — достоверный пиксель
    H: np.ndarray
    phi: float                   # углы, по которым построен кадр, рад
    theta: float


@dataclass
class Correction:
    """Поправки «истинный угол − использованный», рад. При valid = False они равны нулю."""
    method: str                  # horizon | ecc
    valid: bool
    d_phi: float = 0.0
    d_theta: float = 0.0
    reason: str = ""
    horizon: HorizonResult | None = None
    cc: float = float("nan")


def normalize_by_angles(img: np.ndarray, phi: float, theta: float, K: np.ndarray,
                        src_mask: np.ndarray | None = None, R_bc: np.ndarray | None = None) -> NormalizedFrame:
    """(11), (14), пп. 4.2, 4.5. Нормализация кадра по заданным углам, рад. R_bc — установка камеры."""
    H = homography(phi, theta, K, R_bc)
    image, mask = normalize_frame(img, H, src_mask=src_mask)
    return NormalizedFrame(image, mask, H, phi, theta)


def refine_by_horizon(frame: NormalizedFrame, v0: float, gamma0: float, K: np.ndarray,
                      delta_z: float | None, params: HorizonParams | None = None) -> Correction:
    """(15), (16), пп. 5.2–5.3. Поправки по горизонту нормализованного кадра.

    delta_z — полуширина строба Δ_z в пикселях; None — поиск по всему кадру.
    """
    band = None if delta_z is None else (v0 - delta_z, v0 + delta_z)
    hz = detect_horizon(to_gray(frame.image), K, band, frame.mask, params)
    if not hz.valid:
        return Correction("horizon", False, reason=f"горизонт не принят: {hz.reason}", horizon=hz)
    d_phi, d_theta = corrections_from_horizon(hz, v0, gamma0, K[1, 1])
    return Correction("horizon", True, d_phi, d_theta, horizon=hz)


def refine_by_ecc(frame: NormalizedFrame, template: NormalizedFrame, K: np.ndarray,
                  min_cc: float = 0.0, max_step: float = np.inf) -> Correction:
    """(19), п. 5.4. Относительные поправки: насколько ошибка углов frame отличается от ошибки template.

    max_step — наибольшая правдоподобная поправка, рад. Поправка больше неё или корреляция
    ниже min_cc означает, что совмещение не удалось.
    """
    # чёрные углы есть у обоих кадров; кадры почти совмещены, поэтому хватает пересечения масок
    common = cv2.bitwise_and(frame.mask, template.mask)
    # Ошибка угла обратно пропорциональна ширине кадра на точном масштабе: у 320 px ≈ 0.02° на шаг,
    # у 640 px ≈ 0.006°, а в цепочке она накапливается. Кадр 1920 px даёт масштабы 1/8, 1/4, 1/2.
    fine = min(1.0, ECC_FINE_WIDTH / frame.image.shape[1])
    e = ecc_euclidean(to_gray(template.image), to_gray(frame.image), common,
                      scales=(fine / 4, fine / 2, fine), max_iter=ECC_MAX_ITER, eps=ECC_EPS,
                      mask_margin=ECC_MASK_MARGIN)
    if not e.ok:
        return Correction("ecc", False, reason=e.reason)
    d_phi, d_theta, _, _ = corrections_from_ecc(e.warp, K)
    if e.cc < min_cc:
        return Correction("ecc", False, reason=f"ECC: корреляция {e.cc:.2f} < {min_cc:g}", cc=e.cc)
    if max(abs(d_phi), abs(d_theta)) > max_step:
        return Correction("ecc", False, cc=e.cc,
                          reason=f"ECC: поправка больше допустимой ({np.degrees(d_phi):+.2f}°, {np.degrees(d_theta):+.2f}°)")
    return Correction("ecc", True, d_phi, d_theta, cc=e.cc)
