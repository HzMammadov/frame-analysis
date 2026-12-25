"""Тестовые пары кадров с известными углами качки.

Процедурная морская сцена рендерится лучами для любой ориентации камеры, поэтому
второй кадр — это настоящий кадр наклонённой камеры, без чёрных углов.
Второй режим — искажение собственной фотографии пользователя гомографией H⁻¹.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.geometry import homography, r_corr
from ..core.warp import normalize_frame


@dataclass
class Boat:
    x: float          # смещение вбок, м (вправо +)
    z: float          # дальность, м
    length: float     # длина корпуса, м
    hull_h: float     # высота борта над водой, м
    cabin_h: float    # высота надстройки, м
    cabin_frac: float = 0.35


DEFAULT_BOATS = [
    Boat(x=-60.0, z=450.0, length=28.0, hull_h=3.0, cabin_h=4.0),
    Boat(x=90.0, z=900.0, length=45.0, hull_h=5.0, cabin_h=7.0),
    Boat(x=-15.0, z=1800.0, length=60.0, hull_h=7.0, cabin_h=9.0),
]


# Волны: размер, м; амплитуда; направление бега, градусы (0 — вправо, 90 — от камеры).
# Направления разные, поэтому рисунок волн со временем меняется, а не сдвигается целиком.
WAVES = [(1.5, 0.5, 250.0), (4.0, 0.8, 300.0), (12.0, 1.0, 215.0), (35.0, 0.7, 275.0)]


def _wave_shift(scale: float, direction_deg: float, t: float) -> tuple[float, float]:
    """Смещение волн за время t, м. Скорость — фазовая для глубокой воды, √(g·λ/2π), λ ≈ 4·scale."""
    path = float(np.sqrt(9.81 * 4.0 * scale / (2.0 * np.pi))) * t
    a = np.radians(direction_deg)
    return path * float(np.cos(a)), path * float(np.sin(a))


def _noise_texture(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    tex = rng.random((size, size)).astype(np.float32)
    return cv2.GaussianBlur(tex, (0, 0), 1.2)


def _sample(tex: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Билинейная выборка периодической текстуры в точках (x, y), координаты — в ячейках."""
    n = tex.shape[0]
    mx = np.mod(x, n).astype(np.float32)
    my = np.mod(y, n).astype(np.float32)
    return cv2.remap(tex, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def render_scene(width: int, height: int, K: np.ndarray, phi: float = 0.0, theta: float = 0.0,
                 cam_height: float = 15.0, boats: list[Boat] | None = None, seed: int = 7, noise_seed: int = 0,
                 noise_sigma: float = 2.0, fog: float = 0.0, supersample: int = 2,
                 wave_t: float = 0.0, wave_gain: float = 1.0, R_bc: np.ndarray | None = None) -> np.ndarray:
    """Кадр морской сцены (BGR uint8) для камеры с креном φ и дифферентом θ (радианы).

    seed — зерно сцены (облака, волны), noise_seed — зерно шума матрицы.
    fog — дымка у горизонта: 0 — ясно, при 1 контраст «небо — море» падает в несколько раз,
    при 1.5 и больше горизонт закрыт полностью. wave_t — время, с: волны бегут.
    wave_gain — контраст волн; при 1 они слабее, чем на реальных кадрах, в 3–5 раз.
    R_bc — установка камеры относительно судна; φ, θ — углы судна.
    """
    boats = DEFAULT_BOATS if boats is None else boats
    rng = np.random.default_rng(seed)
    tex_cloud = _noise_texture(rng)
    tex_wave = _noise_texture(rng)

    ss = supersample
    W, Hh = width * ss, height * ss
    # центры субпикселей в координатах исходного кадра
    u, v = np.meshgrid((np.arange(W, dtype=np.float32) + 0.5) / ss - 0.5,
                       (np.arange(Hh, dtype=np.float32) + 0.5) / ss - 0.5)
    Kinv = np.linalg.inv(K)
    dc = np.stack([u, v, np.ones_like(u)], axis=-1) @ Kinv.T.astype(np.float32)
    # Луч в системе виртуальной (горизонтальной) камеры: d_v = R_corr · d_c
    dv = dc @ r_corr(phi, theta, R_bc).T.astype(np.float32)
    x, y, z = dv[..., 0], dv[..., 1], dv[..., 2]
    horiz = np.sqrt(x * x + z * z) + 1e-9
    elev = np.arctan2(-y, horiz)                       # > 0 — выше горизонта

    img = np.zeros((Hh, W, 3), np.float32)
    f = K[0, 0] * ss

    # --- небо: градиент + облака на «облачной плоскости» ---
    sky = y < 0
    sky_h = np.array([228, 216, 200], np.float32)       # BGR у горизонта
    sky_z = np.array([205, 150, 95], np.float32)        # BGR в зените
    a = (1.0 - np.exp(-np.clip(elev, 0, None) / 0.18))[..., None]
    sky_col = sky_h * (1 - a) + sky_z * a
    t_c = np.where(sky, 1200.0 / np.maximum(-y, 1e-4), 0.0)
    cx_, cz_ = x * t_c / 400.0, z * t_c / 400.0
    cloud = 0.6 * _sample(tex_cloud, cx_, cz_) + 0.4 * _sample(tex_cloud, 2.1 * cx_ + 17, 2.1 * cz_ + 5)
    cloud = np.clip((cloud - 0.5) * 3.0, 0, 1) * np.clip(elev / 0.05, 0, 1)
    sky_col = sky_col * (1 - 0.55 * cloud[..., None]) + 245.0 * 0.55 * cloud[..., None]
    img[sky] = sky_col[sky]

    # --- море: пересечение с плоскостью Y = h, волны с подавлением наложения ---
    sea = ~sky
    t_s = np.where(sea, cam_height / np.maximum(y, 1e-6), 0.0)
    X, Z = x * t_s, z * t_s
    D = np.sqrt(X * X + Z * Z)
    footprint = D * D / (f * cam_height) + 1e-3        # м на пиксель вдоль дальности
    waves = np.zeros_like(D)
    for scale, amp, direction in WAVES:
        sx, sz = _wave_shift(scale, direction, wave_t)
        w = np.clip(scale / (2.5 * footprint) - 1.0, 0.0, 1.0)
        waves += amp * w * (_sample(tex_wave, (X - sx) / (3.0 * scale), (Z - sz) / scale) - 0.5)
    fres = np.exp(-np.clip(-elev, 0, None) / 0.04)[..., None]   # отражение неба у горизонта
    sea_dark = np.array([88, 70, 42], np.float32)
    sea_far = np.array([170, 160, 145], np.float32)
    sea_col = sea_dark * (1 - fres) + sea_far * fres
    sea_col = sea_col + 38.0 * wave_gain * waves[..., None] * (1 - 0.7 * fres)
    img[sea] = sea_col[sea]

    # --- суда: вертикальные щиты корпуса и надстройки, от дальних к ближним ---
    for b in sorted(boats, key=lambda b: -b.z):
        tb = np.where(z > 1e-6, b.z / np.maximum(z, 1e-6), np.inf)
        xb, yb = x * tb, y * tb
        top_hull = cam_height - b.hull_h
        hull = (np.abs(xb - b.x) <= b.length / 2) & (yb >= top_hull) & (yb <= cam_height) & (tb < np.where(sea, t_s, np.inf))
        cab_half = b.length * b.cabin_frac / 2
        cabin = (np.abs(xb - b.x + 0.1 * b.length) <= cab_half) & (yb >= top_hull - b.cabin_h) & (yb < top_hull)
        img[hull] = (55, 52, 50)
        img[cabin] = (225, 228, 230)

    # --- дымка у горизонта ---
    haze = np.clip(np.exp(-np.abs(elev) / (0.012 + 0.06 * fog)) * (0.35 + 0.55 * fog), 0.0, 1.0)[..., None]
    img = img * (1 - haze) + np.array([210, 205, 195], np.float32) * haze

    if ss > 1:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    img += np.random.default_rng(noise_seed).normal(0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def disturb_image(img: np.ndarray, phi: float, theta: float, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Кадр «наклонённой» камеры из собственной фотографии: I₂(p) = I₁(H·p).

    Содержимое вне исходной фотографии взять неоткуда, поэтому углы кадра будут чёрными;
    маска таких пикселей возвращается вторым значением.
    """
    Hi = np.linalg.inv(homography(phi, theta, K))
    return normalize_frame(img, Hi)
