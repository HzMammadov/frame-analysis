"""Построение нормализованного кадра обратным отображением: (14), п. 4.5."""
from __future__ import annotations

import cv2
import numpy as np


def valid_mask(H: np.ndarray, src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    """(14), п. 4.5. Маска достоверных пикселей: прообраз H⁻¹·p' лежит внутри исходного кадра.

    src_size, dst_size — (ширина, высота). Возвращает uint8 (255 — достоверно, 0 — нет).
    """
    w_src, h_src = src_size
    w_dst, h_dst = dst_size
    Hi = np.linalg.inv(H)
    u, v = np.meshgrid(np.arange(w_dst, dtype=np.float64), np.arange(h_dst, dtype=np.float64))
    den = Hi[2, 0] * u + Hi[2, 1] * v + Hi[2, 2]
    us = (Hi[0, 0] * u + Hi[0, 1] * v + Hi[0, 2]) / den
    vs = (Hi[1, 0] * u + Hi[1, 1] * v + Hi[1, 2]) / den
    ok = (us >= 0) & (us <= w_src - 1) & (vs >= 0) & (vs <= h_src - 1) & (den > 0)
    return (ok * 255).astype(np.uint8)


def normalize_frame(img: np.ndarray, H: np.ndarray,
                    dst_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(14), п. 4.5. Нормализованный кадр и маска недостоверных пикселей.

    Для каждого пикселя выходного кадра прообраз берётся по H⁻¹, яркость —
    билинейной интерполяцией (так работает warpPerspective с матрицей H).
    """
    h, w = img.shape[:2]
    if dst_size is None:
        dst_size = (w, h)
    out = cv2.warpPerspective(img, H, dst_size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = valid_mask(H, (w, h), dst_size)
    out[mask == 0] = 0
    return out, mask
