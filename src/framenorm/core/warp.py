"""Построение нормализованного кадра обратным отображением: (14), п. 4.5."""
from __future__ import annotations

import cv2
import numpy as np


def valid_mask(H: np.ndarray, src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    """(14), п. 4.5. Маска достоверных пикселей: прообраз H⁻¹·p' лежит внутри исходного кадра.

    src_size, dst_size — (ширина, высота). Возвращает uint8 (255 — достоверно, 0 — нет).

    При den > 0 условия 0 ≤ u ≤ w−1, 0 ≤ v ≤ h−1 линейны по u': каждое задаёт полуплоскость
    a·u' + b(v') ≥ 0. Поэтому в каждой строке достоверен один отрезок, и его границы считаются
    сразу, без перебора всех пикселей.
    """
    w_src, h_src = src_size
    w_dst, h_dst = dst_size
    Hi = np.linalg.inv(H)
    v = np.arange(h_dst, dtype=np.float64)
    nu, nv, den = Hi  # строки: числители u и v, знаменатель
    lo = np.full(h_dst, 0.0)
    hi = np.full(h_dst, w_dst - 1.0)
    for a, bv, c in (nu, (w_src - 1) * den - nu, nv, (h_src - 1) * den - nv, den):
        b = bv * v + c
        if a > 0:
            lo = np.maximum(lo, -b / a)
        elif a < 0:
            hi = np.minimum(hi, -b / a)
        else:
            hi = np.where(b >= 0, hi, -1.0)
    cols = np.arange(w_dst)
    # допуск снимает ошибку округления на границе, когда прообраз попадает ровно на край кадра
    ok = (cols >= np.ceil(lo - 1e-9)[:, None]) & (cols <= np.floor(hi + 1e-9)[:, None])
    return ok.astype(np.uint8) * 255


def normalize_frame(img: np.ndarray, H: np.ndarray, dst_size: tuple[int, int] | None = None,
                    src_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(14), п. 4.5. Нормализованный кадр и маска недостоверных пикселей.

    Для каждого пикселя выходного кадра прообраз берётся по H⁻¹, яркость —
    билинейной интерполяцией (так работает warpPerspective с матрицей H).
    src_mask — маска достоверных пикселей исходного кадра (255/0) или None.
    """
    h, w = img.shape[:2]
    if dst_size is None:
        dst_size = (w, h)
    out = cv2.warpPerspective(img, H, dst_size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = valid_mask(H, (w, h), dst_size)
    if src_mask is not None:
        m = cv2.warpPerspective(src_mask, H, dst_size, flags=cv2.INTER_NEAREST)
        mask = np.where(m > 0, mask, 0).astype(np.uint8)
    return cv2.bitwise_and(out, out, mask=mask), mask
