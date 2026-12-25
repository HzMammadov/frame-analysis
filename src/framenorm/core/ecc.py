"""Резервный режим (п. 5.4): прямое совмещение кадров методом ECC в евклидовом классе."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EccResult:
    ok: bool
    warp: np.ndarray            # 2×3, координаты эталона -> координаты входного кадра (полное разрешение)
    cc: float = float("nan")    # итоговый коэффициент корреляции
    reason: str = ""


def ecc_euclidean(template_gray: np.ndarray, input_gray: np.ndarray,
                  input_mask: np.ndarray | None = None,
                  scales: tuple[float, ...] = (0.125, 0.25, 0.5),
                  max_iter: int = 200, eps: float = 1e-6, mask_margin: int = 1) -> EccResult:
    """П. 5.4. ECC [22] с пирамидой «грубо → точно».

    mask_margin — на сколько пикселей каждого масштаба сузить маску. ECC сам размывает кадры ядром
    5×5, и чернота за границей маски просачивается внутрь. Если чёрные углы есть и у эталона,
    1 px мало: в цепочке кадров при качке это уводит крен.

    Ищется W такая, что input(W·x) ≈ template(x), W = [[cos a, −sin a, t_u], [sin a, cos a, t_v]].
    """
    W = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
    cc = float("nan")
    for s in scales:
        t = cv2.resize(template_gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
        i = cv2.resize(input_gray, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
        m = None
        if input_mask is not None:
            m = cv2.resize(input_mask, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = cv2.erode(m, np.ones((2 * mask_margin + 1,) * 2, np.uint8))
        Ws = W.copy()
        Ws[:, 2] *= s
        try:
            cc, Ws = cv2.findTransformECC(t, i, Ws, cv2.MOTION_EUCLIDEAN, crit, m, 5)
        except cv2.error as e:
            return EccResult(False, W, reason=f"ECC не сошёлся на масштабе {s}: {str(e).splitlines()[-1]}")
        W = Ws.copy()
        W[:, 2] /= s
    return EccResult(True, W.astype(np.float64), float(cc))


def corrections_from_ecc(W: np.ndarray, K: np.ndarray) -> tuple[float, float, float, float]:
    """(19), п. 5.4. Поправки к углам по евклидову преобразованию, рад: δφ ≈ −γ, δθ ≈ t_v/f.

    Сдвиг пересчитывается к повороту вокруг главной точки c: t_c = R·c + t − c.
    Возвращает (δφ, δθ, γ, t_v).
    """
    gamma = float(np.arctan2(W[1, 0], W[0, 0]))
    c = np.array([K[0, 2], K[1, 2]])
    t_c = W[:, :2] @ c + W[:, 2] - c
    t_v = float(t_c[1])
    return -gamma, t_v / K[1, 1], gamma, t_v
