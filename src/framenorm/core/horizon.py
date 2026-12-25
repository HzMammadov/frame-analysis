"""Детекция линии горизонта и пересчёт рассогласования в поправки углов (пп. 5.2–5.3)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class HorizonParams:
    blur_sigma: float = 2.0          # подавление ряби перед градиентом
    col_step: int = 4                # шаг по столбцам кадра
    ransac_thresh_px: float = 1.5    # порог «внутренней» точки RANSAC
    ransac_iters: int = 200          # с запасом: по документу хватает 12 при доле 0.7
    min_peak_frac: float = 0.4       # доля столбцов, где максимум градиента — пик внутри полосы
    min_inlier_ratio: float = 0.5
    min_span_frac: float = 0.4       # внутренние точки должны покрывать ≥ 40 % ширины
    min_contrast: float = 6.0        # перепад яркости через линию, уровни 0–255
    min_sharpness: float = 3.0       # градиент на линии / фоновый градиент рядом, см. _sharpness
    max_gamma_deg: float = 25.0
    seed: int = 0


@dataclass
class HorizonResult:
    valid: bool
    v_center: float = float("nan")   # v_ü — высота горизонта в столбце u = c_x
    gamma: float = float("nan")      # γ_ü, рад; tg γ = dv/du (ось v вниз)
    inlier_ratio: float = 0.0
    contrast: float = 0.0
    sharpness: float = 0.0
    n_points: int = 0
    reason: str = ""
    points: np.ndarray | None = field(default=None, repr=False)
    inliers: np.ndarray | None = field(default=None, repr=False)

    def v_at(self, u, cx: float):
        """(15), п. 5.2. v(u) = v_ü + tg(γ_ü)·(u − c_x)."""
        return self.v_center + np.tan(self.gamma) * (np.asarray(u, float) - cx)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _column_candidates(resp: np.ndarray, v_lo: int, v_hi: int, step: int):
    """По одному кандидату на столбец: максимум |∂I/∂v| с субпиксельным уточнением параболой."""
    h, w = resp.shape
    cols = np.arange(0, w, step)
    sub = resp[v_lo:v_hi + 1, cols]
    idx = np.argmax(sub, axis=0)
    val = sub[idx, np.arange(len(cols))]
    rows = idx + v_lo
    r0 = resp[rows, cols]
    rm = resp[np.clip(rows - 1, 0, h - 1), cols]
    rp = resp[np.clip(rows + 1, 0, h - 1), cols]
    den = rm - 2 * r0 + rp
    off = np.zeros_like(den)
    np.divide(0.5 * (rm - rp), den, out=off, where=np.abs(den) > 1e-6)
    v = rows + np.clip(off, -0.5, 0.5)
    # максимум на краю полосы — это «хвост» перепада, лежащего за стробом, а не пик
    interior = (idx >= 2) & (idx <= (v_hi - v_lo) - 2)
    pos = (val > 0) & interior
    if pos.any():
        keep = pos & (val >= 0.3 * np.median(val[pos]))
    else:
        keep = pos
    return np.c_[cols[keep].astype(float), v[keep]]


def _fit_line(pts: np.ndarray, cx: float):
    b, a = np.polyfit(pts[:, 0] - cx, pts[:, 1], 1)
    return a, b


def _ransac_line(pts: np.ndarray, cx: float, p: HorizonParams):
    n = len(pts)
    rng = np.random.default_rng(p.seed)
    i1 = rng.integers(0, n, p.ransac_iters)
    i2 = rng.integers(0, n, p.ransac_iters)
    du = pts[i2, 0] - pts[i1, 0]
    ok = np.abs(du) > 1e-9
    i1, i2, du = i1[ok], i2[ok], du[ok]
    b = (pts[i2, 1] - pts[i1, 1]) / du
    a = pts[i1, 1] + b * (cx - pts[i1, 0])
    lim = np.tan(np.radians(p.max_gamma_deg))
    ok = np.abs(b) <= lim
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return None
    res = np.abs(pts[None, :, 1] - (a[:, None] + b[:, None] * (pts[None, :, 0] - cx))) / np.sqrt(1 + b[:, None] ** 2)
    counts = (res < p.ransac_thresh_px).sum(axis=1)
    k = int(np.argmax(counts))
    inl = res[k] < p.ransac_thresh_px
    for _ in range(2):  # уточнение МНК по внутренним точкам
        if inl.sum() < 2:
            return None
        a_k, b_k = _fit_line(pts[inl], cx)
        r = np.abs(pts[:, 1] - (a_k + b_k * (pts[:, 0] - cx))) / np.sqrt(1 + b_k ** 2)
        inl = r < p.ransac_thresh_px
    return a_k, b_k, inl


def _contrast(gray_blur: np.ndarray, valid: np.ndarray, u: np.ndarray, v_line: np.ndarray) -> float:
    h, w = gray_blur.shape
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    above, below = [], []
    for d in range(3, 9):
        va = np.clip(np.round(v_line - d).astype(int), 0, h - 1)
        vb = np.clip(np.round(v_line + d).astype(int), 0, h - 1)
        ok = valid[va, ui] & valid[vb, ui]
        above.append(gray_blur[va[ok], ui[ok]])
        below.append(gray_blur[vb[ok], ui[ok]])
    above, below = np.concatenate(above), np.concatenate(below)
    if len(above) == 0:
        return 0.0
    return float(abs(above.mean() - below.mean()))


def _sharpness(gray: np.ndarray, valid: np.ndarray, u: np.ndarray, v_line: np.ndarray) -> float:
    """Резкость перепада: градиент профиля на линии, делённый на фоновый градиент в 6–12 px от неё.

    Профиль яркости поперёк линии — медиана по всем столбцам, а не только по внутренним точкам
    RANSAC: у тех пик лежит на линии по построению, и гребень волны выглядел бы резким. У горизонта яркость меняется на
    нескольких пикселях, у границы густой дымки — плавно на десятках. Контраст у них похож,
    а граница дымки уводит дифферент на ~1.3°, поэтому одного контраста мало.

    На синтетике: граница дымки ≈ 1.2; горизонт, ослабленный дымкой, — 2–3, его пик смещён
    яркостным склоном на 2–4 px; от 3 и выше ошибка положения не больше ~1.5 px.
    На реальных кадрах при ясной погоде — 25 и больше.
    """
    h, w = gray.shape
    offs = np.arange(-13, 14)
    mu = np.repeat(u[None, :], len(offs), axis=0).astype(np.float32)
    mv = (v_line[None, :] + offs[:, None]).astype(np.float32)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    prof = cv2.remap(smooth, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ui = np.clip(np.round(mu).astype(int), 0, w - 1)
    vi = np.round(mv).astype(int)
    inside = (vi >= 0) & (vi <= h - 1)
    # только столбцы, где весь профиль лежит на достоверных пикселях
    cols = (inside & valid[np.clip(vi, 0, h - 1), ui]).all(axis=0)
    if cols.sum() < 10:
        return 0.0
    grad = np.abs(np.gradient(np.median(prof[:, cols], axis=1)))
    dist = np.abs(offs)
    peak = grad[dist <= 3].max()
    background = np.median(grad[(dist >= 6) & (dist <= 12)])
    return float(peak / max(background, 0.05))


def detect_horizon(gray: np.ndarray, cx: float, band: tuple[float, float] | None = None,
                   mask: np.ndarray | None = None, params: HorizonParams | None = None) -> HorizonResult:
    """(15), п. 5.2. Горизонт как прямая.

    1) вертикальный градиент Собеля в полосе поиска, максимум в каждом столбце;
    2) прямая по кандидатам методом RANSAC;
    3) проверка достоверности: доля внутренних точек, их охват по ширине,
       контраст и резкость перепада, попадание в строб.
    band — полоса строк (v_min, v_max); None — поиск по всему кадру.
    mask — маска достоверных пикселей (255/0) нормализованного кадра.
    """
    p = params or HorizonParams()
    h, w = gray.shape[:2]
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), p.blur_sigma)
    resp = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    valid = np.ones((h, w), bool) if mask is None else mask > 0
    if mask is not None:
        # границы чёрных углов дают ложный перепад — отступаем от них
        valid_e = cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0
        resp[~valid_e] = 0
    resp[:3] = 0
    resp[-3:] = 0

    v_lo, v_hi = 0, h - 1
    if band is not None:
        v_lo = int(max(0, np.floor(band[0])))
        v_hi = int(min(h - 1, np.ceil(band[1])))
    if v_hi - v_lo < 3:
        return HorizonResult(False, reason="полоса поиска вне кадра")

    pts = _column_candidates(resp, v_lo, v_hi, p.col_step)
    if len(pts) < 20:
        return HorizonResult(False, n_points=len(pts), reason="мало кандидатов")
    # столбцы, где максимум лежит на краю полосы, выше отброшены; если таких большинство,
    # горизонта в полосе нет, а оставшиеся точки могут случайно лечь на прямую
    n_cols = int((resp[v_lo:v_hi + 1, ::p.col_step] > 0).any(axis=0).sum())
    if len(pts) < p.min_peak_frac * n_cols:
        return HorizonResult(False, n_points=len(pts), points=pts,
                             reason=f"пик внутри полосы только в {len(pts)} из {n_cols} столбцов")
    fit = _ransac_line(pts, cx, p)
    if fit is None:
        return HorizonResult(False, n_points=len(pts), points=pts, reason="RANSAC не нашёл прямую")
    a, b, inl = fit
    ratio = float(inl.mean())
    u_in = pts[inl, 0]
    span = (u_in.max() - u_in.min()) / w if inl.any() else 0.0
    contrast = _contrast(g, valid, u_in, a + b * (u_in - cx))
    u_all = np.arange(0, w, p.col_step, dtype=float)
    sharp = _sharpness(gray, valid, u_all, a + b * (u_all - cx))
    res = HorizonResult(True, v_center=float(a), gamma=float(np.arctan(b)), inlier_ratio=ratio,
                        contrast=contrast, sharpness=sharp, n_points=len(pts), points=pts, inliers=inl)
    if ratio < p.min_inlier_ratio:
        res.valid, res.reason = False, f"доля внутренних точек {ratio:.2f} < {p.min_inlier_ratio}"
    elif span < p.min_span_frac:
        res.valid, res.reason = False, f"линия покрывает {span:.0%} ширины"
    elif contrast < p.min_contrast:
        res.valid, res.reason = False, f"контраст {contrast:.1f} < {p.min_contrast}"
    elif sharp < p.min_sharpness:
        res.valid, res.reason = False, f"перепад размыт: резкость {sharp:.1f} < {p.min_sharpness} (граница дымки?)"
    elif band is not None and not (band[0] <= a <= band[1]):
        res.valid, res.reason = False, "горизонт вне строба"
    return res


def corrections_from_horizon(hz: HorizonResult, v0: float, gamma0: float, f: float) -> tuple[float, float]:
    """(16), п. 5.3. Поправки к углам по рассогласованию горизонта, рад.

    Δφ = −(γ_ü − γ₀),  Δθ ≈ (v_ü − v₀)/f.
    Знак: поправка равна «истинный угол − использованный в H», поэтому её прибавляют к углам.
    γ₀ — наклон горизонта в эталонном кадре (для строго нормального кадра 0).
    """
    return -(hz.gamma - gamma0), (hz.v_center - v0) / f
