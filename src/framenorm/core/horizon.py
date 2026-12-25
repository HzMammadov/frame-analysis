"""Детекция линии горизонта и пересчёт рассогласования в поправки углов (пп. 5.2–5.3)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


F_REF = 1000.0                       # фокусное расстояние, px, при котором заданы все размеры в пикселях
MIN_BLUR_PX = 0.5                    # нижние границы при малом f: мельче пикселя окна не бывают
MIN_RANSAC_PX = 0.75


@dataclass
class HorizonParams:
    """Размеры в пикселях заданы при f = 1000 px и умножаются на f/1000: дымка и горизонт имеют
    угловую ширину, поэтому и окна должны быть угловыми, одинаковыми при любом разрешении."""
    blur_sigma: float = 2.0          # подавление ряби перед градиентом
    col_step: int = 4                # шаг по столбцам кадра, от f не зависит
    ransac_thresh_px: float = 1.5    # порог «внутренней» точки RANSAC
    ransac_iters: int = 200          # с запасом: по документу хватает 12 при доле 0.7
    min_peak_frac: float = 0.4       # доля столбцов, где максимум градиента — пик внутри полосы
    min_inlier_ratio: float = 0.5    # доля точек, согласных с прямой, в стробе
    min_inlier_ratio_full: float = 0.5   # то же при поиске по всему кадру; при 0.4 за горизонт сходят гребни волн
    min_span_frac: float = 0.4       # внутренние точки должны покрывать ≥ 40 % ширины
    min_contrast: float = 6.0        # перепад яркости через линию, уровни 0–255
    min_sharpness: float = 2.0       # градиент на линии / фоновый градиент рядом, см. _sharpness
    min_sharpness_wide: float = 3.0  # строгий порог: весь кадр или строб шире wide_band_px
    wide_band_px: float = 40.0       # полуширина строба, после которой действует строгий порог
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


def _ransac_line(pts: np.ndarray, cx: float, p: HorizonParams, thresh: float):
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
    counts = (res < thresh).sum(axis=1)
    k = int(np.argmax(counts))
    inl = res[k] < thresh
    for _ in range(2):  # уточнение МНК по внутренним точкам
        if inl.sum() < 2:
            return None
        a_k, b_k = _fit_line(pts[inl], cx)
        r = np.abs(pts[:, 1] - (a_k + b_k * (pts[:, 0] - cx))) / np.sqrt(1 + b_k ** 2)
        inl = r < thresh
    return a_k, b_k, inl


def _contrast(gray_blur: np.ndarray, valid: np.ndarray, u: np.ndarray, v_line: np.ndarray, scale: float) -> float:
    """Перепад средней яркости на расстоянии 3–8 px (при f = 1000) по обе стороны от линии."""
    h, w = gray_blur.shape
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    above, below = [], []
    for d in np.maximum(np.arange(3, 9) * scale, 1.0):
        va = np.clip(np.round(v_line - d).astype(int), 0, h - 1)
        vb = np.clip(np.round(v_line + d).astype(int), 0, h - 1)
        ok = valid[va, ui] & valid[vb, ui]
        above.append(gray_blur[va[ok], ui[ok]])
        below.append(gray_blur[vb[ok], ui[ok]])
    above, below = np.concatenate(above), np.concatenate(below)
    if len(above) == 0:
        return 0.0
    return float(abs(above.mean() - below.mean()))


def _sharpness(gray: np.ndarray, valid: np.ndarray, u: np.ndarray, v_line: np.ndarray, scale: float) -> float:
    """Резкость перепада: градиент профиля на линии, делённый на фоновый градиент рядом.

    Размеры — при f = 1000 px: пик ищется в ±3 px от линии, фон — в 6–12 px (0.17° и 0.34–0.69°).
    Профиль яркости поперёк линии — медиана по всем столбцам, а не только по внутренним точкам
    RANSAC: у тех пик лежит на линии по построению, и гребень волны выглядел бы резким.
    У горизонта яркость меняется на нескольких пикселях, у границы густой дымки — плавно
    на десятках. Контраст у них похож, а граница дымки уводит дифферент на градус и больше.

    На синтетике (640×360 и 1920×1080, дымка 0.8–2.0): ложные линии в стробе — до 1.4, при поиске
    по широкой полосе — до 2.3; горизонт, ослабленный дымкой 1.0, — от 2.5 при f = 333 px и от 4.2
    при f = 1000 px, ошибка его положения до 0.12°. Реальные кадры в ясную погоду — 25 и больше.
    У рядов гребней при поиске по всему кадру резкость до 7.5: их отсекает доля согласных точек.
    """
    h, w = gray.shape
    steps = np.arange(-13, 14)
    offs = steps * scale
    mu = np.repeat(u[None, :], len(offs), axis=0).astype(np.float32)
    mv = (v_line[None, :] + offs[:, None]).astype(np.float32)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(0.8 * scale, 0.3))
    prof = cv2.remap(smooth, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ui = np.clip(np.round(mu).astype(int), 0, w - 1)
    vi = np.round(mv).astype(int)
    inside = (vi >= 0) & (vi <= h - 1)
    # только столбцы, где весь профиль лежит на достоверных пикселях
    cols = (inside & valid[np.clip(vi, 0, h - 1), ui]).all(axis=0)
    if cols.sum() < 10:
        return 0.0
    grad = np.abs(np.gradient(np.median(prof[:, cols], axis=1)))
    dist = np.abs(steps)
    peak = grad[dist <= 3].max()
    background = np.median(grad[(dist >= 6) & (dist <= 12)])
    return float(peak / max(background, 0.05 * scale))      # градиент взят на шаг scale, а не на пиксель


def detect_horizon(gray: np.ndarray, K: np.ndarray, band: tuple[float, float] | None = None,
                   mask: np.ndarray | None = None, params: HorizonParams | None = None) -> HorizonResult:
    """(15), п. 5.2. Горизонт как прямая.

    1) вертикальный градиент Собеля в полосе поиска, максимум в каждом столбце;
    2) прямая по кандидатам методом RANSAC;
    3) проверка достоверности: доля внутренних точек, их охват по ширине,
       контраст и резкость перепада, попадание в строб.
    K — матрица камеры: c_x задаёт столбец отсчёта, f — размер всех окон (см. HorizonParams).
    band — полоса строк (v_min, v_max); None — поиск по всему кадру.
    mask — маска достоверных пикселей (255/0) нормализованного кадра.
    """
    p = params or HorizonParams()
    h, w = gray.shape[:2]
    cx, scale = K[0, 2], K[1, 1] / F_REF
    sigma = max(p.blur_sigma * scale, MIN_BLUR_PX)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    resp = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    valid = np.ones((h, w), bool) if mask is None else mask > 0
    if mask is not None:
        # Границы чёрных углов дают ложный перепад — отступаем от них. При поиске по всему кадру отступ
        # больше, чем перепад разносят размытие и Собель: иначе край кадра забирает кандидатов у горизонта.
        # В строб край попадает только у боковых столбцов, там отступ как в прототипе.
        margin = int(np.ceil(4 * sigma)) + 1 if band is None else max(3, round(4 * scale))
        valid_e = cv2.erode(mask, np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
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
    fit = _ransac_line(pts, cx, p, max(p.ransac_thresh_px * scale, MIN_RANSAC_PX))
    if fit is None:
        return HorizonResult(False, n_points=len(pts), points=pts, reason="RANSAC не нашёл прямую")
    a, b, inl = fit
    ratio = float(inl.mean())
    u_in = pts[inl, 0]
    span = (u_in.max() - u_in.min()) / w if inl.any() else 0.0
    contrast = _contrast(g, valid, u_in, a + b * (u_in - cx), scale)
    u_all = np.arange(0, w, p.col_step, dtype=float)
    sharp = _sharpness(gray, valid, u_all, a + b * (u_all - cx), scale)
    wide = band is None or band[1] - band[0] > 2 * p.wide_band_px * scale
    min_sharp = p.min_sharpness_wide if wide else p.min_sharpness
    min_ratio = p.min_inlier_ratio_full if band is None else p.min_inlier_ratio
    res = HorizonResult(True, v_center=float(a), gamma=float(np.arctan(b)), inlier_ratio=ratio,
                        contrast=contrast, sharpness=sharp, n_points=len(pts), points=pts, inliers=inl)
    if ratio < min_ratio:
        res.valid, res.reason = False, f"доля внутренних точек {ratio:.2f} < {min_ratio:g}"
    elif span < p.min_span_frac:
        res.valid, res.reason = False, f"линия покрывает {span:.0%} ширины"
    elif contrast < p.min_contrast:
        res.valid, res.reason = False, f"контраст {contrast:.1f} < {p.min_contrast}"
    elif sharp < min_sharp:
        res.valid, res.reason = False, f"перепад размыт: резкость {sharp:.1f} < {min_sharp:g} (граница дымки?)"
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
