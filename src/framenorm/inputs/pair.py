"""Нормализация второго кадра пары относительно первого (нормального) кадра.

Иерархия как в п. 5.4: инерциальный прогноз (углы AHRS, если заданы) →
визуальное уточнение по горизонту (пп. 5.2–5.3) → резерв ECC (п. 5.4).
Без углов AHRS первая итерация ищет горизонт по всему кадру, следующие — в стробе v₀ ± Δz.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..core.ecc import corrections_from_ecc, ecc_euclidean
from ..core.geometry import homography
from ..core.horizon import HorizonParams, HorizonResult, corrections_from_horizon, detect_horizon, to_gray
from ..core.warp import normalize_frame


@dataclass
class PipelineParams:
    band_px: float = 25.0        # Δ_z при f = 1000 px (п. 5.5); масштабируется пропорционально f
    max_iter: int = 6
    tol_deg: float = 0.005       # остановка, когда поправка меньше этого значения
    use_horizon: bool = True
    use_ecc: bool = True
    horizon: HorizonParams = field(default_factory=HorizonParams)


@dataclass
class IterationLog:
    k: int
    method: str                  # horizon | ecc | none
    phi_deg: float               # углы ПОСЛЕ поправки
    theta_deg: float
    d_phi_deg: float
    d_theta_deg: float
    detail: str


@dataclass
class PairResult:
    normalized: np.ndarray
    mask: np.ndarray
    H: np.ndarray
    phi: float                   # итоговые углы, рад
    theta: float
    K: np.ndarray
    v0: float
    gamma0: float
    reference: str
    angle_source: str
    ref_horizon: HorizonResult
    first_horizon: HorizonResult | None
    final_horizon: HorizonResult | None
    log: list[IterationLog]
    metrics: dict

    def summary(self) -> dict:
        return {
            "angles_deg": {"roll_phi": float(np.degrees(self.phi)), "pitch_theta": float(np.degrees(self.theta))},
            "angle_source": self.angle_source,
            "reference": self.reference,
            "v0_px": self.v0,
            "gamma0_deg": float(np.degrees(self.gamma0)),
            "K": self.K.tolist(),
            "H": self.H.tolist(),
            "iterations": [asdict(it) for it in self.log],
            "metrics": self.metrics,
        }


def _zncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    x = a[m].astype(np.float64)
    y = b[m].astype(np.float64)
    if x.size < 100:
        return float("nan")
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def _evaluate(g1, g2_raw, g2_norm, mask, mask2, ref: HorizonResult, final: HorizonResult | None,
              v0: float, gamma0: float, cx: float, width: int) -> dict:
    m_norm = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    m_all = np.ones_like(m_norm) if mask2 is None else cv2.erode(mask2, np.ones((5, 5), np.uint8)) > 0
    out = {
        "valid_fraction": float((mask > 0).mean()),
        "zncc_before": _zncc(g1, g2_raw, m_all),
        "zncc_after": _zncc(g1, g2_norm, m_norm),
        "mad_before": float(np.abs(g1.astype(float) - g2_raw.astype(float))[m_all].mean()),
        "mad_after": float(np.abs(g1.astype(float) - g2_norm.astype(float))[m_norm].mean()),
    }
    if final is not None and final.valid:
        u = np.array([0.0, width - 1.0])
        v_ref = v0 + np.tan(gamma0) * (u - cx)
        out["horizon_residual"] = {
            "dv_center_px": float(final.v_center - v0),
            "dgamma_deg": float(np.degrees(final.gamma - gamma0)),
            "max_dev_px": float(np.max(np.abs(final.v_at(u, cx) - v_ref))),
        }
    return out


def _normalize(frame2: np.ndarray, H: np.ndarray, mask2: np.ndarray | None):
    norm, mask = normalize_frame(frame2, H)
    if mask2 is not None:
        m2 = cv2.warpPerspective(mask2, H, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
        mask = np.where(m2 > 0, mask, 0).astype(np.uint8)
        norm[mask == 0] = 0
    return norm, mask


def normalize_pair(frame1: np.ndarray, frame2: np.ndarray, K: np.ndarray,
                   ahrs_deg: tuple[float, float] | None = None,
                   params: PipelineParams | None = None,
                   mask2: np.ndarray | None = None) -> PairResult:
    """Нормализует frame2 так, чтобы горизонт совпал с горизонтом frame1.

    ahrs_deg — (крен φ, дифферент θ) второго кадра по AHRS в градусах или None.
    mask2 — маска достоверных пикселей исходного кадра 2 (255/0), например без
    чёрных углов искусственно повёрнутой фотографии или без экранных надписей.
    """
    p = params or PipelineParams()
    if frame1.shape[:2] != frame2.shape[:2]:
        raise ValueError("Кадры должны быть одного размера")
    h, w = frame2.shape[:2]
    f, cx, cy = K[1, 1], K[0, 2], K[1, 2]
    band = p.band_px * f / 1000.0
    g1, g2_raw = to_gray(frame1), to_gray(frame2)

    # Эталон: горизонт первого кадра задаёт целевую строку v₀ и наклон γ₀
    ref = detect_horizon(g1, cx, None, None, p.horizon) if p.use_horizon else HorizonResult(False, reason="отключено")
    if ref.valid:
        v0, gamma0, reference = ref.v_center, ref.gamma, "горизонт кадра 1"
    else:
        v0, gamma0, reference = cy, 0.0, f"v0 = c_y (горизонт кадра 1 не найден: {ref.reason})"

    phi, theta = (np.radians(ahrs_deg[0]), np.radians(ahrs_deg[1])) if ahrs_deg is not None else (0.0, 0.0)
    angle_source = "AHRS + уточнение по изображению" if ahrs_deg is not None else "только изображение"
    have_prior = ahrs_deg is not None
    log: list[IterationLog] = []
    first_hz: HorizonResult | None = None

    for k in range(1, p.max_iter + 1):
        norm, mask = _normalize(frame2, homography(phi, theta, K), mask2)
        g2 = to_gray(norm)
        method, d_phi, d_theta, detail = "none", 0.0, 0.0, ""
        if p.use_horizon:
            strobe = (v0 - band, v0 + band) if have_prior else None
            hz = detect_horizon(g2, cx, strobe, mask, p.horizon)
            if first_hz is None:
                first_hz = hz
            if hz.valid:
                d_phi, d_theta = corrections_from_horizon(hz, v0, gamma0, f)
                method = "horizon"
                where = "строб ±%.0f px" % band if strobe else "весь кадр"
                detail = f"горизонт ({where}): v_ü={hz.v_center:.2f} px, γ_ü={np.degrees(hz.gamma):.3f}°"
            else:
                detail = f"горизонт не принят: {hz.reason}"
        if method == "none" and p.use_ecc:
            e = ecc_euclidean(g1, g2, mask)
            if e.ok:
                d_phi, d_theta, gam, tv = corrections_from_ecc(e.warp, K)
                method = "ecc"
                detail += ("; " if detail else "") + f"ECC: γ={np.degrees(gam):.3f}°, t_v={tv:.2f} px, cc={e.cc:.4f}"
            else:
                detail += ("; " if detail else "") + e.reason
        if method == "none":
            log.append(IterationLog(k, method, float(np.degrees(phi)), float(np.degrees(theta)), 0.0, 0.0, detail))
            break
        phi += d_phi
        theta += d_theta
        have_prior = True
        log.append(IterationLog(k, method, float(np.degrees(phi)), float(np.degrees(theta)),
                                float(np.degrees(d_phi)), float(np.degrees(d_theta)), detail))
        if max(abs(d_phi), abs(d_theta)) < np.radians(p.tol_deg):
            break

    H = homography(phi, theta, K)
    norm, mask = _normalize(frame2, H, mask2)
    g2n = to_gray(norm)
    final_hz = detect_horizon(g2n, cx, (v0 - band, v0 + band), mask, p.horizon) if p.use_horizon else None
    metrics = _evaluate(g1, g2_raw, g2n, mask, mask2, ref, final_hz, v0, gamma0, cx, w)
    return PairResult(norm, mask, H, phi, theta, K, v0, gamma0, reference, angle_source,
                      ref, first_hz, final_hz, log, metrics)


def compare_with_truth(res: PairResult, roll_deg: float, pitch_deg: float) -> dict:
    """Ошибки относительно истинных углов и максимальное смещение пикселя по кадру."""
    K = res.K
    h, w = res.mask.shape
    H_true = homography(np.radians(roll_deg), np.radians(pitch_deg), K)
    u, v = np.meshgrid(np.linspace(0, w - 1, 33), np.linspace(0, h - 1, 19))
    P = np.c_[u.ravel(), v.ravel(), np.ones(u.size)]

    def proj(H):
        q = P @ H.T
        return q[:, :2] / q[:, 2:3]

    err = np.linalg.norm(proj(res.H) - proj(H_true), axis=1)
    return {
        "roll_error_deg": float(np.degrees(res.phi) - roll_deg),
        "pitch_error_deg": float(np.degrees(res.theta) - pitch_deg),
        "max_pixel_error_px": float(err.max()),
        "mean_pixel_error_px": float(err.mean()),
    }
