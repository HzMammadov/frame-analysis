"""Нормализация одного кадра: относительно эталона или без него, с углами AHRS или без них.

Иерархия как в п. 5.4: инерциальный прогноз (углы AHRS, если заданы) →
визуальное уточнение по горизонту (пп. 5.2–5.3) → резерв ECC (п. 5.4) → только AHRS.
Без углов AHRS первая итерация ищет горизонт по всему кадру, следующие — в стробе v₀ ± Δ_z.

Порядок источников поправки:
  эталон с горизонтом   горизонт кадра 2, при неудаче ECC по эталону;
  эталон без горизонта  ECC по эталону, при неудаче горизонт кадра 2 относительно абсолютной нормали;
  без эталона           только горизонт относительно абсолютной нормали v₀ = c_y + f·tg(понижение).
Источник, сработавший на первой итерации, держится до конца кадра: у ECC и горизонта разные цели,
и чередование уводило бы углы то к одной, то к другой.

Статусы:
  ok         углы уточнены по изображению, итерации сошлись;
  partial    поправки есть, но итерации не сошлись или прервались, либо ECC расходится
             с достоверным горизонтом кадра 2 больше чем на 0.5°;
  ahrs_only  изображение не помогло, взяты углы AHRS;
  failed     нет ни одного источника углов, нормализованного кадра нет.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..core.ecc import corrections_from_ecc, ecc_euclidean
from ..core.geometry import homography, horizon_row
from ..core.horizon import HorizonParams, HorizonResult, corrections_from_horizon, detect_horizon, to_gray
from ..core.warp import normalize_frame

SOURCE_AHRS = "AHRS + уточнение по изображению"
SOURCE_IMAGE = "только изображение"


@dataclass
class PipelineParams:
    band_px: float = 25.0        # Δ_z при f = 1000 px (п. 5.5); масштабируется пропорционально f
    max_iter: int = 6
    tol_px: float = 0.5          # остановка, когда поправка сдвигает кадр меньше чем на столько пикселей
    use_horizon: bool = True
    use_ecc: bool = True
    cam_height_m: float = 0.0    # высота камеры для абсолютной нормали (понижение горизонта, п. 4.4)
    max_disagreement_deg: float = 0.5   # расхождение ECC с горизонтом кадра 2, после которого статус partial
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
    normalized: np.ndarray | None    # None при статусе failed
    mask: np.ndarray | None
    H: np.ndarray | None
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
    status: str = "ok"
    reason: str = ""

    def summary(self) -> dict:
        failed = self.status == "failed"
        return {
            "status": self.status,
            "reason": self.reason,
            "angles_deg": None if failed else {"roll_phi": float(np.degrees(self.phi)),
                                               "pitch_theta": float(np.degrees(self.theta))},
            "angle_source": self.angle_source,
            "reference": self.reference,
            "v0_px": self.v0,
            "gamma0_deg": float(np.degrees(self.gamma0)),
            "K": self.K.tolist(),
            "H": None if failed else self.H.tolist(),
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


def _evaluate(g1, g2_raw, g2_norm, mask, mask2, final: HorizonResult | None,
              v0: float, gamma0: float, cx: float, width: int) -> dict:
    out = {"valid_fraction": float((mask > 0).mean())}
    if g1 is not None:
        m_norm = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
        m_all = np.ones_like(m_norm) if mask2 is None else cv2.erode(mask2, np.ones((5, 5), np.uint8)) > 0
        out |= {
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


def _compare_with_horizon(g2n, mask, K, v0, gamma0, p: PipelineParams) -> str:
    """Сверка итога ECC с горизонтом кадра 2. Возвращает причину недоверия или пустую строку.

    ECC может уверенно сойтись к ложному совмещению, например когда эталон в дымке, а кадр 2 ясный.
    """
    hz = detect_horizon(g2n, K[0, 2], None, mask, p.horizon)
    if not hz.valid:
        return ""
    d_phi, d_theta = np.degrees(corrections_from_horizon(hz, v0, gamma0, K[1, 1]))
    if max(abs(d_phi), abs(d_theta)) <= p.max_disagreement_deg:
        return ""
    return (f"ECC расходится с горизонтом кадра 2: крен {d_phi:+.2f}°, дифферент {d_theta:+.2f}° "
            f"(допуск {p.max_disagreement_deg:g}°); ложное совмещение или эталон снят не при нулевых углах")


def normalize_pair(frame1: np.ndarray | None, frame2: np.ndarray, K: np.ndarray,
                   ahrs_deg: tuple[float, float] | None = None,
                   params: PipelineParams | None = None,
                   mask2: np.ndarray | None = None) -> PairResult:
    """Нормализует frame2 так, чтобы горизонт совпал с горизонтом frame1.

    frame1 — эталон или None. Без эталона горизонт приводится к строке
    v₀ = c_y + f·tg(понижение), γ₀ = 0.
    ahrs_deg — (крен φ, дифферент θ) второго кадра по AHRS в градусах или None.
    mask2 — маска достоверных пикселей исходного кадра 2 (255/0), например без
    чёрных углов искусственно повёрнутой фотографии или без экранных надписей.
    """
    p = params or PipelineParams()
    if frame1 is not None and frame1.shape[:2] != frame2.shape[:2]:
        raise ValueError("Кадры должны быть одного размера")
    h, w = frame2.shape[:2]
    f, cx, cy = K[1, 1], K[0, 2], K[1, 2]
    r_max = float(np.hypot(max(cx, w - cx), max(cy, h - cy)))    # самый дальний от главной точки пиксель
    band = p.band_px * f / 1000.0
    g1 = None if frame1 is None else to_gray(frame1)
    g2_raw = to_gray(frame2)

    # Эталон: горизонт первого кадра задаёт целевую строку v₀ и наклон γ₀. Без него — абсолютная нормаль
    v0, gamma0 = horizon_row(K, p.cam_height_m), 0.0
    if g1 is None:
        ref = HorizonResult(False, reason="эталон не задан")
        reference = "без эталона: v0 = c_y + f·tg(понижение горизонта)"
        order = ["horizon"]
    else:
        ref = (detect_horizon(g1, cx, None, None, p.horizon) if p.use_horizon
               else HorizonResult(False, reason="отключено"))
        if ref.valid:
            v0, gamma0, reference = ref.v_center, ref.gamma, "горизонт кадра 1"
            order = ["horizon", "ecc"]
        else:
            # горизонт кадра 2 нельзя брать первым: в густой дымке за него сошла бы её граница
            reference = (f"кадр 1 через ECC (горизонт кадра 1 не найден: {ref.reason}); "
                         "запасной вариант: v0 = c_y + f·tg(понижение горизонта)")
            order = ["ecc", "horizon"]
    order = [m for m in order if (p.use_horizon if m == "horizon" else p.use_ecc)]

    have_ahrs = ahrs_deg is not None
    phi, theta = (np.radians(ahrs_deg[0]), np.radians(ahrs_deg[1])) if have_ahrs else (0.0, 0.0)
    angle_source = SOURCE_AHRS if have_ahrs else SOURCE_IMAGE
    have_prior = have_ahrs
    log: list[IterationLog] = []
    first_hz: HorizonResult | None = None
    chosen: str | None = None    # источник поправки этого кадра
    converged = False
    detail = ""

    for k in range(1, p.max_iter + 1):
        norm, mask = normalize_frame(frame2, homography(phi, theta, K), src_mask=mask2)
        g2 = to_gray(norm)
        details: list[str] = []

        def by_horizon():
            nonlocal first_hz
            strobe = (v0 - band, v0 + band) if have_prior else None
            hz = detect_horizon(g2, cx, strobe, mask, p.horizon)
            if first_hz is None:
                first_hz = hz
            if not hz.valid:
                details.append(f"горизонт не принят: {hz.reason}")
                return None
            where = "строб ±%.0f px" % band if strobe else "весь кадр"
            details.append(f"горизонт ({where}): v_ü={hz.v_center:.2f} px, γ_ü={np.degrees(hz.gamma):.3f}°")
            return corrections_from_horizon(hz, v0, gamma0, f)

        def by_ecc():
            e = ecc_euclidean(g1, g2, mask)
            if not e.ok:
                details.append(e.reason)
                return None
            d_phi, d_theta, gam, tv = corrections_from_ecc(e.warp, K)
            details.append(f"ECC: γ={np.degrees(gam):.3f}°, t_v={tv:.2f} px, cc={e.cc:.4f}")
            return d_phi, d_theta

        step = None
        for method in [chosen] if chosen else order:
            step = by_horizon() if method == "horizon" else by_ecc()
            if step is not None:
                chosen = method
                break
        detail = "; ".join(details) or "нет источников поправки"

        if step is None:
            log.append(IterationLog(k, "none", float(np.degrees(phi)), float(np.degrees(theta)), 0.0, 0.0, detail))
            break
        d_phi, d_theta = step
        phi += d_phi
        theta += d_theta
        have_prior = True
        log.append(IterationLog(k, chosen, float(np.degrees(phi)), float(np.degrees(theta)),
                                float(np.degrees(d_phi)), float(np.degrees(d_theta)), detail))
        # крен поворачивает кадр вокруг главной точки, дифферент сдвигает по вертикали
        if abs(d_phi) * r_max + abs(d_theta) * f < p.tol_px:
            converged = True
            break

    if converged:
        status, reason = "ok", ""
    elif chosen:
        status = "partial"
        reason = detail if log[-1].method == "none" else f"поправки не сошлись за {p.max_iter} итераций"
    elif have_ahrs:
        status, reason = "ahrs_only", detail
    else:
        nan = float("nan")
        return PairResult(None, None, None, nan, nan, K, v0, gamma0, reference, angle_source, ref, first_hz,
                          None, log, {}, "failed", detail)

    H = homography(phi, theta, K)
    norm, mask = normalize_frame(frame2, H, src_mask=mask2)
    g2n = to_gray(norm)
    final_hz = detect_horizon(g2n, cx, (v0 - band, v0 + band), mask, p.horizon) if p.use_horizon else None
    if chosen == "ecc" and p.use_horizon:
        doubt = _compare_with_horizon(g2n, mask, K, v0, gamma0, p)
        if doubt:
            status, reason = "partial", "; ".join(filter(None, (reason, doubt)))
            log[-1].detail += f"; {doubt}"
    metrics = _evaluate(g1, g2_raw, g2n, mask, mask2, final_hz, v0, gamma0, cx, w)
    return PairResult(norm, mask, H, phi, theta, K, v0, gamma0, reference, angle_source,
                      ref, first_hz, final_hz, log, metrics, status, reason)


def compare_with_truth(res: PairResult, roll_deg: float, pitch_deg: float) -> dict:
    """Ошибки относительно истинных углов и максимальное смещение пикселя по кадру."""
    if res.H is None:
        raise ValueError("кадр не нормализован (failed), сравнивать нечего")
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
