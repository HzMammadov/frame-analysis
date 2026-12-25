"""Оценка углов по последовательности кадров, п. 4.3 TASK.md.

AhrsEstimator   есть AHRS: углы прибора — основа, изображение оценивает их смещение;
ImageEstimator  AHRS нет: углы даёт само изображение.

Статусы кадра:
  horizon    угол уточнён по горизонту;
  ecc        горизонта нет, работает резерв — совмещение соседних кадров
             (с AHRS по умолчанию выключен: reserve.limit_ahrs_s = 0);
  ahrs_only  изображение не помогает, угол φ_AHRS − b̂;
  failed     угла нет, нормализованного кадра нет.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..core.horizon import detect_horizon, to_gray
from ..core.single import Correction, NormalizedFrame, normalize_by_angles, refine_by_ecc, refine_by_horizon
from .ahrs import AhrsSource
from .bias_filter import BiasFilter
from .frames import Frame

NAN = float("nan")
HORIZON, ECC, AHRS_ONLY, FAILED = "horizon", "ecc", "ahrs_only", "failed"
STATUSES = (HORIZON, ECC, AHRS_ONLY, FAILED)


class NoReferenceHorizonError(ValueError):
    """На эталонном кадре нет горизонта."""


def _nan2() -> np.ndarray:
    return np.full(2, NAN)


@dataclass
class FrameResult:
    """Итог по кадру. Пары — (крен, дифферент), рад."""
    index: int
    t: float
    name: str
    status: str
    reason: str = ""
    method: str = "none"                                  # чем измерено изображение: horizon | ecc | none
    angles: np.ndarray = field(default_factory=_nan2)     # углы, по которым построен кадр
    ahrs: np.ndarray = field(default_factory=_nan2)
    bias: np.ndarray = field(default_factory=_nan2)       # b̂ после обновления на этом кадре
    reserve: np.ndarray = field(default_factory=_nan2)    # c, с которым построен кадр
    jump: np.ndarray = field(default_factory=lambda: np.zeros(2))   # скачок угла из-за сброса c
    v_u: float = NAN
    gamma_u: float = NAN
    ecc_cc: float = NAN
    frame: NormalizedFrame | None = None

    def set_measurement(self, m: Correction) -> None:
        self.method = m.method
        if m.horizon is not None:
            self.v_u, self.gamma_u = m.horizon.v_center, m.horizon.gamma
        self.ecc_cc = m.cc


class AhrsEstimator:
    """Режим с AHRS. Один warp на кадр: кадр k строится по φ_AHRS(t_k) − b̂_{k−1} + c_{k−1}."""

    def __init__(self, K: np.ndarray, cfg: Config, source: AhrsSource, src_mask: np.ndarray | None = None):
        self.K, self.cfg, self.source, self.src_mask = K, cfg, source, src_mask
        self.v0, self.gamma0 = cfg.camera.v0(K), 0.0      # нормаль задаёт AHRS, эталон не нужен
        self.delta_z = cfg.horizon.delta_z(K)
        f = cfg.filter
        q, p0 = f.q_deg2_per_s * np.radians(1) ** 2, np.radians(f.p0_deg) ** 2
        self.filters = [BiasFilter(q, np.radians(s) ** 2, p0) for s in (f.sigma_phi_deg, f.sigma_theta_deg)]
        self._c = np.zeros(2)                             # резерв ECC
        self._pending_jump = np.zeros(2)
        self._armed = False                               # резерв разрешён: горизонт был и цепочка цела
        self._why_off = "горизонта ещё не было"
        self._t_filter: float | None = None
        self._t_horizon = NAN
        self._prev: NormalizedFrame | None = None
        self._prev_a = np.zeros(2)                        # поправка −b̂ + c, с которой построен прошлый кадр

    @property
    def bias(self) -> np.ndarray:
        return np.array([f.b for f in self.filters])

    def _disarm(self, why: str) -> None:
        self._armed, self._why_off = False, why
        self._reset_reserve()

    def _reset_reserve(self) -> None:
        self._pending_jump = self._pending_jump - self._c
        self._c = np.zeros(2)

    def _strobe(self, width: int) -> float:
        """Δ_z с запасом на c: относительно φ_AHRS − b̂ резерв мог уйти, и горизонт вернётся со сдвигом."""
        c_phi, c_theta = np.abs(np.tan(self._c))
        return self.delta_z + self.K[1, 1] * c_theta + 0.5 * width * c_phi

    def process(self, frame: Frame) -> FrameResult:
        res = FrameResult(frame.index, frame.t, frame.name, FAILED, bias=self.bias)
        s = self.source.sample(frame.t)
        if not s.valid:
            # b̂ сохраняется; прогноз P за весь пропуск выполнится на следующем кадре с данными
            self._disarm("цепочка прервана: не было данных AHRS")
            self._prev = None
            res.reason = s.reason
            return res

        for flt in self.filters:
            flt.predict(0.0 if self._t_filter is None else frame.t - self._t_filter)
        self._t_filter = frame.t
        limit = self.cfg.reserve.limit_ahrs_s
        if self._armed and frame.t - self._t_horizon > limit:
            self._disarm(f"предел резерва ECC: больше {limit:g} с без горизонта")

        # (18): кадр строится по прогнозу, на нём же измеряется горизонт
        res.ahrs = np.array([s.phi, s.theta])
        res.reserve = self._c.copy()
        a = -self.bias + self._c
        res.angles = res.ahrs + a
        res.jump, self._pending_jump = self._pending_jump, np.zeros(2)
        nf = res.frame = normalize_by_angles(frame.image, *res.angles, self.K, self.src_mask)

        hz = refine_by_horizon(nf, self.v0, self.gamma0, self.K, self._strobe(nf.image.shape[1]), self.cfg.horizon)
        if hz.valid:
            measured = res.angles + (hz.d_phi, hz.d_theta)        # истинный угол по (16)
            for flt, z in zip(self.filters, res.ahrs - measured):  # z = b̂ − c − Δ
                flt.correct(z)
            self._reset_reserve()
            self._armed, self._t_horizon = self.cfg.reserve.limit_ahrs_s > 0, frame.t
            res.status = HORIZON
            res.set_measurement(hz)
        elif self._armed and self._prev is not None:
            e = refine_by_ecc(nf, self._prev, self.K, self.cfg.reserve.min_cc, np.arctan(self.delta_z / self.K[1, 1]))
            res.set_measurement(e)
            if e.valid:
                # ECC сравнил кадры, построенные с разными поправками a; разность известна точно
                self._c = self._c + (e.d_phi, e.d_theta) + (a - self._prev_a)
                res.status, res.reason = ECC, hz.reason
            else:
                self._disarm(f"сбой ECC: {e.reason}")
                res.status, res.reason = AHRS_ONLY, f"{hz.reason}; {e.reason}"
        else:
            res.status = AHRS_ONLY
            why = self._why_off if limit > 0 else "предел 0 с"
            res.reason = f"{hz.reason}; резерв ECC выключен: {why}"
        res.bias = self.bias
        self._prev, self._prev_a = nf, a
        return res


class ImageEstimator:
    """Режим без AHRS. Измерение — по прогнозу, выходной кадр — по исправленному углу."""

    def __init__(self, K: np.ndarray, cfg: Config, reference: np.ndarray | None = None,
                 src_mask: np.ndarray | None = None):
        self.K, self.cfg, self.src_mask = K, cfg, src_mask
        self.delta_z = cfg.horizon.delta_z(K)
        if reference is None:
            self.v0, self.gamma0 = cfg.camera.v0(K), 0.0
        else:
            hz = detect_horizon(to_gray(reference), K[0, 2], None, src_mask, cfg.horizon)
            if not hz.valid:
                raise NoReferenceHorizonError(f"на эталонном кадре не найден горизонт ({hz.reason}). "
                                      "Возьмите другой эталон или запустите без эталона.")
            self.v0, self.gamma0 = hz.v_center, hz.gamma
        self._history: list[tuple[float, np.ndarray]] = []       # до двух последних (t, углы)
        self._prev: NormalizedFrame | None = None
        self._t_horizon = NAN

    def _lose(self) -> None:
        """Углы потеряны: дальше горизонт ищется по всему кадру, как на первом."""
        self._history, self._prev = [], None

    def _predict(self, t: float) -> tuple[np.ndarray, bool]:
        """Прогноз углов и признак поиска по всему кадру."""
        if not self._history:
            return np.zeros(2), True
        t1, a1 = self._history[-1]
        if t <= t1:
            raise ValueError("время кадров должно возрастать")
        if t - t1 > self.cfg.image_only.max_interval_s:
            return a1, True
        if self.cfg.image_only.extrapolate and len(self._history) == 2:
            t0, a0 = self._history[0]
            return a1 + (a1 - a0) * (t - t1) / (t1 - t0), False
        return a1, False

    def _iterate(self, image: np.ndarray, start: np.ndarray, measure) -> tuple[NormalizedFrame | None, Correction]:
        """Измерение → поправка, до max_iter раз. measure(кадр, номер итерации) → Correction."""
        p = self.cfg.image_only
        angles, last = start, None
        for k in range(p.max_iter):
            nf = normalize_by_angles(image, *angles, self.K, self.src_mask)
            m = measure(nf, k)
            if not m.valid:
                if last is not None:
                    m.reason = f"не подтвердилось на итерации {k + 1}: {m.reason}"
                return None, m
            if max(abs(m.d_phi), abs(m.d_theta)) < np.radians(p.tol_deg):
                return nf, m
            angles, last = angles + (m.d_phi, m.d_theta), m
        return normalize_by_angles(image, *angles, self.K, self.src_mask), last

    def _by_horizon(self, image, start, full: bool):
        return self._iterate(image, start, lambda nf, k: refine_by_horizon(
            nf, self.v0, self.gamma0, self.K, None if full and k == 0 else self.delta_z, self.cfg.horizon))

    def _search_everywhere(self, image, start, failed: Correction):
        """Повтор поиска по всему кадру. При неудаче остаётся причина первого отказа."""
        nf, m = self._by_horizon(image, start, True)
        return (nf, m) if nf is not None else (None, failed)

    def _by_ecc(self, image, start):
        step = np.arctan(self.delta_z / self.K[1, 1])
        return self._iterate(image, start, lambda nf, k: refine_by_ecc(
            nf, self._prev, self.K, self.cfg.reserve.min_cc, step))

    def process(self, frame: Frame) -> FrameResult:
        res = FrameResult(frame.index, frame.t, frame.name, FAILED)
        start, full = self._predict(frame.t)
        in_reserve = bool(self._history) and self._history[-1][0] > self._t_horizon
        nf, m = self._by_horizon(frame.image, start, full)
        if nf is None and in_reserve and not full:
            # цепочка ECC могла уйти дальше строба, тогда вернувшийся горизонт виден только по всему кадру
            nf, m = self._search_everywhere(frame.image, start, m)
            full = True
        res.set_measurement(m)
        if nf is not None:
            res.status, self._t_horizon = HORIZON, frame.t
        else:
            res.reason = m.reason
            limit = self.cfg.reserve.limit_image_s
            if self._prev is None:
                res.reason += "; резерва ECC нет: горизонта ещё не было или углы потеряны"
            elif frame.t - self._t_horizon > limit:
                res.reason += f"; предел резерва ECC: больше {limit:g} с без горизонта"
            else:
                nf, e = self._by_ecc(frame.image, start)
                res.set_measurement(e)
                if nf is not None:
                    res.status = ECC
                else:
                    res.reason += f"; {e.reason}"
            if nf is None and not full:
                # прежде чем объявить failed: резкий рывок мог вывести видимый горизонт из строба
                nf, m = self._search_everywhere(frame.image, start, m)
                if nf is not None:
                    res.set_measurement(m)
                    res.status, res.reason, self._t_horizon = HORIZON, "", frame.t
        if nf is None:
            self._lose()
            return res
        res.frame, res.angles = nf, np.array([nf.phi, nf.theta])
        self._prev = nf
        self._history = [*self._history, (frame.t, res.angles)][-2:]
        return res
