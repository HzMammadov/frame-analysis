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

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..core.horizon import detect_horizon, to_gray
from ..core.single import Correction, NormalizedFrame, normalize_by_angles, refine_by_ecc, refine_by_horizon
from .ahrs import AhrsSource
from .bias_filter import BiasFilter
from .frames import Frame
from .lowpass import LowPass

NAN = float("nan")
HORIZON, ECC, AHRS_ONLY, FAILED = "horizon", "ecc", "ahrs_only", "failed"
STATUSES = (HORIZON, ECC, AHRS_ONLY, FAILED)
SIGMAS = 3.0             # запас строба и порог невязки при захвате, в √P


class NoReferenceHorizonError(ValueError):
    """На эталонном кадре нет горизонта."""


def _axes_mask(ecc_axes: str) -> np.ndarray:
    """Множители поправок ECC (крен, дифферент): 1 — применяется, 0 — нет."""
    return np.array([1.0, 1.0 if ecc_axes == "both" else 0.0])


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
    bias_jump: np.ndarray = field(default_factory=lambda: np.zeros(2))   # скачок b̂ после переинициализации фильтра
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
    """Режим с AHRS. Один warp на кадр: кадр k строится по φ_AHRS(t_k) − b̂_{k−1} + c_{k−1}.

    Горизонт ищется в стробе Δ_z + 3√P + |c|. Если смещение AHRS ушло дальше, строб его не догонит:
    √P растёт как корень из времени, а уход бывает линейным. Поэтому после recapture.after_s
    без горизонта он дополнительно ищется по всему кадру, см. _recapture.

    measure(кадр) = False — на этом кадре изображение не используется: кадр строится по прогнозу, состояние
    не меняется. Так откладываются кадры для проверки, а measure = False для всех даёт чистый AHRS.
    """

    def __init__(self, K: np.ndarray, cfg: Config, source: AhrsSource, src_mask: np.ndarray | None = None,
                 measure: Callable[[Frame], bool] | None = None):
        self._measure = measure or (lambda frame: True)
        self.K, self.cfg, self.source, self.src_mask = K, cfg, source, src_mask
        self.R_bc = cfg.camera.mount()
        self.v0, self.gamma0 = cfg.camera.v0(K), 0.0      # нормаль задаёт AHRS, эталон не нужен
        self.delta_z = cfg.horizon.delta_z(K)
        f = cfg.filter
        q, p0 = f.q_deg2_per_s * np.radians(1) ** 2, np.radians(f.p0_deg) ** 2
        self.filters = [BiasFilter(q, np.radians(s) ** 2, p0) for s in (f.sigma_phi_deg, f.sigma_theta_deg)]
        self._c = np.zeros(2)                             # резерв ECC
        self._axes = _axes_mask(cfg.reserve.ecc_axes_ahrs)
        self._pending_jump = np.zeros(2)
        self._armed = False                               # резерв разрешён: горизонт был и цепочка цела
        self._why_off = "горизонта ещё не было"
        self._t_filter: float | None = None
        self._t_horizon = NAN
        self._t_seen: float | None = None                 # последний горизонт в стробе; до него — первый кадр
        self._candidates: list[np.ndarray] = []           # смещения по линиям, найденным вне строба подряд
        self._tol_px = cfg.recapture.tol(K)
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
        """Δ_z с запасом на неопределённость b̂ (3√P) и на резерв c: горизонт может вернуться со сдвигом."""
        phi, theta = np.tan(np.abs(self._c) + [SIGMAS * f.sigma for f in self.filters])
        return self.delta_z + self.K[1, 1] * theta + 0.5 * width * phi

    def _recapture(self, nf: NormalizedFrame, res: FrameResult) -> tuple[Correction | None, str]:
        """Повторный захват: строгий поиск по всему кадру и согласие нескольких кадров подряд.

        Сравниваются смещения z = φ_AHRS − φ_изм, а не строки: они не зависят от резерва c.
        Возвращает (измерение, "") при захвате и (None, пояснение) без него.
        """
        rc, width = self.cfg.recapture, nf.image.shape[1]
        hz = refine_by_horizon(nf, self.v0, self.gamma0, self.K, None, self.cfg.horizon)
        if not hz.valid:
            self._candidates = []
            return None, ""
        z = res.ahrs - (res.angles + (hz.d_phi, hz.d_theta))
        self._candidates = [*self._candidates, z][-rc.frames:]
        phi, theta = np.array(self._candidates).T
        # высота линии на левом и правом краях кадра
        spread = max(np.ptp(self.K[1, 1] * theta + side * 0.5 * width * phi) for side in (-1, 1))
        if spread > self._tol_px:
            self._candidates = [z]
        if len(self._candidates) < rc.frames:
            return None, f"; горизонт виден вне строба, подтверждение {len(self._candidates)} из {rc.frames}"
        return hz, ""

    def _restart_filters(self, z: np.ndarray) -> np.ndarray:
        """P = P₀ на осях, где невязка больше 3√P: прежней оценке верить нельзя. Возвращает признаки таких осей."""
        restarted = np.array([abs(zi - f.b) > SIGMAS * f.sigma for f, zi in zip(self.filters, z)])
        for flt, yes in zip(self.filters, restarted):
            if yes:
                flt.restart()
        return restarted

    def process(self, frame: Frame) -> FrameResult:
        res = FrameResult(frame.index, frame.t, frame.name, FAILED, bias=self.bias)
        s = self.source.sample(frame.t)
        if not s.valid:
            # b̂ сохраняется; прогноз P за весь пропуск выполнится на следующем кадре с данными
            self._disarm("цепочка прервана: не было данных AHRS")
            self._prev, self._candidates = None, []
            res.reason = s.reason
            return res

        for flt in self.filters:
            flt.predict(0.0 if self._t_filter is None else frame.t - self._t_filter)
        self._t_filter = frame.t
        if self._t_seen is None:
            self._t_seen = frame.t
        limit = self.cfg.reserve.limit_ahrs_s
        if self._armed and frame.t - self._t_horizon > limit:
            self._disarm(f"предел резерва ECC: больше {limit:g} с без горизонта")

        # (18): кадр строится по прогнозу, на нём же измеряется горизонт
        res.ahrs = np.array([s.phi, s.theta])
        res.reserve = self._c.copy()
        a = -self.bias + self._c
        res.angles = res.ahrs + a
        res.jump, self._pending_jump = self._pending_jump, np.zeros(2)
        nf = res.frame = normalize_by_angles(frame.image, *res.angles, self.K, self.src_mask, self.R_bc)
        if not self._measure(frame):
            res.status, res.reason = AHRS_ONLY, "измерение по изображению на этом кадре отключено"
            return res

        hz = refine_by_horizon(nf, self.v0, self.gamma0, self.K, self._strobe(nf.image.shape[1]), self.cfg.horizon)
        captured, note = None, ""
        if not hz.valid and frame.t - self._t_seen > self.cfg.recapture.after_s:
            captured, note = self._recapture(nf, res)
        if hz.valid or captured:
            m = captured or hz
            measured = res.angles + (m.d_phi, m.d_theta)          # истинный угол по (16)
            z = res.ahrs - measured                               # z = b̂ − c − Δ
            before = self.bias
            restarted = self._restart_filters(z) if captured else np.zeros(2, bool)
            for flt, zi in zip(self.filters, z):
                flt.correct(zi)
            self._reset_reserve()
            self._armed, self._t_horizon, self._t_seen = self.cfg.reserve.limit_ahrs_s > 0, frame.t, frame.t
            self._candidates = []
            res.status = HORIZON
            res.set_measurement(m)
            if captured:
                # этот кадр построен по прежнему b̂ и на горизонт не выведен, исправится следующий
                res.status = AHRS_ONLY
                res.reason = "горизонт захвачен повторно, b̂ со следующего кадра исправлено на ({:+.2f}°, {:+.2f}°)".format(
                    *np.degrees(self.bias - before))
                res.bias_jump = np.where(restarted, self.bias - before, 0.0)
                if restarted.any():
                    axes = " и ".join(n for n, yes in zip(("крена", "дифферента"), restarted) if yes)
                    res.reason += f"; фильтр {axes} переинициализирован"
        elif self._armed and self._prev is not None:
            e = refine_by_ecc(nf, self._prev, self.K, self.cfg.reserve.min_cc, np.arctan(self.delta_z / self.K[1, 1]))
            res.set_measurement(e)
            if e.valid:
                # ECC сравнил кадры, построенные с разными поправками a; разность известна точно
                self._c = self._c + self._axes * ((e.d_phi, e.d_theta) + (a - self._prev_a))
                res.status, res.reason = ECC, hz.reason + note
            else:
                self._disarm(f"сбой ECC: {e.reason}")
                res.status, res.reason = AHRS_ONLY, f"{hz.reason}; {e.reason}{note}"
        else:
            res.status = AHRS_ONLY
            why = self._why_off if limit > 0 else "предел 0 с"
            res.reason = f"{hz.reason}; резерв ECC выключен: {why}{note}"
        res.bias = self.bias
        self._prev, self._prev_a = nf, a
        return res


class ImageEstimator:
    """Режим без AHRS. Измерение — по прогнозу, выходной кадр — по исправленному углу."""

    def __init__(self, K: np.ndarray, cfg: Config, reference: np.ndarray | None = None,
                 src_mask: np.ndarray | None = None):
        self.K, self.cfg, self.src_mask, self.R_bc = K, cfg, src_mask, cfg.camera.mount()
        self.delta_z = cfg.horizon.delta_z(K)
        self._axes = _axes_mask(cfg.reserve.ecc_axes_image)
        self._hold_pitch = cfg.reserve.ecc_axes_image == "roll"
        self._pitch_mean = LowPass(cfg.reserve.pitch_lpf_s)      # θ̄ по кадрам с горизонтом
        if reference is None:
            self.v0, self.gamma0 = cfg.camera.v0(K), 0.0
        else:
            hz = detect_horizon(to_gray(reference), K, None, src_mask, cfg.horizon)
            if not hz.valid:
                raise NoReferenceHorizonError(f"на эталонном кадре не найден горизонт ({hz.reason}). "
                                      "Возьмите другой эталон или запустите без эталона.")
            self.v0, self.gamma0 = hz.v_center, hz.gamma
        self._history: list[tuple[float, np.ndarray]] = []       # до двух последних (t, углы)
        self._prev: NormalizedFrame | None = None
        self._prev_image: np.ndarray | None = None               # исходный кадр, из которого построен _prev
        self._t_prev: float | None = None                        # время прошлого кадра с любым статусом
        self._t_horizon = NAN

    def _lose(self) -> None:
        """Углы потеряны: дальше горизонт ищется по всему кадру, как на первом."""
        self._history, self._prev, self._prev_image = [], None, None

    def _remember(self, frame: Frame, nf: NormalizedFrame, held: bool) -> None:
        """held — дифферент этого или прошлого кадра не измерен, а равен θ̄. Скачок между θ̄ и измеренным
        дифферентом — не движение, скорости из него не взять, поэтому прогноз берёт дифферент без экстраполяции."""
        angles = np.array([nf.phi, nf.theta])
        if held and self._history:
            t, prev = self._history[-1]
            self._history[-1] = (t, np.array([prev[0], angles[1]]))
        self._history = [*self._history, (frame.t, angles)][-2:]
        self._prev, self._prev_image = nf, frame.image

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
            nf = normalize_by_angles(image, *angles, self.K, self.src_mask, self.R_bc)
            m = measure(nf, k)
            if not m.valid:
                if last is not None:
                    m.reason = f"не подтвердилось на итерации {k + 1}: {m.reason}"
                return None, m
            if max(abs(m.d_phi), abs(m.d_theta)) < np.radians(p.tol_deg):
                return nf, m
            angles, last = angles + (m.d_phi, m.d_theta), m
        return normalize_by_angles(image, *angles, self.K, self.src_mask, self.R_bc), last

    def _by_horizon(self, image, start, full: bool):
        return self._iterate(image, start, lambda nf, k: refine_by_horizon(
            nf, self.v0, self.gamma0, self.K, None if full and k == 0 else self.delta_z, self.cfg.horizon))

    def _search_everywhere(self, image, start, failed: Correction):
        """Повтор поиска по всему кадру. При неудаче остаётся причина первого отказа."""
        nf, m = self._by_horizon(image, start, True)
        return (nf, m) if nf is not None else (None, failed)

    def _by_ecc(self, image, start):
        """Совмещение с прошлым кадром. При ecc_axes_image = roll измеряется только крен, дифферент равен θ̄.

        Прошлый кадр тогда тоже строится с дифферентом θ̄. Иначе на первом кадре без горизонта ECC увидел бы
        сдвиг на θ − θ̄, а это вся амплитуда качки.
        """
        step, prev = np.arctan(self.delta_z / self.K[1, 1]), self._prev
        if self._hold_pitch:
            mean = self._pitch_mean.value
            start = np.array([start[0], mean])
            if prev.theta != mean:
                prev = normalize_by_angles(self._prev_image, prev.phi, mean, self.K, self.src_mask, self.R_bc)

        def measure(nf, _):
            m = refine_by_ecc(nf, prev, self.K, self.cfg.reserve.min_cc, step)
            m.d_phi, m.d_theta = self._axes * (m.d_phi, m.d_theta)
            return m

        return self._iterate(image, start, measure)

    def process(self, frame: Frame) -> FrameResult:
        res = FrameResult(frame.index, frame.t, frame.name, FAILED)
        start, full = self._predict(frame.t)
        dt, self._t_prev = 0.0 if self._t_prev is None else frame.t - self._t_prev, frame.t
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
            if self._pitch_mean.value is None:
                res.reason += "; резерва ECC нет: горизонта ещё не было, крен и средний дифферент θ̄ неизвестны"
            elif self._prev is None:
                res.reason += "; резерва ECC нет: углы потеряны, нужен горизонт"
            elif frame.t - self._t_horizon > limit:
                res.reason += f"; предел резерва ECC: больше {limit:g} с без горизонта"
            else:
                nf, e = self._by_ecc(frame.image, start)
                res.set_measurement(e)
                if nf is not None:
                    res.status = ECC
                    if self._hold_pitch:
                        res.reason += f"; дифферент не измерен, взят средний θ̄ = {np.degrees(nf.theta):+.2f}°"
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
        if res.status == HORIZON:
            self._pitch_mean.update(nf.theta, dt)                # время без горизонта θ̄ не старит
        self._remember(frame, nf, held=self._hold_pitch and (in_reserve or res.status == ECC))
        return res
