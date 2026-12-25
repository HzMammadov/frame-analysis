"""Конфигурация: YAML → dataclass. Пример с пояснениями — configs/example.yaml.

Здесь углы в градусах, потому что это ввод. В радианы их переводят методы ниже.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np
import yaml

from .core.geometry import camera_matrix, horizon_row
from .core.horizon import HorizonParams


class ConfigError(ValueError):
    """Ошибка в конфигурации."""


@dataclass
class CameraConfig:
    f_px: float | None = None            # None — 1000·ширина/1920
    cx_px: float | None = None           # None — центр кадра
    cy_px: float | None = None
    distortion: list[float] = field(default_factory=list)   # k1, k2, p1, p2[, k3]; пусто — дисторсии нет
    height_m: float = 0.0                # высота камеры над водой; 0 — без поправки на понижение
    r_bc: list[float] = field(default_factory=list)   # поворот камера → судно, 3×3 по строкам; пусто — камера смотрит в нос ровно

    def matrix(self, width: int, height: int) -> np.ndarray:
        return camera_matrix(width, height, self.f_px, self.cx_px, self.cy_px)

    def mount(self) -> np.ndarray | None:
        """Матрица R_bc или None, если установка не задана."""
        return np.array(self.r_bc).reshape(3, 3) if self.r_bc else None

    def v0(self, K: np.ndarray) -> float:
        return horizon_row(K, self.height_m)


@dataclass
class AhrsConfig:
    units: str = "deg"                   # deg | rad
    swap_roll_pitch: bool = False        # выполняется до знаков
    sign_roll: int = 1
    sign_pitch: int = 1
    mount_roll_deg: float = 0.0          # φ₀: угол камеры = угол прибора + φ₀
    mount_pitch_deg: float = 0.0         # θ₀
    time_shift_s: float = 0.0            # время камеры = время AHRS + сдвиг
    max_gap_s: float = 0.1               # больший разрыв не интерполируется


@dataclass
class FilterConfig:
    """(17), п. 5.3; числа — из п. 5.5."""
    q_deg2_per_s: float = 0.00012        # (0.002°)² на такт при 30 Гц = 1.2e-4 град²/с
    sigma_phi_deg: float = 0.064         # √r для крена
    sigma_theta_deg: float = 0.086       # √r для дифферента
    p0_deg: float = 1.0                  # √P₀


@dataclass
class HorizonConfig(HorizonParams):
    band_px: float = 25.0                # Δ_z при f = 1000 px, масштабируется пропорционально f

    def delta_z(self, K: np.ndarray) -> float:
        return self.band_px * K[1, 1] / 1000.0


@dataclass
class ReserveConfig:
    """Резерв ECC, п. 5.4. Предел — сколько секунд он может работать без горизонта; 0 — резерв выключен."""
    limit_ahrs_s: float = 0.0            # с AHRS: угол φ_AHRS − b̂ уходит медленнее, чем цепочка ECC
    limit_image_s: float = 10.0          # без AHRS: дрейф ~0.5° за 10 с (п. 5.5)
    # Что поправляет ECC: both — крен и дифферент, roll — только крен (experiments/ecc_*.py)
    ecc_axes_ahrs: str = "roll"          # дифферент — φ_AHRS − b̂: ECC в дымке уводит его на градусы
    ecc_axes_image: str = "roll"         # дифферент — средний θ̄ по кадрам с горизонтом
    pitch_lpf_s: float = 5.0             # T_ф сглаживания θ̄, (5), п. 2.3: 3–8 с; 0 — держать последний дифферент
    min_cc: float = 0.5                  # меньшая корреляция — совмещение не удалось


@dataclass
class RecaptureConfig:
    """Повторный захват горизонта, ушедшего из строба (режим с AHRS)."""
    after_s: float = 2.0                 # сколько секунд горизонта нет в стробе до поиска по всему кадру
    frames: int = 3                      # сколько кадров подряд должны дать согласованную линию
    sigma_v_px: float = 1.5              # СКО детектора по высоте при f = 1000 px (п. 5.5), пропорционально f
    min_tol_px: float = 2.0              # допуск на разброс линии не меньше этого, px кадра

    def tol(self, K: np.ndarray) -> float:
        """Допустимый разброс линии на краях кадра, px: 3·√2·σ_v. √2 — потому что сравниваются два измерения."""
        return max(self.min_tol_px, 3.0 * np.sqrt(2.0) * self.sigma_v_px * K[1, 1] / 1000.0)


@dataclass
class ImageOnlyConfig:
    max_interval_s: float = 0.5          # при большем интервале горизонт ищется по всему кадру
    extrapolate: bool = True             # прогноз по двум предыдущим кадрам, иначе — углы предыдущего
    max_iter: int = 3
    tol_deg: float = 0.005


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    ahrs: AhrsConfig = field(default_factory=AhrsConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    horizon: HorizonConfig = field(default_factory=HorizonConfig)
    reserve: ReserveConfig = field(default_factory=ReserveConfig)
    recapture: RecaptureConfig = field(default_factory=RecaptureConfig)
    image_only: ImageOnlyConfig = field(default_factory=ImageOnlyConfig)

    def validate(self) -> "Config":
        def need(ok: bool, text: str) -> None:
            if not ok:
                raise ConfigError(text)

        c, a, f, h, r, i = self.camera, self.ahrs, self.filter, self.horizon, self.reserve, self.image_only
        need(c.f_px is None or c.f_px > 0, "camera.f_px должно быть больше 0")
        need(c.height_m >= 0, "camera.height_m не может быть отрицательной")
        need(len(c.distortion) in (0, 4, 5, 8, 12, 14), "camera.distortion: нужно 4, 5, 8, 12 или 14 коэффициентов OpenCV")
        need(len(c.r_bc) in (0, 9), "camera.r_bc: нужна матрица 3×3")
        R = c.mount()
        need(R is None or (np.allclose(R @ R.T, np.eye(3), atol=1e-4) and np.linalg.det(R) > 0),
             "camera.r_bc: это не матрица поворота")
        need(a.units in ("deg", "rad"), "ahrs.units: deg или rad")
        need(a.sign_roll in (1, -1) and a.sign_pitch in (1, -1), "ahrs.sign_roll и ahrs.sign_pitch: 1 или -1")
        need(a.max_gap_s > 0, "ahrs.max_gap_s должно быть больше 0")
        need(f.q_deg2_per_s >= 0, "filter.q_deg2_per_s не может быть отрицательным")
        need(min(f.sigma_phi_deg, f.sigma_theta_deg, f.p0_deg) > 0, "filter: sigma_*_deg и p0_deg должны быть больше 0")
        need(h.band_px > 0, "horizon.band_px должно быть больше 0")
        need({r.ecc_axes_ahrs, r.ecc_axes_image} <= {"both", "roll"}, "reserve.ecc_axes_ahrs и ecc_axes_image: both или roll")
        need(min(r.limit_ahrs_s, r.limit_image_s) >= 0, "reserve: limit_ahrs_s и limit_image_s не могут быть отрицательными")
        rc = self.recapture
        need(r.pitch_lpf_s >= 0, "reserve.pitch_lpf_s не может быть отрицательным")
        need(rc.after_s >= 0 and rc.frames >= 1 and rc.sigma_v_px >= 0 and rc.min_tol_px > 0,
             "recapture: after_s >= 0, frames >= 1, sigma_v_px >= 0 и min_tol_px > 0")
        need(i.max_interval_s > 0 and i.max_iter >= 1, "image_only: max_interval_s > 0 и max_iter >= 1")
        return self


def _convert(value, current, name: str):
    """Приводит значение из YAML к типу поля. current — значение по умолчанию."""
    try:
        if isinstance(current, bool):
            if not isinstance(value, bool):
                raise TypeError
            return value
        if isinstance(current, int):
            if isinstance(value, bool) or float(value) != int(value):
                raise TypeError
            return int(value)
        if isinstance(current, list):
            return [float(x) for x in np.ravel(value if value is not None else [])]
        if isinstance(current, str):
            return str(value)
        if value is None:
            if current is not None:
                raise TypeError
            return None
        if isinstance(value, bool):
            raise TypeError
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name}: недопустимое значение {value!r}") from None


def _fill(obj, data, prefix: str = "") -> None:
    if data is None:
        return
    if not isinstance(data, dict):
        raise ConfigError(f"{prefix or 'конфигурация'}: ожидался раздел с параметрами")
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        full = f"{prefix}.{key}" if prefix else str(key)
        if key not in names:
            raise ConfigError(f"неизвестный параметр {full}; допустимы: {', '.join(sorted(names))}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _fill(current, value, full)
        else:
            setattr(obj, key, _convert(value, current, full))


def load_config(path=None, overrides: dict | None = None, dataset: dict | None = None) -> Config:
    """Читает YAML, затем применяет параметры набора данных и переопределения из командной строки.

    overrides и dataset — {"camera.f_px": 900, …}; значения None пропускаются (аргумент не задан).
    """
    cfg = Config()
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"файл конфигурации не найден: {p}")
        try:
            _fill(cfg, yaml.safe_load(p.read_text(encoding="utf-8-sig")))
        except yaml.YAMLError as e:
            raise ConfigError(f"{p}: ошибка YAML: {e}") from None
    for name, value in [*(dataset or {}).items(), *(overrides or {}).items()]:
        if value is not None:
            section, key = name.split(".")
            _fill(cfg, {section: {key: value}})
    return cfg.validate()
