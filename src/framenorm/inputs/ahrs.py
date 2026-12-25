"""Источник углов MRU/AHRS.

После чтения углы приведены к соглашению документа (п. 1.1): X — в нос, Y — на правый борт,
Z — вниз; крен положителен при опускании правого борта, дифферент — при подъёме носа.
Время приведено к часам камеры.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import AhrsConfig

REQUIRED = ("t", "roll", "pitch")
OPTIONAL = ("yaw", "p", "q", "r", "ax", "ay", "az", "v_log")
NO_DATA = "нет данных AHRS"


class AhrsError(ValueError):
    """Данные AHRS не читаются."""


@dataclass(frozen=True)
class AhrsSample:
    valid: bool
    phi: float = float("nan")       # рад
    theta: float = float("nan")
    reason: str = ""


class AhrsSource(Protocol):
    def sample(self, t: float) -> AhrsSample:
        """Углы на момент t по часам камеры."""
        ...


class ArrayAhrsSource:
    """Углы из массивов: линейная интерполяция, контроль диапазона и разрывов.

    phi, theta — в радианах, уже в соглашении документа; t — по часам камеры.
    """

    def __init__(self, t, phi, theta, max_gap_s: float = 0.1, extra: dict[str, np.ndarray] | None = None):
        self.t = np.asarray(t, float)
        self.phi = np.asarray(phi, float)
        self.theta = np.asarray(theta, float)
        self.max_gap_s = max_gap_s
        self.extra = extra or {}
        if len(self.t) == 0:
            raise AhrsError("в данных AHRS нет ни одной строки с углами")

    def sample(self, t: float) -> AhrsSample:
        eps = 1e-6
        ts = self.t
        if t < ts[0] - eps or t > ts[-1] + eps:
            return AhrsSample(False, reason=f"{NO_DATA}: t = {t:.3f} с вне диапазона {ts[0]:.3f}…{ts[-1]:.3f} с")
        i = int(np.clip(np.searchsorted(ts, t), 1, max(len(ts) - 1, 1)))
        for j in (i - 1, min(i, len(ts) - 1)):
            if abs(ts[j] - t) <= eps:          # момент кадра совпал с отсчётом, интерполяция не нужна
                return AhrsSample(True, float(self.phi[j]), float(self.theta[j]))
        gap = ts[i] - ts[i - 1]
        if gap > self.max_gap_s + eps:         # шаг ровно 0,1 с в двоичной записи бывает чуть больше 0,1
            return AhrsSample(False, reason=f"{NO_DATA}: разрыв {gap:.2f} с")
        w = (t - ts[i - 1]) / gap
        return AhrsSample(True, float((1 - w) * self.phi[i - 1] + w * self.phi[i]),
                          float((1 - w) * self.theta[i - 1] + w * self.theta[i]))


def read_columns(path, extra: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Столбцы t, roll, pitch и те из необязательных (OPTIONAL и extra), что есть в файле."""
    p = Path(path)
    if not p.is_file():
        raise AhrsError(f"файл AHRS не найден: {p}")
    with p.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, skipinitialspace=True)
        names = [n.strip() for n in (reader.fieldnames or [])]
        reader.fieldnames = names
        missing = [n for n in REQUIRED if n not in names]
        if missing:
            raise AhrsError(f"{p}: нет столбцов {', '.join(missing)}; есть {', '.join(names)}")
        cols = {n: [] for n in REQUIRED + tuple(n for n in OPTIONAL + extra if n in names)}
        for row in reader:
            try:
                values = {n: float(row[n]) if (row[n] or "").strip() else float("nan") for n in cols}
            except ValueError:
                raise AhrsError(f"{p}, строка {reader.line_num}: не число") from None
            if any(np.isnan(values[n]) for n in REQUIRED):
                continue                       # пропуск в данных станет разрывом
            if cols["t"] and values["t"] <= cols["t"][-1]:
                raise AhrsError(f"{p}, строка {reader.line_num}: время не возрастает")
            for n, x in values.items():
                cols[n].append(x)
    return {n: np.array(x, float) for n, x in cols.items()}


class CsvAhrsSource(ArrayAhrsSource):
    """CSV t,roll,pitch с необязательными столбцами yaw, p, q, r, ax, ay, az, v_log.

    Порядок приведения: перестановка roll/pitch → знаки → единицы → углы установки → сдвиг времени.
    Необязательные столбцы хранятся в extra как есть, для будущего модуля 3.
    """

    def __init__(self, path, cfg: AhrsConfig | None = None):
        cfg = cfg or AhrsConfig()
        cols = read_columns(path)
        roll, pitch = cols["roll"], cols["pitch"]
        if cfg.swap_roll_pitch:
            roll, pitch = pitch, roll
        scale = np.pi / 180.0 if cfg.units == "deg" else 1.0
        phi = cfg.sign_roll * roll * scale + np.radians(cfg.mount_roll_deg)
        theta = cfg.sign_pitch * pitch * scale + np.radians(cfg.mount_pitch_deg)
        super().__init__(cols["t"] + cfg.time_shift_s, phi, theta, cfg.max_gap_s,
                         {n: cols[n] for n in OPTIONAL if n in cols})
