"""Синтетическая последовательность: качка, кадры, показания AHRS, истинные углы.

Море в сцене плоское и бесконечное, понижения горизонта в ней нет, поэтому в конфигурации
для таких данных camera.height_m = 0.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..core.geometry import camera_matrix, mount_rotation
from ..inputs.dataset import write_dataset
from ..inputs.frames import Frame
from ..inputs.imageio import write_image
from .scene import render_scene


@dataclass(frozen=True)
class SequenceSpec:
    width: int = 640
    height: int = 360
    f_px: float | None = None
    duration_s: float = 10.0
    fps: float = 10.0
    # качка
    roll_amp_deg: float = 8.0
    roll_period_s: float = 6.0
    pitch_amp_deg: float = 3.0
    pitch_period_s: float = 6.0
    pitch_phase_deg: float = 60.0
    pitch_mean_deg: float = 0.0          # ходовой дифферент
    mount_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)   # установка камеры φ₀, θ₀, ψ₀ относительно судна
    # AHRS: показание = истинный угол + смещение + дрейф·t + белый шум
    ahrs_rate_hz: float = 100.0
    bias_roll_deg: float = 0.3
    bias_pitch_deg: float = -0.3
    drift_deg_per_s: float = 0.002
    bias_jump_s: float | None = None     # момент скачка смещения, с
    bias_jump_deg: tuple[float, float] = (0.0, 0.0)   # скачок смещения крена и дифферента
    ahrs_noise_deg: float = 0.02
    # дымка: отрезок [начало, конец), с; в начале густеет, в конце редеет за fog_ramp_s
    fog_interval: tuple[float, float] | None = None
    fog_level: float = 1.5               # горизонт закрыт полностью
    fog_ramp_s: float = 1.0
    base_fog: float = 0.0
    noise_sigma: float = 2.0
    wave_gain: float = 3.0               # контраст волн как на реальных кадрах
    supersample: int = 1                 # 2 — мелкие гребни не гасятся, ближе к реальным кадрам, но в 4 раза дольше
    seed: int = 7

    @property
    def K(self) -> np.ndarray:
        return camera_matrix(self.width, self.height, self.f_px)

    @property
    def R_bc(self) -> np.ndarray | None:
        return mount_rotation(*np.radians(self.mount_deg)) if any(self.mount_deg) else None

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))

    @property
    def frame_times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.fps

    def fog_at(self, t: float) -> float:
        """Густота дымки. Мгновенной дымка не бывает: ECC не совместил бы ясный кадр с закрытым."""
        if self.fog_interval is None or not self.fog_interval[0] <= t < self.fog_interval[1]:
            return self.base_fog
        edge = min(t - self.fog_interval[0], self.fog_interval[1] - t)
        share = 1.0 if self.fog_ramp_s <= 0 else min(1.0, edge / self.fog_ramp_s)
        return self.base_fog + (self.fog_level - self.base_fog) * share


def true_angles_deg(spec: SequenceSpec, t) -> tuple[np.ndarray, np.ndarray]:
    """Истинные крен и дифферент на моменты t, градусы."""
    t = np.asarray(t, float)
    roll = spec.roll_amp_deg * np.sin(2 * np.pi * t / spec.roll_period_s)
    pitch = spec.pitch_mean_deg + spec.pitch_amp_deg * np.sin(
        2 * np.pi * t / spec.pitch_period_s + np.radians(spec.pitch_phase_deg))
    return roll, pitch


def true_bias_deg(spec: SequenceSpec, t) -> tuple[np.ndarray, np.ndarray]:
    """Истинное смещение AHRS b = φ_AHRS − φ_ист без белого шума, градусы."""
    t = np.asarray(t, float)
    drift = spec.drift_deg_per_s * t
    after = 0.0 if spec.bias_jump_s is None else (t >= spec.bias_jump_s).astype(float)
    return (spec.bias_roll_deg + drift + spec.bias_jump_deg[0] * after,
            spec.bias_pitch_deg + drift + spec.bias_jump_deg[1] * after)


def ahrs_series_deg(spec: SequenceSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Показания AHRS: t, крен, дифферент (градусы). Запись чуть длиннее видео с обеих сторон."""
    dt = 1.0 / spec.ahrs_rate_hz
    t = np.arange(-5, int(np.ceil(spec.duration_s / dt)) + 6) * dt
    rng = np.random.default_rng(spec.seed + 1000)
    roll, pitch = true_angles_deg(spec, t)
    b_roll, b_pitch = true_bias_deg(spec, t)
    return (t, roll + b_roll + rng.normal(0, spec.ahrs_noise_deg, t.size),
            pitch + b_pitch + rng.normal(0, spec.ahrs_noise_deg, t.size))


def frame_name(index: int) -> str:
    return f"frame_{index:06d}.png"


def render_frame(spec: SequenceSpec, index: int) -> Frame:
    t = index / spec.fps
    roll, pitch = true_angles_deg(spec, t)
    img = render_scene(spec.width, spec.height, spec.K, float(np.radians(roll)), float(np.radians(pitch)),
                       seed=spec.seed, noise_seed=index + 1, noise_sigma=spec.noise_sigma,
                       fog=spec.fog_at(t),
                       supersample=spec.supersample, wave_t=t, wave_gain=spec.wave_gain, R_bc=spec.R_bc)
    return Frame(index, t, img, frame_name(index))


class SyntheticSource:
    """Источник кадров: рендерит последовательность на лету."""

    def __init__(self, spec: SequenceSpec):
        self.spec = spec

    def __len__(self) -> int:
        return self.spec.n_frames

    def __iter__(self) -> Iterator[Frame]:
        for i in range(self.spec.n_frames):
            yield render_frame(self.spec, i)


def write_dataset_files(spec: SequenceSpec, out, meta: dict | None = None) -> list[str]:
    """Всё, кроме кадров: frames.csv, camera.yaml, ahrs.csv, truth.csv, meta.json. Возвращает имена кадров."""
    t = spec.frame_times
    names = [frame_name(i) for i in range(spec.n_frames)]
    K = spec.K
    camera = {"width": spec.width, "height": spec.height, "f": float(K[0, 0]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
              "dist": [], "cam_height": 0.0, **({} if spec.R_bc is None else {"R_bc": spec.R_bc.tolist()})}
    write_dataset(out, names, t, camera, {
        "source": "синтетика, framenorm.synth", "units": "углы в градусах, время в секундах",
        "axes": "по документу: крен > 0 — правый борт опущен, дифферент > 0 — нос поднят", "time_shift_s": 0.0,
        "corrections": [], "notes": "море плоское, понижения горизонта нет, поэтому cam_height = 0",
        "spec": asdict(spec), **(meta or {})},
        ahrs=dict(zip(("t", "roll", "pitch"), ahrs_series_deg(spec))),
        truth=dict(zip(("t", "roll", "pitch", "bias_roll", "bias_pitch"),
                       (t, *true_angles_deg(spec, t), *true_bias_deg(spec, t)))))
    return names


def write_sequence(spec: SequenceSpec, out) -> None:
    """Сохраняет последовательность как набор данных единого формата (inputs/dataset.py)."""
    write_dataset_files(spec, out)
    for fr in SyntheticSource(spec):
        write_image(Path(out) / "frames" / fr.name, fr.image)
