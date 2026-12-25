"""Общее для тестов последовательностей: рендер с кэшем и прогон оценщика."""
from dataclasses import replace
from functools import lru_cache
from itertools import groupby

import numpy as np

from framenorm.config import Config
from framenorm.inputs.ahrs import ArrayAhrsSource
from framenorm.synth.sequence import SequenceSpec, ahrs_series_deg, render_frame, true_angles_deg

BASE = SequenceSpec(width=640, height=360, duration_s=6.0, fps=10)

# Детектор без эталона смещён до ~1 px (п. 1.3 TASK.md). У одиночного кадра без сглаживания
# к этому добавляется ступенька пикселя, до 0.5 px, когда горизонт параллелен строкам.
PX_DEG = float(np.degrees(1.0 / BASE.K[1, 1]))
MEAN_TOL, FRAME_TOL = 1.0 * PX_DEG, 1.5 * PX_DEG


@lru_cache(maxsize=None)
def _frame(spec: SequenceSpec, index: int):
    return render_frame(spec, index)


def frames(spec: SequenceSpec, indices=None) -> list:
    """Кадры последовательности (все или с номерами indices). Одинаковые кадры общие для разных тестов."""
    plain = SequenceSpec(width=spec.width, height=spec.height, fps=spec.fps, wave_gain=spec.wave_gain,
                         pitch_mean_deg=spec.pitch_mean_deg, mount_deg=spec.mount_deg)
    return [_frame(replace(plain, base_fog=round(spec.fog_at(i / spec.fps), 6)), i)
            for i in (range(spec.n_frames) if indices is None else indices)]


def lost_part(results) -> list:
    """Кадры от первого без горизонта до последнего без горизонта."""
    idx = [i for i, r in enumerate(results) if r.status != "horizon"]
    return results[idx[0]:idx[-1] + 1]


def ahrs_source(spec: SequenceSpec, max_gap_s: float = 0.1, drop=None) -> ArrayAhrsSource:
    t, roll, pitch = ahrs_series_deg(spec)
    keep = np.ones(t.size, bool) if drop is None else ~((t > drop[0]) & (t < drop[1]))
    return ArrayAhrsSource(t[keep], np.radians(roll[keep]), np.radians(pitch[keep]), max_gap_s)


def config(spec: SequenceSpec, **reserve) -> Config:
    """Конфигурация по умолчанию для сцены; reserve — явные пределы резерва ECC."""
    cfg = Config()
    cfg.camera.f_px = float(spec.K[0, 0])
    cfg.camera.r_bc = [] if spec.R_bc is None else spec.R_bc.ravel().tolist()
    cfg.reserve = replace(cfg.reserve, **reserve)
    return cfg


def order(results) -> list[str]:
    """Порядок статусов без повторов."""
    return [k for k, _ in groupby(r.status for r in results)]


def errors_deg(spec: SequenceSpec, results) -> np.ndarray:
    """Ошибка углов, по которым построены кадры: N×2, градусы; NaN для failed."""
    truth = np.column_stack(true_angles_deg(spec, [r.t for r in results]))
    return np.degrees([r.angles for r in results]) - truth
