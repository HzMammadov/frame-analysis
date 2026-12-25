"""Синтетическая последовательность."""
from dataclasses import replace

import numpy as np
import pytest

from framenorm.core.geometry import camera_matrix
from framenorm.inputs.ahrs import CsvAhrsSource, read_columns
from framenorm.inputs.frames import ImageFolderSource
from framenorm.synth.scene import render_scene
from framenorm.synth.sequence import (SequenceSpec, SyntheticSource, ahrs_series_deg, true_angles_deg, true_bias_deg, write_dataset_files,
                                      write_sequence)

SMALL = SequenceSpec(width=160, height=90, duration_s=1.0, fps=10)


def test_motion_parameters():
    t = np.linspace(0, 6, 6001)
    roll, pitch = true_angles_deg(SMALL, t)
    assert roll.max() == pytest.approx(8, abs=1e-3) and pitch.max() == pytest.approx(3, abs=1e-3)
    assert roll[0] == pytest.approx(roll[-1], abs=1e-9)                      # период 6 с
    assert abs(np.corrcoef(roll, pitch)[0, 1]) < 0.9                         # есть сдвиг фазы


def test_ahrs_series():
    spec = replace(SMALL, duration_s=20.0)
    t, roll, pitch = ahrs_series_deg(spec)
    assert np.diff(t) == pytest.approx(0.01)
    err_roll, err_pitch = roll - true_angles_deg(spec, t)[0], pitch - true_angles_deg(spec, t)[1]
    first = t < 2
    assert err_roll[first].mean() == pytest.approx(0.3, abs=0.01)
    assert err_pitch[first].mean() == pytest.approx(-0.3, abs=0.01)
    noise = err_roll - true_bias_deg(spec, t)[0]
    assert noise.std() == pytest.approx(spec.ahrs_noise_deg, rel=0.1)
    assert err_roll[t > 18].mean() - err_roll[first].mean() == pytest.approx(0.036, abs=0.01)   # дрейф


def test_waves_change_with_time():
    """Меняется только море; за секунду рисунок волн заметно меняется, за две — почти весь."""
    K = camera_matrix(320, 180)
    a, b, c = (render_scene(320, 180, K, supersample=1, noise_sigma=0, wave_gain=3, wave_t=t).astype(float)
               for t in (0.0, 1.0, 2.0))
    assert np.array_equal(a[:85], b[:85])

    def correlation(x, y):
        tx, ty = ((g[100:] - g[100:].mean(axis=1, keepdims=True)).ravel() for g in (x, y))
        return np.corrcoef(tx, ty)[0, 1]

    assert 0.9 > correlation(a, b) > correlation(a, c)
    assert correlation(a, c) < 0.5


def test_written_sequence_is_readable(tmp_path):
    out = tmp_path / "последовательность"
    write_sequence(SMALL, out)
    saved = list(ImageFolderSource(out / "frames", timestamps=out / "frames.csv"))
    direct = list(SyntheticSource(SMALL))
    assert len(saved) == len(direct) == 10
    assert all(np.array_equal(a.image, b.image) and abs(a.t - b.t) < 1e-6 for a, b in zip(saved, direct))
    ahrs = CsvAhrsSource(out / "ahrs.csv")
    assert all(ahrs.sample(f.t).valid for f in saved)


def test_bias_jump_is_written_to_truth(tmp_path):
    """Скачок смещения попадает и в показания AHRS, и в truth.csv."""
    spec = replace(SMALL, bias_pitch_deg=0.3, bias_jump_s=0.5, bias_jump_deg=(0.0, -0.15), drift_deg_per_s=0.0, ahrs_noise_deg=0.0)
    write_dataset_files(spec, tmp_path)
    truth, ahrs = read_columns(tmp_path / "truth.csv", ("bias_pitch",)), read_columns(tmp_path / "ahrs.csv")
    assert truth["bias_pitch"].round(6).tolist() == [0.3] * 5 + [0.15] * 5
    error = np.interp(truth["t"], ahrs["t"], ahrs["pitch"]) - truth["pitch"]
    assert np.allclose(error, truth["bias_pitch"], atol=2e-3)
