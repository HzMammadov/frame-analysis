"""Режим без AHRS: углы только по изображению."""
from dataclasses import replace

import numpy as np
import pytest
from seqtools import BASE, FRAME_TOL, MEAN_TOL, config, errors_deg, frames, order

from framenorm.inputs.estimator import ImageEstimator, NoReferenceHorizonError
from framenorm.inputs.lowpass import LowPass
from framenorm.synth.scene import render_scene
from framenorm.synth.sequence import true_angles_deg


def run(spec, reference=None, pick=slice(None), reserve=None, **image_only):
    cfg = config(spec, **(reserve or {}))
    for k, v in image_only.items():
        setattr(cfg.image_only, k, v)
    est = ImageEstimator(spec.K, cfg, reference)
    return [est.process(f) for f in frames(spec)[pick]]


def _reference(**kw):
    return render_scene(BASE.width, BASE.height, BASE.K, supersample=2, noise_seed=999, wave_gain=3, **kw)


@pytest.mark.parametrize("extrapolate", [True, False])
def test_clear_sequence(extrapolate):
    res = run(replace(BASE, duration_s=4.0), extrapolate=extrapolate)
    assert order(res) == ["horizon"]
    err = np.abs(errors_deg(BASE, res))
    assert np.all(err.max(axis=0) < (0.08, FRAME_TOL))
    assert err[:, 1].mean() < MEAN_TOL


def test_reference_removes_detector_offset():
    res = run(replace(BASE, duration_s=2.0), reference=_reference())
    assert order(res) == ["horizon"]
    assert np.abs(errors_deg(BASE, res)[:, 1].mean()) < 0.05


def test_reference_without_horizon_stops_with_hint():
    with pytest.raises(NoReferenceHorizonError, match="без эталона"):
        run(BASE, reference=_reference(fog=1.5))


def test_fog_ecc_then_failed_then_horizon():
    spec = replace(BASE, fog_interval=(1.5, 5.0))
    res = run(spec, reserve={"limit_image_s": 1.0})
    assert order(res) == ["horizon", "ecc", "failed", "horizon"]
    for r in res:
        assert (r.frame is None) == (r.status == "failed")
        assert r.reason or r.status == "horizon"
    back = [r for r in res if r.t >= 5.0]
    assert np.abs(errors_deg(spec, back)).max() < FRAME_TOL


@pytest.mark.parametrize("axes, limit_deg", [("both", 2.5), ("roll", 6.0)])
def test_short_fog_is_bridged_by_ecc(axes, limit_deg):
    spec = replace(BASE, fog_interval=(1.5, 4.5))
    res = run(spec, reserve={"ecc_axes_image": axes})
    assert order(res) == ["horizon", "ecc", "horizon"]
    fog = np.abs(errors_deg(spec, [r for r in res if r.status == "ecc"])).max(axis=0)
    # both: ECC дрейфует — видит бегущие волны и границу дымки, которая отходит от горизонта, пока дымка
    # густеет, и возвращается, когда редеет. Пик ошибки θ ≈ 2.2°. roll: ошибка θ — сама качка, размах 6°
    assert fog[0] < 0.5 and 0.1 < fog[1] < limit_deg
    back = [r for r in res if r.t >= 4.5]
    assert np.abs(errors_deg(spec, back)).max() < FRAME_TOL


# --- дифферент в дымке: средний θ̄ ---

def test_low_pass_step_and_ripple():
    """(5), п. 2.3: скачок отрабатывается за T_ф на 63 %, качка с периодом 6 с ослабляется в √(1 + (ωT)²) раз."""
    step, wave, w = LowPass(5.0), LowPass(5.0), 2 * np.pi / 6
    step.update(0.0, 0.0)
    assert [step.update(1.0, 0.1) for _ in range(50)][-1] == pytest.approx(1 - np.exp(-1))
    out = np.array([wave.update(2.0 + 3.0 * np.sin(w * k / 10), 0.1) for k in range(600)])[-60:]
    assert out.mean() == pytest.approx(2.0, abs=0.01)
    assert np.ptp(out) / 2 == pytest.approx(3.0 / np.hypot(1, 5 * w), rel=0.05)


@pytest.mark.parametrize("time_const", [5.0, 0.0])
def test_pitch_in_fog_is_the_smoothed_one(time_const):
    """По умолчанию дифферент в дымке равен θ̄, крен по-прежнему ведёт ECC. T_ф = 0 — последний дифферент."""
    spec = replace(BASE, duration_s=4.0, fog_interval=(1.5, 9.0))
    res = run(spec, reserve={"pitch_lpf_s": time_const})
    assert order(res) == ["horizon", "ecc"]
    clear, lost = [r for r in res if r.status == "horizon"], [r for r in res if r.status == "ecc"]
    mean, gain = clear[0].angles[1], 1 - np.exp(-0.1 / time_const) if time_const else 1.0
    for r in clear[1:]:
        mean += gain * (r.angles[1] - mean)
    assert np.array([r.angles[1] for r in lost]) == pytest.approx(mean, abs=1e-9)
    assert np.abs(errors_deg(spec, lost)[:, 0]).max() < 0.5
    assert all("взят средний θ̄" in r.reason for r in lost)


def test_pitch_mean_follows_trim_and_survives_fog():
    """Ходовой дифферент 2°: в дымке держится он, а не ноль. Время в дымке θ̄ не старит."""
    spec = replace(BASE, duration_s=12.0, pitch_mean_deg=2.0, fog_interval=(9.0, 11.0))
    # до дымки хватает редких кадров: при интервале больше 0.5 с горизонт ищется по всему кадру
    pick = [i for i in range(spec.n_frames) if i % 6 == 0 or i >= 87]
    est = ImageEstimator(spec.K, config(spec))
    res = [est.process(f) for f in frames(spec, pick)]
    assert order(res) == ["horizon", "ecc", "horizon"]
    held = {float(np.degrees(r.angles[1])) for r in res if r.status == "ecc"}
    assert len(held) == 1 and held.pop() == pytest.approx(2.0, abs=0.25 * spec.pitch_amp_deg)
    last = [r for r in res if r.status == "ecc"][-1]
    back = res[res.index(last) + 1:]
    assert np.abs(errors_deg(spec, back)).max() < FRAME_TOL
    mean = last.angles[1]
    for r in back:                                             # шаг фильтра — 0.1 с, а не вся пауза
        mean += (1 - np.exp(-0.1 / 5.0)) * (r.angles[1] - mean)
    assert est._pitch_mean.value == pytest.approx(mean, abs=1e-9)


def test_first_frame_in_fog_waits_for_horizon():
    """Ясных кадров не было: неизвестны и θ̄, и крен, ECC не от чего отсчитывать. Кадр — failed с причиной."""
    res = run(replace(BASE, duration_s=2.0, fog_interval=(-5.0, 1.0)))
    assert order(res) == ["failed", "horizon"]
    assert all("средний дифферент θ̄ неизвестны" in r.reason for r in res if r.status == "failed")


def test_sudden_jump_is_found_in_the_same_frame():
    """Рывок на 7° за 0.1 с: горизонт вне строба, ECC не помогает, но на кадре он виден."""
    fr = frames(BASE)
    est = ImageEstimator(BASE.K, config(BASE))
    est.process(fr[0])
    r = est.process(replace(fr[10], t=0.1))
    assert r.status == "horizon"
    assert np.abs(np.degrees(r.angles) - np.array(true_angles_deg(BASE, 1.0))).max() < FRAME_TOL


def test_sparse_frames_use_full_search():
    """Интервал 1 с: крен между кадрами меняется на градусы, строб бесполезен."""
    res = run(BASE, pick=slice(None, None, 10))
    assert order(res) == ["horizon"]
    assert np.abs(errors_deg(BASE, res)).max() < FRAME_TOL


def test_tilted_camera_without_ahrs():
    """R_bc задана, AHRS нет: углы по горизонту — углы судна, а не камеры."""
    spec = replace(BASE, duration_s=1.5, mount_deg=(4.0, -5.0, 8.0))
    est = ImageEstimator(spec.K, config(spec))
    results = [est.process(f) for f in frames(spec)]
    assert order(results) == ["horizon"]
    assert np.abs(errors_deg(spec, results)).max() < FRAME_TOL
