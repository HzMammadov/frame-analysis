"""Режим без AHRS: углы только по изображению."""
from dataclasses import replace

import numpy as np
import pytest
from seqtools import BASE, FRAME_TOL, MEAN_TOL, config, errors_deg, frames, order

from framenorm.inputs.estimator import ImageEstimator, NoReferenceHorizonError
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


def test_short_fog_is_bridged_by_ecc():
    spec = replace(BASE, fog_interval=(1.5, 4.5))
    res = run(spec)
    assert order(res) == ["horizon", "ecc", "horizon"]
    fog = [r for r in res if r.status == "ecc"]
    # ECC дрейфует: видит бегущие волны и границу дымки, которая отходит от горизонта, пока дымка
    # густеет, и возвращается, когда редеет. Пик ошибки θ ≈ 2.2°, размах качки по θ — 6°
    assert 0.1 < np.abs(errors_deg(spec, fog)).max() < 2.5
    back = [r for r in res if r.t >= 4.5]
    assert np.abs(errors_deg(spec, back)).max() < FRAME_TOL


def test_roll_only_ecc_holds_pitch():
    """ecc_axes_image = roll: дифферент держится на последнем, найденном по горизонту, крен идёт за качкой."""
    spec = replace(BASE, duration_s=4.0, fog_interval=(1.5, 9.0))
    res = run(spec, reserve={"ecc_axes_image": "roll"})
    assert order(res) == ["horizon", "ecc"]
    lost = [r for r in res if r.status == "ecc"]
    assert all(r.angles[1] == res[lost[0].index - 1].angles[1] for r in lost)
    assert np.abs(errors_deg(spec, lost)[:, 0]).max() < 0.5


def test_first_frame_in_fog_waits_for_horizon():
    res = run(replace(BASE, duration_s=2.0, fog_interval=(-5.0, 1.0)))
    assert order(res) == ["failed", "horizon"]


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
