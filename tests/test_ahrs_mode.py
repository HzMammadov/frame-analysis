"""Режим с AHRS: фильтр смещения, резерв ECC, разрывы данных."""
from dataclasses import replace

import numpy as np
import pytest
from seqtools import BASE, FRAME_TOL, MEAN_TOL, ahrs_source, config, errors_deg, frames, lost_part, order

from framenorm.inputs.ahrs import AhrsSample
from framenorm.inputs.bias_filter import BiasFilter
from framenorm.inputs.estimator import AhrsEstimator
from framenorm.synth.sequence import true_angles_deg, true_bias_deg

d = np.radians


def run(spec, source=None, **reserve):
    est = AhrsEstimator(spec.K, config(spec, **reserve), source or ahrs_source(spec))
    return [est.process(f) for f in frames(spec)], est


# --- фильтр отдельно, без изображений ---

def _simulate(rate_hz, seconds, seed=0, measure=lambda b_hat, delta: b_hat - delta):
    """Смещение 0.3°, горизонт с шумом 0.086°. Возвращает b̂ по кадрам, градусы."""
    rng = np.random.default_rng(seed)
    flt = BiasFilter(q=0.00012, r=0.086 ** 2, p0=1.0)     # единицы — градусы
    out = []
    for _ in range(int(rate_hz * seconds)):
        flt.predict(1 / rate_hz)
        delta = (0.0 - (0.3 - flt.b)) + rng.normal(0, 0.086)   # истинный угол 0, использованный 0.3 − b̂
        flt.correct(measure(flt.b, delta))
        out.append(flt.b)
    return np.array(out)


def test_filter_converges_and_keeps_document_accuracy():
    """П. 5.5: установившаяся σ_b = (q·r)^¼ ≈ 0.013° при 30 Гц."""
    b = _simulate(30, 120)
    assert b[60] == pytest.approx(0.3, abs=0.06)             # через 2 с
    assert b[600:].mean() == pytest.approx(0.3, abs=0.01)
    assert b[600:].std() == pytest.approx(0.013, abs=0.006)


def test_document_measurement_model_is_wrong():
    """П. 6.1 TASK.md: если подать Δ вместо b̂ − Δ, смещение не устраняется."""
    wrong = _simulate(30, 20, measure=lambda b_hat, delta: delta)
    assert abs(wrong[-1] - 0.3) > 0.1


def test_filter_depends_on_time_not_on_frame_count():
    a, b = BiasFilter(1e-4, 1e-2, 1e-3), BiasFilter(1e-4, 1e-2, 1e-3)
    a.predict(2.0)
    for _ in range(20):
        b.predict(0.1)
    assert a.P == pytest.approx(b.P)


# --- последовательности ---

def test_bias_converges_and_angles_beat_raw_ahrs():
    res, est = run(BASE)
    assert order(res) == ["horizon"]
    late = [r for r in res if r.t >= 2.0]
    truth = np.array(true_bias_deg(BASE, 6.0))
    tol = np.array([0.04, MEAN_TOL])         # по дифференту — систематическое смещение детектора
    assert np.all(np.abs(np.degrees(est.bias) - truth) < tol)
    raw = np.degrees([r.ahrs for r in late]) - np.column_stack(true_angles_deg(BASE, [r.t for r in late]))
    mine = errors_deg(BASE, late)
    rms = lambda e: np.sqrt((e ** 2).mean(axis=0))
    assert np.all(rms(mine) < 0.6 * rms(raw))


def test_correction_sign():
    """Смещение AHRS +0.3° даёт поправку −0.3°."""
    spec = replace(BASE, bias_roll_deg=0.3, bias_pitch_deg=0.3, ahrs_noise_deg=0.0, drift_deg_per_s=0.0,
                   duration_s=1.0)
    res, _ = run(spec)
    assert np.all(errors_deg(spec, res[:1]) == pytest.approx(0.3, abs=1e-6))      # первый кадр — сырой AHRS
    applied = np.degrees(res[1].angles - res[1].ahrs)
    assert applied == pytest.approx([-0.3, -0.3], abs=FRAME_TOL)


def test_frame_is_built_with_previous_bias():
    """П. 5.3 MD: b̂_k идёт в кадр k+1."""
    res, _ = run(replace(BASE, duration_s=1.0))
    for a, b in zip(res, res[1:]):
        assert b.angles == pytest.approx(b.ahrs - a.bias)


def _check_fog(spec, res):
    """В полной дымке горизонта нет, b̂ не меняется, failed нет. Возвращает последний кадр до потери."""
    lost = lost_part(res)
    before = res[lost[0].index - 1]
    assert all(np.array_equal(r.bias, before.bias) for r in lost)
    assert all(r.status in ("ecc", "ahrs_only") for r in lost)
    assert all(r.status != "horizon" for r in res if spec.fog_at(r.t) >= 1.2)
    return before


def test_fog_by_default_keeps_ahrs_with_saved_bias():
    """По умолчанию с AHRS резерв выключен: без горизонта сразу φ_AHRS − b̂, скачков нет."""
    spec = replace(BASE, fog_interval=(1.5, 5.0))
    res, _ = run(spec)
    assert order(res) == ["horizon", "ahrs_only", "horizon"]
    before = _check_fog(spec, res)
    lost = lost_part(res)
    assert all(r.angles == pytest.approx(r.ahrs - before.bias) for r in lost)
    assert all("резерв ECC выключен: предел 0 с" in r.reason and r.method == "none" for r in lost)
    assert not any(np.any(r.jump != 0) or np.any(r.reserve != 0) for r in res)


def test_short_fog_uses_ecc_when_enabled():
    spec = replace(BASE, fog_interval=(1.5, 4.5))
    res, _ = run(spec, limit_ahrs_s=10.0)
    assert order(res) == ["horizon", "ecc", "horizon"]
    _check_fog(spec, res)


def test_long_fog_with_explicit_limit_ends_with_ahrs_only():
    """Предел 3 с задан явно: horizon → ecc → ahrs_only → horizon."""
    spec = replace(BASE, duration_s=7.0, fog_interval=(1.0, 6.5))
    res, _ = run(spec, limit_ahrs_s=3.0)
    assert order(res) == ["horizon", "ecc", "ahrs_only", "horizon"]
    before = _check_fog(spec, res)
    ecc = [r.t for r in res if r.status == "ecc"]
    assert ecc[-1] - before.t == pytest.approx(3.0)             # резерв кончился по пределу, а не из-за сбоя
    # сброс c отмечен скачком на первом кадре без резерва и больше нигде
    first = next(r for r in res if r.status == "ahrs_only")
    last_ecc = [r for r in res if r.status == "ecc"][-1]
    assert np.any(first.jump != 0) and np.all(first.reserve == 0) and np.any(last_ecc.reserve != 0)
    assert [r.index for r in res if np.any(r.jump != 0)] == [first.index]
    assert first.angles == pytest.approx(first.ahrs - before.bias)


def test_ecc_reserve_follows_ahrs_change():
    """Уход AHRS в дымке: резерв видит его целиком, а не наполовину (п. 4.3, δ при одном warp)."""
    spec = replace(BASE, duration_s=4.5, fog_interval=(1.0, 9.0), wave_gain=0.0, ahrs_noise_deg=0.0,
                   drift_deg_per_s=0.0)
    base = ahrs_source(spec)

    class Drifting:
        def sample(self, t):
            s = base.sample(t)
            extra = d(0.4) * max(0.0, t - 2.0)               # 0.4°/с по крену, к концу ≈ 0.96°
            return AhrsSample(s.valid, s.phi + extra, s.theta, s.reason)

    res, _ = run(spec, source=Drifting(), limit_ahrs_s=10.0)
    assert order(res) == ["horizon", "ecc"]
    assert res[20].status == "ecc"
    # кадр построен по c прошлого кадра, поэтому отстаёт на один такт: 0.04°
    err = errors_deg(spec, res)
    assert err[-1, 0] - err[20, 0] == pytest.approx(0.04, abs=0.15)


def test_ahrs_gap_is_failed_and_keeps_bias():
    spec = replace(BASE, duration_s=4.0)
    res, est = run(spec, source=ahrs_source(spec, drop=(1.95, 2.95)))
    assert order(res) == ["horizon", "failed", "horizon"]
    lost = [r for r in res if r.status == "failed"]
    before = [r for r in res if r.t < lost[0].t][-1]
    assert all(r.reason.startswith("нет данных AHRS") and r.frame is None for r in lost)
    assert all(np.array_equal(r.bias, before.bias) for r in lost)
    after = res[lost[-1].index + 1]
    assert after.angles == pytest.approx(after.ahrs - before.bias)


def test_gap_in_fog_breaks_ecc_chain():
    """Разрыв данных в дымке: после него резерва нет, пока не вернётся горизонт."""
    spec = replace(BASE, fog_interval=(1.5, 5.0))
    res, _ = run(spec, source=ahrs_source(spec, drop=(2.95, 3.45)), limit_ahrs_s=10.0)
    assert order(res) == ["horizon", "ecc", "failed", "ahrs_only", "horizon"]


def test_variance_grows_over_the_whole_gap():
    spec = replace(BASE, duration_s=2.0)
    est = AhrsEstimator(spec.K, config(spec), ahrs_source(spec, drop=(0.55, 1.55)))
    fr = frames(spec)
    for f in fr[:6]:
        est.process(f)
    p = est.filters[0].P
    for f in fr[6:16]:
        est.process(f)
    assert est.filters[0].P == p                             # на кадрах без данных фильтр стоит
    est.filters[0].correct = lambda z: 0.0                   # смотрим только на прогноз
    est.process(fr[16])
    assert est.filters[0].P == pytest.approx(p + est.filters[0].q * 1.1)
