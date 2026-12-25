"""Режим с AHRS: фильтр смещения, резерв ECC, разрывы данных."""
from dataclasses import replace

import numpy as np
import pytest
from seqtools import BASE, FRAME_TOL, MEAN_TOL, ahrs_source, config, errors_deg, frames, lost_part, order

from framenorm.config import Config
from framenorm.core.geometry import camera_matrix
from framenorm.inputs.ahrs import AhrsSample, ArrayAhrsSource
from framenorm.inputs.bias_filter import BiasFilter
from framenorm.inputs.estimator import AhrsEstimator
from framenorm.inputs.report import journal_row, summarize
from framenorm.synth.sequence import ahrs_series_deg, true_angles_deg, true_bias_deg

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
    res, _ = run(spec, limit_ahrs_s=3.0, ecc_axes_ahrs="both")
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


def test_roll_only_reserve_leaves_pitch_to_ahrs():
    """Включённый резерв по умолчанию ведёт только крен, дифферент остаётся φ_AHRS − b̂."""
    spec = replace(BASE, duration_s=4.0, fog_interval=(1.5, 9.0))
    res, _ = run(spec, limit_ahrs_s=10.0)
    assert order(res) == ["horizon", "ecc"]
    late = [r for r in res if r.status == "ecc"][1:]
    assert all(r.reserve[1] == 0 and r.angles[1] == pytest.approx(r.ahrs[1] - r.bias[1]) for r in late)
    assert all(r.reserve[0] != 0 for r in late)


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


# --- повторный захват горизонта ---

def test_strobe_widens_with_filter_uncertainty():
    """Строб Δ_z + 3√P: к запасу по дифференту добавляется запас на крен у края кадра."""
    est = AhrsEstimator(BASE.K, config(BASE), ahrs_source(BASE))
    for f in est.filters:
        f.P = d(0.5) ** 2
    extra = est._strobe(BASE.width) - est.delta_z
    assert extra == pytest.approx((BASE.K[1, 1] + 0.5 * BASE.width) * np.tan(d(1.5)))


def test_recapture_tolerance_scales_with_focal_length():
    """3·√2·σ_v, σ_v = 1.5 px при f = 1000 px (пример 7), но не меньше 2 px."""
    tol = lambda width: Config().recapture.tol(camera_matrix(width, width * 9 // 16))
    assert tol(1920) == pytest.approx(6.36, abs=0.01)
    assert tol(3840) == pytest.approx(12.73, abs=0.01)
    assert tol(640) == pytest.approx(2.12, abs=0.01)
    assert tol(320) == 2.0


def test_fast_drift_in_long_fog_is_recaptured():
    """Уход 0.2°/с, дымка 10 с: смещение ушло из строба на ~2°, горизонт возвращается за несколько кадров."""
    spec = replace(BASE, duration_s=13.0, fog_interval=(1.5, 11.5), drift_deg_per_s=0.2)
    est = AhrsEstimator(spec.K, config(spec), ahrs_source(spec))
    # в глубине дымки хватает каждого пятого кадра: фильтр зависит от времени, а не от числа кадров
    pick = [i for i in range(spec.n_frames) if i < 30 or i >= 105 or i % 5 == 0]
    res = [est.process(f) for f in frames(spec, pick)]
    assert order(res) == ["horizon", "ahrs_only", "horizon"]
    before = _check_fog(spec, [r for r in res if "захвачен" not in r.reason])
    captured = next(r for r in res if "захвачен повторно" in r.reason)
    drifted = np.degrees(captured.bias - before.bias)
    assert np.all(drifted > np.degrees(np.arctan(est.delta_z / spec.K[1, 1])))         # строба не хватило бы
    # скачок b̂ отмечен в журнале на кадре захвата и больше нигде
    assert captured.bias_jump == pytest.approx(captured.bias - before.bias) and "переинициализирован" in captured.reason
    assert [r.index for r in res if np.any(r.bias_jump != 0)] == [captured.index]
    assert journal_row(captured)["b_jump_theta_deg"] == pytest.approx(drifted[1])
    assert summarize([journal_row(r) for r in res])["filter_restarts"] == {
        "count": 1, "max_bias_jump_deg": pytest.approx(drifted, abs=1e-3)}
    # первые два подтверждения — на двух предыдущих кадрах, дальше сразу horizon
    k = res.index(captured)
    assert [f"подтверждение {n} из 3" in r.reason for n, r in zip((1, 2), res[k - 2:k])] == [True, True]
    assert res[k + 1].status == "horizon" and captured.t < 11.6
    assert np.abs(errors_deg(spec, res[k + 1:k + 6])).max() < 0.3


def test_horizon_outside_first_strobe_is_captured():
    """Ошибка установки 9° больше начального строба: горизонт находится через 2 с, а не никогда."""
    spec = replace(BASE, duration_s=3.0, bias_pitch_deg=9.0)
    res, est = run(spec)
    assert order(res) == ["ahrs_only", "horizon"]
    assert next(r.t for r in res if r.status == "horizon") == pytest.approx(2.4)       # 2 с + 3 кадра
    assert np.degrees(est.bias[1]) == pytest.approx(9.0, abs=2 * MEAN_TOL)


# --- камера наклонена относительно судна ---

TILTED = replace(BASE, duration_s=3.0, mount_deg=(4.0, -5.0, 8.0))


def test_tilted_camera_with_known_mount():
    """R_bc задана: углы судна восстанавливаются так же точно, как у ровной камеры."""
    results, _ = run(TILTED)
    assert order(results) == ["horizon"]
    e = errors_deg(TILTED, results)[10:]
    assert np.abs(e.mean(axis=0)).max() < MEAN_TOL and np.abs(e).max() < FRAME_TOL


def test_added_mount_angles_are_worse_than_rotation():
    """Прибавка φ₀, θ₀ к углам AHRS вместо R_bc: разворот камеры по курсу даёт ошибку дифферента
    ~ψ₀·sin φ, которую постоянное смещение b̂ не поглощает."""
    cfg = config(TILTED)
    cfg.camera.r_bc = []
    t, roll, pitch = ahrs_series_deg(TILTED)
    source = ArrayAhrsSource(t, d(roll + 4.0), d(pitch - 5.0))
    est = AhrsEstimator(TILTED.K, cfg, source)
    added = [est.process(f) for f in frames(TILTED)]
    seen = lambda rs: np.ptp([(r.v_u - TILTED.K[1, 2]) / TILTED.K[1, 1] for r in rs[10:] if r.status == "horizon"])
    known, _ = run(TILTED)
    assert np.degrees(seen(added)) > 0.8 > 4 * np.degrees(seen(known))


# --- кадры, отложенные для проверки ---

def test_frames_without_measurement():
    """measure = False: на отложенных кадрах b̂ не меняется, а совсем без измерений угол равен φ_AHRS."""
    fr, cfg = frames(BASE)[:20], config(BASE)
    odd = AhrsEstimator(BASE.K, cfg, ahrs_source(BASE), measure=lambda f: f.index % 2 == 0)
    results = [odd.process(f) for f in fr]
    assert [r.status for r in results] == ["horizon", "ahrs_only"] * 10
    assert all(np.array_equal(a.bias, b.bias) for a, b in zip(results[::2], results[1::2]))
    assert np.abs(errors_deg(BASE, results)[10:].mean(axis=0)).max() < MEAN_TOL
    never = AhrsEstimator(BASE.K, cfg, ahrs_source(BASE), measure=lambda f: False)
    results = [never.process(f) for f in fr]
    assert all(np.array_equal(r.angles, r.ahrs) and r.status == "ahrs_only" and not r.bias.any() for r in results)
