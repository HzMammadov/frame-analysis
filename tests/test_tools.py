"""Скрипты tools/: метрики на числах и прогон маленьких наборов целиком."""
import csv
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from seqtools import BASE

from framenorm.core.geometry import camera_matrix, homography, mount_rotation, r_trunc
from framenorm.synth.sequence import true_angles_deg, write_sequence

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import alignment  # noqa: E402
import metrics  # noqa: E402
import run_sets  # noqa: E402

K = camera_matrix(1920, 1080)


def test_corner_error():
    """Ошибка дифферента 0.1° при f = 1000 px сдвигает центр на 1.75 px, угол кадра — сильнее; failed — NaN."""
    used = np.array([[0.0, 0.0], [0.0, 0.1], [np.nan, np.nan]])
    e = metrics.corner_error_px(K, None, (1920, 1080), used, np.zeros((3, 2)))
    assert e[0] == 0 and 1.75 < e[1] < 5 and np.isnan(e[2])


def test_convergence_time():
    """b̂ подходит к новому уровню по экспоненте с T = 1.5 с: 10 % скачка остаётся через 1.5·ln 10 = 3.45 с.
    Постоянное смещение детектора на ответ не влияет."""
    t = np.arange(0, 30, 1 / 30)
    true = np.where(t >= 10, 0.15, 0.30)
    b = true + 0.02 + np.where(t >= 10, 0.15 * np.exp(-(t - 10) / 1.5), 0.0)
    assert metrics.convergence_time(t, b, true, 10.0, -0.15) == pytest.approx(3.45, abs=0.05)


@pytest.mark.parametrize("mount", [(0, 0, 0), (4, -5, 8)])
def test_horizon_gt_error(mount):
    """Верные углы: линия нормализации совпадает с горизонтом кадра. Ошибка дифферента 0.1° — около 1.75 px."""
    R_bc, angles = mount_rotation(*np.radians(mount)), np.radians([6.0, -2.0])
    ray = lambda a: K @ R_bc.T @ r_trunc(*angles).T @ np.array([np.cos(a), np.sin(a), 0.0])
    (u0, v0), (u1, v1) = (p[:2] / p[2] for p in (ray(-0.3), ray(0.3)))
    slope = (v1 - v0) / (u1 - u0)
    gt = v0 + slope * (960 - u0), np.degrees(np.arctan(slope))
    assert np.allclose(metrics.horizon_gt_error(homography(*angles, K, R_bc), 540.0, K, 1920, *gt), 0, atol=1e-6)
    off = metrics.horizon_gt_error(homography(angles[0], angles[1] + np.radians(0.1), K, R_bc), 540.0, K, 1920, *gt)
    assert abs(off[0]) == pytest.approx(1.75, abs=0.05)


def test_stability_measures_rotation_and_shift():
    """Поворот на 0.5° вокруг центра и сдвиг на 3 px между соседними кадрами; failed рвёт цепочку."""
    import cv2
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (540, 960), np.uint8), (0, 0), 6)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    s = metrics.Stability(camera_matrix(960, 540), 960)
    A = cv2.getRotationMatrix2D((480, 270), -0.5, 1.0)
    A[1, 2] += 3.0
    for frame in (img, cv2.warpAffine(img, A, (960, 540), borderMode=cv2.BORDER_REFLECT), None, img):
        s.add(frame)
    rot, shift = np.array(s.values).T
    assert np.isnan(rot[[0, 2, 3]]).all()
    assert abs(rot[1]) == pytest.approx(0.5, abs=0.03) and abs(shift[1]) == pytest.approx(3.0, abs=0.3)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """Набор с дымкой и истинными углами и «реальный»: без truth.csv, с разметкой горизонта и калибровочной частью."""
    root = tmp_path_factory.mktemp("данные")
    small = replace(BASE, duration_s=2.4, fps=5)
    write_sequence(replace(small, fog_interval=(0.8, 2.2), fog_ramp_s=0.3), root / "sets" / "fog")
    real = root / "sets" / "modd2_x"
    write_sequence(small, real)
    (real / "truth.csv").unlink()
    meta = {"source": "проба", "corrections": ["знак дифферента изменён"], "calibration_until_s": 0.35, "time_shift_s": 0.0}
    (real / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    phi, theta = np.radians(true_angles_deg(small, small.frame_times))
    v = small.K[1, 2] + small.K[1, 1] * np.tan(theta) / np.cos(phi)
    lines = [f"frame_{i:06d}.png,{v[i]},{-np.degrees(phi[i])}" for i in range(small.n_frames)]
    (real / "horizon_gt.csv").write_text("file,v_center,gamma\n" + "\n".join(lines), encoding="utf-8")
    return root


def test_run_sets(data_root, capsys):
    out = data_root / "runs" / "проба"
    assert run_sets.main(["--data-root", str(data_root), "--out", str(out), "--workers", "2"]) == 0, capsys.readouterr().out
    with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = {(r["set"], r["mode"]): r for r in csv.DictReader(fh)}
    assert {m for s, m in rows if s == "fog"} == set(run_sets.MODES)
    assert {m for s, m in rows if s == "modd2_x"} == {"ahrs_raw", "ahrs_filter", "frames_only"}
    raw, flt = rows["fog", "ahrs_raw"], rows["fog", "ahrs_filter"]
    assert float(raw["err_phi_rms_deg"]) == pytest.approx(0.3, abs=0.03) and float(raw["share_ahrs_only"]) == 1
    assert float(flt["err_phi_rms_deg"]) < 0.5 * float(raw["err_phi_rms_deg"]) and flt["pause_phi_rms_deg"]
    assert float(rows["fog", "ahrs_ecc3"]["share_ecc"]) > 0

    # «реальный» набор: калибровочные кадры не считаются, проверка — на нечётных
    raw, flt, img = (rows["modd2_x", m] for m in ("ahrs_raw", "ahrs_filter", "frames_only"))
    assert (raw["frames"], raw["metric_frames"], raw["holdout_frames"]) == ("12", "10", "5")
    assert abs(float(raw["holdout_v_mean_px"])) == pytest.approx(333 * np.tan(np.radians(0.3)), abs=0.7)
    assert abs(float(flt["holdout_v_mean_px"])) < 0.8 and img["holdout_frames"] == ""
    assert abs(float(img["gt_center_mean_px"])) < 1 < abs(float(raw["gt_center_mean_px"]))
    assert float(img["stab_rot_std_deg"]) < 0.2 * float(img["stab_rot_std_source_deg"])

    folder = out / "modd2_x" / "ahrs_filter"
    assert all((folder / n).is_file() for n in ("log.csv", "holdout.csv", "summary.json", "plots.png", "normalized/frame_000000.png"))
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "знак дифферента изменён" in readme and "Выборка MODD2 благоприятная" in readme
    names = zipfile.ZipFile(out / "проба.zip").namelist()
    assert "проба/summary.csv" in names and not [n for n in names if "normalized" in n or n.endswith(".mp4")]


# --- сопоставление горизонта и AHRS: причина известна заранее ---

FS, T = 10.0, np.arange(900) / 10.0


def _sea(seed=0, n=len(T)):
    """Качка как на малом катере: шум в полосе 0.1–1.5 Гц, крен и дифферент независимы, градусы."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / FS)
    band = np.exp(-0.5 * ((f - 0.5) / 0.35) ** 2) * (f > 0.05)
    x = np.stack([np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * band, n) for _ in range(2)], axis=1)
    return x / x.std(axis=0) * [3.0, 1.0]


def _band(tr, lo=0.3, hi=1.0):
    return (tr.f >= lo) & (tr.f <= hi)


def test_angles_from_line_with_mount():
    R_bc, angles = mount_rotation(*np.radians([4, -5, 8])), np.array([6.0, -2.0])
    ray = lambda a: K @ R_bc.T @ r_trunc(*np.radians(angles)).T @ np.array([np.cos(a), np.sin(a), 0.0])
    (u0, v0), (u1, v1) = (p[:2] / p[2] for p in (ray(-0.3), ray(0.3)))
    s = (v1 - v0) / (u1 - u0)
    got = alignment.angles_from_line(v0 + s * (960 - u0), np.degrees(np.arctan(s)), K, R_bc)
    assert np.allclose(got, angles, atol=1e-9)


def test_shift_and_phase():
    """Прибор отстаёт на 120 мс: τ находится, усиление 1, фаза растёт линейно с частотой."""
    t = np.arange(-20, len(T) + 20) / FS
    truth = _sea(n=len(t))
    late = np.stack([np.interp(T - 0.12, t, truth[:, i]) for i in (0, 1)], axis=1)
    s = alignment.best_shift(T, truth[20:-20, 0], T, late[:, 0])
    assert s.tau_s == pytest.approx(-0.12, abs=0.01) and s.r > 0.98 and np.ptp(s.parts) < 0.02
    tr = alignment.transfer_function(late, truth[20:-20], FS)
    b = _band(tr)
    assert np.allclose(tr.phase_deg[b, 0, 0], 360 * 0.12 * tr.f[b], atol=8)


def test_instrument_filter_is_seen_as_gain_change():
    """Прибор гасит быструю качку (ФНЧ, T = 0.4 с): отношение «горизонт / прибор» растёт с частотой."""
    truth, a = _sea(), np.exp(-0.1 / 0.4)
    slow = np.zeros_like(truth)
    for k in range(1, len(T)):
        slow[k] = a * slow[k - 1] + (1 - a) * truth[k]
    tr = alignment.transfer_function(slow, truth, FS)
    low, high = tr.gain[_band(tr, 0.15, 0.3), 0, 0].mean(), tr.gain[_band(tr, 0.9, 1.1), 0, 0].mean()
    assert low < 1.5 < 2.0 < high and tr.coherence[_band(tr)].min() > 0.95


def test_yaw_offset_is_seen_as_coupling():
    """Прибор развёрнут по курсу на 20°: дифферент горизонта зависит от крена прибора, fit_mount находит угол."""
    truth = _sea()
    camera = np.array([alignment.angles_from_line(*_line(p, mount_rotation(*np.radians([1.0, 3.0, 20.0]))), K)[0] for p in truth])
    tr = alignment.transfer_function(truth, camera, FS)
    b = _band(tr)
    assert np.allclose(tr.gain[b, 1, 0], np.sin(np.radians(20)), atol=0.03) and np.allclose(tr.gain[b, 0, 0], np.cos(np.radians(20)), atol=0.03)
    mount, rest = alignment.fit_mount(camera, truth)
    assert np.allclose(mount, [1, 3, 20], atol=0.01) and np.abs(rest).max() < 1e-3


def _line(angles_deg, R_bc):
    n = K @ R_bc.T @ r_trunc(*np.radians(angles_deg)).T
    (u0, v0), (u1, v1) = (p[:2] / p[2] for p in (n @ [np.cos(a), np.sin(a), 0.0] for a in (-0.3, 0.3)))
    s = (v1 - v0) / (u1 - u0)
    return v0 + s * (960 - u0), np.degrees(np.arctan(s))
