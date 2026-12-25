"""Сквозные проверки на синтетических парах с известными углами (кадр 960×540, f = 500 px)."""
import numpy as np
import pytest

from framenorm.core.geometry import camera_matrix, homography
from framenorm.core.horizon import corrections_from_horizon, detect_horizon, to_gray
from framenorm.inputs.pair import PipelineParams, compare_with_truth, normalize_pair
from framenorm.synth.scene import disturb_image, render_scene
from framenorm.core.warp import normalize_frame

W, H = 960, 540
K = camera_matrix(W, H)
TRUE = (8.0, 3.0)
TOL_DEG = 0.03


@pytest.fixture(scope="module")
def pair():
    f1 = render_scene(W, H, K, 0.0, 0.0, noise_seed=1)
    f2 = render_scene(W, H, K, *np.radians(TRUE), noise_seed=2)
    return f1, f2


def test_sign_of_eq16(pair):
    """Поправки (16) равны «истинный угол − использованный»: смещение AHRS +0.3° даёт поправку −0.3°."""
    f1, f2 = pair
    ref = detect_horizon(to_gray(f1), K[0, 2])
    for b_phi, b_theta in [(0.3, -0.3), (-0.5, 0.4)]:
        used = np.radians([TRUE[0] + b_phi, TRUE[1] + b_theta])
        norm, mask = normalize_frame(f2, homography(*used, K))
        hz = detect_horizon(to_gray(norm), K[0, 2], (ref.v_center - 15, ref.v_center + 15), mask)
        assert hz.valid
        d_phi, d_theta = np.degrees(corrections_from_horizon(hz, ref.v_center, ref.gamma, K[1, 1]))
        assert d_phi == pytest.approx(-b_phi, abs=0.02)
        assert d_theta == pytest.approx(-b_theta, abs=0.03)


@pytest.mark.parametrize("mode", ["image", "ahrs", "ecc"])
def test_modes_recover_true_angles(pair, mode):
    f1, f2 = pair
    ahrs = (TRUE[0] + 0.3, TRUE[1] - 0.3) if mode == "ahrs" else None
    params = PipelineParams(use_horizon=(mode != "ecc"))
    res = normalize_pair(f1, f2, K, ahrs, params)
    err = compare_with_truth(res, *TRUE)
    assert abs(err["roll_error_deg"]) < TOL_DEG
    assert abs(err["pitch_error_deg"]) < TOL_DEG
    assert err["max_pixel_error_px"] < 0.5
    assert res.metrics["zncc_after"] > 0.98 > res.metrics["zncc_before"]
    expected = "ecc" if mode == "ecc" else "horizon"
    assert all(it.method == expected for it in res.log)


def test_photo_mode_with_mask(pair):
    f1, _ = pair
    f2, m2 = disturb_image(f1, np.radians(5.0), np.radians(-2.0), K)
    res = normalize_pair(f1, f2, K, None, None, m2)
    err = compare_with_truth(res, 5.0, -2.0)
    assert abs(err["roll_error_deg"]) < TOL_DEG and abs(err["pitch_error_deg"]) < TOL_DEG


def test_ahrs_outside_strobe_falls_back_to_ecc(pair):
    """Большая ошибка AHRS (3°) выводит горизонт из строба — должен включиться ECC."""
    f1, f2 = pair
    res = normalize_pair(f1, f2, K, (TRUE[0] + 3.0, TRUE[1] + 3.0))
    assert res.log[0].method == "ecc"
    err = compare_with_truth(res, *TRUE)
    assert abs(err["roll_error_deg"]) < TOL_DEG and abs(err["pitch_error_deg"]) < TOL_DEG
