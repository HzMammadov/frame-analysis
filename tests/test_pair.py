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


# --- дымка, работа без эталона, статусы ---

FW, FH = 640, 360
FK = camera_matrix(FW, FH)


def _scene(phi=0.0, theta=0.0, fog=0.0, noise_seed=1):
    return render_scene(FW, FH, FK, np.radians(phi), np.radians(theta), fog=fog,
                        noise_seed=noise_seed, supersample=1)


@pytest.mark.parametrize("fog, visible", [(0.0, True), (0.5, True), (0.9, False), (1.0, False)])
def test_fog_boundary_is_not_horizon(fog, visible):
    """Граница густой дымки контрастна, но размыта: без проверки резкости ошибка θ ≈ 1.3°."""
    hz = detect_horizon(to_gray(_scene(fog=fog)), FK[0, 2])
    assert hz.valid == visible
    if visible:
        assert abs(hz.v_center - FK[1, 2]) < 1.5
    else:
        assert hz.contrast > 6.0 and "резкость" in hz.reason


def test_wave_crest_is_not_horizon():
    """Горизонт не виден: гребень волны собирает половину столбцов, но поперёк кадра он размыт."""
    img = render_scene(FW, FH, FK, supersample=2, noise_seed=999, wave_gain=3, fog=1.2)
    assert not detect_horizon(to_gray(img), FK[0, 2]).valid


# --- пять тестов последней версии прототипа: работа без эталона и без видимого горизонта ---

@pytest.fixture(scope="module")
def fog_pair():
    """Дымка 1.5: на истинной линии горизонта перепад яркости равен нулю."""
    f1 = render_scene(W, H, K, 0.0, 0.0, noise_seed=1, noise_sigma=3, fog=1.5)
    f2 = render_scene(W, H, K, *np.radians(TRUE), noise_seed=2, noise_sigma=3, fog=1.5)
    return f1, f2


def test_fog_hides_true_horizon():
    """Условие остальных тестов: горизонта в дымке действительно не видно, а в ясном кадре он есть."""
    def step(fog):
        g = to_gray(render_scene(W, H, K, noise_sigma=0, fog=fog, boats=[])).astype(float).mean(axis=1)
        return abs(g[H // 2 - 3] - g[H // 2 + 3])
    assert step(1.5) < 0.01 and step(0.0) > 40


def test_single_frame_without_reference(pair):
    """Без эталона нормаль абсолютная: горизонт на строке c_y, углы находятся по горизонту.

    Смещение детектора (до ~1 px, п. 1.3 TASK.md) здесь не вычитается, поэтому допуск шире.
    """
    _, f2 = pair
    res = normalize_pair(None, f2, K)
    err = compare_with_truth(res, *TRUE)
    assert res.status == "ok" and "zncc_after" not in res.metrics
    assert abs(err["roll_error_deg"]) < 0.05 and abs(err["pitch_error_deg"]) < 0.1


def test_fog_edge_is_not_accepted_as_horizon(fog_pair):
    """Граница густой дымки — пологий перепад, в стробе она не должна сойти за горизонт."""
    _, f2 = fog_pair
    norm, mask = normalize_frame(f2, homography(*np.radians(TRUE), K))
    for strobe in [None, (K[1, 2] - 13, K[1, 2] + 13)]:
        assert not detect_horizon(to_gray(norm), K[0, 2], strobe, mask).valid


def test_fog_single_frame_with_ahrs_keeps_ahrs(fog_pair):
    _, f2 = fog_pair
    res = normalize_pair(None, f2, K, (TRUE[0] + 0.3, TRUE[1] - 0.3))
    assert res.status == "ahrs_only"
    assert np.degrees([res.phi, res.theta]) == pytest.approx([TRUE[0] + 0.3, TRUE[1] - 0.3])


def test_fog_single_frame_without_ahrs_fails_explicitly(fog_pair):
    _, f2 = fog_pair
    res = normalize_pair(None, f2, K)
    assert res.status == "failed" and res.reason
    assert res.normalized is None and res.H is None


def test_fog_pair_uses_ecc(fog_pair):
    """На эталоне горизонта нет — на кадре 2 его первым не берут, работает ECC."""
    f1, f2 = fog_pair
    res = normalize_pair(f1, f2, K)
    err = compare_with_truth(res, *TRUE)
    assert not res.ref_horizon.valid and res.first_horizon is None
    assert res.status == "ok" and all(it.method == "ecc" for it in res.log)
    assert abs(err["roll_error_deg"]) < 0.08 and abs(err["pitch_error_deg"]) < 0.05
