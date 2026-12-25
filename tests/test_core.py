"""Ядро: маска, дисторсия, операции над одним кадром."""
import cv2
import numpy as np
import pytest

from framenorm.core.distortion import undistort, undistort_maps
from framenorm.core.geometry import apply_h, camera_matrix, homography, horizon_row
from framenorm.core.single import normalize_by_angles, refine_by_ecc, refine_by_horizon
from framenorm.core.warp import valid_mask
from framenorm.synth.scene import render_scene

W, H = 640, 360
K = camera_matrix(W, H)
d = np.radians


def _mask_by_definition(Hm, src, dst):
    u, v = np.meshgrid(np.arange(dst[0]), np.arange(dst[1]))
    Hi = np.linalg.inv(Hm)
    den = Hi[2, 0] * u + Hi[2, 1] * v + Hi[2, 2]
    p = apply_h(Hi, np.c_[u.ravel(), v.ravel()]).reshape(dst[1], dst[0], 2)
    eps = 1e-9
    ok = ((p[..., 0] >= -eps) & (p[..., 0] <= src[0] - 1 + eps)
          & (p[..., 1] >= -eps) & (p[..., 1] <= src[1] - 1 + eps) & (den > 0))
    return ok.astype(np.uint8) * 255


def test_valid_mask_matches_definition():
    """(14): быстрый расчёт по строкам совпадает с проверкой каждого пикселя."""
    rng = np.random.default_rng(0)
    angles = [(0, 0), (8, 3), (0, 5), (0, -5), (12, 0)] + [tuple(rng.uniform(-20, 20, 2)) for _ in range(25)]
    for phi, theta in angles:
        Hm = homography(d(phi), d(theta), K)
        assert np.array_equal(valid_mask(Hm, (W, H), (W, H)), _mask_by_definition(Hm, (W, H), (W, H))), (phi, theta)


def test_horizon_row_with_dip():
    """П. 4.4: h_k = 20 м, f = 1000 px — горизонт ниже c_y на ≈ 2.5 px."""
    K1 = camera_matrix(1920, 1080)
    assert horizon_row(K1) == 540.0
    assert horizon_row(K1, 20.0) == pytest.approx(542.5, abs=0.1)


def test_undistort_restores_straight_line():
    """Прямая, искривлённая дисторсией, после исправления снова прямая и на своём месте."""
    dist = [-0.25, 0.05, 0.001, -0.001]
    maps = undistort_maps(K, dist, (W, H))
    # искажённый кадр: для каждого его пикселя находим, где он лежал в идеальном кадре
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ideal = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, np.array(dist), P=K).reshape(H, W, 2)
    distorted = np.where(ideal[..., 1] > 100, 200, 50).astype(np.uint8)
    fixed = undistort(distorted, maps)
    for col in (60, 320, 580):
        assert abs(int(np.argmax(fixed[:, col] > 125)) - 100.5) <= 1.5
        assert abs(int(np.argmax(distorted[:, col] > 125)) - 100.5) > 1.5 or col == 320


def test_refine_by_horizon_sign():
    """(16): углы завышены на +0.3° и +0.4° — поправки отрицательные."""
    img = render_scene(W, H, K, d(5), d(-2), supersample=1)
    nf = normalize_by_angles(img, d(5.3), d(-1.6), K)
    c = refine_by_horizon(nf, K[1, 2], 0.0, K, 25 * K[1, 1] / 1000)
    assert c.valid
    assert np.degrees(c.d_phi) == pytest.approx(-0.3, abs=0.05)
    assert np.degrees(c.d_theta) == pytest.approx(-0.4, abs=np.degrees(1 / K[1, 1]))


def test_refine_by_ecc_is_relative():
    """(19): ECC видит разность ошибок двух кадров, а не ошибку каждого."""
    a = normalize_by_angles(render_scene(W, H, K, d(4), d(1), supersample=1, noise_seed=1), d(4.2), d(1.2), K)
    b = normalize_by_angles(render_scene(W, H, K, d(5), d(2), supersample=1, noise_seed=2), d(5.5), d(2.1), K)
    c = refine_by_ecc(b, a, K)
    assert c.valid and c.cc > 0.9
    # ошибка a: (−0.2, −0.2), ошибка b: (−0.5, −0.1)
    assert np.degrees([c.d_phi, c.d_theta]) == pytest.approx([-0.3, 0.1], abs=0.05)
    assert not refine_by_ecc(b, a, K, max_step=d(0.1)).valid
    assert not refine_by_ecc(b, a, K, min_cc=1.0).valid
