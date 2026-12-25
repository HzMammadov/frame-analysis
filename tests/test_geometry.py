"""Проверка геометрии по численным примерам документа. Номера примеров — по азербайджанской версии."""
import numpy as np
import pytest

from framenorm.core.geometry import (M_BC, apply_h, camera_matrix, field_of_view_deg, homography,
                                homography_inv, horizon_dip_rad, r_corr, r_trunc, rot_x, rot_z)

d = np.radians
K = camera_matrix(1920, 1080)


def test_example1_field_of_view():
    """Пример 1. По вертикали 2·arctg(540/1000) = 56.7° (в документе указано 56.9°)."""
    fov_h, fov_v = field_of_view_deg(K, 1920, 1080)
    assert fov_h == pytest.approx(87.7, abs=0.05)
    assert fov_v == pytest.approx(56.7, abs=0.05)


def test_eq12_structure():
    """R_corr = M·R(φ,θ)·Mᵀ = R_x(θ)·R_z(φ) в осях камеры."""
    phi, theta = d(8), d(3)
    assert np.allclose(M_BC @ r_trunc(phi, theta) @ M_BC.T, rot_x(theta) @ rot_z(phi))
    assert np.allclose(r_corr(phi, theta), rot_x(theta) @ rot_z(phi))


def test_eq13_inverse_without_inversion():
    H = homography(d(8), d(3), K)
    assert np.allclose(homography_inv(d(8), d(3), K), np.linalg.inv(H) / np.linalg.inv(H)[2, 2])


def test_example4_matrix():
    """Пример 4. Нижняя строка — в нормировке h33 = 1 (в документе стоит строка ненормированной H)."""
    H = homography(d(8), d(3), K)
    expected = np.array([[1.0349, -0.0928, 51.47],
                         [0.1483, 1.0553, -206.92],
                         [0.0000076, 0.0000538, 1.0]])
    assert np.allclose(H[:2], expected[:2], atol=5e-3)
    assert np.allclose(H[2], expected[2], atol=1e-7)


@pytest.mark.parametrize("p, q", [((960, 540), (960.0, 487.6)), ((0, 0), (51.5, -206.9)),
                                  ((1920, 0), (2009.3, 76.7)), ((0, 1080), (-46.1, 881.6)),
                                  ((1920, 1080), (1807.0, 1135.1))])
def test_example4_table(p, q):
    assert np.allclose(apply_h(homography(d(8), d(3), K), [p])[0], q, atol=0.06)


def test_example4_center_shift_equals_f_tan_theta():
    shift = 540 - apply_h(homography(d(8), d(3), K), [(960, 540)])[0, 1]
    assert shift == pytest.approx(1000 * np.tan(d(3)), abs=0.05)


@pytest.mark.parametrize("phi, theta", [(8, 3), (-10, -4), (2, -6)])
def test_horizon_maps_to_cy(phi, theta):
    """П. 4.4: после нормализации весь горизонт лежит на строке v = c_y при любом азимуте."""
    R = r_corr(d(phi), d(theta))
    H = homography(d(phi), d(theta), K)
    for alpha in np.radians(np.linspace(-40, 40, 9)):
        d_virtual = np.array([np.sin(alpha), 0.0, np.cos(alpha)])
        d_cam = R.T @ d_virtual
        p = K @ d_cam
        raw = p[:2] / p[2]
        assert apply_h(H, [raw])[0, 1] == pytest.approx(540.0, abs=1e-6)


def test_horizon_dip_example():
    """П. 4.4: при h_k = 20 м понижение горизонта ≈ 0.14°, то есть ≈ 2.5 px."""
    dip = horizon_dip_rad(20.0)
    assert np.degrees(dip) == pytest.approx(0.14, abs=0.01)
    assert 1000 * np.tan(dip) == pytest.approx(2.5, abs=0.1)
