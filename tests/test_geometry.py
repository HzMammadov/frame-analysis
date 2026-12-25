"""Проверка геометрии по численным примерам документа. Номера примеров — по азербайджанской версии."""
import numpy as np
import pytest

from framenorm.core.geometry import (M_BC, apply_h, camera_matrix, field_of_view_deg, homography,
                                homography_inv, horizon_dip_rad, mount_rotation, r_corr, r_trunc, rot_x, rot_z)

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


def test_default_mount_is_eq12():
    """R_bc = Mᵀ — формула (12), H совпадает побитово."""
    assert np.array_equal(r_corr(d(8), d(3), M_BC.T), r_corr(d(8), d(3)))
    assert np.array_equal(homography(d(8), d(3), K, M_BC.T), homography(d(8), d(3), K))
    assert np.allclose(mount_rotation(0, 0), M_BC.T)


@pytest.mark.parametrize("mount", [(0, 5, 0), (0, -12, 0), (4, -5, 0), (-3, 6, 10)])
@pytest.mark.parametrize("phi, theta", [(0, 0), (8, 3), (-10, -4)])
def test_horizon_maps_to_cy_with_tilted_camera(mount, phi, theta):
    """Камера наклонена относительно судна (крен, дифферент, курс): горизонт всё равно на строке c_y."""
    R_bc = mount_rotation(*d(mount))
    # луч на горизонт в судовых осях с учётом качки → оси камеры
    for alpha in np.radians(np.linspace(-20, 20, 5)):
        level = np.array([np.cos(alpha), np.sin(alpha), 0.0])
        p = K @ R_bc.T @ r_trunc(d(phi), d(theta)).T @ level
        u, v = apply_h(homography(d(phi), d(theta), K, R_bc), [p[:2] / p[2]])[0]
        assert v == pytest.approx(540.0, abs=1e-6)
        assert u == pytest.approx(960 + 1000 * np.tan(alpha), abs=1e-6)      # камера смотрит в нос


def _camera_angles(phi, theta, mount):
    """Крен, дифферент и курс самой камеры при качке судна φ, θ, градусы."""
    R = r_trunc(d(phi), d(theta)) @ mount_rotation(*d(mount)) @ M_BC
    return np.degrees([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(R[2, 0]), np.arctan2(R[1, 0], R[0, 0])])


def test_when_mount_angles_add_up():
    """Чем плоха прибавка φ₀, θ₀ к углам вместо R_bc.

    Наклон камеры 5° при крене 8°: крен и дифферент почти складываются (ошибка меньше 0.1°),
    перекрёстные θ₀·sin φ = 0.7° уходят в курс, а он горизонт не сдвигает.
    Разворот по курсу ещё на 10°: ошибка дифферента уже ψ₀·sin φ ≈ 1.4°.
    """
    roll, pitch, heading = _camera_angles(8, 0, (0, 5, 0))
    assert abs(roll - 8) < 0.1 and abs(pitch - 5) < 0.1
    assert heading == pytest.approx(5 * np.sin(d(8)), abs=0.01)
    roll, pitch, _ = _camera_angles(8, 0, (0, 5, 10))
    assert abs(pitch - 5) == pytest.approx(10 * np.sin(d(8)), abs=0.1)


def test_horizon_dip_example():
    """П. 4.4: при h_k = 20 м понижение горизонта ≈ 0.14°, то есть ≈ 2.5 px."""
    dip = horizon_dip_rad(20.0)
    assert np.degrees(dip) == pytest.approx(0.14, abs=0.01)
    assert 1000 * np.tan(dip) == pytest.approx(2.5, abs=0.1)
