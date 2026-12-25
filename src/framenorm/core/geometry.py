"""Геометрия нормализации кадра.

Разделы документа: 1 (системы координат, модель камеры) и 4 (гомография чистого поворота).
Все углы внутри модуля — в радианах. Номера формул — по азербайджанской версии,
номера разделов — по docs/Normalization.md.
"""
from __future__ import annotations

import numpy as np

# Перестановка осей судно B -> камера C (п. 1.4): X_c = Y_b, Y_c = Z_b, Z_c = X_b.
M_BC = np.array([[0.0, 1.0, 0.0],
                 [0.0, 0.0, 1.0],
                 [1.0, 0.0, 0.0]])

EARTH_RADIUS_M = 6_371_000.0


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def r_wb(phi: float, theta: float, psi: float) -> np.ndarray:
    """(1), п. 1.2. Поворот B -> W, последовательность Z–Y–X."""
    return rot_z(psi) @ rot_y(theta) @ rot_x(phi)


def r_trunc(phi: float, theta: float) -> np.ndarray:
    """(2), п. 1.2. Усечённый поворот без курса: R = R_y(θ)·R_x(φ)."""
    return rot_y(theta) @ rot_x(phi)


def r_corr(phi: float, theta: float, R_bc: np.ndarray | None = None) -> np.ndarray:
    """(12), п. 4.3. Поворот реальной камеры в виртуальную: R_corr = M·R(φ,θ)·R_bc.

    R_bc — установка камеры: поворот из осей камеры в оси судна (или прибора, если углы даёт AHRS).
    По умолчанию R_bc = Mᵀ, камера смотрит в нос без наклона, и это формула (12).
    """
    return M_BC @ r_trunc(phi, theta) @ (M_BC.T if R_bc is None else R_bc)


def mount_rotation(phi0: float, theta0: float, psi0: float = 0.0) -> np.ndarray:
    """R_bc камеры, повёрнутой относительно судна на φ₀, θ₀, ψ₀ (порядок Z–Y–X, как в (1)).

    φ₀, θ₀ — крен и дифферент камеры, когда судно стоит ровно. Прибавка их к φ, θ вместо поворота
    при ψ₀ = 0 ошибается меньше чем на 0.1° (θ₀·sin φ уходит в курс камеры), а при развороте
    по курсу — на ~ψ₀·sin φ в дифференте.
    """
    return r_wb(phi0, theta0, psi0) @ M_BC.T


def camera_matrix(width: int, height: int, f: float | None = None,
                  cx: float | None = None, cy: float | None = None) -> np.ndarray:
    """(3), п. 1.3. Матрица K. По умолчанию f = 1000 px для ширины 1920 (пример 1),
    для другого размера f масштабируется по ширине, чтобы сохранить поле зрения 87.7°."""
    if f is None:
        f = 1000.0 * width / 1920.0
    if cx is None:
        cx = width / 2.0
    if cy is None:
        cy = height / 2.0
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def homography(phi: float, theta: float, K: np.ndarray, R_bc: np.ndarray | None = None) -> np.ndarray:
    """(11), п. 4.2. H = K·R_corr·K⁻¹, нормировка h33 = 1. Переводит пиксель исходного кадра
    в пиксель нормализованного: p' ∝ H·p. R_bc — установка камеры, см. r_corr."""
    H = K @ r_corr(phi, theta, R_bc) @ np.linalg.inv(K)
    return H / H[2, 2]


def homography_inv(phi: float, theta: float, K: np.ndarray, R_bc: np.ndarray | None = None) -> np.ndarray:
    """(13), п. 4.3. H⁻¹ = K·R_corrᵀ·K⁻¹ без численного обращения матрицы поворота."""
    Hi = K @ r_corr(phi, theta, R_bc).T @ np.linalg.inv(K)
    return Hi / Hi[2, 2]


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """(14), п. 4.5. Отображение точек (N×2) гомографией в неоднородных координатах."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    ph = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


def field_of_view_deg(K: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Поле зрения по горизонтали и вертикали (пример 1)."""
    fx, fy = K[0, 0], K[1, 1]
    return (float(np.degrees(2 * np.arctan(width / (2 * fx)))),
            float(np.degrees(2 * np.arctan(height / (2 * fy)))))


def horizon_dip_rad(camera_height_m: float) -> float:
    """П. 4.4. Понижение видимого горизонта δ_üf ≈ sqrt(2·h_k / R_E)."""
    return float(np.sqrt(2.0 * camera_height_m / EARTH_RADIUS_M))


def horizon_row(K: np.ndarray, camera_height_m: float = 0.0) -> float:
    """П. 4.4. Строка горизонта нормализованного кадра v₀ = c_y + f·tg(δ_üf)."""
    return float(K[1, 2] + K[1, 1] * np.tan(horizon_dip_rad(camera_height_m)))
