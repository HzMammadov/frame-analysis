"""Конвертер MODD2: чтение .mat, край воды, столбцы, установка камеры и сдвиг времени."""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from framenorm.core.geometry import camera_matrix, mount_rotation, r_trunc

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import alignment  # noqa: E402
import convert_modd2  # noqa: E402
from matfile import load_mat  # noqa: E402

K = camera_matrix(1278, 958)
NO_DIST = np.zeros(5)


def _element(kind: int, data: bytes) -> bytes:
    return struct.pack("<II", kind, len(data)) + data + b"\0" * (-len(data) % 8)


def _matrix(kind: int, shape, *parts: bytes, name: str = "") -> bytes:
    return _element(14, _element(6, struct.pack("<II", kind, 0)) + _element(5, np.array(shape, "<i4").tobytes())
                    + _element(1, name.encode()) + b"".join(parts))


def test_load_mat():
    """Структура с матрицей по столбцам, целыми числами и пустым полем, в сжатом элементе, как у разметки MODD2."""
    edge = np.array([[1.0, 500.5], [640.0, 498.25], [1278.0, 497.0]])
    small = struct.pack("<HH", 2, 2) + bytes([7, 9, 0, 0])                     # короткий элемент: два uint8 в 8 байтах
    body = _matrix(2, (1, 1), struct.pack("<HHi", 5, 4, 16), _element(1, b"".join(f.ljust(16, b"\0") for f in (b"sea_edge", b"kind", b"empty"))),
                   _matrix(6, (3, 2), _element(9, edge.tobytes("F"))), _matrix(9, (1, 2), small), _element(14, b""), name="annotations")
    packed = zlib.compress(body)
    got = load_mat(b"\0" * 128 + struct.pack("<II", 15, len(packed)) + packed)["annotations"][0]
    assert np.array_equal(got["sea_edge"], edge) and got["kind"].tolist() == [[7, 9]] and got["empty"] is None


def test_fit_edge_ignores_near_shore():
    """Ближний берег на четверти ширины лежит ниже горизонта: прямая идёт по дальнему краю воды."""
    u = np.arange(1.0, 1279.0, 9.0)
    v = 500 + 0.05 * (u - 1 - K[0, 2]) + 1
    v[u > 960] += 0.12 * (u[u > 960] - 960)
    row, slope, cover = convert_modd2.fit_edge(np.stack([u, v], axis=1)[::-1], K, NO_DIST, K, 1278)
    assert row == pytest.approx(500, abs=0.3) and slope == pytest.approx(np.degrees(np.arctan(0.05)), abs=0.05) and 0.7 < cover < 0.8


@pytest.mark.parametrize("edge", [np.zeros((0, 2)), np.array([[1.0, 500.0], [400.0, 500.0]]),
                                  np.stack([np.arange(1.0, 1279), 500 + 60 * np.sin(np.arange(1278) / 60)], axis=1)])
def test_fit_edge_rejects(edge):
    """Края воды нет, он короткий или кривой — прямой нет."""
    assert np.isnan(convert_modd2.fit_edge(edge, K, NO_DIST, K, 1278)[0])


def test_open_share():
    """Плавное небо над водой — открытый горизонт; тёмный берег высотой 25 px на правой половине кадра — нет."""
    v, u = np.mgrid[0:958, 0:1278]
    img = np.where(v < 500, 230 - 0.1 * v, 110).astype(np.uint8)
    assert convert_modd2.open_share(np.dstack([img] * 3), 500, 0, 639) == 1
    img[(v >= 475) & (v < 500) & (u > 639)] = 60
    assert convert_modd2.open_share(np.dstack([img] * 3), 500, 0, 639) == pytest.approx(0.5, abs=0.02)


def test_modd2_columns():
    raw = np.radians([[4.0, -2.0, 90.0]])
    assert np.allclose(convert_modd2.to_document_angles(raw, "kope71-01-1"), [[-2, -4, 90]])
    assert np.allclose(convert_modd2.to_document_angles(raw, "kope81-00-1"), [[4, 2, 90]])


def _record(mount_deg, seconds=60, fs=10.0, drift=None, tau=0.0, seed=1) -> convert_modd2.Sequence:
    """Качка на прямом курсе; прибор ошибается в дифференте на drift(t), камера отстаёт на tau."""
    t = np.arange(int(seconds * fs)) / fs
    f, p = np.random.default_rng(seed).uniform((0.4, 0), (1.1, 6.28), (2, 6, 2)).transpose(2, 0, 1)
    sea = lambda s: np.stack([(a * np.sin(2 * np.pi * f[i] * s[:, None] + p[i])).sum(axis=1) for i, a in enumerate((0.8, 0.4))], axis=1)
    truth, ahrs = sea(t - tau), sea(t)
    ahrs[:, 1] += 0 if drift is None else drift(t)
    R = mount_rotation(*np.radians(mount_deg))
    down = np.stack([r_trunc(*a)[2] @ R for a in np.radians(truth)])           # «вниз» в осях камеры: вправо, вниз, вперёд
    line = np.stack([K[1, 2] - K[0, 0] * down[:, 2] / down[:, 1], np.degrees(np.arctan(-down[:, 0] / down[:, 1]))], axis=1)
    return convert_modd2.Sequence("запись", np.arange(len(t)), (1278, 958), K, NO_DIST, K, np.column_stack([ahrs, np.full(len(t), 30.0)]),
                                  line, np.ones(len(t)))


def test_estimate_mount():
    """Установка находится при сдвиге времени; запись с ошибкой прибора не уводит медиану."""
    good = [_record((-2.5, -4.9, 6.0), tau=0.07, seed=k) for k in (1, 2)]
    bad = _record((-2.5, -4.9, 6.0), tau=0.07, drift=lambda t: 1.5 * np.ones_like(t), seed=3)
    m = convert_modd2.estimate_mount([*good, bad])
    assert np.allclose(m.angles, (-2.5, -4.9, 6.0), atol=(0.05, 0.05, 0.4)) and m.spread[1] > 1.4
    s = _record((-2.5, -4.9, 6.0))
    rest = alignment.angles_from_line(s.line[:, 0], s.line[:, 1], K, m.R_bc) - s.ahrs[:, :2]        # с R_bc горизонт сходится с прибором
    assert np.abs(rest).max() < 0.1


def test_shift_ignores_slow_instrument_error():
    """Медленная ошибка прибора сбивает τ по исходным углам, а в полосе качки — нет."""
    s = _record((0, 0, 0), tau=0.07, drift=lambda t: 3 * np.sin(2 * np.pi * t / 40))
    got = alignment.best_shift(s.t, alignment.wave_band(s.camera, 10.0), s.t, alignment.wave_band(s.ahrs[:, :2], 10.0))
    assert got.tau_s == pytest.approx(0.07, abs=0.01) and got.r > 0.98
