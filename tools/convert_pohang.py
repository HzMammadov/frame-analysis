#!/usr/bin/env python3
"""Pohang Canal → единый формат набора, п. 3.3 docs/TEST_PLAN.md.

  python tools/convert_pohang.py                  # raw\\pohang\\pohang00_* → sets\\pohang_*
  python tools/estimate_time_offset.py pohang_near_coastal pohang_port --by motion --write

Что известно о данных (проверено на пробах near_coastal и port):
- ahrs.txt: t, qx, qy, qz, qw, ωx, ωy, ωz, ax, ay, az. Кватернион — из осей прибора в мировые, оси прибора —
  как у судна в документе (X в нос, Y на правый борт, Z вниз), знаки φ и θ совпадают с документом.
- Прибор работает ровно на 100 Гц без пропусков (шаг по регрессии 10,000 мс, по гироскопу — такой же), но метки
  времени ставились при получении, пачками: разброс 57 мс. Поэтому время отсчёта берётся по номеру.
- extrinsics.json: кватернион левой камеры — поворот из осей камеры в оси AHRS, то есть R_bc.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import add_data_root, init_worker

from framenorm.core.distortion import undistort, undistort_maps
from framenorm.inputs.dataset import write_dataset
from framenorm.inputs.imageio import read_image, write_image

URL = "https://sites.google.com/view/pohang-canal-dataset"
STEP_TOL = 0.0005            # шаг по регрессии должен отличаться от 10 мс не больше чем на 0.5 мс


def rotations(q: np.ndarray) -> np.ndarray:
    """Кватернионы (qx, qy, qz, qw), N×4 → матрицы поворота N×3×3."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def euler_deg(R: np.ndarray) -> np.ndarray:
    """Крен, дифферент, курс по (1): N×3, градусы."""
    return np.degrees(np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), -np.arcsin(np.clip(R[:, 2, 0], -1, 1)),
                                np.arctan2(R[:, 1, 0], R[:, 0, 0])], axis=1))


def regular_time(t: np.ndarray) -> tuple[np.ndarray, dict]:
    """Время отсчётов по их номеру. Метка не может быть раньше измерения, поэтому сетка проходит по самым ранним
    меткам, а не через их середину: иначе добавилась бы средняя задержка передачи."""
    i = np.arange(len(t))
    step, start = np.polyfit(i, t - t[0], 1)
    rest = t - t[0] - (start + step * i)
    if abs(step - 0.01) > STEP_TOL or np.ptp(rest) > 0.1:
        raise ValueError(f"метки AHRS не ложатся на сетку 100 Гц: шаг {step * 1e3:.3f} мс, разброс {np.ptp(rest) * 1e3:.0f} мс")
    early = np.percentile(rest, 1)
    return t[0] + start + early + step * i, {"step_ms": step * 1e3, "spread_ms": float(np.ptp(rest)) * 1e3, "early_ms": early * 1e3}


def _convert(task) -> None:
    src, dst, K, dist, size = task
    if not dst.exists():
        write_image(dst, undistort(read_image(src), undistort_maps(K, dist, size)))


def convert(raw: Path, sets: Path, pool) -> None:
    name = "pohang_" + raw.name.split("_", 1)[1]
    out = sets / name
    cam = json.loads((raw / "calibration" / "intrinsics.json").read_text(encoding="utf-8"))["stereo_left"]
    mount = json.loads((raw / "calibration" / "extrinsics.json").read_text(encoding="utf-8"))["stereo_left"]
    R_bc = rotations(np.array([mount["quaternion"]]))[0]
    size = cam["image_width"], cam["image_height"]
    K = np.array([[cam["focal_length"], 0, cam["cc_x"]], [0, cam["focal_length"], cam["cc_y"]], [0, 0, 1]])
    dist = cam["distortion_coefficients"]
    if not undistort_maps(K, dist, size).mask.all():
        raise ValueError("после исправления дисторсии остались пустые пиксели, нужна другая матрица K")
    stamps = np.loadtxt(raw / "stereo" / "timestamp.txt")
    a = np.loadtxt(raw / "navigation" / "ahrs.txt")
    t_ahrs, grid = regular_time(a[:, 0])
    t0 = stamps[0, 0]
    names = [f"{int(k):06d}.png" for k in stamps[:, 1]]
    (out / "frames").mkdir(parents=True, exist_ok=True)
    list(pool.map(_convert, [(raw / "stereo" / "left_images" / n, out / "frames" / n, K, dist, size) for n in names], chunksize=4))
    roll, pitch, yaw = euler_deg(rotations(a[:, 1:5])).T
    corrections = [
        "камера: дисторсия устранена по intrinsics.json (Браун, 5 коэффициентов), K прежняя, пустых пикселей нет",
        "установка: R_bc — кватернион stereo_left из extrinsics.json (калибровка авторов), по кадрам не подбиралась",
        "столбцы и знаки: углы из кватерниона (qx, qy, qz, qw) по (1), перестановок и смены знаков нет",
        f"метки времени AHRS: приходят пачками, разброс {grid['spread_ms']:.0f} мс; заменены равномерной сеткой по номеру отсчёта, "
        f"шаг {grid['step_ms']:.3f} мс, по самым ранним меткам",
        f"время: отсчитывается от первого кадра (t₀ = {t0:.6f} с Unix)",
    ]
    write_dataset(out, names, stamps[:, 0] - t0,
                  {"width": size[0], "height": size[1], "f": K[0, 0], "cx": K[0, 2], "cy": K[1, 2], "dist": [], "cam_height": 0.0,
                   "R_bc": R_bc.round(9).tolist()},
                  {"name": name, "source": f"Pohang Canal (KAIST), проба {raw.name}, левая камера", "url": URL, "license": "CC BY-NC 4.0",
                   "units": "углы в градусах, p, q, r — рад/с, ax, ay, az — м/с², время в секундах",
                   "axes": "по документу: X в нос, Y на правый борт, Z вниз; крен > 0 — правый борт опущен, дифферент > 0 — нос поднят",
                   "time_shift_s": 0.0, "corrections": corrections,
                   "notes": "открытого горизонта нет, за водой берег: линия воды лежит ниже горизонта, и детектор может принять её за горизонт. "
                            "Высота камеры над водой авторами не указана, cam_height = 0 (при 2–3 м понижение 0,05°, 1,6 px)"},
                  ahrs=dict(zip(("t", "roll", "pitch", "yaw", "p", "q", "r", "ax", "ay", "az"),
                                (t_ahrs - t0, roll, pitch, yaw, *a[:, 5:11].T))))
    print(f"{name}: кадров {len(names)}, отсчётов AHRS {len(t_ahrs)}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pohang Canal → единый формат набора")
    ap.add_argument("--workers", type=int, default=4)
    add_data_root(ap)
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(a.workers, initializer=init_worker) as pool:
        for raw in sorted((a.data_root / "raw" / "pohang").glob("pohang00_*")):
            convert(raw, a.data_root / "sets", pool)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
