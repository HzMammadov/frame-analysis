#!/usr/bin/env python3
"""MODD2 → единый формат набора, п. 3.2 docs/TEST_PLAN.md.

  python tools/convert_modd2.py                                         # raw\\modd2 → sets\\modd2_*
  python tools/estimate_time_offset.py modd2_03 modd2_06 modd2_10 modd2_11 modd2_20 \\
      modd2_03_no_mount modd2_06_no_mount modd2_20_no_mount --by edge --write

Что известно о данных (проверено на всех 28 последовательностях по ручной разметке края воды):
- Меток времени нет, кадры и показания прибора пронумерованы, 10 в секунду: t = номер / 10.
- Показания — три числа в радианах с шагом 0,001. В записях kope67 и kope71 порядок (дифферент, крен, курс), в остальных —
  (крен, дифферент, курс). Знак крена — как в документе, дифферента — обратный.
- В полосе качки 0,35–1,3 Гц горизонт и прибор совпадают (усиление около 1, фаза после снятия сдвига около 0), то есть
  столбцы и знаки верны. Медленная часть дифферента у прибора уходит на 1–2° на поворотах и при смене скорости. Это
  ошибка самого прибора (п. 5.1 документа), и конвертер её не трогает.
- Установка камеры относительно прибора меняется от дня к дню. Калибровка авторов по ровной площадке (camera-imu-calib)
  расходится с горизонтом на ~1°, авторы сами вводят ручные добавки до 4°. Поэтому установка оценивается по горизонту на
  последовательностях того же дня, которых нет в прогоне, на участках без поворотов.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from alignment import angles_from_line, at, best_shift, fit_mount, wave_band, yaw_from_waves
from common import add_data_root, init_worker, link_or_copy
from download import MODD2_SEQUENCES
from matfile import load_mat

from framenorm.core.geometry import mount_rotation
from framenorm.inputs.dataset import write_table, write_dataset
from framenorm.inputs.imageio import read_image, write_image

URL = "https://box.vicos.si/borja/modd2_dataset/"
RATE = 10.0                     # кадров и показаний прибора в секунду
SKIP = 2                        # первые кадры: из-за сдвига времени до 0,17 с для них нет показаний прибора
LINE_TOL_PX = 2.0               # край воды прямой в этих пределах…
MIN_COVER = 0.7                 # …на такой доле ширины кадра (п. 3.2 плана)
OPEN_SHARE = 0.4                # эталон горизонта — только если на такой доле ширины над краем воды нет берега
LAND_GRADIENT = 5.0             # уровней на пиксель: у неба и дальней дымки до 3, у берега и построек от 8
MIN_COVER_MOUNT = 0.5           # для калибровки установки хватает половины ширины: там усредняются сотни кадров
CAM_HEIGHT_M = 0.7              # высота камеры над водой по статье авторов
CALM_WINDOW_S, CALM_RATE_DEG_S = 5.0, 4.0      # участок без поворота: курс за последние 5 с менялся медленнее 4°/с
NO_MOUNT = 3, 6, 20              # эти последовательности идут в прогон ещё раз, без калибровки установки


@dataclass
class Sequence:
    name: str
    numbers: np.ndarray         # номера кадров
    size: tuple[int, int]
    K_raw: np.ndarray
    dist: np.ndarray
    K: np.ndarray               # после исправления: одно фокусное расстояние по обеим осям
    ahrs: np.ndarray            # крен, дифферент (знаки документа), курс, градусы: N×3
    line: np.ndarray            # строка горизонта в центре и наклон по разметке, N×2; NaN — края воды прямой нет
    cover: np.ndarray           # доля ширины кадра, на которой край воды совпадает с прямой

    @property
    def t(self) -> np.ndarray:
        return (self.numbers - self.numbers[0]) / RATE

    @property
    def camera(self) -> np.ndarray:
        """Крен и дифферент самой камеры по разметке, градусы: N×2."""
        return angles_from_line(self.line[:, 0], self.line[:, 1], self.K)


def read_calibration(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    fs = cv2.FileStorage(path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    size = fs.getNode("imageSize")
    return fs.getNode("M1").mat(), fs.getNode("D1").mat().ravel(), (int(size.at(0).real()), int(size.at(1).real()))


def to_document_angles(raw_rad: np.ndarray, name: str) -> np.ndarray:
    """Показания прибора → (крен, дифферент, курс) в градусах и знаках документа."""
    a = np.degrees(raw_rad)
    roll, pitch = (1, 0) if name.startswith(("kope67", "kope71")) else (0, 1)
    return np.stack([a[:, roll], -a[:, pitch], a[:, 2]], axis=1)


def fit_edge(edge: np.ndarray, K_raw, dist, K, width: int, seed: int = 0) -> tuple[float, float, float]:
    """Край воды (точки исходного кадра) → прямая исправленного кадра: строка в центре, наклон в градусах, доля ширины.

    Ближний берег даёт излом, суда — разрывы: прямая ищется перебором пар точек.
    NaN — прямая покрывает меньше MIN_COVER_MOUNT.
    """
    nan = (np.nan, np.nan, 0.0)
    edge = edge[np.argsort(edge[:, 0], kind="stable")]
    if len(edge) < 2 or np.ptp(edge[:, 0]) < MIN_COVER_MOUNT * width:
        return nan
    u = np.arange(max(edge[0, 0], 1.0), min(edge[-1, 0], width), 6.0)
    p = np.stack([u, np.interp(u, edge[:, 0], edge[:, 1])], axis=1) - 1.0                  # MATLAB считает пиксели с 1
    x, y = cv2.undistortPoints(p.reshape(-1, 1, 2), K_raw, dist, P=K).reshape(-1, 2).T
    a, b = np.random.default_rng(seed).integers(0, len(x), (2, 200))
    far = np.abs(x[a] - x[b]) > 120
    a, b = a[far], b[far]
    if not len(a):
        return nan
    slope = (y[b] - y[a]) / (x[b] - x[a])
    near = np.abs(y - (slope[:, None] * (x - x[a][:, None]) + y[a][:, None])) < LINE_TOL_PX
    k = near[near.sum(axis=1).argmax()]
    for _ in range(3):
        c = np.polyfit(x[k], y[k], 1)
        k = np.abs(y - np.polyval(c, x)) < LINE_TOL_PX
    cover = min(k.sum() * 6.0 / width, 1.0)
    return nan if cover < MIN_COVER_MOUNT else (float(np.polyval(c, K[0, 2])), float(np.degrees(np.arctan(c[0]))), float(cover))


def read_sequence(raw: Path, name: str) -> Sequence:
    video, marks = raw / "video_data" / name, raw / "annotations_v2_redone" / name / "ground_truth"
    K_raw, dist, size = read_calibration(video / "calibration.yaml")
    K = K_raw.copy()
    K[0, 0] = K[1, 1] = (K_raw[0, 0] + K_raw[1, 1]) / 2
    files = sorted((video / "imu").glob("*.txt"))
    numbers = np.array([int(p.stem) for p in files])
    if (np.diff(numbers) != 1).any():
        raise ValueError(f"{name}: в номерах показаний прибора есть пропуски")
    line = []
    for n in numbers:
        p = marks / f"{n:08d}L.mat"
        edge = np.zeros((0, 2))
        if p.exists():
            edge = np.asarray(load_mat(p.read_bytes())["annotations"][0]["sea_edge"], float).reshape(-1, 2)
        line.append(fit_edge(edge, K_raw, dist, K, size[0]))
    ahrs = to_document_angles(np.array([np.loadtxt(p) for p in files]), name)
    return Sequence(name, numbers, size, K_raw, dist, K, ahrs, np.array(line)[:, :2], np.array(line)[:, 2])


@dataclass
class Mount:
    angles: tuple[float, float, float]      # φ₀, θ₀, ψ₀, градусы
    rows: list[tuple]                       # по последовательностям: имя, кадров, φ₀, θ₀, ψ₀

    @property
    def R_bc(self) -> np.ndarray:
        return mount_rotation(*np.radians(self.angles))

    @property
    def spread(self) -> np.ndarray:
        return np.ptp(np.array([r[2:] for r in self.rows]), axis=0)


def estimate_mount(sequences: list[Sequence]) -> Mount:
    """Установка камеры за день: ψ₀ — по полосе качки, φ₀ и θ₀ — по участкам без поворотов, медиана по записям."""
    data, rows = [], []
    for s in sequences:
        cam, ok = s.camera, np.isfinite(s.line[:, 0])
        if ok.mean() < 0.6:
            continue
        cw, aw = wave_band(cam, RATE), wave_band(s.ahrs[:, :2], RATE)
        tau = best_shift(s.t[ok], cw[ok], s.t, aw, limit_s=0.3).tau_s
        lag = int(CALM_WINDOW_S * RATE)
        yaw = np.degrees(np.unwrap(np.radians(s.ahrs[:, 2])))
        calm = ok & (np.abs(yaw - np.roll(yaw, lag)) < CALM_RATE_DEG_S * CALM_WINDOW_S)
        calm[:lag] = False
        if calm.sum() >= 50:
            data.append((s.name, cam[calm], at(s.t - tau, s.t, s.ahrs[:, :2])[calm], yaw_from_waves(cw[ok], at(s.t - tau, s.t, aw)[ok])))
    if not data:
        raise ValueError("нет записей для калибровки установки")
    psi = float(np.median([d[3] for d in data]))
    for name, cam, ahrs, yaw in data:
        m, _ = fit_mount(cam, ahrs, with_yaw=False, start=(0.0, 0.0, psi))
        rows.append((name, len(cam), m[0], m[1], yaw))
    return Mount((*(float(np.median([r[k] for r in rows])) for k in (2, 3)), psi), rows)


def open_share(img: np.ndarray, row: float, slope_deg: float, cx: float) -> float:
    """Доля ширины кадра, где над краем воды небо, а не берег: в полосе 8–68 px над линией нет резких перепадов.

    Камера стоит в 0,7 м над водой, горизонт — в 3 км. Берег в дымке дальше этого расстояния горизонту не мешает.
    """
    g, r = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), 6
    centers = np.arange(r, g.shape[1] - r, 8)
    free = 0
    for u in centers:
        v = round(row + np.tan(np.radians(slope_deg)) * (u - cx))
        if 72 <= v <= g.shape[0]:
            profile = cv2.GaussianBlur(g[v - 68:v - 8, u - r:u + r].mean(axis=1)[:, None], (1, 5), 1.0)[2:-2, 0]
            free += np.abs(np.diff(profile)).max() < LAND_GRADIENT
    return free / len(centers)


def _convert(task) -> float:
    """Кадр без дисторсии; возвращает open_share (0, если прямого края воды нет)."""
    src, dst, maps, line, cx = task
    if dst.exists():
        img = read_image(dst)
    else:
        img = cv2.remap(read_image(src), *maps, cv2.INTER_LINEAR)
        write_image(dst, img)
    return open_share(img, *line, cx) if np.isfinite(line).all() else 0.0


def convert(raw: Path, sets: Path, number: int, s: Sequence, mount: Mount, pool, is_open=None) -> np.ndarray:
    """Возвращает признак «над краем воды небо» по кадрам. С готовым is_open делает вариант без калибровки
    установки: те же кадры, R_bc нет."""
    base = f"modd2_{number:02d}"
    bare = is_open is not None
    out = sets / (f"{base}_no_mount" if bare else base)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    names = [f"{n:08d}.png" for n in s.numbers[SKIP:]]
    if bare:
        for n in names:
            link_or_copy(sets / base / "frames" / n, out / "frames" / n)
    else:
        w, h = s.size
        maps = cv2.initUndistortRectifyMap(s.K_raw, s.dist, None, s.K, (w, h), cv2.CV_32FC1)
        if (maps[0] < 0).any() or (maps[0] > w - 1).any() or (maps[1] < 0).any() or (maps[1] > h - 1).any():
            raise ValueError("после исправления дисторсии остались пустые пиксели, нужна другая матрица K")
        src = raw / "video_data" / s.name / "frames"
        tasks = [(src / f"{n:08d}L.jpg", out / "frames" / f"{n:08d}.png", maps, v, s.K[0, 2]) for n, v in zip(s.numbers[SKIP:], s.line[SKIP:])]
        is_open = np.array(list(pool.map(_convert, tasks, chunksize=8))) >= OPEN_SHARE
    edge = {n: tuple(v) for n, v, c in zip(names, s.line[SKIP:].round(4), s.cover[SKIP:]) if c >= MIN_COVER}
    gt = {n: edge[n] for n, free in zip(names, is_open) if free and n in edge}
    order = "дифферент, крен, курс" if s.name.startswith(("kope67", "kope71")) else "крен, дифферент, курс"
    p0, t0, y0 = mount.angles
    used = ", ".join(f"{n} ({c} кадров: φ₀ = {a:+.2f}°, θ₀ = {b:+.2f}°, ψ₀ = {y:+.1f}°)" for n, c, a, b, y in mount.rows)
    fitted = (f"φ₀ = {p0:+.2f}°, θ₀ = {t0:+.2f}°, ψ₀ = {y0:+.1f}° — по краю воды на других записях того же дня, "
              f"на участках без поворотов: {used}")
    corrections = [
        f"камера: дисторсия устранена по calibration.yaml авторов (M1, D1, {np.count_nonzero(s.dist)} ненулевых коэффициентов); у исправленного кадра "
        f"одно f = {s.K[0, 0]:.1f} px вместо f_x = {s.K_raw[0, 0]:.1f} и f_y = {s.K_raw[1, 1]:.1f}, пустых пикселей нет",
        f"столбцы прибора: в файлах ({order}), радианы; переставлены в (крен, дифферент, курс), градусы",
        "знаки: крен как в документе, у дифферента знак изменён",
        "установка: не откалибрована намеренно, R_bc нет — проверка захвата горизонта на старте. Известная ошибка: " + fitted if bare else
        "установка: R_bc — поворот " + fitted,
        f"время: меток нет, t = номер кадра / {RATE:.0f}; первые {SKIP} кадра не взяты: для них нет показаний прибора",
    ]
    write_dataset(out, names, s.t[SKIP:],
                  {"width": s.size[0], "height": s.size[1], "f": s.K[0, 0], "cx": s.K[0, 2], "cy": s.K[1, 2], "dist": [],
                   "cam_height": CAM_HEIGHT_M,
                   **({} if bare else {"R_bc": mount.R_bc.round(9)})},
                  {"name": out.name, "source": f"MODD2 (ViCoS, Люблянский университет), последовательность {number}: {s.name}, левая камера",
                   "url": URL, "license": "у архива не указана; цитировать Bovcon et al., RAS 2018",
                   "units": "углы в градусах, время в секундах",
                   "axes": "по документу: X в нос, Y на правый борт, Z вниз; крен > 0 — правый борт опущен, дифферент > 0 — нос поднят; "
                           "курс — как в исходных данных, знак не проверялся, в расчёте не участвует",
                   "time_shift_s": 0.0, "corrections": corrections, "frames_shared_with": base if bare else None,
                   "notes": f"horizon_gt — ручная разметка края воды там, где он служит горизонтом: прямая в пределах {LINE_TOL_PX:g} px на "
                            f"{100 * MIN_COVER:.0f} % ширины и хотя бы на {100 * OPEN_SHARE:.0f} % ширины над водой небо, а не берег; "
                            f"таких кадров {len(gt)} из {len(names)}. "
                            "Показания прибора округлены до 0,001 рад (1 px)"},
                  ahrs=dict(zip(("t", "roll", "pitch", "yaw"), (s.t, *s.ahrs.T))), horizon_gt=gt)
    write_table(out / "water_edge.csv", ("file", "v_center", "gamma"), ((n, *v) for n, v in edge.items()))
    print(f"{out.name}: кадров {len(names)}, с прямым краем воды {len(edge)}, из них с открытым горизонтом {len(gt)}", flush=True)
    return is_open


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MODD2 → единый формат набора")
    ap.add_argument("--workers", type=int, default=4)
    add_data_root(ap)
    a = ap.parse_args(argv)
    raw, sets = a.data_root / "raw" / "modd2", a.data_root / "sets"
    chosen = {name: k for k, name in MODD2_SEQUENCES.items()}
    days = {name[:9] for name in chosen}
    names = [p.name for p in sorted((raw / "video_data").iterdir()) if p.name[:9] in days]
    with ProcessPoolExecutor(a.workers, initializer=init_worker) as pool:
        read = dict(zip(names, pool.map(read_sequence, [raw] * len(names), names)))
        mounts = {}
        for day in sorted(days):
            mounts[day] = estimate_mount([s for n, s in read.items() if n[:9] == day and n not in chosen])
            print(f"{day}: установка φ₀, θ₀, ψ₀ = {np.round(mounts[day].angles, 2)}, размах по записям {mounts[day].spread.round(2)}")
            for r in mounts[day].rows:
                print("   ", r[0], r[1], np.round(r[2:], 2))
        for name, number in chosen.items():
            is_open = convert(raw, sets, number, read[name], mounts[name[:9]], pool)
            if number in NO_MOUNT:
                convert(raw, sets, number, read[name], mounts[name[:9]], pool, is_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
