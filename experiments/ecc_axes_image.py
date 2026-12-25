#!/usr/bin/env python3
"""Эксперимент: режим без AHRS в дымке — что делать, когда горизонта нет.

Варианты: полный ECC; ECC только по крену, дифферент держится на последнем по горизонту
(reserve.ecc_axes_image = roll); сразу failed (предел резерва 0). У failed углов нет, поэтому для сравнения
приведено СКО самих углов качки — такова ошибка кадра, показанного без нормализации.

Удержание дифферента зависит от фазы качки, в которой пропал горизонт, и от амплитуды. Поэтому
дымка начинается в четырёх фазах качки (--starts), а амплитуда дифферента перебирается (--pitch-amps).
СКО считается по кадрам, где горизонта нет (по варианту failed); набор кадров общий.

  python experiments/ecc_axes_image.py --out experiments/results/image_pause_6s
  python experiments/ecc_axes_image.py --fog-duration 11.1 --out experiments/results/image_pause_10s

Выход: table.csv, table.md, график ecc_axes_image.png и .pdf. Расчёт идёт до 10 минут на 6 процессах.
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import GRAY, MAGENTA, VIOLET, finish, init_worker, num, render_all, rms, style_panel, two_panels

from framenorm.config import Config
from framenorm.inputs.estimator import HORIZON, ImageEstimator
from framenorm.inputs.frames import Frame
from framenorm.synth.sequence import SequenceSpec, true_angles_deg

LEAD_S = 0.5                             # сколько ясных секунд обработать до дымки
NAMES = {"both": "полный ECC", "roll": "ECC только крен, дифферент удержан", "raw": "failed: кадр без нормализации"}
COLORS = {"both": VIOLET, "roll": MAGENTA, "raw": GRAY}


def _run(task) -> tuple[np.ndarray, np.ndarray]:
    """Ошибки углов, градусы (NaN у failed), и признак «горизонт найден» по кадрам записи."""
    spec, path, first, axes, limit = task
    frames = np.load(path, mmap_mode="r")
    cfg = Config()
    cfg.camera.f_px = float(spec.K[0, 0])
    cfg.reserve.ecc_axes_image, cfg.reserve.limit_image_s = axes, limit
    est, times = ImageEstimator(spec.K, cfg), spec.frame_times[first:]
    res = [est.process(Frame(first + i, t, np.array(frames[i]), "")) for i, t in enumerate(times)]
    return (np.degrees([r.angles for r in res]) - np.column_stack(true_angles_deg(spec, times)),
            np.array([r.status == HORIZON for r in res]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Режим без AHRS в дымке: полный ECC, ECC только по крену или failed")
    ap.add_argument("--pitch-amps", type=float, nargs="+", default=[1, 3, 5], help="амплитуды дифферента, °")
    ap.add_argument("--starts", type=float, nargs="+", default=[5.0, 6.5, 8.0, 9.5], help="начало дымки, с (период качки 6 с)")
    ap.add_argument("--fog-duration", type=float, default=7.0, help="длина дымки, с")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8], help="реализации сцены")
    ap.add_argument("--workers", type=int, default=8, help="число процессов")
    ap.add_argument("--out", default="out/ecc_axes_image")
    ap.add_argument("--plot-only", action="store_true", help="перестроить график по table.csv из --out")
    a = ap.parse_args(argv)
    if a.plot_only:
        plot(Path(a.out))
        return 0
    started = time.perf_counter()
    records = [(amp, t0, seed) for amp in a.pitch_amps for t0 in a.starts for seed in a.seeds]
    specs = [SequenceSpec(duration_s=t0 + a.fog_duration + LEAD_S, fps=a.fps, fog_interval=(t0, t0 + a.fog_duration),
                          pitch_amp_deg=amp, seed=seed) for amp, t0, seed in records]
    first = [int(round((t0 - LEAD_S) * a.fps)) for _, t0, _ in records]
    limits = {"both": 1e3, "roll": 1e3, "raw": 0.0}                     # предел не мешает: сравниваются способы
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, \
            ProcessPoolExecutor(a.workers, initializer=init_worker) as pool:
        paths = render_all(pool, specs, tmp, first)
        print(f"кадры готовы: записей {len(specs)}, {time.perf_counter() - started:.0f} с", flush=True)
        keys = [(k, v) for k in range(len(specs)) for v in NAMES]
        runs = dict(zip(keys, pool.map(_run, [(specs[k], paths[k], first[k], "both" if v == "raw" else v, limits[v])
                                              for k, v in keys])))
    rows, pauses = [], []
    for k, (amp, t0, seed) in enumerate(records):
        lost = ~runs[k, "raw"][1]
        pauses.append(lost.sum() / a.fps)
        truth = np.column_stack(true_angles_deg(specs[k], specs[k].frame_times[first[k]:]))[lost]
        for v in NAMES:
            e = -truth if v == "raw" else runs[k, v][0][lost]
            done = ~np.isnan(e).any(axis=1)
            r = rms(e[done]) if done.any() else np.full(2, np.nan)
            rows.append([amp, t0, seed, v, 0.0 if v == "raw" else done.mean(), *r, *np.abs(e[done]).max(axis=0)])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "table.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pitch_amp_deg", "fog_start_s", "seed", "variant", "normalized_share",
                    "rms_phi_deg", "rms_theta_deg", "max_phi_deg", "max_theta_deg"])
        w.writerows([[f"{x:g}" if isinstance(x, float) and i < 2 else f"{x:.4f}" if isinstance(x, float) else x
                      for i, x in enumerate(r)] for r in rows])
    write_markdown(out, a, pauses)
    plot(out)
    print((out / "table.md").read_text(encoding="utf-8"))
    print(f"Готово за {time.perf_counter() - started:.0f} с: {out.resolve()}")
    return 0


def _load(out: Path):
    """Амплитуды и СКО по записям: вариант → амплитуда × запись × (доля кадров, φ, θ)."""
    with (out / "table.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    amps = sorted({float(r["pitch_amp_deg"]) for r in rows})
    cols = ("normalized_share", "rms_phi_deg", "rms_theta_deg")
    return amps, {v: np.array([[[float(r[c]) for c in cols] for r in rows
                                if r["variant"] == v and float(r["pitch_amp_deg"]) == amp] for amp in amps]) for v in NAMES}


def write_markdown(out: Path, a, pauses) -> None:
    amps, data = _load(out)
    lines = [f"СКО ошибки углов на кадрах без горизонта, градусы. Режим без AHRS, горизонта нет {num(min(pauses), 1)}–"
             f"{num(max(pauses), 1)} с. Записей на строку {len(a.starts) * len(a.seeds)}: фаз качки {len(a.starts)}, "
             f"реализаций {len(a.seeds)}. В скобках — от лучшей записи до худшей.", "",
             "| Амплитуда дифферента, ° | " + " | ".join(f"{x}, {n}" for x in "φθ" for n in NAMES.values()) + " |",
             "|" + "---:|" * (1 + 2 * len(NAMES))]
    for i, amp in enumerate(amps):
        cells = []
        for x in (1, 2):
            for v in NAMES:
                q = data[v][i, :, x]
                cells.append(f"{num(rms(q))} ({num(q.min())}–{num(q.max())})")
        lines.append("| " + " | ".join([f"{amp:g}".replace(".", ","), *cells]) + " |")
    shares = ", ".join(f"{NAMES[v]} — {data[v][..., 0].mean():.0%}" for v in ("both", "roll"))
    lines += ["", f"Доля нормализованных кадров паузы: {shares}, failed — 0%."]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out: Path) -> None:
    amps, data = _load(out)
    fig, axes = two_panels()
    for x, (ax, name) in enumerate(zip(axes, ("крена φ", "дифферента θ")), 1):
        for v, q in data.items():
            ax.fill_between(amps, q[..., x].min(axis=1), q[..., x].max(axis=1), color=COLORS[v], alpha=0.12, lw=0)
            ax.plot(amps, rms(q[..., x], axis=1), "o", ls=(0, (3, 2)) if v == "roll" else "-", lw=2, ms=6, mec="white", mew=1,
                    color=COLORS[v], label=NAMES[v], zorder=4 if v == "roll" else 3)
        style_panel(ax, f"СКО ошибки {name} без горизонта, без AHRS", "амплитуда дифферента, °", x == 1)
        ax.set_xticks(amps)
        ax.set_ylim(bottom=0)
    finish(fig, axes, out / "ecc_axes_image")


if __name__ == "__main__":
    sys.exit(main())
