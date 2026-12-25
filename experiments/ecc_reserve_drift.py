#!/usr/bin/env python3
"""Эксперимент: при какой скорости ухода смещения AHRS резерв ECC точнее, чем φ_AHRS − b̂.

Одна и та же запись с дымкой обрабатывается с разной скоростью ухода смещения AHRS и разным
пределом резерва (0 — резерв выключен). Кадры от скорости ухода не зависят и рендерятся один раз.
Смещение растёт линейно с начала записи, поэтому к началу дымки фильтр уже отстаёт от него.
Уход берётся с обоими знаками: ошибка ECC имеет свой знак и с одним из них вычиталась бы из ухода.
СКО ошибки углов считается по кадрам паузы — тем, где горизонта не видно при нулевом уходе;
набор кадров общий для всех вариантов. Каждая реализация (--seeds) — своё море, облака и шум AHRS.

  python experiments/ecc_reserve_drift.py --out experiments/results/pause_6s
  python experiments/ecc_reserve_drift.py --fog 5 16.1 --duration 18 --out experiments/results/pause_10s
  python experiments/ecc_reserve_drift.py --plot-only --out experiments/results/pause_10s   # график без пересчёта

Выход: table.csv, table.md, summary.json, график ecc_reserve_drift.png и .pdf.
Полный расчёт идёт 2–3 минуты на 10 процессах.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from framenorm.config import Config
from framenorm.inputs.ahrs import ArrayAhrsSource
from framenorm.inputs.estimator import HORIZON, AhrsEstimator
from framenorm.inputs.frames import Frame
from framenorm.synth.sequence import SequenceSpec, ahrs_series_deg, render_frame, true_angles_deg

ESTIMATE_DEG_S = 0.05                    # п. 5.5, пример 7: дрейф ECC ~0.5° за 10 с


def _init() -> None:
    cv2.setNumThreads(1)                 # параллельно работают процессы, а не потоки OpenCV


def _render(task) -> None:
    spec, path, indices = task
    frames = np.load(path, mmap_mode="r+")
    for i in indices:
        frames[i] = render_frame(spec, i).image
    frames.flush()


def _run(task) -> tuple[np.ndarray, np.ndarray]:
    """Ошибки углов кадра, градусы (N×2), и признак «горизонт найден» (N)."""
    spec, path, limit = task
    frames = np.load(path, mmap_mode="r")
    cfg = Config()
    cfg.camera.f_px = float(spec.K[0, 0])
    cfg.reserve.limit_ahrs_s = limit
    t, roll, pitch = ahrs_series_deg(spec)
    est = AhrsEstimator(spec.K, cfg, ArrayAhrsSource(t, np.radians(roll), np.radians(pitch), 0.1))
    res = [est.process(Frame(i, tk, np.array(frames[i]), "")) for i, tk in enumerate(spec.frame_times)]
    truth = np.column_stack(true_angles_deg(spec, spec.frame_times))
    return np.degrees([r.angles for r in res]) - truth, np.array([r.status == HORIZON for r in res])


def crossing(rates: np.ndarray, off: np.ndarray, reserve: np.ndarray) -> float:
    """Скорость ухода, с которой резерв точнее: линейная интерполяция между узлами; NaN — не нашлась."""
    gain = off - reserve
    if gain[0] > 0:
        return float(rates[0])
    for k in range(1, len(rates)):
        if gain[k] > 0:
            return float(rates[k - 1] - gain[k - 1] * (rates[k] - rates[k - 1]) / (gain[k] - gain[k - 1]))
    return float("nan")


def rms(e: np.ndarray, axis=0) -> np.ndarray:
    return np.sqrt((e ** 2).mean(axis=axis))


def main(argv=None) -> int:
    s = SequenceSpec()
    ap = argparse.ArgumentParser(description="Резерв ECC против φ_AHRS − b̂ при разной скорости ухода смещения")
    ap.add_argument("--rates", type=float, nargs="+", default=[0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
                    help="скорости ухода смещения AHRS, °/с")
    ap.add_argument("--limits", type=float, nargs="+", default=[3, 10], help="пределы резерва, с (вариант 0 есть всегда)")
    ap.add_argument("--duration", type=float, default=16.0, help="длина записи, с")
    ap.add_argument("--fog", type=float, nargs=2, default=(5.0, 12.0), metavar=("ОТ", "ДО"), help="отрезок дымки, с")
    ap.add_argument("--fog-level", type=float, default=s.fog_level)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9], help="реализации сцены и шума AHRS")
    ap.add_argument("--workers", type=int, default=8, help="число процессов")
    ap.add_argument("--out", default="out/ecc_reserve_drift")
    ap.add_argument("--plot-only", action="store_true", help="перестроить график по table.csv и summary.json из --out")
    a = ap.parse_args(argv)
    if a.plot_only:
        plot(Path(a.out))
        return 0
    rates, limits = np.array(sorted(set(a.rates))), [0.0, *sorted(set(a.limits) - {0.0})]
    started = time.perf_counter()

    specs = [SequenceSpec(duration_s=a.duration, fps=a.fps, fog_interval=tuple(a.fog), fog_level=a.fog_level, seed=k)
             for k in a.seeds]
    n = specs[0].n_frames
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, \
            ProcessPoolExecutor(a.workers, initializer=_init) as pool:
        paths = [str(Path(tmp) / f"{sp.seed}.npy") for sp in specs]
        for p in paths:
            np.lib.format.open_memmap(p, "w+", np.uint8, (n, s.height, s.width, 3)).flush()
        list(pool.map(_render, [(sp, p, range(k, n, 8)) for sp, p in zip(specs, paths) for k in range(8)]))
        print(f"кадры готовы: {len(specs)}×{n}, {time.perf_counter() - started:.0f} с", flush=True)
        keys = [(k, i, sign, j) for k in range(len(specs)) for i, r in enumerate(rates)
                for sign in ((1, -1) if r else (1,)) for j in range(len(limits))]
        runs = dict(zip(keys, pool.map(_run, [(replace(specs[k], drift_deg_per_s=float(sign * rates[i])), paths[k], limits[j])
                                              for k, i, sign, j in keys])))

    if rates[0] != 0:
        ap.error("в --rates нужен 0: по нему определяются кадры без горизонта")
    pause = [~runs[k, 0, 1, 0][1] for k in range(len(specs))]
    lost_s = [float(np.ptp(np.flatnonzero(p)) + 1) / a.fps for p in pause]
    # СКО по кадрам паузы: реализация × скорость × предел × ось; оба знака ухода вместе
    each, peaks = (np.zeros((len(specs), len(rates), len(limits), 2)) for _ in range(2))
    returned = np.ones((len(rates), len(limits)), bool)                # после дымки горизонт снова принят
    for k, i, j in np.ndindex(each.shape[:3]):
        pair = [runs[k, i, sign, j] for sign in (1, -1) if (k, i, sign, j) in runs]
        e = np.concatenate([err[pause[k]] for err, _ in pair])
        each[k, i, j], peaks[k, i, j] = rms(e), np.abs(e).max(axis=0)
        returned[i, j] &= all(seen[-1] for _, seen in pair)
    pooled, peak = np.sqrt(np.mean(each ** 2, axis=0)), peaks.max(axis=0)
    thresholds = {}
    for j, lim in enumerate(limits[1:], 1):
        for x, axis in enumerate(("phi", "theta")):
            thresholds[f"{axis}_limit_{lim:g}s"] = {
                "pooled": crossing(rates, pooled[:, 0, x], pooled[:, j, x]),
                "by_seed": [crossing(rates, e[:, 0, x], e[:, j, x]) for e in each]}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "table.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["drift_deg_per_s", "limit_s", "rms_phi_deg", "rms_theta_deg", "max_phi_deg", "max_theta_deg", "horizon_returned"]
                   + [f"rms_{x}_deg_seed{k}" for k in a.seeds for x in ("phi", "theta")])
        for i, r in enumerate(rates):
            for j, lim in enumerate(limits):
                w.writerow([f"{r:g}", f"{lim:g}", *(f"{v:.4f}" for v in (*pooled[i, j], *peak[i, j])), int(returned[i, j]),
                            *(f"{v:.4f}" for v in each[:, i, j].ravel())])
    write_markdown(out / "table.md", a, rates, limits, pooled, returned, thresholds, lost_s)
    (out / "summary.json").write_text(json.dumps({
        "record": {"duration_s": a.duration, "fps": a.fps, "fog_interval_s": list(a.fog), "fog_level": a.fog_level,
                   "seeds": a.seeds, "pause_s": lost_s, "size": [s.width, s.height]},
        "threshold_deg_per_s": thresholds, "estimate_example_7_deg_per_s": ESTIMATE_DEG_S},
        ensure_ascii=False, indent=2).replace("NaN", "null"), encoding="utf-8")
    plot(out)
    print((out / "table.md").read_text(encoding="utf-8"))
    print(f"Готово за {time.perf_counter() - started:.0f} с: {out.resolve()}")
    return 0


def _num(v: float, digits: int = 2) -> str:
    return "нет" if np.isnan(v) else f"{v:.{digits}f}".replace(".", ",")


def _rate(v: float) -> str:
    return _num(v, 3) + ("" if np.isnan(v) else " °/с")


def write_markdown(path: Path, a, rates, limits, pooled, returned, thresholds, lost_s) -> None:
    names = ["резерв выключен" if lim == 0 else f"предел {lim:g} с" for lim in limits]
    lines = [f"СКО ошибки углов на кадрах без горизонта, градусы. Дымка {a.fog[0]:g}–{a.fog[1]:g} с, "
             f"горизонта нет {_num(min(lost_s), 1)}–{_num(max(lost_s), 1)} с, реализаций {len(a.seeds)}, "
             "уход с обоими знаками.", "",
             "| Уход AHRS, °/с | " + " | ".join(f"φ, {n}" for n in names) + " | " + " | ".join(f"θ, {n}" for n in names) + " |",
             "|" + "---:|" * (1 + 2 * len(names))]
    for i, r in enumerate(rates):
        lines.append("| " + " | ".join([f"{r:g}".replace(".", ",")] + [_num(pooled[i, j, x]) for x in (0, 1)
                                                                      for j in range(len(limits))]) + " |")
    lost = [f"{_num(rates[i])} °/с ({names[j]})" for i, j in zip(*np.nonzero(~returned))]
    if lost:
        lines += ["", "После дымки горизонт не вернулся в строб хотя бы в одном прогоне: " + ", ".join(lost) + "."]
    lines += ["", f"Скорость ухода, с которой резерв точнее (в скобках — по реализациям); «нет» — не найдена до {_num(rates[-1], 1)} °/с:", ""]
    for key, v in thresholds.items():
        axis, lim = key.split("_limit_")
        lines.append(f"- {'крен φ' if axis == 'phi' else 'дифферент θ'}, предел {lim[:-1]} с: {_rate(v['pooled'])} "
                     f"({'; '.join(_num(x, 3) for x in v['by_seed'])})")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out: Path) -> None:
    """График по сохранённым table.csv и summary.json."""
    with (out / "table.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    thresholds = json.loads((out / "summary.json").read_text(encoding="utf-8"))["threshold_deg_per_s"]
    rates, limits = (np.array(sorted({float(r[k]) for r in rows})) for k in ("drift_deg_per_s", "limit_s"))
    seeds = [k.removeprefix("rms_phi_deg_seed") for k in rows[0] if k.startswith("rms_phi_deg_seed")]

    def column(suffix):                                                 # скорость × предел × ось
        return np.array([[float(r[f"rms_{x}_deg{suffix}"]) for x in ("phi", "theta")] for r in rows]).reshape(
            len(rates), len(limits), 2)

    pooled, each = column(""), np.array([column(f"_seed{k}") for k in seeds])
    from framenorm.inputs.plots import AXIS, INK, INK_2, _style
    from framenorm.inputs.viz import plt, save_figure
    # выключен — нейтральный цвет; синий и оранжевый заняты: на других графиках это крен и дифферент
    colors = [INK_2, "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, sharey=True, layout="constrained")
    for x, (ax, name, key) in enumerate(zip(axes, ("крена φ", "дифферента θ"), ("phi", "theta"))):
        notes = []
        ax.axvline(ESTIMATE_DEG_S, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
        for j, lim in enumerate(limits):
            ax.fill_between(rates, each[:, :, j, x].min(axis=0), each[:, :, j, x].max(axis=0),
                            color=colors[j], alpha=0.12, lw=0)
            ax.plot(rates, pooled[:, j, x], "o-", lw=2, ms=6, mec="white", mew=1, color=colors[j],
                    label="резерв выключен (φ_AHRS − b̂)" if lim == 0 else f"резерв ECC, предел {lim:g} с")
            if lim == 0:
                continue
            t = thresholds[f"{key}_limit_{lim:g}s"]["pooled"]
            if t is not None:
                ax.plot([t], [np.interp(t, rates, pooled[:, 0, x])], "D", ms=9, mfc="none", mec=INK, mew=1.4, zorder=5)
            notes.append(f"предел {lim:g} с: " + (f"с {_num(t, 3)} °/с" if t is not None else f"нет до {_num(rates[-1], 1)} °/с"))
        ax.annotate("Резерв точнее ◇\n" + "\n".join(notes), (0.99, 0.985), xycoords="axes fraction", ha="right", va="top",
                    fontsize=9, color=INK, linespacing=1.4, bbox={"fc": "white", "ec": "none", "pad": 1})
        _style(ax, f"СКО ошибки {name} без горизонта", "градусы" if x == 0 else "")
        for ticks in (ax.xaxis, ax.yaxis):
            ticks.set_major_formatter(lambda v, _: f"{v:.10g}".replace(".", ","))
        ax.set_xlabel("скорость ухода смещения AHRS, °/с", color=INK_2)
        ax.set_xlim(-0.005, rates[-1] * 1.03)
        ax.set_ylim(0, 1.3 * each.max())
        ax.annotate("оценка\nпримера 7", (ESTIMATE_DEG_S, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -4),
                    textcoords="offset points", va="top", fontsize=8, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(limits), frameon=False, fontsize=9, labelcolor=INK)
    for ext in ("pdf", "png"):
        save_figure(out / f"ecc_reserve_drift.{ext}", fig)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
