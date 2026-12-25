#!/usr/bin/env python3
"""Эксперимент: режим без AHRS в дымке — что делать, когда горизонта нет.

Варианты:
  both  полный ECC;
  last  ECC только по крену, дифферент держится на последнем по горизонту (reserve.pitch_lpf_s = 0);
  mean  ECC только по крену, дифферент — средний θ̄ с постоянной времени T_ф (по умолчанию в проекте);
  raw   сразу failed (предел резерва 0). Углов нет, поэтому для сравнения приведено СКО самих углов
        качки — такова ошибка кадра, показанного без нормализации.

Удержание дифферента зависит от фазы качки, в которой пропал горизонт, и от амплитуды. Поэтому
дымка начинается в четырёх фазах качки (--starts), а амплитуда дифферента перебирается (--pitch-amps).
Запись обрабатывается с начала: θ̄ накапливается по ясным кадрам до дымки. СКО считается по кадрам,
где горизонта нет (по варианту raw); набор кадров общий.

  python experiments/ecc_axes_image.py --out experiments/results/image_pause_6s
  python experiments/ecc_axes_image.py --fog-duration 11.1 --out experiments/results/image_pause_10s

Выход: table.csv, table.md, график ecc_axes_image.png и .pdf. Расчёт идёт 10–18 минут на 6 процессах.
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
from common import AQUA, GRAY, MAGENTA, VIOLET, finish, init_worker, num, render_all, rms, style_panel, two_panels

from framenorm.config import Config
from framenorm.inputs.estimator import HORIZON, ImageEstimator
from framenorm.inputs.frames import Frame
from framenorm.synth.sequence import SequenceSpec, true_angles_deg

TAIL_S = 0.5                             # сколько ясных секунд обработать после дымки
NAMES = {"both": "полный ECC", "last": "крен ECC, дифферент последний", "mean": "крен ECC, дифферент средний θ̄",
         "raw": "failed: без нормализации"}
COLORS = {"both": VIOLET, "last": MAGENTA, "mean": AQUA, "raw": GRAY}
STYLES = {"both": "-", "last": (0, (3, 2)), "mean": "-", "raw": (0, (1, 1.5))}


def _run(task) -> tuple[np.ndarray, np.ndarray]:
    """Ошибки углов, градусы (NaN у failed), и признак «горизонт найден» по кадрам записи."""
    spec, clear, fog, first, variant = task
    clear, fog = (np.load(p, mmap_mode="r") for p in (clear, fog))
    cfg = Config()
    cfg.camera.f_px = float(spec.K[0, 0])
    cfg.reserve.ecc_axes_image = "both" if variant == "both" else "roll"
    cfg.reserve.limit_image_s = 0.0 if variant == "raw" else 1e3        # предел не мешает: сравниваются способы
    if variant == "last":
        cfg.reserve.pitch_lpf_s = 0.0
    est, times = ImageEstimator(spec.K, cfg), spec.frame_times
    res = [est.process(Frame(i, t, np.array(clear[i] if i < first else fog[i - first]), "")) for i, t in enumerate(times)]
    return (np.degrees([r.angles for r in res]) - np.column_stack(true_angles_deg(spec, times)),
            np.array([r.status == HORIZON for r in res]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Режим без AHRS в дымке: чем заменить горизонт")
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
    specs = [SequenceSpec(duration_s=t0 + a.fog_duration + TAIL_S, fps=a.fps, fog_interval=(t0, t0 + a.fog_duration),
                          pitch_amp_deg=amp, seed=seed) for amp, t0, seed in records]
    first = [int(round(t0 * a.fps)) for _, t0, _ in records]
    # ясные кадры до дымки у записей с одной качкой и сценой одинаковы, рендерятся один раз
    lead = {(amp, seed): SequenceSpec(duration_s=max(a.starts), fps=a.fps, pitch_amp_deg=amp, seed=seed)
            for amp in a.pitch_amps for seed in a.seeds}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, \
            ProcessPoolExecutor(a.workers, initializer=init_worker) as pool:
        paths = render_all(pool, [*specs, *lead.values()], tmp, first + [0] * len(lead))
        clear = dict(zip(lead, paths[len(specs):]))
        print(f"кадры готовы: записей {len(specs)}, {time.perf_counter() - started:.0f} с", flush=True)
        keys = [(k, v) for k in range(len(specs)) for v in NAMES]
        runs = dict(zip(keys, pool.map(_run, [(specs[k], clear[records[k][0], records[k][2]], paths[k], first[k], v)
                                              for k, v in keys])))
    rows, pauses, false, late = [], [], 0, dict.fromkeys(NAMES, 0)
    for k, (amp, t0, seed) in enumerate(records):
        lost = ~runs[k, "raw"][1]
        hidden = np.array([specs[k].fog_at(t) >= 1.2 for t in specs[k].frame_times])
        false += sum(int((runs[k, v][1] & hidden).sum()) for v in NAMES)
        for v in NAMES:                                                 # на сколько кадров позже raw вернулся горизонт
            late[v] = max(late[v], int((~runs[k, v][1] & ~lost).sum()))
        pauses.append(lost.sum() / a.fps)
        truth = np.column_stack(true_angles_deg(specs[k], specs[k].frame_times))[lost]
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
    print(f"Ложно принятых горизонтов в дымке 1.2 и гуще: {false}. Наибольшая задержка возврата горизонта, кадров: {late}")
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
    share = min(data[v][..., 0].min() for v in NAMES if v != "raw")
    lines += ["", f"Доля нормализованных кадров паузы: с ECC — не меньше {share:.0%}, failed — 0%."]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out: Path) -> None:
    amps, data = _load(out)
    fig, axes = two_panels()
    for x, (ax, name) in enumerate(zip(axes, ("крена φ", "дифферента θ")), 1):
        for v, q in data.items():
            ax.fill_between(amps, q[..., x].min(axis=1), q[..., x].max(axis=1), color=COLORS[v], alpha=0.12, lw=0)
            ax.plot(amps, rms(q[..., x], axis=1), "o", ls=STYLES[v], lw=2, ms=6, mec="white", mew=1,
                    color=COLORS[v], label=NAMES[v], zorder=4 if v != "both" else 3)
        style_panel(ax, f"СКО ошибки {name} без горизонта, без AHRS", "амплитуда дифферента, °", x == 1)
        ax.set_xticks(amps)
        ax.set_ylim(bottom=0)
    finish(fig, axes, out / "ecc_axes_image")


if __name__ == "__main__":
    sys.exit(main())
