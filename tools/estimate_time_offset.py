#!/usr/bin/env python3
"""Сдвиг времени камера–AHRS и передаточная функция «AHRS → горизонт», пп. 3.2 и 4 docs/TEST_PLAN.md.

  python tools/estimate_time_offset.py modd2_11 modd2_20           # τ, корреляция, графики: горизонт находит детектор
  python tools/estimate_time_offset.py modd2_11 --by edge --write  # по разметке края воды; записать τ в meta.json, если |τ| > 5 мс
  python tools/estimate_time_offset.py pohang_port --by motion     # без горизонта: по повороту между кадрами

Время камеры = время AHRS + τ. τ < 0 — показания прибора запаздывают относительно кадров.
По горизонту τ ищется в полосе качки по обеим осям сразу: медленная ошибка прибора на поворотах на него не влияет.
Графики и углы по кадрам — в папке analysis рядом с sets.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from alignment import angles_from_line, at, best_shift, correlation_curve, transfer_function, wave_band
from common import add_data_root, init_worker
from metrics import Stability

from framenorm.config import load_config
from framenorm.inputs.ahrs import read_columns
from framenorm.inputs.dataset import open_dataset
from framenorm.inputs.estimator import HORIZON, ImageEstimator
from framenorm.inputs.plots import AXIS, C_PHI, C_THETA, INK_2, _legend, _save, _style
from framenorm.inputs.sequence import frame_rate
from framenorm.inputs.viz import plt

MIN_TAU_S = 0.005            # п. 7.1 MD: требование к синхронизации
TAU_NOTE = "сдвиг времени камера–AHRS: "


def horizon_angles(ds) -> tuple[np.ndarray, np.ndarray]:
    """t кадров и углы судна по горизонту (режим без AHRS); NaN, где горизонт не принят."""
    cfg = load_config(None, None, ds.parameters())
    est = ImageEstimator(cfg.camera.matrix(*ds.size), cfg)
    t, angles = [], []
    for fr in ds.frames:
        r = est.process(fr)
        t.append(fr.t)
        angles.append(np.degrees(r.angles) if r.status == HORIZON else (np.nan, np.nan))
    return np.array(t), np.array(angles)


def marked_angles(ds) -> tuple[np.ndarray, np.ndarray]:
    """t кадров и углы судна по разметке края воды (water_edge.csv, пишет convert_modd2.py); NaN, где разметки нет."""
    gt = ds.horizon_gt("water_edge.csv")
    if not gt:
        raise SystemExit(f"{ds.name}: нет water_edge.csv")
    cam = load_config(None, None, ds.parameters()).camera
    line = np.array([gt.get(name, (np.nan, np.nan)) for name, _ in ds.frames.items])
    return np.array([t for _, t in ds.frames.items]), angles_from_line(line[:, 0], line[:, 1], cam.matrix(*ds.size), cam.mount())


def frame_rotation(ds) -> tuple[np.ndarray, np.ndarray]:
    """t кадров и поворот кадра относительно предыдущего, градусы; знак — как у приращения крена."""
    cfg = load_config(None, None, ds.parameters())
    s, t = Stability(cfg.camera.matrix(*ds.size), ds.size[0]), []
    for fr in ds.frames:
        s.add(fr.image)
        t.append(fr.t)
    return np.array(t), -np.array(s.values)[:, 0]


def _plot(out: Path, name: str, t, x, ta, xa, shift, tr, curve) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.6), dpi=150, layout="constrained")
    a = ax[0, 0]
    a.plot(t, x - np.nanmean(x), lw=1.5, color=C_PHI, label="по кадрам")
    a.plot(t, np.interp(t - shift.tau_s, ta, xa) - np.mean(xa), lw=1.2, color=INK_2, label="AHRS со сдвигом")
    _style(a, f"{name}: крен, τ = {shift.tau_s * 1e3:+.0f} мс, r = {shift.r:.3f}", "градусы, без среднего")
    a.set_xlabel("время, с", color=INK_2)
    a = ax[0, 1]
    a.plot(*curve, lw=2, color=C_PHI)
    a.axvline(shift.tau_s * 1e3, color=INK_2, lw=1, ls=(0, (6, 4)))
    _style(a, "Корреляция от сдвига")
    a.set_xlabel("τ, мс", color=INK_2)
    if tr is not None:
        for i, (label, color) in enumerate((("крен", C_PHI), ("дифферент", C_THETA))):
            good = tr.coherence[:, i] > 0.5
            ax[1, 0].plot(tr.f[good], tr.gain[good, i, i], "o-", lw=2, ms=4, color=color, label=label)
            ax[1, 1].plot(tr.f[good], tr.phase_deg[good, i, i], "o-", lw=2, ms=4, color=color, label=label)
        cross = tr.coherence[:, 1] > 0.5
        ax[1, 0].plot(tr.f[cross], tr.gain[cross, 1, 0], "s--", lw=1.2, ms=3, color=INK_2, label="крен AHRS → дифферент")
        ax[1, 0].axhline(1, color=AXIS, lw=1)
        ax[1, 1].axhline(0, color=AXIS, lw=1)
        for a in ax[1]:
            _legend(a)
            a.set_xlabel("частота, Гц (точки с когерентностью больше 0,5)", color=INK_2)
    _style(ax[1, 0], "Усиление: горизонт / AHRS")
    _style(ax[1, 1], "Фаза, градусы; > 0 — горизонт опережает AHRS")
    _legend(ax[0, 0])
    _save(out, name, fig)


def analyse(path: Path, by: str, out: Path) -> dict:
    ds = open_dataset(path)
    cols = read_columns(ds.ahrs)
    ta, attitude = cols["t"], np.stack([cols["roll"], cols["pitch"]], axis=1)
    tr = None
    if by != "motion":
        t, angles = horizon_angles(ds) if by == "horizon" else marked_angles(ds)
        x, xa, fs = angles[:, 0], attitude[:, 0], frame_rate(t)
        with (out / f"{ds.name}.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("t", "roll_horizon", "pitch_horizon", "roll_ahrs", "pitch_ahrs"))
            w.writerows([[f"{v:.5f}" for v in (a, *b, *(np.interp(a, ta, attitude[:, i]) for i in (0, 1)))] for a, b in zip(t, angles)])
    else:
        t, x = frame_rotation(ds)
        fs = frame_rate(t)
        xa = attitude[:, 0] - np.interp(ta - 1 / fs, ta, attitude[:, 0])
    ok = np.isfinite(x) & (t - 0.5 > ta[0]) & (t + 0.5 < ta[-1])
    if ok.sum() < 60:
        return {"set": ds.name, "frames": int(ok.sum()), "error": "мало кадров с горизонтом"}
    # что сдвигаем: качку по обеим осям или поворот между кадрами
    pair = (x[ok], xa) if by == "motion" else (wave_band(angles, fs)[ok], wave_band(attitude, frame_rate(ta)))
    s = best_shift(t[ok], pair[0], ta, pair[1])
    if by != "motion":
        tr = transfer_function(at(t - s.tau_s, ta, attitude), angles, fs, nperseg=round(4.8 * fs))
    taus = np.arange(-0.5, 0.5001, 0.01)
    _plot(out, ds.name, np.where(ok, t, np.nan), np.where(ok, x, np.nan), ta, xa, s, tr,
          (taus * 1e3, correlation_curve(t[ok], pair[0], ta, pair[1], taus)))
    return {"set": ds.name, "by": by, "frames": int(ok.sum()), "tau_ms": round(s.tau_s * 1e3, 1), "r": round(s.r, 4), "r0": round(s.r0, 4),
            "tau_parts_ms": [round(p * 1e3) for p in s.parts],
            "transfer": None if tr is None else {
                "f_hz": tr.f.round(3).tolist(), "gain": tr.gain.round(3).tolist(), "phase_deg": tr.phase_deg.round(1).tolist(),
                "coherence": tr.coherence.round(3).tolist(), "power": tr.power.round(4).tolist(), "segments": tr.segments}}


def write_tau(path: Path, r: dict) -> str:
    """τ → meta.json. Сдвиг в пределах 5 мс не вводится."""
    p = path / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    tau = r["tau_ms"] / 1e3 if abs(r["tau_ms"]) > MIN_TAU_S * 1e3 else 0.0
    how = {"horizon": "качке по горизонту, найденному детектором", "edge": "качке по ручной разметке края воды", "motion": "повороту между кадрами: открытого горизонта нет"}[r["by"]]
    text = (f"{TAU_NOTE}τ = {r['tau_ms']:+.0f} мс (время камеры = время AHRS + τ), оценён по {how}; r = {r['r']:.3f} вместо {r['r0']:.3f}, "
            f"по третям записи {', '.join(f'{x:+d}' for x in r['tau_parts_ms'])} мс" + ("" if tau else "; меньше 5 мс, не вводится"))
    meta["time_shift_s"] = tau
    meta["corrections"] = [c for c in meta.get("corrections", []) if not c.startswith(TAU_NOTE)] + [text]
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Сдвиг времени камера–AHRS")
    ap.add_argument("sets", nargs="+", metavar="набор")
    ap.add_argument("--by", choices=("horizon", "edge", "motion"), default="horizon",
                    help="чем измерять углы: горизонтом детектора, разметкой края воды или поворотом между кадрами")
    ap.add_argument("--write", action="store_true", help="записать τ в meta.json наборов")
    ap.add_argument("--workers", type=int, default=5)
    add_data_root(ap)
    a = ap.parse_args(argv)
    out = a.data_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    paths, bad = [a.data_root / "sets" / n for n in a.sets], 0
    with ProcessPoolExecutor(min(a.workers, len(paths)), initializer=init_worker) as pool:
        for path, r in zip(paths, pool.map(analyse, paths, [a.by] * len(paths), [out] * len(paths))):
            (out / f"{r['set']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            if "error" in r:
                print(f"{r['set']}: {r['error']} ({r['frames']})", file=sys.stderr)
                bad = 1
                continue
            print(f"{r['set']}: τ = {r['tau_ms']:+.1f} мс (по третям {r['tau_parts_ms']}), r = {r['r']:.4f}, без сдвига {r['r0']:.4f}, кадров {r['frames']}")
            if a.write:
                write_tau(path, r)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
