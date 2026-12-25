#!/usr/bin/env python3
r"""Прогон наборов по режимам и сводка, пп. 5–6 docs/TEST_PLAN.md.

  python tools/run_sets.py                          # все наборы из sets\
  python tools/run_sets.py synth_clear --video
  python tools/run_sets.py --out D:\tmp\проба --limit 60

Результат — runs\<дата>_<коммит>\: по папке на набор и режим (log.csv, summary.json, графики, каждый
30-й кадр), summary.csv, README.md и zip без кадров и видео.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from common import add_data_root, init_worker
from metrics import (Stability, convergence_time, corner_error_px, horizon_gt_error, largest, mean_std, residual_horizon,
                     rms)

from framenorm.config import Config, load_config
from framenorm.core.distortion import undistort, undistort_maps
from framenorm.inputs.ahrs import CsvAhrsSource, read_columns
from framenorm.inputs.dataset import Dataset, is_dataset, open_dataset
from framenorm.inputs.estimator import STATUSES, AhrsEstimator, ImageEstimator
from framenorm.inputs.imageio import write_image
from framenorm.inputs.plots import plot_errors, plot_sequence
from framenorm.inputs.report import COLUMNS, csv_cell, journal_row, pair_column, summarize, write_summary
from framenorm.inputs.sequence import frame_rate
from framenorm.synth.sequence import SequenceSpec

REPO = Path(__file__).resolve().parents[1]
FRAME_EVERY = 30                     # каждый 30-й нормализованный кадр сохраняется
CLOSED_FOG = 1.2                     # с этой густоты дымка в синтетике закрывает горизонт
MODES = {
    "ahrs_raw": "только AHRS, без уточнения — базовая линия",
    "ahrs_filter": "AHRS + фильтр смещения по горизонту, настройки по умолчанию",
    "ahrs_ecc3": "то же с резервом ECC 3 с, `ecc_axes_ahrs = roll`",
    "ahrs_ecc10": "то же с резервом ECC 10 с, `ecc_axes_ahrs = roll`",
    "frames_only": "без AHRS, настройки по умолчанию: в дымке крен по ECC, дифферент — средний θ̄",
    "frames_only_both": "без AHRS, полный ECC (`ecc_axes_image = both`)",
}
HOLDOUT = "ahrs_filter_holdout"      # фильтр измеряет горизонт только на чётных кадрах; отдельно не показывается


def modes_for(ds: Dataset) -> list[str]:
    """Режимы набора: резерв ECC и полный ECC — только там, где есть дымка."""
    foggy = bool((ds.meta.get("spec") or {}).get("fog_interval"))
    modes = ["ahrs_raw", "ahrs_filter", *(["ahrs_ecc3", "ahrs_ecc10"] if foggy else [])] if ds.ahrs else []
    if not ds.meta.get("frames_shared_with"):          # те же кадры без AHRS дали бы тот же результат
        modes += ["frames_only", *(["frames_only_both"] if foggy else [])]
    return modes


def _config(ds: Dataset, mode: str) -> Config:
    extra = {"ahrs_ecc3": {"reserve.limit_ahrs_s": 3.0, "reserve.ecc_axes_ahrs": "roll"},
             "ahrs_ecc10": {"reserve.limit_ahrs_s": 10.0, "reserve.ecc_axes_ahrs": "roll"},
             "frames_only_both": {"reserve.ecc_axes_image": "both"}}.get(mode, {})
    return load_config(None, extra, ds.parameters())


def _estimator(ds: Dataset, mode: str, cfg: Config, K, mask):
    if mode.startswith("frames_only"):
        return ImageEstimator(K, cfg, src_mask=mask)
    measure = {"ahrs_raw": lambda f: False, HOLDOUT: lambda f: f.index % 2 == 0}.get(mode)
    return AhrsEstimator(K, cfg, CsvAhrsSource(ds.ahrs, cfg.ahrs), mask, measure)


@dataclass
class ModeRun:
    """Один режим: оценщик и всё, что накапливается по кадрам, кроме самих кадров."""
    mode: str
    cfg: Config
    est: object
    out: Path
    stability: Stability | None
    fps: float
    video: bool = False
    rows: list[dict] = field(default_factory=list)
    residual: list[tuple[float, float]] = field(default_factory=list)
    gt_error: list[tuple[float, float, float]] = field(default_factory=list)
    _writer: object = None

    def step(self, frame, gt, measure_residual: bool) -> None:
        t0 = time.perf_counter()
        r = self.est.process(frame)
        spent = time.perf_counter() - t0
        self.rows.append({**journal_row(r), "time_ms": spent * 1000})
        nf, K = r.frame, self.est.K
        nan = (np.nan, np.nan)
        self.residual.append(residual_horizon(nf.image, nf.mask, K, self.est.v0, self.cfg.horizon, self.est.delta_z)
                             if nf is not None and measure_residual else nan)
        self.gt_error.append(horizon_gt_error(nf.H, self.est.v0, K, frame.image.shape[1], *gt)
                             if nf is not None and gt is not None else (np.nan,) * 3)
        if self.stability is not None:
            self.stability.add(None if nf is None else nf.image, None if nf is None else nf.mask)
        if self.mode == HOLDOUT:
            return
        if nf is not None and frame.index % FRAME_EVERY == 0:
            write_image(self.out / "normalized" / f"{Path(frame.name).stem}.png", nf.image)
        if self.video:
            self._write_video(frame, nf)

    def _write_video(self, frame, nf) -> None:
        h, w = frame.image.shape[:2]
        size = (640, round(640 * h / w / 2) * 2)
        left = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        right = np.zeros_like(left) if nf is None else cv2.resize(nf.image, size, interpolation=cv2.INTER_AREA)
        row = round(self.est.v0 * size[1] / h)
        cv2.line(right, (0, row), (size[0], row), (80, 220, 80), 1)
        cv2.putText(right, self.rows[-1]["status"], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if self._writer is None:
            self._writer = cv2.VideoWriter(str(self.out / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                           (2 * size[0], size[1]))
        self._writer.write(np.hstack([left, right]))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()


def _synthetic_metrics(run: ModeRun, ds: Dataset, truth: np.ndarray, true_bias, use: np.ndarray) -> dict:
    rows, spec = run.rows, ds.meta.get("spec") or {}
    t = np.array([r["t"] for r in rows])
    used = pair_column(rows, "{}_deg")
    e = used - truth
    corner = corner_error_px(run.est.K, run.est.R_bc, ds.size, used, truth)
    out = {"err_phi_rms_deg": rms(e[use, 0]), "err_theta_rms_deg": rms(e[use, 1]), "err_phi_max_deg": largest(e[use, 0]),
           "err_theta_max_deg": largest(e[use, 1]), "corner_rms_px": rms(corner[use]), "corner_max_px": largest(corner[use])}
    if spec.get("fog_interval"):
        s = SequenceSpec(**{**spec, "fog_interval": tuple(spec["fog_interval"])})
        closed = np.array([s.fog_at(x) >= CLOSED_FOG for x in t])
        out |= {"pause_phi_rms_deg": rms(e[closed, 0]), "pause_theta_rms_deg": rms(e[closed, 1]),
                "pause_failed_share": round(float(np.mean([r["status"] == "failed" for r, c in zip(rows, closed) if c])), 4)}
    jump = spec.get("bias_jump_s")
    if jump is not None and run.mode.startswith("ahrs") and run.mode != "ahrs_raw":
        out["convergence_s"] = convergence_time(t, pair_column(rows, "b_{}_deg")[:, 1], true_bias[:, 1], jump, spec["bias_jump_deg"][1])
    return out


def _real_metrics(run: ModeRun, use: np.ndarray, source: Stability) -> dict:
    gt = np.array(run.gt_error)[use]
    out = {"gt_frames": int(np.isfinite(gt[:, 0]).sum())}
    if out["gt_frames"]:
        out["gt_center_mean_px"], out["gt_center_std_px"] = mean_std(gt[:, 0])
        out["gt_edges_rms_px"] = rms(gt[:, 1:])
    v, s = np.array(run.stability.values)[use], np.array(source.values)[use]
    both = np.isfinite(v[:, 0]) & np.isfinite(s[:, 0])          # до и после — по одним и тем же парам кадров
    out |= {"stab_pairs": int(both.sum()), "stab_rot_std_deg": mean_std(v[both, 0])[1], "stab_v_std_px": mean_std(v[both, 1])[1],
            "stab_rot_std_source_deg": mean_std(s[both, 0])[1], "stab_v_std_source_px": mean_std(s[both, 1])[1]}
    return out


def _holdout_metrics(runs: dict[str, ModeRun], use: np.ndarray) -> dict[str, dict]:
    """Остаток горизонта на нечётных кадрах. Набор кадров общий: горизонт принят и у ahrs_raw, и у фильтра."""
    pairs = {"ahrs_raw": np.array(runs["ahrs_raw"].residual), "ahrs_filter": np.array(runs[HOLDOUT].residual)}
    odd = np.arange(len(use)) % 2 == 1
    seen = use & odd & np.all([np.isfinite(p[:, 0]) for p in pairs.values()], axis=0)
    out = {}
    for mode, p in pairs.items():
        (vm, vs), (gm, gs) = mean_std(p[seen, 0]), mean_std(p[seen, 1])
        out[mode] = {"holdout_frames": int(seen.sum()), "holdout_v_mean_px": vm, "holdout_v_std_px": vs,
                     "holdout_gamma_mean_deg": gm, "holdout_gamma_std_deg": gs}
    return out


def run_set(path: Path, out: Path, video: bool, limit: int | None) -> list[dict]:
    """Все режимы набора за один проход по кадрам. Возвращает строки сводки."""
    ds = open_dataset(path)
    size, real = ds.size, ds.truth is None
    cfg0 = _config(ds, "ahrs_raw")
    K = cfg0.camera.matrix(*size)
    table = undistort_maps(K, cfg0.camera.distortion, size) if cfg0.camera.distortion else None
    mask = None if table is None else table.mask
    modes = modes_for(ds)
    if real and ds.ahrs:
        modes.append(HOLDOUT)
    fps = frame_rate(np.array([t for _, t in ds.frames.items])) or 10.0
    runs = {}
    for mode in modes:
        cfg = _config(ds, mode)
        folder = out / ds.name / mode
        if mode != HOLDOUT:
            folder.mkdir(parents=True, exist_ok=True)
        runs[mode] = ModeRun(mode, cfg, _estimator(ds, mode, cfg, K, mask), folder,
                             Stability(K, size[0]) if real and mode != HOLDOUT else None, fps, video)
    source, gt = Stability(K, size[0]), ds.horizon_gt() or {}
    for frame in ds.frames:
        if limit is not None and frame.index >= limit:
            break
        if frame.image.shape[1::-1] != size:
            raise ValueError(f"{ds.name}: {frame.name}: размер кадра не совпадает с camera.yaml")
        if table is not None:
            frame.image = undistort(frame.image, table)
        if real:
            source.add(frame.image, mask)
        for mode, run in runs.items():
            run.step(frame, gt.get(frame.name), real and mode in ("ahrs_raw", HOLDOUT))
    t = np.array([r["t"] for r in next(iter(runs.values())).rows])
    # кадры, по которым оценивали установку камеры, в метрики не входят
    use = t > ds.meta["calibration_until_s"] if ds.meta.get("calibration_until_s") is not None else np.ones(len(t), bool)
    truth = true_bias = None
    if ds.truth:
        cols = read_columns(ds.truth, ("bias_roll", "bias_pitch"))
        truth = np.column_stack([cols["roll"], cols["pitch"]])[:len(t)]
        true_bias = np.column_stack([cols["bias_roll"], cols["bias_pitch"]])[:len(t)]
    holdout = _holdout_metrics(runs, use) if HOLDOUT in runs else {}
    if HOLDOUT in runs:
        _write_log(out / ds.name / "ahrs_filter" / "holdout.csv", runs[HOLDOUT])
    result = []
    for mode, run in runs.items():
        run.close()
        if mode == HOLDOUT:
            continue
        chosen = [r for r, u in zip(run.rows, use) if u]
        share = {f"share_{s}": round(sum(r["status"] == s for r in chosen) / max(len(chosen), 1), 4) for s in STATUSES}
        bias = pair_column(run.rows, "b_{}_deg")[-1]
        row = {"set": ds.name, "mode": mode, "frames": len(run.rows), "metric_frames": len(chosen), **share,
               "recaptures": sum("захвачен повторно" in r["reason"] for r in run.rows),
               "final_b_phi_deg": round(bias[0], 4) if np.isfinite(bias[0]) else None,
               "final_b_theta_deg": round(bias[1], 4) if np.isfinite(bias[1]) else None,
               "time_ms_mean": round(float(np.mean([r["time_ms"] for r in run.rows])), 1),
               **(_real_metrics(run, use, source) if real else _synthetic_metrics(run, ds, truth, true_bias, use)),
               **holdout.get(mode, {}), "tau_ms": round(1000 * float(ds.meta.get("time_shift_s") or 0.0), 1)}
        _write_log(run.out / "log.csv", run)
        write_summary(run.out / "summary.json", {"set": ds.name, "mode": mode, "metrics": row, "K": K.tolist(),
                                                 **summarize(run.rows, truth), "config": asdict(run.cfg)})
        plot_sequence(run.out, run.rows, true_bias if mode.startswith("ahrs") else None)
        if truth is not None:
            plot_errors(run.out, run.rows, truth)
        result.append(row)
    return result


def _write_log(path: Path, run: ModeRun) -> None:
    extra = ("time_ms", "residual_v_px", "residual_gamma_deg", "gt_center_px", "gt_left_px", "gt_right_px")
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, (*COLUMNS, *extra))
        w.writeheader()
        for r, res, g in zip(run.rows, run.residual, run.gt_error):
            w.writerow({k: csv_cell(float(v) if isinstance(v, np.floating) else v)
                        for k, v in {**r, **dict(zip(extra[1:], (*res, *g)))}.items()})


# --- сводка ---

def _git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def write_table(path: Path, rows: list[dict]) -> None:
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, names, restval="")
        w.writeheader()
        w.writerows({k: "" if v is None else v for k, v in r.items()} for r in rows)


def write_readme(path: Path, sets: list[Dataset], a, commit: str, problems: dict[str, str]) -> None:
    lines = [f"# Прогон {path.parent.name}", "",
             f"- **Код:** коммит `{commit}`" + (", в рабочей копии были незакоммиченные изменения" if commit.endswith("-dirty") else ""),
             f"- **Параметры:** по умолчанию (`configs/example.yaml`), отличия режимов — ниже; полная конфигурация — в `summary.json` каждого режима",
             f"- **Время на кадр** (`time_ms_mean`) измерено при {a.workers} параллельных процессах, в один процесс оно меньше",
             "- `summary.csv` — строка на пару «набор × режим». Ошибки углов считаются по кадрам, у которых есть угол: "
             "сравнивая режимы, смотрите и на `share_failed`", "", "## Режимы", ""]
    lines += [f"- `{m}` — {text}" for m, text in MODES.items()]
    lines += ["", "## Метрики", "",
              "- `corner_*_px` — смещение пикселя в углу кадра из-за ошибки углов;",
              f"- `pause_*` — кадры, где дымка закрывает горизонт (густота от {CLOSED_FOG});",
              "- `convergence_s` — время, за которое b̂_θ после скачка подходит к новому уровню на 10 % скачка;",
              "- `holdout_*` — остаток горизонта на нечётных кадрах; фильтр в этом проходе измеряет горизонт только на чётных. Кадры общие для `ahrs_raw` и `ahrs_filter`;",
              "- `gt_*` — отклонение линии горизонта, которую даёт нормализация, от размеченной, px исходного кадра;",
              "- `stab_*` — поворот и вертикальный сдвиг между соседними кадрами (ECC), СКО; `*_source_*` — то же на исходных кадрах."]
    if any(ds.name.startswith("modd2") for ds in sets):
        lines += ["", "**Выборка MODD2 благоприятная:** последовательности отобраны по открытому горизонту, прямому краю воды и "
                      "качке. На случайных последовательностях доля кадров с горизонтом будет меньше."]
    lines += ["", "## Наборы и поправки конвертеров", ""]
    for ds in sets:
        m = ds.meta
        lines += [f"### {ds.name}", "", f"- источник: {m.get('source', 'не указан')}" + (f", {m['url']}" if m.get("url") else "")
                  + (f"; лицензия {m['license']}" if m.get("license") else "")]
        lines += [f"- {c}" for c in m.get("corrections") or ["поправок нет"]]
        if m.get("calibration_until_s") is not None:
            lines.append(f"- кадры до t = {m['calibration_until_s']:g} с использованы для калибровки и в метрики не входят")
        if m.get("frames_shared_with"):
            lines.append(f"- кадры те же, что у `{m['frames_shared_with']}`: режимы без AHRS посчитаны только там")
        if m.get("notes"):
            lines.append(f"- {m['notes']}")
        if ds.name in problems:
            lines.append(f"- **ошибка прогона:** {problems[ds.name]}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def pack(root: Path) -> Path:
    """Сводка, журналы и графики одним архивом, без кадров и видео."""
    target = root / f"{root.name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p != target and p.suffix != ".mp4" and "normalized" not in p.parts:
                z.write(p, Path(root.name) / p.relative_to(root))
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Прогон наборов по режимам и сводка")
    ap.add_argument("sets", nargs="*", metavar="набор", help="имена папок в sets; по умолчанию все")
    ap.add_argument("--workers", type=int, default=7, help="сколько наборов обрабатывать одновременно")
    ap.add_argument("--video", action="store_true", help="сохранить сравнительное видео: исходный | нормализованный")
    ap.add_argument("--limit", type=int, help="только первые N кадров (проба)")
    ap.add_argument("--out", type=Path, help="папка результата вместо runs\\<дата>_<коммит>")
    add_data_root(ap)
    a = ap.parse_args(argv)
    folder = a.data_root / "sets"
    paths = [folder / n for n in a.sets] if a.sets else sorted(p for p in folder.iterdir() if is_dataset(p))
    if missing := [p.name for p in paths if not is_dataset(p)]:
        ap.error(f"нет набора: {', '.join(missing)}")
    commit = _git("rev-parse", "--short", "HEAD") + ("-dirty" if _git("status", "--porcelain") else "")
    out = a.out or a.data_root / "runs" / f"{date.today():%Y-%m-%d}_{commit}"
    out.mkdir(parents=True, exist_ok=True)
    done, problems, started = {}, {}, time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, len(paths)), initializer=init_worker) as pool:
        jobs = {pool.submit(run_set, p, out, a.video, a.limit): p.name for p in paths}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                done[name] = job.result()
                print(f"{name}: готово, {time.perf_counter() - started:.0f} с", flush=True)
            except Exception as e:                        # один плохой набор не должен отменить остальные
                problems[name] = f"{type(e).__name__}: {e}"
                print(f"{name}: ОШИБКА {problems[name]}", flush=True)
    write_table(out / "summary.csv", [r for p in paths for r in done.get(p.name, [])])
    write_readme(out / "README.md", [open_dataset(p) for p in paths], a, commit, problems)
    print(f"Сводка: {out / 'summary.csv'}\nАрхив: {pack(out)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
