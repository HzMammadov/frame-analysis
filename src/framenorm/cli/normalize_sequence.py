"""Нормализация последовательности кадров: набор данных, папка с картинками, видео или один кадр.

Примеры:
  python normalize_sequence.py sequences/demo --out out/demo                # набор: камера, время и AHRS из его файлов
  python normalize_sequence.py frames --timestamps frames/timestamps.csv --ahrs ahrs.csv --config my.yaml --out out/run1
  python normalize_sequence.py video.avi --ahrs ahrs.csv --time-shift 0.12 --video
  python normalize_sequence.py frames --fps 25 --reference level.png        # без AHRS
"""
from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import ConfigError, load_config
from ..core.distortion import undistort, undistort_maps
from ..inputs.ahrs import AhrsError, ArrayAhrsSource, CsvAhrsSource, read_columns
from ..inputs.dataset import DatasetError, is_dataset, open_dataset
from ..inputs.estimator import FAILED, AhrsEstimator, ImageEstimator, NoReferenceHorizonError
from ..inputs.frames import FrameSourceError, ImageFolderSource, VideoSource, open_frames
from ..inputs.imageio import ImageIOError, read_image
from ..inputs.plots import plot_errors, plot_sequence
from ..inputs.report import OutputError, SequenceWriter, summarize, write_summary
from ..inputs.sequence import frame_rate, process_sequence

USER_ERRORS = (ConfigError, DatasetError, FrameSourceError, AhrsError, ImageIOError, OutputError, NoReferenceHorizonError)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Нормализация последовательности кадров (разд. 4–5 документа)")
    ap.add_argument("frames", help="набор данных (inputs/dataset.py), папка с картинками, видеофайл или одна картинка")
    ap.add_argument("--ahrs", help="CSV с углами: t,roll,pitch. Без него углы оцениваются по изображению")
    ap.add_argument("--no-ahrs", action="store_true", help="для набора данных: не использовать его ahrs.csv")
    ap.add_argument("--reference", help="эталонный кадр (только без --ahrs): его горизонт задаёт v₀ и γ₀")
    ap.add_argument("--config", help="YAML-конфигурация (configs/example.yaml); аргументы командной строки важнее")
    ap.add_argument("--out", default="out/sequence", help="папка для результатов")
    ap.add_argument("--overwrite", action="store_true", help="заменить результат прошлого запуска в --out")
    ap.add_argument("--video", action="store_true", help="сохранить видео вместо папки PNG")
    ap.add_argument("--save-masks", action="store_true", help="сохранить маски достоверных пикселей")
    ap.add_argument("--truth", help="CSV с истинными углами t,roll,pitch (градусы) — для расчёта ошибок")
    g = ap.add_argument_group("время кадров")
    g.add_argument("--timestamps", help="CSV file,t для папки с кадрами")
    g.add_argument("--fps", type=float, help="частота кадров, если нет меток времени")
    g.add_argument("--t0", type=float, default=0.0, help="время первого кадра при заданной частоте, с")
    g = ap.add_argument_group("переопределение конфигурации")
    g.add_argument("--f", type=float, help="фокусное расстояние, px")
    g.add_argument("--cx", type=float)
    g.add_argument("--cy", type=float)
    g.add_argument("--height", type=float, help="высота камеры над водой, м")
    g.add_argument("--ahrs-units", choices=("deg", "rad"))
    g.add_argument("--time-shift", type=float, help="время камеры = время AHRS + сдвиг, с")
    g.add_argument("--band", type=float, help="полуширина строба Δz при f = 1000 px")
    g.add_argument("--ecc-limit", type=float,
                   help="предел резерва ECC для текущего режима, с; 0 — резерв выключен (по умолчанию с --ahrs 0, без него 10)")
    return ap


def _run(a) -> int:
    ds = open_dataset(a.frames) if is_dataset(a.frames) else None
    if a.no_ahrs and a.ahrs:
        raise ConfigError("--ahrs и --no-ahrs нельзя задать вместе")
    if ds is not None:
        a.ahrs = a.ahrs or (None if a.no_ahrs else ds.ahrs)
        a.truth = a.truth or ds.truth
    cfg = load_config(a.config, {
        "camera.f_px": a.f, "camera.cx_px": a.cx, "camera.cy_px": a.cy, "camera.height_m": a.height,
        "ahrs.units": a.ahrs_units, "ahrs.time_shift_s": a.time_shift, "horizon.band_px": a.band,
        "reserve.limit_ahrs_s" if a.ahrs else "reserve.limit_image_s": a.ecc_limit},
        ds.parameters() if ds else None)
    source = open_frames(a.frames, a.fps, a.timestamps, a.t0) if ds is None else ds.frames
    ahrs = CsvAhrsSource(a.ahrs, cfg.ahrs) if a.ahrs else None
    truth_src, truth_cols = None, None
    if a.truth:
        truth_cols = read_columns(a.truth, extra=("bias_roll", "bias_pitch"))
        truth_src = ArrayAhrsSource(truth_cols["t"], np.radians(truth_cols["roll"]), np.radians(truth_cols["pitch"]),
                                    max_gap_s=np.inf)
    if ahrs is not None and a.reference:
        print("Предупреждение: с AHRS эталон не используется, --reference пропущен. "
              "Нормаль задаёт AHRS, постоянную ошибку установки оценит фильтр.", file=sys.stderr)
    if cfg.camera.f_px is None:
        print("Предупреждение: фокусное расстояние не задано, взято 1000·ширина/1920. "
              "Если оно неверно, углы будут оценены неверно.", file=sys.stderr)

    video_fps = None
    if a.video:
        video_fps = a.fps
        if isinstance(source, VideoSource):
            video_fps = source.fps
        elif isinstance(source, ImageFolderSource):
            video_fps = frame_rate(np.array([t for _, t in source.items])) or a.fps
        video_fps = video_fps or 25.0

    def maps(size):
        return undistort_maps(cfg.camera.matrix(*size), cfg.camera.distortion, size)

    def make_estimator(size):
        if ds is not None and size != ds.size:
            raise DatasetError(f"{ds.root}: кадры {size[0]}x{size[1]}, а в camera.yaml {ds.size[0]}x{ds.size[1]}")
        K = cfg.camera.matrix(*size)
        table = maps(size) if cfg.camera.distortion else None
        mask = None if table is None else table.mask
        if ahrs is not None:
            return AhrsEstimator(K, cfg, ahrs, mask)
        reference = None
        if a.reference:
            reference = read_image(a.reference)
            if reference.shape[1::-1] != size:
                raise FrameSourceError(f"эталон {reference.shape[1]}x{reference.shape[0]}, а кадры {size[0]}x{size[1]}")
            reference = reference if table is None else undistort(reference, table)
        return ImageEstimator(K, cfg, reference, mask)

    total = len(source)

    def progress(r, mean_s):
        done = r.index + 1
        if done % 50 == 0 or done == total:
            print(f"  кадр {done} из {total or '?'}, {mean_s * 1000:.0f} мс на кадр, статус {r.status}", flush=True)

    writer = SequenceWriter(a.out, video_fps, a.save_masks, a.overwrite)
    try:
        estimator, mean_s = process_sequence(source, make_estimator, writer,
                                             maps if cfg.camera.distortion else None, progress)
    finally:
        writer.close()

    rows = writer.rows
    truth = true_bias = None
    if truth_src is not None:
        samples = [truth_src.sample(r["t"]) for r in rows]
        truth = np.degrees([[s.phi, s.theta] for s in samples])
        if {"bias_roll", "bias_pitch"} <= set(truth_cols):
            t = [r["t"] for r in rows]
            true_bias = np.column_stack([np.interp(t, truth_cols["t"], truth_cols[c])
                                         for c in ("bias_roll", "bias_pitch")])
    result = summarize(rows, truth)
    out = Path(a.out)
    write_summary(out / "summary.json", {
        "mode": "ahrs" if ahrs is not None else "image",
        "source": {"frames": str(a.frames), "ahrs": str(a.ahrs) if a.ahrs else None, "reference": None if ahrs is not None else a.reference},
        "K": estimator.K.tolist(), "v0_px": float(estimator.v0), "gamma0_deg": float(np.degrees(estimator.gamma0)),
        "mean_time_per_frame_ms": round(mean_s * 1000, 1), **result, "config": asdict(cfg)})
    plot_sequence(out, rows, true_bias)
    if truth is not None:
        plot_errors(out, rows, truth)

    counts = result["status_counts"]
    print("Статусы: " + ", ".join(f"{s} {c}" for s, c in counts.items() if c))
    if result["final_bias_deg"]:
        print("Смещение AHRS в конце: b̂_φ = {:+.3f}°, b̂_θ = {:+.3f}°".format(*result["final_bias_deg"]))
    if "errors_deg" in result:
        e = result["errors_deg"]
        if e["rms"]:
            print("СКО ошибки углов: φ {:.3f}°, θ {:.3f}°".format(*e["rms"]))
        if e["rms_raw_ahrs"]:
            print("СКО ошибки сырого AHRS: φ {:.3f}°, θ {:.3f}°".format(*e["rms_raw_ahrs"]))
    print(f"Результаты: {out.resolve()}")
    if counts[FAILED] == len(rows):
        print("Ни один кадр не нормализован. Причина на первом кадре: " + rows[0]["reason"], file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = lambda m, *_, **__: print(f"Предупреждение: {m}", file=sys.stderr)
        try:
            return _run(a)
        except USER_ERRORS as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
