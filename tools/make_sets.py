#!/usr/bin/env python3
"""Синтетические наборы для прогона, п. 3.1 docs/TEST_PLAN.md.

  python tools/make_sets.py                       # все наборы
  python tools/make_sets.py synth_clear --workers 4

Волны x3 и supersample = 2: гребни ближе к реальным кадрам. У пяти наборов synth_drift кадры общие,
различается только AHRS: файлы кадров — жёсткие ссылки, места они не занимают. Уже готовые кадры
не рендерятся повторно, прерванный расчёт можно продолжить той же командой.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from common import add_data_root, init_worker

from framenorm.inputs.imageio import write_image
from framenorm.synth.sequence import SequenceSpec, frame_name, render_frame, write_dataset_files

BASE = SequenceSpec(width=1280, height=720, fps=30.0, supersample=2, wave_gain=3.0, drift_deg_per_s=0.0)
DRIFTS = (0.0, 0.01, 0.03, 0.05, 0.1)
# дымка закрывает горизонт при густоте от ~1.2, поэтому пауза короче отрезка fog_interval примерно на 1.6 с
SETS = {
    "synth_clear": replace(BASE, width=1920, height=1080, duration_s=25.0),
    # числа примера 7 MD: b_θ = 0.3°, b_φ = −0.3°
    "synth_bias_jump": replace(BASE, duration_s=25.0, bias_roll_deg=-0.3, bias_pitch_deg=0.3,
                               bias_jump_s=12.5, bias_jump_deg=(0.0, -0.15)),
    "synth_fog_short": replace(BASE, duration_s=20.0, fog_interval=(8.0, 12.0)),      # закрыт ~2.4 с, меньше 3 с
    "synth_fog_long": replace(BASE, duration_s=26.0, fog_interval=(6.0, 20.6)),       # закрыт ~13 с, больше 10 с
    **{f"synth_drift_{v:g}": replace(BASE, duration_s=24.0, fog_interval=(8.0, 17.6), drift_deg_per_s=v)   # ~8 с
       for v in DRIFTS},
}
AHRS_FIELDS = ("ahrs_rate_hz", "bias_roll_deg", "bias_pitch_deg", "drift_deg_per_s", "ahrs_noise_deg",
               "bias_jump_s", "bias_jump_deg")


def _image_key(spec: SequenceSpec) -> str:
    """Записи с одинаковым ключом дают одинаковые кадры: AHRS на них не влияет."""
    d = asdict(spec)
    for name in AHRS_FIELDS:
        d.pop(name)
    return json.dumps(d, sort_keys=True)


def _render(task) -> None:
    spec, index, path = task
    tmp = path.with_name(path.stem + ".part.png")      # недописанный кадр не сойдёт за готовый
    write_image(tmp, render_frame(spec, index).image)
    os.replace(tmp, path)


def _link(src: Path, dst: Path) -> None:
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Синтетические наборы для прогона")
    ap.add_argument("sets", nargs="*", metavar="набор", help=f"по умолчанию все: {', '.join(SETS)}")
    ap.add_argument("--workers", type=int, default=7)
    add_data_root(ap)
    a = ap.parse_args(argv)
    names = a.sets or list(SETS)
    if unknown := set(names) - set(SETS):
        ap.error(f"нет такого набора: {', '.join(sorted(unknown))}")
    ready: dict[str, Path] = {}
    with ProcessPoolExecutor(a.workers, initializer=init_worker) as pool:
        for name in names:
            spec, started = SETS[name], time.perf_counter()
            folder = a.data_root / "sets" / name / "frames"
            folder.mkdir(parents=True, exist_ok=True)
            twin = ready.setdefault(_image_key(spec), folder)
            todo = [i for i in range(spec.n_frames) if not (folder / frame_name(i)).exists()]
            if twin != folder:
                for i in todo:
                    _link(twin / frame_name(i), folder / frame_name(i))
            else:
                list(pool.map(_render, [(spec, i, folder / frame_name(i)) for i in todo], chunksize=2))
            write_dataset_files(spec, folder.parent, {"name": name, "frames_shared_with": twin.parent.name if twin != folder else None})
            print(f"{name}: {spec.n_frames} кадров, {time.perf_counter() - started:.0f} с", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
