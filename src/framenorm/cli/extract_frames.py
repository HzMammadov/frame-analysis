"""Извлечение кадров из видео в папку вместе с файлом меток времени.

Примеры:
  python extract_frames.py video.mp4 --out frames
  python extract_frames.py video.mp4 --out frames --step 5 --start 10 --end 20
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from ..inputs.frames import FrameSourceError, VideoSource
from ..inputs.imageio import ImageIOError, write_image


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Извлечение кадров из видео: PNG и timestamps.csv (file,t)")
    ap.add_argument("video")
    ap.add_argument("--out", default="frames", help="папка для кадров")
    ap.add_argument("--step", type=int, default=1, help="брать каждый N-й кадр")
    ap.add_argument("--start", type=float, default=0.0, help="начало, с")
    ap.add_argument("--end", type=float, help="конец, с")
    ap.add_argument("--fps", type=float, help="частота кадров, если в файле она неверна")
    a = ap.parse_args(argv)
    if a.step < 1:
        ap.error("--step должен быть не меньше 1")
    try:
        source = VideoSource(a.video, a.fps)
    except (FrameSourceError, ImageIOError) as e:
        ap.error(str(e))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fr in source:
        if a.end is not None and fr.t > a.end:
            break
        if fr.t < a.start or fr.index % a.step:
            continue
        name = f"frame_{fr.index:06d}.png"
        write_image(out / name, fr.image)
        rows.append((name, f"{fr.t:.6f}"))
    if not rows:
        print("В заданном промежутке кадров нет.")
        return 1
    with (out / "timestamps.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([("file", "t"), *rows])
    print(f"Кадров: {len(rows)}, частота видео {source.fps:g} кадр/с. Папка: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
