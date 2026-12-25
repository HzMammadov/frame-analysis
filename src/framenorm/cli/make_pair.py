"""Тестовая пара кадров с известными углами качки.

Примеры:
  python make_pair.py --roll 8 --pitch 3 --out pairs/demo
  python make_pair.py --roll 8 --pitch 3 --ahrs-bias 0.3 -0.3 --out pairs/ahrs
  python make_pair.py --image my_sea_photo.jpg --roll 5 --pitch -2 --out pairs/photo
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from ..core.geometry import camera_matrix
from ..inputs.imageio import ImageIOError, read_image, write_image
from ..synth.scene import disturb_image, render_scene


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Генератор пары «нормальный кадр + кадр со смещением»")
    ap.add_argument("--roll", type=float, default=8.0, help="истинный крен φ кадра 2, градусы")
    ap.add_argument("--pitch", type=float, default=3.0, help="истинный дифферент θ кадра 2, градусы")
    ap.add_argument("--ahrs-bias", type=float, nargs=2, default=(0.3, -0.3), metavar=("Bφ", "Bθ"),
                    help="систематическая ошибка AHRS, градусы (по умолчанию 0.3 −0.3, как в п. 5.5)")
    ap.add_argument("--image", help="своя фотография вместо синтетической сцены (будет кадром 1)")
    ap.add_argument("--size", default="1920x1080", help="размер синтетического кадра, ШxВ")
    ap.add_argument("--f", type=float, help="фокусное расстояние, px (по умолчанию 1000·ширина/1920)")
    ap.add_argument("--seed", type=int, default=7, help="зерно синтетической сцены")
    ap.add_argument("--noise", type=float, default=2.0, help="СКО шума матрицы, уровни яркости")
    ap.add_argument("--fog", type=float, default=0.0, help="дымка у горизонта, 0…1")
    ap.add_argument("--out", default="pairs/demo")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    phi, theta = np.radians(a.roll), np.radians(a.pitch)
    if a.image:
        try:
            f1 = read_image(a.image)
        except ImageIOError as e:
            ap.error(str(e))
        h, w = f1.shape[:2]
        K = camera_matrix(w, h, a.f)
        f2, m2 = disturb_image(f1, phi, theta, K)
        write_image(os.path.join(a.out, "frame2_mask.png"), m2)
        source = f"photo:{os.path.basename(a.image)}"
    else:
        w, h = (int(x) for x in a.size.lower().split("x"))
        K = camera_matrix(w, h, a.f)
        f1 = render_scene(w, h, K, 0.0, 0.0, seed=a.seed, noise_seed=1, noise_sigma=a.noise, fog=a.fog)
        f2 = render_scene(w, h, K, phi, theta, seed=a.seed, noise_seed=2, noise_sigma=a.noise, fog=a.fog)
        source = "synthetic"

    write_image(os.path.join(a.out, "frame1.png"), f1)
    write_image(os.path.join(a.out, "frame2.png"), f2)
    truth = {
        "roll_deg": a.roll, "pitch_deg": a.pitch,
        "ahrs_roll_deg": a.roll + a.ahrs_bias[0], "ahrs_pitch_deg": a.pitch + a.ahrs_bias[1],
        "f_px": float(K[0, 0]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
        "width": w, "height": h, "source": source,
    }
    with open(os.path.join(a.out, "truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, ensure_ascii=False, indent=2)
    print(f"Пара сохранена в {os.path.abspath(a.out)}")
    extra = f" --mask2 {a.out}/frame2_mask.png" if a.image else ""
    if a.f:
        extra += f" --f {a.f:g}"
    base = f"python normalize_pair.py {a.out}/frame1.png {a.out}/frame2.png --truth {a.out}/truth.json{extra}"
    print("Только по изображению:")
    print(f"  {base} --out out/{os.path.basename(a.out)}")
    print("С углами AHRS (с ошибкой):")
    print(f"  {base} --roll {truth['ahrs_roll_deg']:g} --pitch {truth['ahrs_pitch_deg']:g} "
          f"--out out/{os.path.basename(a.out)}_ahrs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
