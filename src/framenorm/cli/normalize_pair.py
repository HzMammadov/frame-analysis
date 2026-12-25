"""Нормализация второго кадра по первому.

Примеры:
  python normalize_pair.py pairs/demo/frame1.png pairs/demo/frame2.png
  python normalize_pair.py f1.png f2.png --roll 8.3 --pitch 2.7      # углы AHRS для кадра 2
  python normalize_pair.py f1.png f2.png --truth pairs/demo/truth.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

from ..core.geometry import camera_matrix
from ..inputs.imageio import ImageIOError, read_image, write_image
from ..inputs.pair import PipelineParams, compare_with_truth, normalize_pair
from ..inputs.viz import save_comparison


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Нормализация кадра 2 относительно кадра 1 (разд. 4–5 документа)")
    ap.add_argument("frame1", help="нормальный (эталонный) кадр")
    ap.add_argument("frame2", help="кадр со смещением")
    ap.add_argument("--roll", type=float, help="крен φ кадра 2 по AHRS, градусы")
    ap.add_argument("--pitch", type=float, help="дифферент θ кадра 2 по AHRS, градусы")
    ap.add_argument("--f", type=float, help="фокусное расстояние, px (по умолчанию 1000·ширина/1920)")
    ap.add_argument("--cx", type=float, help="главная точка, u (по умолчанию центр кадра)")
    ap.add_argument("--cy", type=float, help="главная точка, v (по умолчанию центр кадра)")
    ap.add_argument("--band", type=float, default=25.0, help="полуширина строба Δz при f = 1000 px (по умолчанию 25)")
    ap.add_argument("--max-iter", type=int, default=6)
    ap.add_argument("--no-horizon", action="store_true", help="не использовать горизонт (только ECC)")
    ap.add_argument("--no-ecc", action="store_true", help="не использовать резерв ECC")
    ap.add_argument("--mask2", help="маска достоверных пикселей кадра 2 (белое — достоверно)")
    ap.add_argument("--truth", help="truth.json от make_pair.py — для расчёта ошибок")
    ap.add_argument("--out", default="out", help="папка для результатов")
    a = ap.parse_args(argv)

    if (a.roll is None) != (a.pitch is None):
        ap.error("--roll и --pitch задаются вместе")
    try:
        f1, f2 = read_image(a.frame1), read_image(a.frame2)
        mask2 = read_image(a.mask2, cv2.IMREAD_GRAYSCALE) if a.mask2 else None
    except ImageIOError as e:
        ap.error(str(e))
    h, w = f1.shape[:2]
    K = camera_matrix(w, h, a.f, a.cx, a.cy)
    params = PipelineParams(band_px=a.band, max_iter=a.max_iter,
                            use_horizon=not a.no_horizon, use_ecc=not a.no_ecc)
    ahrs = (a.roll, a.pitch) if a.roll is not None else None

    if mask2 is not None:
        if mask2.shape != f2.shape[:2]:
            ap.error("маска --mask2 не совпадает по размеру с кадром 2")
        mask2 = np.where(mask2 > 127, 255, 0).astype(np.uint8)

    res = normalize_pair(f1, f2, K, ahrs, params, mask2)

    os.makedirs(a.out, exist_ok=True)
    write_image(os.path.join(a.out, "frame2_normalized.png"), res.normalized)
    write_image(os.path.join(a.out, "frame2_normalized_mask.png"), res.mask)
    save_comparison(os.path.join(a.out, "comparison.png"), f1, f2, res)
    report = res.summary()
    if a.truth:
        with open(a.truth, encoding="utf-8") as fh:
            t = json.load(fh)
        report["truth"] = t
        report["errors"] = compare_with_truth(res, t["roll_deg"], t["pitch_deg"])
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"K: f = {K[1, 1]:.1f} px, c = ({K[0, 2]:.1f}, {K[1, 2]:.1f})")
    print(f"Эталон: {res.reference}, v0 = {res.v0:.2f} px, γ0 = {report['gamma0_deg']:.3f}°")
    print(f"Источник углов: {res.angle_source}")
    for it in res.log:
        print(f"  итерация {it.k} [{it.method}]: φ = {it.phi_deg:.3f}°, θ = {it.theta_deg:.3f}° "
              f"(поправка {it.d_phi_deg:+.3f}°, {it.d_theta_deg:+.3f}°) — {it.detail}")
    print(f"Итог: φ = {report['angles_deg']['roll_phi']:.3f}°, θ = {report['angles_deg']['pitch_theta']:.3f}°")
    m = res.metrics
    print(f"ZNCC с кадром 1: {m['zncc_before']:.3f} → {m['zncc_after']:.3f}; "
          f"достоверных пикселей {m['valid_fraction']:.1%}")
    if "horizon_residual" in m:
        r = m["horizon_residual"]
        print(f"Остаток по горизонту: Δv = {r['dv_center_px']:+.2f} px, Δγ = {r['dgamma_deg']:+.3f}°, "
              f"макс. отклонение {r['max_dev_px']:.2f} px")
    if "errors" in report:
        e = report["errors"]
        print(f"Ошибка против истины: φ {e['roll_error_deg']:+.4f}°, θ {e['pitch_error_deg']:+.4f}°, "
              f"смещение пикселя: макс {e['max_pixel_error_px']:.2f} px, среднее {e['mean_pixel_error_px']:.2f} px")
    print(f"Результаты: {os.path.abspath(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
