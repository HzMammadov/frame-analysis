"""Нормализация кадра по эталону или без него.

Примеры:
  python normalize_pair.py pairs/demo/frame1.png pairs/demo/frame2.png
  python normalize_pair.py f1.png f2.png --roll 8.3 --pitch 2.7      # углы AHRS для кадра 2
  python normalize_pair.py f1.png f2.png --truth pairs/demo/truth.json
  python normalize_pair.py f2.png --height 15                        # один кадр, без эталона
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ..config import ConfigError, load_config
from ..core.distortion import undistort, undistort_maps
from ..inputs.imageio import ImageIOError, read_image, write_image
from ..inputs.pair import PipelineParams, compare_with_truth, normalize_pair
from ..inputs.viz import save_comparison


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Нормализация кадра 2 относительно кадра 1 (разд. 4–5 документа)")
    ap.add_argument("frames", nargs="+", metavar="кадр",
                    help="эталон и кадр со смещением; если кадр один, он нормализуется без эталона")
    ap.add_argument("--config", help="YAML-конфигурация (configs/example.yaml); аргументы командной строки важнее")
    ap.add_argument("--roll", type=float, help="крен φ кадра 2 по AHRS, градусы")
    ap.add_argument("--pitch", type=float, help="дифферент θ кадра 2 по AHRS, градусы")
    ap.add_argument("--f", type=float, help="фокусное расстояние, px (по умолчанию 1000·ширина/1920)")
    ap.add_argument("--cx", type=float, help="главная точка, u (по умолчанию центр кадра)")
    ap.add_argument("--cy", type=float, help="главная точка, v (по умолчанию центр кадра)")
    ap.add_argument("--height", type=float,
                    help="высота камеры над водой, м: понижение горизонта для v₀ без эталона (по умолчанию 0)")
    ap.add_argument("--band", type=float, help="полуширина строба Δz при f = 1000 px (по умолчанию 25)")
    ap.add_argument("--max-iter", type=int, default=6)
    ap.add_argument("--no-horizon", action="store_true", help="не использовать горизонт (только ECC)")
    ap.add_argument("--no-ecc", action="store_true", help="не использовать резерв ECC")
    ap.add_argument("--mask2", help="маска достоверных пикселей кадра 2 (белое — достоверно)")
    ap.add_argument("--truth", help="truth.json от make_pair.py — для расчёта ошибок")
    ap.add_argument("--out", default="out", help="папка для результатов")
    a = ap.parse_args(argv)

    if len(a.frames) > 2:
        ap.error("нужен один кадр или пара «эталон кадр»")
    if (a.roll is None) != (a.pitch is None):
        ap.error("--roll и --pitch задаются вместе")
    try:
        f1 = read_image(a.frames[0]) if len(a.frames) == 2 else None
        f2 = read_image(a.frames[-1])
        mask2 = read_image(a.mask2, cv2.IMREAD_GRAYSCALE) if a.mask2 else None
    except ImageIOError as e:
        ap.error(str(e))
    if f1 is not None and f1.shape[:2] != f2.shape[:2]:
        ap.error("кадры должны быть одного размера")
    h, w = f2.shape[:2]
    try:
        cfg = load_config(a.config, {"camera.f_px": a.f, "camera.cx_px": a.cx, "camera.cy_px": a.cy,
                                     "camera.height_m": a.height, "horizon.band_px": a.band})
    except ConfigError as e:
        ap.error(str(e))
    K = cfg.camera.matrix(w, h)
    params = PipelineParams(band_px=cfg.horizon.band_px, max_iter=a.max_iter, cam_height_m=cfg.camera.height_m,
                            use_horizon=not a.no_horizon, use_ecc=not a.no_ecc, horizon=cfg.horizon)
    ahrs = (a.roll, a.pitch) if a.roll is not None else None
    if mask2 is not None:
        if mask2.shape != f2.shape[:2]:
            ap.error("маска --mask2 не совпадает по размеру с кадром 2")
        mask2 = np.where(mask2 > 127, 255, 0).astype(np.uint8)
    if cfg.camera.distortion:
        maps = undistort_maps(K, cfg.camera.distortion, (w, h))
        f1 = None if f1 is None else undistort(f1, maps)
        f2 = undistort(f2, maps)
        mask2 = maps.mask if mask2 is None else cv2.bitwise_and(undistort(mask2, maps), maps.mask)
        mask2 = np.where(mask2 == 255, 255, 0).astype(np.uint8)

    res = normalize_pair(f1, f2, K, ahrs, params, mask2)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = {out / "frame2_normalized.png": res.normalized, out / "frame2_normalized_mask.png": res.mask}
    for path, img in targets.items():
        if img is not None:
            write_image(path, img)
        else:
            path.unlink(missing_ok=True)   # иначе за результат сойдёт кадр прошлого запуска
    save_comparison(out / "comparison.png", f1, f2, res)
    report = res.summary()
    if a.truth:
        t = json.loads(Path(a.truth).read_text(encoding="utf-8"))
        report["truth"] = t
        if res.status != "failed":
            report["errors"] = compare_with_truth(res, t["roll_deg"], t["pitch_deg"])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"K: f = {K[1, 1]:.1f} px, c = ({K[0, 2]:.1f}, {K[1, 2]:.1f})")
    print(f"Эталон: {res.reference}, v0 = {res.v0:.2f} px, γ0 = {report['gamma0_deg']:.3f}°")
    print(f"Источник углов: {res.angle_source}")
    for it in res.log:
        print(f"  итерация {it.k} [{it.method}]: φ = {it.phi_deg:.3f}°, θ = {it.theta_deg:.3f}° "
              f"(поправка {it.d_phi_deg:+.3f}°, {it.d_theta_deg:+.3f}°) — {it.detail}")
    print(f"Статус: {res.status}" + (f" — {res.reason}" if res.reason else ""))
    if res.status == "failed":
        print("Нормализованного кадра нет.")
        print(f"Результаты: {out.resolve()}")
        return 2
    print(f"Итог: φ = {report['angles_deg']['roll_phi']:.3f}°, θ = {report['angles_deg']['pitch_theta']:.3f}°")
    m = res.metrics
    if "zncc_after" in m:
        print(f"ZNCC с кадром 1: {m['zncc_before']:.3f} → {m['zncc_after']:.3f}; "
              f"достоверных пикселей {m['valid_fraction']:.1%}")
    else:
        print(f"Достоверных пикселей {m['valid_fraction']:.1%}")
    if "horizon_residual" in m:
        r = m["horizon_residual"]
        print(f"Остаток по горизонту: Δv = {r['dv_center_px']:+.2f} px, Δγ = {r['dgamma_deg']:+.3f}°, "
              f"макс. отклонение {r['max_dev_px']:.2f} px")
    if "errors" in report:
        e = report["errors"]
        print(f"Ошибка против истины: φ {e['roll_error_deg']:+.4f}°, θ {e['pitch_error_deg']:+.4f}°, "
              f"смещение пикселя: макс {e['max_pixel_error_px']:.2f} px, среднее {e['mean_pixel_error_px']:.2f} px")
    print(f"Результаты: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
