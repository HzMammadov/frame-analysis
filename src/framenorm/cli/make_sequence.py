"""Синтетическая последовательность кадров с записью AHRS и истинными углами.

Примеры:
  python make_sequence.py --out sequences/demo
  python make_sequence.py --duration 20 --fps 10 --fog 6 10 --out sequences/fog
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..synth.sequence import SequenceSpec, write_sequence


def main(argv=None) -> int:
    s = SequenceSpec()
    ap = argparse.ArgumentParser(description="Генератор последовательности: кадры, AHRS, истинные углы")
    ap.add_argument("--out", default="sequences/demo")
    ap.add_argument("--size", default=f"{s.width}x{s.height}", help="размер кадра, ШxВ")
    ap.add_argument("--f", type=float, help="фокусное расстояние, px (по умолчанию 1000·ширина/1920)")
    ap.add_argument("--duration", type=float, default=s.duration_s, help="длительность, с")
    ap.add_argument("--fps", type=float, default=s.fps, help="частота кадров")
    ap.add_argument("--roll-amp", type=float, default=s.roll_amp_deg, help="амплитуда крена, градусы")
    ap.add_argument("--pitch-amp", type=float, default=s.pitch_amp_deg, help="амплитуда дифферента, градусы")
    ap.add_argument("--period", type=float, default=s.roll_period_s, help="период качки, с")
    ap.add_argument("--ahrs-rate", type=float, default=s.ahrs_rate_hz, help="частота AHRS, Гц")
    ap.add_argument("--ahrs-bias", type=float, nargs=2, default=(s.bias_roll_deg, s.bias_pitch_deg),
                    metavar=("Bφ", "Bθ"), help="смещение AHRS, градусы")
    ap.add_argument("--ahrs-noise", type=float, default=s.ahrs_noise_deg, help="СКО белого шума AHRS, градусы")
    ap.add_argument("--ahrs-drift", type=float, default=s.drift_deg_per_s, help="дрейф AHRS, градусов в секунду")
    ap.add_argument("--fog", type=float, nargs=2, metavar=("НАЧАЛО", "КОНЕЦ"), help="отрезок густой дымки, с")
    ap.add_argument("--fog-level", type=float, default=s.fog_level, help="густота дымки; от 1.5 горизонт закрыт полностью")
    ap.add_argument("--fog-ramp", type=float, default=s.fog_ramp_s, help="за сколько секунд дымка густеет и редеет")
    ap.add_argument("--noise", type=float, default=s.noise_sigma, help="СКО шума матрицы, уровни яркости")
    ap.add_argument("--supersample", type=int, default=s.supersample, help="сглаживание; 2 — качественнее и медленнее")
    ap.add_argument("--seed", type=int, default=s.seed)
    a = ap.parse_args(argv)
    try:
        w, h = (int(x) for x in a.size.lower().split("x"))
    except ValueError:
        ap.error("--size задаётся как ШxВ, например 640x360")
    if min(w, h, a.duration, a.fps, a.period, a.ahrs_rate, a.supersample) <= 0:
        ap.error("размер, длительность, частоты, период и supersample должны быть больше 0")
    spec = SequenceSpec(width=w, height=h, f_px=a.f, duration_s=a.duration, fps=a.fps,
                        roll_amp_deg=a.roll_amp, pitch_amp_deg=a.pitch_amp, roll_period_s=a.period,
                        pitch_period_s=a.period, ahrs_rate_hz=a.ahrs_rate, bias_roll_deg=a.ahrs_bias[0],
                        bias_pitch_deg=a.ahrs_bias[1], ahrs_noise_deg=a.ahrs_noise, drift_deg_per_s=a.ahrs_drift,
                        fog_interval=tuple(a.fog) if a.fog else None, fog_level=a.fog_level, fog_ramp_s=a.fog_ramp, noise_sigma=a.noise,
                        supersample=a.supersample, seed=a.seed)
    write_sequence(spec, a.out)
    o = a.out.rstrip("/\\")
    print(f"Кадров: {spec.n_frames}. Папка: {Path(a.out).resolve()}")
    base = f"python normalize_sequence.py {o}/frames --timestamps {o}/timestamps.csv --config {o}/config.yaml --truth {o}/truth.csv"
    print(f"С AHRS:       {base} --ahrs {o}/ahrs.csv --out out/{Path(o).name}_ahrs")
    print(f"Только кадры: {base} --out out/{Path(o).name}_image")
    return 0


if __name__ == "__main__":
    sys.exit(main())
