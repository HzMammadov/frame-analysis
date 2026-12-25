"""Вывод для последовательности, п. 4.4 TASK.md: кадры, журнал CSV, графики, сводка JSON."""
from __future__ import annotations

import csv
import json
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from .estimator import AHRS_ONLY, ECC, HORIZON, STATUSES, FrameResult
from .imageio import require_ascii_video_path, write_image

COLUMNS = ("index", "name", "t", "phi_ahrs_deg", "theta_ahrs_deg", "b_phi_deg", "b_theta_deg", "phi_deg", "theta_deg",
           "c_phi_deg", "c_theta_deg", "jump_phi_deg", "jump_theta_deg", "b_jump_phi_deg", "b_jump_theta_deg",
           "method", "status", "reason",
           "v_u_px", "gamma_u_deg", "ecc_cc")


class OutputError(OSError):
    """Папка результата не годится."""


def journal_row(r: FrameResult) -> dict:
    """Строка журнала. phi/theta — углы, по которым построен кадр; b — после обновления на этом кадре."""
    pairs = {"ahrs": r.ahrs, "b": r.bias, "": r.angles, "c": r.reserve, "jump": r.jump, "b_jump": r.bias_jump}
    row = {"index": r.index, "name": r.name, "t": r.t, "method": r.method, "status": r.status, "reason": r.reason,
           "v_u_px": r.v_u, "gamma_u_deg": float(np.degrees(r.gamma_u)), "ecc_cc": r.ecc_cc}
    for key, pair in pairs.items():
        phi, theta = np.degrees(pair)
        names = {"ahrs": ("phi_ahrs_deg", "theta_ahrs_deg"), "": ("phi_deg", "theta_deg")}.get(
            key, (f"{key}_phi_deg", f"{key}_theta_deg"))
        row[names[0]], row[names[1]] = float(phi), float(theta)
    return row


def csv_cell(x):
    if isinstance(x, float):
        return "" if np.isnan(x) else f"{x:.6f}"
    return x


class SequenceWriter:
    """Пишет результат по мере обработки. В памяти остаются только числа журнала, не кадры."""

    def __init__(self, out, video_fps: float | None = None, save_masks: bool = False, overwrite: bool = False):
        self.out = Path(out)
        self.frames_dir = self.out / "normalized"
        self.masks_dir = self.out / "masks" if save_masks else None
        self._video_path = None
        if video_fps:
            self._video_path = require_ascii_video_path((self.out / "normalized.mp4").resolve())
        self._video_fps, self._video = video_fps, None
        self._clean(overwrite)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self._csv_file = (self.out / "journal.csv").open("w", encoding="utf-8-sig", newline="")
        self._csv = csv.DictWriter(self._csv_file, COLUMNS)
        self._csv.writeheader()

    def _clean(self, overwrite: bool) -> None:
        """Кадры прошлого запуска нельзя оставить рядом: на месте failed они сошли бы за результат."""
        old = [p for d in (self.frames_dir, self.out / "masks") if d.is_dir() for p in d.glob("*.png")]
        old += [p for p in (self.out / "normalized.mp4",) if p.exists()]
        if old and not overwrite:
            raise OutputError(f"в {self.out} уже есть результат ({len(old)} файлов). "
                              "Укажите другую папку --out или добавьте --overwrite.")
        for p in old:
            p.unlink()

    def add(self, r: FrameResult, size: tuple[int, int]) -> None:
        row = journal_row(r)
        self.rows.append(row)
        self._csv.writerow({k: csv_cell(v) for k, v in row.items()})
        stem = f"{r.index:06d}_{Path(r.name).stem}"
        if r.frame is not None:
            if self._video_path is None:
                write_image(self.frames_dir / f"{stem}.png", r.frame.image)
            if self.masks_dir is not None:
                write_image(self.masks_dir / f"{stem}.png", r.frame.mask)
        if self._video_path is not None:
            self._write_video(r, size)

    def _write_video(self, r: FrameResult, size: tuple[int, int]) -> None:
        if self._video is None:
            self._video = cv2.VideoWriter(self._video_path, cv2.VideoWriter_fourcc(*"mp4v"), self._video_fps, size)
            if not self._video.isOpened():
                raise OutputError(f"OpenCV не создал видео {self._video_path}")
        if r.frame is not None:
            self._video.write(r.frame.image)
            return
        # кадр нужен, чтобы время в видео не сбилось, но за нормализованный он сойти не должен
        blank = np.zeros((size[1], size[0], 3), np.uint8)
        cv2.putText(blank, "FAILED", (size[0] // 12, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, size[1] / 240.0,
                    (80, 80, 255), max(1, size[1] // 180), cv2.LINE_AA)
        self._video.write(blank)

    def close(self) -> None:
        self._csv_file.close()
        if self._video is not None:
            self._video.release()


def _rms(x: np.ndarray) -> list[float] | None:
    x = x[~np.isnan(x).any(axis=1)]
    return np.sqrt((x ** 2).mean(axis=0)).round(4).tolist() if len(x) else None


def pair_column(rows: list[dict], name: str) -> np.ndarray:
    """Два столбца журнала (крен, дифферент) как массив N×2. name — например "b_{}_deg"."""
    return np.array([[r[name.format("phi")], r[name.format("theta")]] for r in rows], float).reshape(-1, 2)


def summarize(rows: list[dict], truth: np.ndarray | None = None) -> dict:
    """Сводка по журналу. truth — истинные углы N×2, градусы, если известны. Пары — [крен, дифферент]."""
    n = len(rows)
    counts = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    jumps, restarts = np.abs(pair_column(rows, "jump_{}_deg")), np.abs(pair_column(rows, "b_jump_{}_deg"))
    bias = pair_column(rows, "b_{}_deg")
    segments = []
    for status, group in groupby(rows, key=lambda r: r["status"]):
        g = list(group)
        segments.append({"status": status, "t_start": g[0]["t"], "t_end": g[-1]["t"], "frames": len(g)})
    out = {
        "frames": n,
        "status_counts": counts,
        "status_share": {s: round(c / n, 4) if n else 0.0 for s, c in counts.items()},
        "segments": segments,
        "final_bias_deg": None if not n or np.isnan(bias[-1]).any() else bias[-1].round(4).tolist(),
        "reserve_resets": {"count": int((jumps > 0).any(axis=1).sum()),
                           "max_jump_deg": jumps.max(axis=0).round(4).tolist() if n else None},
        "filter_restarts": {"count": int((restarts > 0).any(axis=1).sum()),
                            "max_bias_jump_deg": restarts.max(axis=0).round(4).tolist() if n else None},
    }
    if truth is not None and n:
        error = pair_column(rows, "{}_deg") - truth
        raw = pair_column(rows, "{}_ahrs_deg") - truth
        status = np.array([r["status"] for r in rows])
        out["errors_deg"] = {
            "rms": _rms(error),
            "max_abs": None if np.isnan(error).all() else np.nanmax(np.abs(error), axis=0).round(4).tolist(),
            "rms_raw_ahrs": _rms(raw),
            "rms_by_status": {s: _rms(error[status == s]) for s in (HORIZON, ECC, AHRS_ONLY) if (status == s).any()},
            "rms_raw_ahrs_by_status": {s: v for s in (HORIZON, ECC, AHRS_ONLY)
                                       if (status == s).any() and (v := _rms(raw[status == s])) is not None},
        }
    return out


def write_summary(path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
