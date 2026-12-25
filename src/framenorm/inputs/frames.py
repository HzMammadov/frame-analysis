"""Источники кадров: папка с картинками, видеофайл, один кадр.

Источник — любой объект, по которому можно пройти циклом и получить Frame по одному.
Кадры не накапливаются в памяти. Новый источник (например, для набора с IMU)
достаточно сделать итерируемым с тем же типом элементов.
"""
from __future__ import annotations

import csv
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .imageio import read_image, require_ascii_video_path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm", ".mpg", ".mpeg"}


class FrameSourceError(ValueError):
    """Источник кадров задан неверно."""


@dataclass
class Frame:
    index: int
    t: float                 # метка времени камеры, с
    image: np.ndarray
    name: str


class FrameSource(Protocol):
    def __iter__(self) -> Iterator[Frame]: ...


def _natural_key(name: str):
    """frame_2 раньше frame_10."""
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def read_timestamps(path) -> list[tuple[str, float]]:
    """CSV со столбцами file,t. Возвращает пары по возрастанию t."""
    p = Path(path)
    if not p.is_file():
        raise FrameSourceError(f"файл меток времени не найден: {p}")
    with p.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, skipinitialspace=True)
        if not {"file", "t"} <= set(reader.fieldnames or []):
            raise FrameSourceError(f"{p}: нужны столбцы file,t, а есть {', '.join(reader.fieldnames or [])}")
        rows = []
        for row in reader:
            try:
                rows.append((row["file"].strip(), float(row["t"])))
            except (TypeError, ValueError, AttributeError):
                raise FrameSourceError(f"{p}, строка {reader.line_num}: не удалось прочитать file,t") from None
    rows.sort(key=lambda r: r[1])
    for (_, a), (name, b) in zip(rows, rows[1:]):
        if a == b:
            raise FrameSourceError(f"{p}: метка t = {b} повторяется ({name})")
    return rows


class ImageFolderSource:
    """Папка с картинками. Время — из CSV file,t или из постоянной частоты fps."""

    def __init__(self, folder, fps: float | None = None, timestamps=None, t0: float = 0.0):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FrameSourceError(f"папка с кадрами не найдена: {self.folder}")
        on_disk = sorted((p.name for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_EXT), key=_natural_key)
        if timestamps is not None:
            self.items = read_timestamps(timestamps)
            missing = [n for n, _ in self.items if not (self.folder / n).is_file()]
            if missing:
                raise FrameSourceError(f"в {self.folder} нет кадров из файла меток: {', '.join(missing[:5])}"
                                       + (f" и ещё {len(missing) - 5}" if len(missing) > 5 else ""))
            extra = set(on_disk) - {n for n, _ in self.items}
            if extra:
                warnings.warn(f"кадров без метки времени: {len(extra)}, они пропущены", stacklevel=2)
        elif fps:
            self.items = [(n, t0 + i / fps) for i, n in enumerate(on_disk)]
        else:
            raise FrameSourceError("для папки с кадрами задайте частоту fps или файл меток времени (file,t)")
        if not self.items:
            raise FrameSourceError(f"в папке нет картинок: {self.folder}")

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Frame]:
        for i, (name, t) in enumerate(self.items):
            yield Frame(i, t, read_image(self.folder / name), name)


class VideoSource:
    """Видеофайл. Время кадра — номер / fps; fps берётся из файла, если не задан явно."""

    def __init__(self, path, fps: float | None = None, t0: float = 0.0):
        self.path = Path(path)
        if not self.path.is_file():
            raise FrameSourceError(f"видео не найдено: {self.path}")
        self._name = require_ascii_video_path(path)
        self.t0 = t0
        cap = self._open()
        self.fps = fps or cap.get(cv2.CAP_PROP_FPS)
        self._count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not self.fps or not np.isfinite(self.fps) or self.fps <= 0:
            raise FrameSourceError(f"{self.path}: в файле нет частоты кадров, задайте fps")

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._name)
        if not cap.isOpened():
            raise FrameSourceError(f"OpenCV не открыл видео: {self.path}")
        return cap

    def __len__(self) -> int:
        return max(self._count, 0)

    def __iter__(self) -> Iterator[Frame]:
        cap = self._open()
        try:
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    return
                yield Frame(i, self.t0 + i / self.fps, img, f"{self.path.stem}_{i:06d}")
                i += 1
        finally:
            cap.release()


class SingleFrameSource:
    """Один кадр. Вместе с эталоном даёт пару «эталон + кадр»."""

    def __init__(self, path, t: float = 0.0):
        self.path, self.t = Path(path), t

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[Frame]:
        yield Frame(0, self.t, read_image(self.path), self.path.name)


def open_frames(path, fps: float | None = None, timestamps=None, t0: float = 0.0) -> FrameSource:
    """Выбирает источник по пути: папка, видео или одна картинка."""
    p = Path(path)
    if p.is_dir():
        return ImageFolderSource(p, fps, timestamps, t0)
    if timestamps is not None:
        raise FrameSourceError("файл меток времени применим только к папке с кадрами")
    if p.suffix.lower() in VIDEO_EXT:
        return VideoSource(p, fps, t0)
    if p.suffix.lower() in IMAGE_EXT:
        return SingleFrameSource(p, t0)
    raise FrameSourceError(f"не папка, не видео и не картинка: {p}")
