"""Чтение и запись картинок по путям с нелатинскими буквами.

OpenCV на Windows не открывает файл, если в пути есть нелатинские буквы, поэтому
байты читает и пишет numpy, а OpenCV только кодирует и декодирует.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class ImageIOError(OSError):
    """Картинку не удалось прочитать или записать."""


def read_image(path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise ImageIOError(f"файл не найден: {p}")
    data = np.fromfile(p, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise ImageIOError(f"не удалось прочитать картинку: {p}")
    return img


def write_image(path, img: np.ndarray) -> None:
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        raise ImageIOError(f"не удалось закодировать картинку: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(p)


def require_ascii_video_path(path) -> str:
    """Путь к видео для OpenCV. Обойти ограничение через память, как для картинок, нельзя."""
    s = str(path)
    if not s.isascii():
        raise ImageIOError(f"путь к видео содержит нелатинские буквы, OpenCV его не откроет: {s}. "
                           "Переместите видео в папку с латинским именем.")
    return s
