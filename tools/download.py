#!/usr/bin/env python3
"""Скачивание нужной части MODD2 и Pohang, пп. 3.2–3.3 docs/TEST_PLAN.md.

  python tools/download.py modd2 pohang --dry-run      # что и сколько будет скачано
  python tools/download.py modd2 pohang

Архивы целиком не нужны: оглавление ZIP и отдельные файлы читаются по HTTP Range. Файлы ложатся в
raw\\<источник>\\ с путями архива и без изменений, контрольные суммы проверяются. Уже скачанное не
качается повторно. Перед скачиванием больше 5 ГБ нужно явное согласие: --limit-gb.
"""
from __future__ import annotations

import argparse
import io
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from common import add_data_root

MODD2 = "https://box.vicos.si/borja/modd2_dataset/"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
# последовательности с открытым морем, прямым краем воды и качкой (номера — по get_seq_details.m авторов)
MODD2_SEQUENCES = {3: "kope67-00-00027400-00027650", 6: "kope67-00-00061851-00062671",
                   10: "kope71-01-00011210-00011320", 11: "kope71-01-00011520-00011800",
                   20: "kope81-00-00004330-00004850"}
_SEQ = "|".join(MODD2_SEQUENCES.values())
PARTS = {
    "modd2": [
        # кадры левой камеры — только выбранные последовательности; IMU и калибровка — все: они нужны для разбора осей
        (MODD2 + "MODD2_video_data.zip",
         rf"video_data/(({_SEQ})/frames/\d+L\.jpg|[^/]+/(imu/\d+\.txt|calibration\.yaml))"),
        (MODD2 + "MODD2_calibration_sequences.zip",
         r"calibration_sequences/[^/]+/(imu/\d+\.txt|calibration\.yaml|frames/00000100L\.jpg|pcl-pointcloud/000000[69]0\.pcd|pcl-pointcloud/00000100\.pcd)"),
        (MODD2 + "MODD2_annotations_v2.zip", r".*\.mat"),
    ],
    "pohang": [(DRIVE + file_id, r"[^/]+/(stereo/left_images/\d+\.png|stereo/timestamp\.txt|navigation/[^/]+\.txt|calibration/[^/]+\.json)")
               for file_id in ("1kI4j_KIRgssWwZOhVQ-iAEh8bkMh3IZP",      # near_coastal
                               "1xbPp3WkjL4qaPcf6-DN4Zriwg7pmSYVE")],    # port
}


def _get(url: str, first: int, last: int, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}), timeout=60) as r:
                if r.status != 206:
                    raise OSError(f"сервер не отдаёт файл по частям (код {r.status})")
                data = r.read()
            if len(data) != last - first + 1:
                raise OSError("ответ оборвался")
            return data
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2.0 * (k + 1))
    raise AssertionError


class _Remote(io.RawIOBase):
    """Удалённый файл для zipfile: читается блоками, нужен только ради оглавления в конце архива."""

    BLOCK = 1 << 20

    def __init__(self, url: str):
        # размер — из ответа на запрос одного байта: на HEAD Google Drive временами отвечает пустой страницей
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            if r.status != 206:
                raise OSError(f"{url}: сервер не отдаёт файл по частям (код {r.status})")
            self.url, self.size = r.geturl(), int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self._pos, self._blocks = 0, {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self._pos

    def seek(self, offset, whence=0):
        self._pos = {0: 0, 1: self._pos, 2: self.size}[whence] + offset
        return self._pos

    def readinto(self, buffer):
        k = self._pos // self.BLOCK
        if k not in self._blocks:
            self._blocks[k] = _get(self.url, k * self.BLOCK, min((k + 1) * self.BLOCK, self.size) - 1) if self._pos < self.size else b""
        part = self._blocks[k][self._pos - k * self.BLOCK:][:len(buffer)]
        buffer[:len(part)] = part
        self._pos += len(part)
        return len(part)


def _target(root: Path, name: str) -> Path:
    """Путь на диске. Имя пришло из чужого архива, поэтому за пределы папки выйти не должно."""
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or ":" in name or "\\" in name:
        raise ValueError(f"недопустимое имя в архиве: {name}")
    return root.joinpath(*p.parts)


def _groups(infos, max_bytes=8 << 20, max_gap=1 << 14):
    """Файлы, лежащие в архиве подряд, качаются одним запросом: мелких файлов тысячи."""
    group = []
    for i in sorted(infos, key=lambda i: i.header_offset):
        if group:
            end = group[-1].header_offset + group[-1].compress_size
            if i.header_offset - end > max_gap or i.header_offset + i.compress_size - group[0].header_offset > max_bytes:
                yield group
                group = []
        group.append(i)
    if group:
        yield group


def _fetch(url: str, size: int, root: Path, group) -> int:
    first = group[0].header_offset
    # локальный заголовок длиннее записи оглавления на неизвестное число байт, 64 КБ хватает с запасом
    last = min(group[-1].header_offset + group[-1].compress_size + (1 << 16), size) - 1
    data = _get(url, first, last)
    for i in group:
        at = i.header_offset - first
        if data[at:at + 4] != b"PK\x03\x04":
            raise OSError(f"{i.filename}: повреждён заголовок")
        start = at + 30 + sum(struct.unpack_from("<HH", data, at + 26))
        body = data[start:start + i.compress_size]
        body = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
        if zlib.crc32(body) != i.CRC:
            raise OSError(f"{i.filename}: не сошлась контрольная сумма")
        path = _target(root, i.filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(body)
        part.replace(path)
    return len(data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Скачивание нужной части MODD2 и Pohang")
    ap.add_argument("sources", nargs="+", choices=PARTS)
    ap.add_argument("--dry-run", action="store_true", help="только показать размеры")
    ap.add_argument("--limit-gb", type=float, default=5.0)
    add_data_root(ap)
    a = ap.parse_args(argv)
    jobs, total = [], 0
    for source in a.sources:
        root = a.data_root / "raw" / source
        for url, pattern in PARTS[source]:
            remote = _Remote(url)
            wanted = [i for i in zipfile.ZipFile(io.BufferedReader(remote)).infolist() if not i.is_dir() and re.fullmatch(pattern, i.filename)]
            todo = [i for i in wanted if not (p := _target(root, i.filename)).exists() or p.stat().st_size != i.file_size]
            size = sum(i.compress_size for i in todo)
            total += size
            print(f"{source}: {url[-60:]}: нужно файлов {len(wanted)}, скачать {len(todo)}, {size / 1e6:.0f} МБ", flush=True)
            jobs += [(remote.url, remote.size, root, g) for g in _groups(todo)]
    if total > a.limit_gb * 1e9:
        print(f"Ошибка: {total / 1e9:.1f} ГБ больше предела {a.limit_gb:g} ГБ", file=sys.stderr)
        return 1
    if a.dry_run or not jobs:
        return 0
    started = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        got = sum(pool.map(lambda j: _fetch(*j), jobs))
    print(f"Готово: {got / 1e6:.0f} МБ за {time.perf_counter() - started:.0f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
