"""Чтение .mat (MATLAB 5) без scipy: ровно столько, сколько нужно разметке MODD2 — числа, строки, ячейки, структуры."""
from __future__ import annotations

import struct
import zlib

import numpy as np

TYPES = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8", 16: "u1"}
MATRIX, COMPRESSED = 14, 15
CELL, STRUCT = 1, 2


def _elements(b: bytes) -> list[tuple[int, bytes]]:
    out, o = [], 0
    while o + 8 <= len(b):
        kind, size = struct.unpack_from("<II", b, o)
        if kind >> 16:                                       # короткий элемент: размер и данные в тех же 8 байтах
            out.append((kind & 0xFFFF, b[o + 4:o + 4 + (kind >> 16)]))
            o += 8
            continue
        out.append((kind, b[o + 8:o + 8 + size]))
        o += 8 + size + (0 if kind == COMPRESSED else -size % 8)
    return out


def _matrix(b: bytes):
    if not b:
        return "", None
    parts = _elements(b)
    kind = parts[0][1][0]
    shape, name = tuple(np.frombuffer(parts[1][1], "<i4")), parts[2][1].decode("ascii", "replace")
    if kind == CELL:
        return name, [_matrix(d)[1] for _, d in parts[3:]]
    if kind == STRUCT:
        width, raw = struct.unpack_from("<i", parts[3][1])[0], parts[4][1]
        fields = [raw[i:i + width].split(b"\0")[0].decode("ascii") for i in range(0, len(raw), width)]
        values = [_matrix(d)[1] for _, d in parts[5:]]
        return name, [dict(zip(fields, values[i:i + len(fields)])) for i in range(0, len(values), len(fields))]
    if len(parts) < 4:
        return name, np.zeros(shape)
    return name, np.frombuffer(parts[3][1], TYPES[parts[3][0]]).reshape(shape, order="F")


def load_mat(data: bytes) -> dict:
    """{имя переменной: значение}; структура — список словарей, ячейки — список."""
    out = {}
    for kind, d in _elements(data[128:]):
        if kind == COMPRESSED:
            kind, d = _elements(zlib.decompress(d))[0]
        if kind == MATRIX:
            name, value = _matrix(d)
            out[name] = value
    return out
