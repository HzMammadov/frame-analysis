"""Конвертер Pohang: оси и время прибора; запись сдвига времени в набор."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from framenorm.core.geometry import r_wb

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import convert_pohang  # noqa: E402
import estimate_time_offset  # noqa: E402


def test_pohang_axes_and_time():
    """Кватернион → углы документа; метки пачками → ровная сетка по самым ранним меткам."""
    angles = np.array([3.0, -4.0, 50.0])
    R = r_wb(*np.radians(angles))
    w = np.sqrt(1 + np.trace(R)) / 2
    q = np.array([[R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 4 * w * w]]) / (4 * w)
    assert np.allclose(convert_pohang.euler_deg(convert_pohang.rotations(q)), angles)
    true = 5.0 + np.arange(2000) * 0.01
    t, info = convert_pohang.regular_time(np.ceil(true / 0.05 - 1e-9) * 0.05)                      # приходят по 5 штук
    assert np.abs(t - true).max() < 0.003 and info["step_ms"] == pytest.approx(10, abs=0.01)
    with pytest.raises(ValueError, match="сетк"):
        convert_pohang.regular_time(true * 1.2)


def test_write_tau(tmp_path):
    """Повторная запись заменяет прошлую поправку, сдвиг до 5 мс не вводится."""
    (tmp_path / "meta.json").write_text(json.dumps({"time_shift_s": 0.0, "corrections": ["установка"]}), encoding="utf-8")
    r = {"by": "edge", "tau_ms": 70.0, "r": 0.99, "r0": 0.9, "tau_parts_ms": [68, 71, 70]}
    read = lambda: json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    estimate_time_offset.write_tau(tmp_path, r)
    assert read()["time_shift_s"] == 0.07
    estimate_time_offset.write_tau(tmp_path, {**r, "tau_ms": 3.0})
    m = read()
    assert m["time_shift_s"] == 0 and len(m["corrections"]) == 2 and "не вводится" in m["corrections"][1]
