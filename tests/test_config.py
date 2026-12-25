"""Конфигурация YAML и ввод-вывод картинок."""
from pathlib import Path

import numpy as np
import pytest

from framenorm.config import Config, ConfigError, load_config
from framenorm.inputs.imageio import ImageIOError, read_image, require_ascii_video_path, write_image

EXAMPLE = Path(__file__).parents[1] / "configs" / "example.yaml"


def test_example_equals_defaults():
    assert load_config(EXAMPLE) == Config()


def test_command_line_overrides_file(tmp_path):
    p = tmp_path / "конфигурация.yaml"
    p.write_text("camera: {f_px: 800, height_m: 12}\nahrs: {sign_pitch: -1}\n", encoding="utf-8")
    cfg = load_config(p, {"camera.f_px": 900.0, "camera.height_m": None})
    assert (cfg.camera.f_px, cfg.camera.height_m, cfg.ahrs.sign_pitch) == (900.0, 12.0, -1)
    assert cfg.camera.matrix(640, 360)[0, 0] == 900.0


@pytest.mark.parametrize("text, message", [
    ("camera: {focal: 1}", "camera.focal"), ("ahrs: {units: grad}", "ahrs.units"),
    ("ahrs: {sign_roll: 0}", "sign_roll"), ("camera: {f_px: abc}", "camera.f_px"),
    ("camera: {distortion: [0.1, 0.2]}", "distortion"), ("camera: 5", "camera"), ("camera: [", "YAML"),
    ("reserve: {limit_ahrs_s: -1}", "limit_ahrs_s"), ("reserve: {ecc_axes_ahrs: pitch}", "ecc_axes_ahrs"),
    ("reserve: {pitch_lpf_s: -1}", "pitch_lpf_s"), ("recapture: {min_tol_px: 0}", "min_tol_px"),
    ("reserve: {limit_s: 3}", "limit_ahrs_s")])
def test_bad_config_is_explained(tmp_path, text, message):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(p)


def test_images_with_non_latin_path(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    path = tmp_path / "Şəkillər и кадры" / "кадр_1.png"
    write_image(path, img)
    assert np.array_equal(read_image(path), img)
    with pytest.raises(ImageIOError, match="не найден"):
        read_image(tmp_path / "нет.png")
    with pytest.raises(ImageIOError, match="нелатинские"):
        require_ascii_video_path(tmp_path / "видео.mp4")
