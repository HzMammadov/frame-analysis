"""Набор данных в едином формате, п. 2 docs/TEST_PLAN.md.

  <набор>/frames/…        кадры
          frames.csv      file,t — секунды по часам камеры
          camera.yaml     width, height, f, cx, cy, dist, cam_height, R_bc (R_bc необязательно)
          ahrs.csv        t,roll,pitch[,yaw,p,q,r,ax,ay,az,v_log] — если есть AHRS
          truth.csv       t,roll,pitch — истинные углы, только у синтетики
          horizon_gt.csv  file,v_center,gamma — размеченный горизонт, если есть
          meta.json       источник, лицензия, оси, time_shift_s, поправки конвертера

Углы в файлах — в градусах, знаки — по документу (п. 1.1). Углы ahrs.csv относятся к осям прибора,
R_bc переводит в них оси камеры.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .frames import ImageFolderSource

CAMERA_KEYS = ("width", "height", "f", "cx", "cy", "dist", "cam_height", "R_bc")


class DatasetError(ValueError):
    """Набор данных не соответствует формату."""


@dataclass
class Dataset:
    root: Path
    frames: ImageFolderSource
    camera: dict
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def size(self) -> tuple[int, int]:
        return self.camera["width"], self.camera["height"]

    def _optional(self, name: str) -> Path | None:
        p = self.root / name
        return p if p.is_file() else None

    @property
    def ahrs(self) -> Path | None:
        return self._optional("ahrs.csv")

    @property
    def truth(self) -> Path | None:
        return self._optional("truth.csv")

    def parameters(self) -> dict:
        """Параметры набора для load_config(dataset=…). Не заданные в наборе — None."""
        c = self.camera
        return {"camera.f_px": c["f"], "camera.cx_px": c.get("cx"), "camera.cy_px": c.get("cy"),
                "camera.distortion": c.get("dist"), "camera.height_m": c.get("cam_height"),
                "camera.r_bc": c.get("R_bc"), "ahrs.time_shift_s": self.meta.get("time_shift_s")}

    def horizon_gt(self, file: str = "horizon_gt.csv") -> dict[str, tuple[float, float]] | None:
        """Размеченный горизонт: имя кадра → (строка в столбце c_x, наклон в градусах)."""
        p = self._optional(file)
        if p is None:
            return None
        with p.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, skipinitialspace=True)
            try:
                return {r["file"]: (float(r["v_center"]), float(r["gamma"])) for r in reader}
            except (KeyError, TypeError, ValueError):
                raise DatasetError(f"{p}, строка {reader.line_num}: нужны file,v_center,gamma") from None


def is_dataset(path) -> bool:
    return all((Path(path) / n).is_file() for n in ("frames.csv", "camera.yaml"))


def _read_camera(p: Path) -> dict:
    try:
        cam = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as e:
        raise DatasetError(f"{p}: ошибка YAML: {e}") from None
    if not isinstance(cam, dict):
        raise DatasetError(f"{p}: нужны параметры {', '.join(CAMERA_KEYS)}")
    unknown = [k for k in cam if k not in CAMERA_KEYS]
    if unknown:
        raise DatasetError(f"{p}: неизвестный параметр {', '.join(map(str, unknown))}; допустимы: {', '.join(CAMERA_KEYS)}")
    for key in ("width", "height", "f"):
        if not isinstance(cam.get(key), (int, float)) or isinstance(cam[key], bool) or cam[key] <= 0:
            raise DatasetError(f"{p}: {key} должно быть числом больше 0")
    cam["width"], cam["height"] = int(cam["width"]), int(cam["height"])
    return cam


def open_dataset(path) -> Dataset:
    root = Path(path)
    missing = [n for n in ("frames.csv", "camera.yaml") if not (root / n).is_file()]
    if missing:
        raise DatasetError(f"{root}: это не набор данных, нет {', '.join(missing)}")
    meta, p = {}, root / "meta.json"
    if p.is_file():
        try:
            meta = json.loads(p.read_text(encoding="utf-8-sig"))
        except ValueError as e:
            raise DatasetError(f"{p}: ошибка JSON: {e}") from None
    return Dataset(root, ImageFolderSource(root / "frames", timestamps=root / "frames.csv"), _read_camera(root / "camera.yaml"), meta)


def write_table(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in rows:
            w.writerow([x if isinstance(x, str) else f"{x:.6f}" for x in row])


def write_dataset(root, names, times, camera: dict, meta: dict, ahrs: dict | None = None,
                  truth: dict | None = None, horizon_gt: dict | None = None) -> None:
    """Записывает всё, кроме самих кадров: их кладёт в frames/ тот, кто делает набор.

    ahrs, truth — {столбец: значения}, углы в градусах; horizon_gt — {имя кадра: (строка, наклон в градусах)}.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_table(root / "frames.csv", ("file", "t"), zip(names, times))
    for name, cols in (("ahrs.csv", ahrs), ("truth.csv", truth)):
        if cols is not None:
            write_table(root / name, cols, zip(*cols.values()))
    if horizon_gt is not None:
        write_table(root / "horizon_gt.csv", ("file", "v_center", "gamma"), ((n, *v) for n, v in horizon_gt.items()))
    camera = {k: np.asarray(v).tolist() for k, v in camera.items()}          # числа numpy YAML не пишет
    (root / "camera.yaml").write_text(yaml.safe_dump(camera, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
