"""Источники кадров и данных AHRS."""
import cv2
import numpy as np
import pytest

from framenorm.cli import extract_frames
from framenorm.config import AhrsConfig, load_config
from framenorm.core.geometry import mount_rotation
from framenorm.inputs.ahrs import AhrsError, ArrayAhrsSource, CsvAhrsSource
from framenorm.inputs.dataset import DatasetError, is_dataset, open_dataset, write_dataset
from framenorm.inputs.frames import FrameSourceError, ImageFolderSource, VideoSource, open_frames
from framenorm.inputs.imageio import write_image


def _csv(tmp_path, text, name="ahrs.csv"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _deg(s):
    return pytest.approx(np.degrees([s.phi, s.theta]).tolist(), abs=1e-9)


SIMPLE = "t,roll,pitch\n0.00,1,10\n0.05,2,20\n0.10,4,0\n"


def test_csv_interpolation(tmp_path):
    a = CsvAhrsSource(_csv(tmp_path, SIMPLE))
    assert [1, 10] == _deg(a.sample(0.0))
    assert [1.5, 15] == _deg(a.sample(0.025))
    assert [3, 10] == _deg(a.sample(0.075))
    assert [4, 0] == _deg(a.sample(0.10))


def test_csv_units_signs_swap_mount(tmp_path):
    p = _csv(tmp_path, "t,roll,pitch\n0,0.1,0.2\n1,0.1,0.2\n")
    s = CsvAhrsSource(p, AhrsConfig(units="rad")).sample(0.0)
    assert (s.phi, s.theta) == pytest.approx((0.1, 0.2))
    s = CsvAhrsSource(p, AhrsConfig(units="rad", sign_pitch=-1, swap_roll_pitch=True)).sample(0.0)
    assert (s.phi, s.theta) == pytest.approx((0.2, -0.1))      # сначала перестановка, потом знаки
    s = CsvAhrsSource(p, AhrsConfig(sign_roll=-1, mount_roll_deg=1.0, mount_pitch_deg=-2.0)).sample(0.0)
    assert [0.9, -1.8] == _deg(s)


def test_csv_time_shift(tmp_path):
    """Время камеры = время AHRS + сдвиг."""
    a = CsvAhrsSource(_csv(tmp_path, SIMPLE), AhrsConfig(time_shift_s=100.0))
    assert [1.5, 15] == _deg(a.sample(100.025))
    assert not a.sample(0.025).valid


def test_csv_gap_and_range_are_marked(tmp_path):
    a = CsvAhrsSource(_csv(tmp_path, "t,roll,pitch\n0,0,0\n0.05,1,1\n0.10,,\n0.15,,\n0.50,2,2\n0.55,3,3\n"))
    for t, word in [(0.3, "разрыв 0.45"), (-0.1, "вне диапазона"), (0.6, "вне диапазона")]:
        s = a.sample(t)
        assert not s.valid and s.reason.startswith("нет данных AHRS") and word in s.reason
    assert a.sample(0.05).valid and a.sample(0.50).valid       # отсчёты на краях разрыва годятся
    regular = ArrayAhrsSource(np.arange(200) * 0.1 + 0.0582, np.zeros(200), np.zeros(200), max_gap_s=0.1)
    assert all(regular.sample(k / 10).valid for k in range(1, 200))          # шаг, равный допустимому разрыву, годится
    wide = CsvAhrsSource(_csv(tmp_path, SIMPLE), AhrsConfig(max_gap_s=0.01))
    assert not wide.sample(0.02).valid


def test_csv_optional_columns_are_kept(tmp_path):
    a = CsvAhrsSource(_csv(tmp_path, "\ufefft, roll, pitch, yaw, v_log\n0,1,2,30,5.5\n1,1,2,31,5.6\n"))
    assert set(a.extra) == {"yaw", "v_log"}
    assert a.extra["v_log"].tolist() == [5.5, 5.6]


@pytest.mark.parametrize("text, message", [("t,roll\n0,1\n", "pitch"), ("t,roll,pitch\n0,1,x\n", "строка 2"),
                                           ("t,roll,pitch\n1,0,0\n1,0,0\n", "не возрастает"),
                                           ("t,roll,pitch\n", "ни одной строки")])
def test_bad_csv_is_explained(tmp_path, text, message):
    with pytest.raises(AhrsError, match=message):
        CsvAhrsSource(_csv(tmp_path, text))


def _folder(tmp_path, numbers):
    d = tmp_path / "кадры"
    for n in numbers:
        write_image(d / f"frame_{n}.png", np.full((8, 8, 3), n, np.uint8))
    return d


def test_folder_order_and_fps(tmp_path):
    frames = list(ImageFolderSource(_folder(tmp_path, [10, 2, 1]), fps=10))
    assert [f.name for f in frames] == ["frame_1.png", "frame_2.png", "frame_10.png"]
    assert [f.t for f in frames] == pytest.approx([0, 0.1, 0.2])
    assert frames[2].image[0, 0, 0] == 10


def test_folder_timestamps(tmp_path):
    d = _folder(tmp_path, [1, 2, 3])
    ts = _csv(tmp_path, "file,t\nframe_2.png,5.5\nframe_1.png,5.0\n", "ts.csv")
    with pytest.warns(UserWarning, match="без метки"):
        src = ImageFolderSource(d, timestamps=ts)
    assert [(f.name, f.t) for f in src] == [("frame_1.png", 5.0), ("frame_2.png", 5.5)]
    with pytest.raises(FrameSourceError, match="fps"):
        ImageFolderSource(d)
    with pytest.raises(FrameSourceError, match="нет кадров"):
        ImageFolderSource(d, timestamps=_csv(tmp_path, "file,t\nframe_9.png,1\n", "bad.csv"))


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "v.avi"
    if not str(p).isascii():
        pytest.skip("временная папка с нелатинскими буквами, OpenCV не запишет видео")
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), 20 * i, np.uint8))
    w.release()
    return p


def test_video_source(video):
    src = open_frames(video)
    assert isinstance(src, VideoSource)
    frames = list(src)
    assert [f.t for f in frames] == pytest.approx([i / 20 for i in range(10)])
    assert [int(f.image.mean().round()) for f in frames] == pytest.approx([20 * i for i in range(10)], abs=3)


def test_extract_frames(video, tmp_path):
    out = tmp_path / "из видео"
    assert extract_frames.main([str(video), "--out", str(out), "--step", "3", "--start", "0.1"]) == 0
    frames = list(ImageFolderSource(out, timestamps=out / "timestamps.csv"))
    assert [f.name for f in frames] == ["frame_000003.png", "frame_000006.png", "frame_000009.png"]
    assert [f.t for f in frames] == pytest.approx([0.15, 0.30, 0.45])


def test_dataset_format(tmp_path):
    """Набор единого формата читается напрямую: камера, R_bc, сдвиг времени, разметка горизонта."""
    root, R = tmp_path / "набор", mount_rotation(0.02, -0.08)
    write_dataset(root, ["a.png", "b.png"], [0.0, 0.1],
                  {"width": 30, "height": 20, "f": 50.0, "cx": 14.0, "cy": 9.0, "dist": [], "cam_height": np.float64(0.7), "R_bc": R},
                  {"time_shift_s": 0.05}, ahrs={"t": [0.0, 0.1], "roll": [1.0, 2.0], "pitch": [0.0, 0.0]},
                  horizon_gt={"b.png": (9.5, -1.0)})
    for n in ("a.png", "b.png"):
        write_image(root / "frames" / n, np.zeros((20, 30, 3), np.uint8))
    assert is_dataset(root) and not is_dataset(root / "frames")
    ds = open_dataset(root)
    cfg = load_config(None, {"camera.height_m": 2.0}, ds.parameters())
    assert np.allclose(cfg.camera.mount(), R) and cfg.camera.matrix(*ds.size)[0].tolist() == [50.0, 0.0, 14.0]
    assert cfg.ahrs.time_shift_s == 0.05 and cfg.camera.height_m == 2.0           # командная строка важнее набора
    assert [(f.name, f.t) for f in ds.frames] == [("a.png", 0.0), ("b.png", 0.1)]
    assert ds.horizon_gt() == {"b.png": (9.5, -1.0)} and ds.truth is None
    assert _deg(CsvAhrsSource(ds.ahrs, cfg.ahrs).sample(0.05)) == [1.0, 0.0]


@pytest.mark.parametrize("text, message", [("width: 30\nheight: 20\n", "f должно"), ("focal: 1\n", "focal"), ("[", "YAML")])
def test_bad_dataset_is_explained(tmp_path, text, message):
    write_dataset(tmp_path, ["a.png"], [0.0], {}, {})
    write_image(tmp_path / "frames" / "a.png", np.zeros((20, 30, 3), np.uint8))
    (tmp_path / "camera.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        open_dataset(tmp_path)
