"""Команды целиком: файлы на входе и на выходе."""
import csv
import json

import cv2
import numpy as np
import pytest

from framenorm.cli import make_pair, make_sequence, normalize_pair, normalize_sequence
from framenorm.inputs.frames import VideoSource
from framenorm.inputs.imageio import read_image, write_image

N = 8


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """8 кадров; запись AHRS обрывается на 0.55 с, поэтому два последних кадра без углов."""
    d = tmp_path_factory.mktemp("данные")
    assert make_sequence.main(["--duration", "0.8", "--fps", "10", "--out", str(d)]) == 0
    lines = (d / "ahrs.csv").read_text(encoding="utf-8").splitlines()
    short = [lines[0]] + [x for x in lines[1:] if float(x.split(",")[0]) <= 0.55]
    (d / "short.csv").write_text("\n".join(short) + "\n", encoding="utf-8")
    return d


def _run(data, out, *extra):
    return normalize_sequence.main([str(data / "frames"), "--timestamps", str(data / "timestamps.csv"),
                                    "--config", str(data / "config.yaml"), "--out", str(out), *extra])


def _journal(out):
    with (out / "journal.csv").open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _limits(out):
    """Пределы резерва ECC с AHRS и без: --ecc-limit меняет только предел текущего режима."""
    r = json.loads((out / "summary.json").read_text(encoding="utf-8"))["config"]["reserve"]
    return r["limit_ahrs_s"], r["limit_image_s"]


def test_sequence_with_ahrs(data, tmp_path, capsys):
    out = tmp_path / "результат"
    assert _run(data, out, "--ahrs", str(data / "short.csv"), "--truth", str(data / "truth.csv"), "--save-masks") == 0
    rows = _journal(out)
    assert [r["status"] for r in rows] == ["horizon"] * 6 + ["failed"] * 2
    # угол кадра — по b̂ прошлого кадра
    for a, b in zip(rows[:5], rows[1:6]):
        for x in ("phi", "theta"):
            assert float(b[f"{x}_deg"]) == pytest.approx(float(b[f"{x}_ahrs_deg"]) - float(a[f"b_{x}_deg"]), abs=1e-5)
    assert rows[6]["reason"].startswith("нет данных AHRS") and rows[6]["phi_deg"] == ""
    assert rows[7]["b_phi_deg"] == rows[5]["b_phi_deg"]
    # у failed нет ни кадра, ни маски
    assert len(list((out / "normalized").glob("*.png"))) == len(list((out / "masks").glob("*.png"))) == 6
    assert read_image(out / "normalized" / "000000_frame_000000.png").shape == (360, 640, 3)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["mode"] == "ahrs" and s["status_counts"] == {"horizon": 6, "ecc": 0, "ahrs_only": 0, "failed": 2}
    assert s["errors_deg"]["rms"][0] < s["errors_deg"]["rms_raw_ahrs"][0]
    assert all((out / f"{n}.{e}").stat().st_size > 1000 for n in ("plots", "errors") for e in ("png", "pdf"))
    assert "Статусы: horizon 6, failed 2" in capsys.readouterr().out


def test_reference_with_ahrs_warns_and_is_ignored(data, tmp_path, capsys):
    args = ["--ahrs", str(data / "ahrs.csv"), "--ecc-limit", "3"]
    assert _run(data, tmp_path / "a", *args) == 0
    assert _limits(tmp_path / "a") == (3.0, 10.0)
    assert _run(data, tmp_path / "b", *args, "--reference", str(data / "frames" / "frame_000003.png")) == 0
    assert "эталон не используется" in capsys.readouterr().err
    assert _journal(tmp_path / "a") == _journal(tmp_path / "b")


def test_image_mode_and_bad_reference(data, tmp_path, capsys):
    assert _run(data, tmp_path / "a", "--ecc-limit", "3") == 0
    assert _limits(tmp_path / "a") == (0.0, 3.0)
    rows = _journal(tmp_path / "a")
    assert {r["status"] for r in rows} == {"horizon"} and rows[0]["b_phi_deg"] == ""
    blank = tmp_path / "blank.png"
    write_image(blank, np.full((360, 640, 3), 128, np.uint8))
    assert _run(data, tmp_path / "b", "--reference", str(blank)) == 1
    assert "запустите без эталона" in capsys.readouterr().err


def test_old_result_is_not_mixed_with_new(data, tmp_path, capsys):
    out = tmp_path / "o"
    assert _run(data, out, "--ahrs", str(data / "ahrs.csv")) == 0
    assert _run(data, out, "--ahrs", str(data / "short.csv")) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert _run(data, out, "--ahrs", str(data / "short.csv"), "--overwrite") == 0
    assert len(list((out / "normalized").glob("*.png"))) == 6


def test_video_keeps_time_and_marks_failed(data, tmp_path):
    if not str(tmp_path).isascii():
        pytest.skip("временная папка с нелатинскими буквами, OpenCV не запишет видео")
    assert _run(data, tmp_path / "v", "--ahrs", str(data / "short.csv"), "--video") == 0
    src = VideoSource(tmp_path / "v" / "normalized.mp4")
    frames = [f.image for f in src]
    assert len(frames) == N and src.fps == pytest.approx(10)
    assert frames[5].mean() > 80 and frames[6].mean() < 20      # failed — чёрный кадр с надписью


def test_all_failed_returns_error_code(data, tmp_path, capsys):
    assert _run(data, tmp_path / "x", "--ahrs", str(data / "ahrs.csv"), "--time-shift", "100") == 2
    assert "вне диапазона" in capsys.readouterr().err


def test_distortion_is_applied(data, tmp_path):
    """Кадры, искажённые объективом, с коэффициентами в конфигурации дают те же углы."""
    dist = [-0.2, 0.03, 0.0, 0.0]
    f = 1000 * 640 / 1920
    K = np.array([[f, 0, 320.0], [0, f, 180.0], [0, 0, 1]])
    u, v = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(360, dtype=np.float32))
    ideal = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, np.array(dist), P=K).reshape(360, 640, 2)
    folder = tmp_path / "frames"
    for i in range(4):
        img = read_image(data / "frames" / f"frame_{i:06d}.png")
        write_image(folder / f"f{i}.png", cv2.remap(img, ideal, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"camera: {{f_px: {f}, distortion: {dist}}}\n", encoding="utf-8")
    args = [str(folder), "--fps", "10"]
    assert normalize_sequence.main([*args, "--config", str(cfg), "--out", str(tmp_path / "o")]) == 0
    assert _run(data, tmp_path / "clean") == 0
    for a, b in zip(_journal(tmp_path / "o"), _journal(tmp_path / "clean")):
        assert a["status"] == "horizon"
        assert float(a["phi_deg"]) == pytest.approx(float(b["phi_deg"]), abs=0.05)
        assert float(a["theta_deg"]) == pytest.approx(float(b["theta_deg"]), abs=0.1)


def test_pair_commands(tmp_path, capsys):
    """make_pair → normalize_pair: эталон + кадр, один кадр, отказ."""
    p = tmp_path / "пара"
    assert make_pair.main(["--size", "640x360", "--out", str(p)]) == 0
    f1, f2, truth, out = str(p / "frame1.png"), str(p / "frame2.png"), str(p / "truth.json"), tmp_path / "out"
    assert normalize_pair.main([f1, f2, "--truth", truth, "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "ok" and abs(rep["errors"]["roll_error_deg"]) < 0.03
    assert normalize_pair.main([f2, "--truth", truth, "--out", str(out)]) == 0
    # отказ: картинка прошлого запуска не остаётся на месте результата
    blank = tmp_path / "blank.png"
    write_image(blank, np.full((360, 640, 3), 128, np.uint8))
    assert normalize_pair.main([str(blank), "--out", str(out)]) == 2
    assert not (out / "frame2_normalized.png").exists() and (out / "comparison.png").exists()
    assert "failed" in capsys.readouterr().out
