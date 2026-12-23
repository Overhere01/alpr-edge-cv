"""End-to-end runs on pieces of the demo clip."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from alpr import main

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "assets/sample_gate.mp4"


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    """The first four seconds of the demo."""
    path = tmp_path_factory.mktemp("clip") / "gate.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", SAMPLE, "-t", "4", path], check=True)
    return path


def rows(path):
    return list(csv.DictReader(path.open()))


def test_log_times_crops_and_preview(clip, tmp_path):
    before = clip.read_bytes()
    out = tmp_path / "log.csv"
    main([str(clip), "--out", str(out), "--start", "2026-12-23T08:00", "--review-crops", str(tmp_path / "crops"),
          "--preview", str(tmp_path / "preview.mp4")])
    found = rows(out)
    assert len(found) >= 2 and all(r["timestamp"].startswith("2026-12-23T08:00:0") for r in found)
    assert len(list((tmp_path / "crops").glob("*.png"))) == sum(r["status"] == "NEEDS_REVIEW" for r in found)
    video = cv2.VideoCapture(str(tmp_path / "preview.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FRAME_COUNT)
    assert clip.read_bytes() == before


def test_no_pictures_are_saved_unless_asked(clip, tmp_path):
    main([str(clip), "--out", str(tmp_path / "log.json")])
    assert [p.name for p in tmp_path.iterdir()] == ["log.json"]


def test_blank_and_noisy_video_gives_an_empty_log(tmp_path):
    video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    rng = np.random.default_rng(0)
    for i in range(20):
        writer.write(np.zeros((360, 640, 3), np.uint8) if i % 2 else rng.integers(0, 256, (360, 640, 3), np.uint8))
    writer.release()
    main([str(video)])
    assert rows(tmp_path / "blank_log.csv") == []


def test_damaged_video_is_reported(clip, tmp_path, capsys):
    broken = tmp_path / "broken.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-c", "copy", "-movflags", "+faststart", broken], check=True)
    broken.write_bytes(broken.read_bytes()[: broken.stat().st_size // 2])
    main([str(broken)])
    assert "may be damaged" in capsys.readouterr().out


def test_refuses_bad_requests(clip, tmp_path):
    secret, short = tmp_path / "key", tmp_path / "short"
    secret.write_text("0123456789abcdef0123456789abcdef")
    short.write_text("abc")
    (tmp_path / "log.csv").write_text("mine")
    (tmp_path / "text.mp4").write_text("not a video")
    for args, message in (
        ([str(clip), "--out", str(tmp_path / "log.csv")], "already exists"),
        ([str(clip), "--hash-key", str(short), "--out", str(tmp_path / "x.csv")], "too short"),
        ([str(tmp_path / "text.mp4")], "not a video"),
        ([str(tmp_path / "missing.mp4")], "does not exist"),
    ):
        with pytest.raises(SystemExit, match=message):
            main(args)
    for args in (["--hash-key", str(secret), "--preview", "p.mp4"], ["--format", "AB9"], ["--line", "2"], ["--out", "x.txt"]):
        with pytest.raises(SystemExit):
            main([str(clip), *args])
    assert (tmp_path / "log.csv").read_text() == "mine"


@pytest.mark.skipif(not shutil.which("sandbox-exec"), reason="needs macOS")
def test_works_with_the_network_blocked(clip, tmp_path):
    rule = "(version 1)(allow default)(deny network*)"
    check = [sys.executable, "-c", "import socket; socket.create_connection(('1.1.1.1', 53), 3)"]
    assert subprocess.run(["sandbox-exec", "-p", rule, *check], capture_output=True).returncode  # the block works
    out = tmp_path / "log.csv"
    subprocess.run(["sandbox-exec", "-p", rule, sys.executable, ROOT / "alpr.py", clip, "--out", out], check=True)
    assert rows(out)
