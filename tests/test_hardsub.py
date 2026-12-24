"""Phụ đề in sẵn: tìm dải chữ, che đúng lúc, đặt phụ đề Việt vào đúng chỗ."""
import subprocess

import cv2
import numpy as np

from core import hardsub, media, renderer, subtitle
from core.config import load_config

LINE = (0.3, 0.86, 0.7, 0.91)


def test_locate_spans_two_rows_and_ignores_scene_text():
    frames = [[] for _ in range(40)]
    for i in range(4, 10):
        frames[i] = [LINE]
    for i in range(20, 26):
        frames[i] = [(0.2, 0.80, 0.8, 0.85), LINE]            # hai dòng
    frames[30] = [(0.4, 0.60, 0.5, 0.64)]                    # biển hiệu trong cảnh, xuất hiện một lần
    found = hardsub.locate(frames, [(2, 5), (10, 13)])
    assert [(s[0], s[1]) for s in found["spans"]] == [(1.5, 5.0), (9.5, 13.0)]
    assert found["spans"][1][3] == 0.80 and 0.8 < found["center"] < 0.9


def test_locate_rejects_text_unrelated_to_speech_and_corner_logo():
    credits = [[LINE] if i < 8 else [] for i in range(60)]
    assert hardsub.locate(credits, [(10, 30)])["spans"] == []
    logo = [[(0.88, 0.9, 0.97, 0.94)]] * 60
    assert hardsub.locate(logo, [(0, 30)])["spans"] == []
    assert hardsub.locate([[]] * 10, [(0, 5)])["spans"] == []


def _video(path):
    """4 giây, chữ gốc chỉ có ở giây 1..3."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for i in range(100):
        image = np.full((360, 640, 3), (120, 90, 60), np.uint8)
        cv2.circle(image, (80 + i * 4, 120), 40, (40, 160, 200), -1)
        if 25 <= i < 75:
            cv2.putText(image, "ORIGINAL SUBTITLE", (150, 322), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        writer.write(image)
    writer.release()


def _frame(path, second):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    image = cap.read()[1].astype(int)
    cap.release()
    return image


def test_real_detector_and_render_hide_original_text(tmp_path):
    source, voice = tmp_path / "goc.mp4", tmp_path / "a.wav"
    _video(source)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=4", str(voice)], check=True)
    info = media.probe(str(source))
    hard = hardsub.find(str(source), info, "auto", [(1.0, 3.0)])
    assert len(hard["spans"]) == 1
    start, end, x0, y0, x1, y1 = hard["spans"][0]
    assert start <= 1.0 and end >= 3.0 and x0 < 0.25 and x1 > 0.7 and y0 < 0.83 and y1 > 0.89

    cfg = load_config(["watermark.enabled=false"])
    folder = tmp_path / "work"
    folder.mkdir()
    ass = folder / "final.ass"
    ass.write_text(subtitle.to_ass([], info, cfg["subtitles"], cfg["watermark"], hard["center"]), encoding="utf-8")
    (folder / "cover.ass").write_text(subtitle.cover_ass(hard, info), encoding="utf-8")
    out = tmp_path / "ra.mp4"
    renderer.render(str(source), str(voice), str(ass), str(out), info, cfg, hard)
    before, after = _frame(source, 2), _frame(out, 2)
    assert before[295:325, 150:480].max() > 230
    text = after[295:325, 150:480]
    assert text.max() < 180                                                   # không còn nét chữ trắng
    assert np.abs(np.diff(text.mean(axis=2), axis=1)).max() < 12              # không còn cạnh sắc để đọc
    assert np.abs(after[:250] - before[:250]).mean() < 4                      # phần còn lại giữ nguyên
    quiet = _frame(out, 3.8)
    assert np.abs(quiet[280:350] - _frame(source, 3.8)[280:350]).mean() < 4   # hết chữ thì không che nữa
    assert abs(media.probe(str(out))["duration"] - 4) < 0.1


def test_vietnamese_line_sits_on_original_band():
    cfg = load_config([])
    info = {"width": 1920, "height": 1080, "duration": 10.0, "fps": 25.0}
    items = [{"start": 0.0, "end": 1.0, "rows": ["Xin chào"]}]
    placed = subtitle.to_ass(items, info, cfg["subtitles"], cfg["watermark"], 0.88)
    assert r"{\an5\pos(960,950)}Xin chào" in placed
    low = subtitle.to_ass(items, info, cfg["subtitles"], cfg["watermark"], 0.99)
    assert int(low.split(r"\pos(960,")[1].split(")")[0]) < 1010                # hai dòng vẫn nằm trong khung
    assert r"\pos" not in subtitle.to_ass(items, info, cfg["subtitles"], cfg["watermark"], None)
