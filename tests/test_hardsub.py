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


def _row(text, score=0.95, y=0.86):
    return (0.3, y, 0.7, y + 0.05, text, score)


def test_read_lines_joins_frames_and_skips_other_language_and_notices():
    frames = [[_row("整座教堂本身", 0.8), _row("The church itself", 0.99, 0.92)], [_row("整座教堂本身就", 0.9)], [], [],
              [_row("就是那道封印")], [_row("The seal", 0.99)], [_row("模糊", 0.3)]] + [[_row("内容纯属虚构")]] * 30
    assert [(d["start"], d["end"], d["zh"]) for d in hardsub.read_lines(frames)] == [
        (0.0, 0.75, "整座教堂本身就"), (1.75, 2.25, "就是那道封印")]


def test_merge_prefers_chinese_subtitle_and_keeps_unsubtitled_speech():
    heard = [{"start": 1.1, "end": 3.0, "zh": "教堂本身就是祭祀"}, {"start": 5.0, "end": 6.0, "zh": "王琳"},
             {"start": 9.0, "end": 10.0, "zh": "没有字幕"}]
    read = [{"start": 0.75, "end": 3.25, "zh": "教堂本身就是封印"}, {"start": 4.75, "end": 6.25, "zh": "王林"},
            {"start": 6.75, "end": 7.25, "zh": "快走"}]
    out = hardsub.merge(heard, read, 0.9)
    assert [d["zh"] for d in out] == ["教堂本身就是封印", "王林", "快走", "没有字幕"] and out[0]["start"] == 1.1
    assert hardsub.merge(heard, [], 0.9) == heard            # phụ đề nước khác: chỉ dùng câu nghe được


def test_channel_promo_in_the_subtitle_band_is_not_dialogue():
    box = lambda text, y=.88: (.3, y, .7, y + .05, text, .95)
    frames = [[box("原创@即白史话抖音观看最新剧集", .8), box("他们在千什么")]] * 3 + [[box("创即白史话证科音观看最新剧集")]] * 3 + [[]] * 3
    assert [d["zh"] for d in hardsub.read_lines(frames)] == ["他们在干什么"]
    frames = ([[box("本片由某某工作室出品")]] * 2 + [[]] * 4) * 5 + [[box("到")]] * 2 + [[]] * 4 + [[box("到")]] * 2
    assert [d["zh"] for d in hardsub.read_lines(frames)] == ["到", "到"]


def test_running_subtitles_keep_spoken_sentences():
    heard = [{"start": 0.0, "end": 3.0, "zh": "在很久以前，"}, {"start": 3.0, "end": 6.0, "zh": "有一个国王叫发老。"}]
    read = [{"start": i * .7, "end": i * .7 + .7, "zh": t} for i, t in enumerate(["在很", "久以前有", "一个国", "王叫", "法老"])]
    assert hardsub.merge(heard, read, 0.9) == heard
    # nghe sót nhiều: lấy phụ đề làm chuẩn như thường
    assert len(hardsub.merge(heard[:1] + [{"start": 3.0, "end": 6.0, "zh": "嗯"}], read, 0.9)) == 6
