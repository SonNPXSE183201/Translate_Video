"""Kiểm thử ngoại tuyến cho phát hiện và xóa logo."""
import subprocess

import cv2
import numpy as np
import pytest

from core.logo import detect, remove_frames, residual, save_mask


def _clip(path, logo=False, alpha=1.0, bars=False, subtitles=False, frames=48, fps=12):
    w, h = 320, 180
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        yy, xx = np.mgrid[:h, :w]
        phase = i * .32
        frame = np.empty((h, w, 3), np.uint8)
        frame[:, :, 0] = np.clip(45 + xx*.35 + 35*np.sin(phase), 0, 255)
        frame[:, :, 1] = np.clip(75 + yy*.45 + 30*np.cos(phase), 0, 255)
        frame[:, :, 2] = np.clip(120 + 28*np.sin(phase + xx/45), 0, 255)
        noise = np.random.default_rng(i).integers(-4, 5, (h, w, 1), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.rectangle(frame, (i*4 % 280, 65), (i*4 % 280 + 34, 100), (10, 210, 30), -1)
        if bars:
            frame[:22] = 0; frame[-22:] = 0
        if logo:
            layer = frame.copy()
            cv2.putText(layer, "BT", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 3, cv2.LINE_AA)
            frame = cv2.addWeighted(layer, alpha, frame, 1-alpha, 0)
        if subtitles:
            cv2.putText(frame, "MOVING SUBTITLE", (92, 167), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
        writer.write(frame)
    writer.release()


def _iou(a, b):
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return inter / max(1, union)


def test_detect_opaque_and_transparent(tmp_path):
    truth = np.zeros((180, 320), np.uint8)
    cv2.rectangle(truth, (15, 12), (72, 50), 255, -1)
    for alpha in (1.0, .45):
        video = tmp_path / f"logo{alpha}.mp4"
        _clip(video, True, alpha)
        result = detect(str(video), {})
        assert result["regions"]
        assert _iou(result["mask"], truth) > .25


@pytest.mark.parametrize("kwargs", [{}, {"bars": True}, {"subtitles": True}])
def test_no_logo_and_static_bars_subtitles(tmp_path, kwargs):
    video = tmp_path / "clean.mp4"
    _clip(video, **kwargs)
    assert detect(str(video), {})["regions"] == []


def test_manual_region_save_and_non_ascii_removal(tmp_path):
    video = tmp_path / "đầu vào.mp4"
    out = tmp_path / "đã xóa.mp4"
    mask_path = tmp_path / "mặt nạ.png"
    _clip(video, True)
    result = detect(str(video), {"regions": [[.04, .05, .22, .25]]})
    assert len(result["regions"]) == 1
    save_mask(result, str(mask_path))
    before = residual(str(video), result, {})
    remove_frames(str(video), str(out), str(mask_path), {"method": "inpaint"})
    assert out.exists()
    after = residual(str(out), result, {})
    assert after < before
    original = cv2.VideoCapture(str(video)); cleaned = cv2.VideoCapture(str(out))
    ok_a, frame_a = original.read(); ok_b, frame_b = cleaned.read()
    original.release(); cleaned.release()
    outside = result["mask"] == 0
    assert ok_a and ok_b
    assert float(np.abs(frame_a.astype(np.int16) - frame_b.astype(np.int16))[outside].mean()) < 3
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,avg_frame_rate", "-of", "default=nw=1", str(out)], text=True)
    assert "nb_frames=48" in probe
    assert "avg_frame_rate=12/1" in probe



def test_still_scene_is_filled_once_and_new_scene_refilled(tmp_path, monkeypatch):
    """Hai cảnh tĩnh, 24 khung: chỉ vá mỗi cảnh một lần, cảnh sau không dùng nhầm phần vá cảnh trước."""
    from core import logo

    video, out, mask = tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path / "m.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=12:d=1", "-f", "lavfi",
                    "-i", "color=c=white:s=320x180:r=12:d=1", "-filter_complex", "concat", str(video)], check=True)
    result = detect(str(video), {"regions": [[.05, .05, .2, .2]]})
    save_mask(result, str(mask))
    calls = []
    monkeypatch.setattr(logo, "_filler", lambda method, m: lambda images: calls.extend(images) or [i.copy() for i in images])
    remove_frames(str(video), str(out), str(mask), {})
    assert len(calls) == 2
    cap = cv2.VideoCapture(str(out))
    values = [cap.read()[1][20, 40].mean() for _ in range(24)]
    cap.release()
    assert max(values[:12]) < 150 and min(values[12:]) > 240


def test_two_faint_logos_with_black_bars(tmp_path):
    """Phim 东郭先生: hai logo mờ ở hai góc + viền đen. Từng bị dò sót và tạo mask rỗng làm dừng cả quy trình."""
    video = tmp_path / "two.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 360))
    rng = np.random.default_rng(3)
    for i in range(60):
        frame = cv2.resize(rng.integers(30, 220, (6, 8, 3), dtype=np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC)
        layer = frame.copy()
        cv2.putText(layer, "M1905", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(layer, "CH", (560, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        frame = cv2.addWeighted(layer, .5, frame, .5, 0)
        frame[:, :6] = 0
        frame[:, -6:] = 0
        writer.write(frame)
    writer.release()
    result = detect(str(video), {})
    assert len(result["regions"]) == 2
    left, right = sorted(result["regions"], key=lambda r: r["x"])
    assert 15 <= left["x"] <= 26 and left["w"] > 85 and left["y"] < 25
    assert right["x"] > 550 and right["y"] > 295
    for r in result["regions"]:
        assert result["mask"][r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]].any()
    from core.logo import _clusters
    assert len(_clusters(result["mask"])) == 2


def test_text_mark_must_repeat_over_different_scenes():
    from core import textmark
    rng = np.random.default_rng(0)
    scenes, still = rng.integers(0, 255, (20, 18, 32)).astype(np.float32), np.full((20, 18, 32), 90, np.float32)
    mark, sign = (.1, .1, .3, .15), (.5, .5, .6, .6)
    reads = [[("小z影视", mark), ("".join(chr(0x4e00 + i * 40 + k) for k in range(6)), sign)] for i in range(20)]
    reads[3] = [("小影视", mark)]
    assert [m["text"] for m in textmark.repeated(reads, scenes)] == ["小z影视"]
    assert textmark.repeated(reads, still) == []          # cả phim một cảnh tĩnh: chữ thuộc về cảnh
    assert textmark.repeated(reads[:3] + [[]] * 17, scenes) == []


def test_moving_mark_position_between_reads():
    from core import textmark
    track = [[0, .1, .1, .2, .15], [2, .2, .1, .3, .15], [3, .7, .8, .8, .85]]
    assert textmark.boxes_at(track, 1)[0][0] == pytest.approx(.15)
    assert len(textmark.boxes_at(track, 2.5)) == 2        # vừa nhảy chỗ: phủ cả hai nơi
    assert textmark.boxes_at(track, 30) == []


def test_moving_text_is_removed(tmp_path):
    path, out, mask = tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path / "m.png"
    writer, x_at = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180)), lambda i: 20 + i * 4
    for i in range(48):
        frame = np.full((180, 320, 3), 90, np.uint8)
        cv2.putText(frame, "MARK", (x_at(i), 90), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    save_mask({"mask": np.zeros((180, 320), np.uint8)}, str(mask))
    track = [{"text": "MARK", "samples": [[t, x_at(t * 12) / 320, 72 / 180, (x_at(t * 12) + 80) / 320, 97 / 180] for t in range(5)]}]
    remove_frames(str(path), str(out), str(mask), {"method": "inpaint"}, track)
    cap, left = cv2.VideoCapture(str(out)), []
    while (got := cap.read())[0]:
        left.append(int(got[1].max()))
    assert len(left) == 48 and max(left) < 130


def test_different_long_sentences_are_not_one_text_mark():
    from core.textmark import _shared
    assert _shared("東坡聽罷對農夫的辛勤勞動十分讚佩", "農夫用手指著林中一間茅庵接著說") < .7
    assert _shared("小影视", "小z影视") >= .7 and _shared("抖音观看最新剧集", "原创即白史话抖音观看最新剧集") >= .7


def test_moving_text_mask_spares_details_beside_the_line():
    import cv2
    import numpy as np
    from core.logo import _glyphs
    box = np.full((66, 520), 110, np.uint8)
    for x in range(10, 500, 30):
        cv2.rectangle(box, (x, 16), (x + 18, 42), 200, 3)
    cv2.circle(box, (400, 60), 5, 220, -1)   # mắt nhân vật ngay dưới dòng chữ
    mask = _glyphs(box, 66)
    assert mask[box == 200].min() == 255 and mask[56:].max() == 0


def test_title_shown_in_part_of_the_film_is_not_a_watermark():
    import numpy as np
    from core.textmark import repeated
    thumbs = np.random.default_rng(0).uniform(0, 255, (40, 18, 32)).astype(np.float32)
    title, mark = ("掩耳盗铃", (.92, .27, .97, .61)), ("小z影视", (.1, .1, .2, .15))
    reads = [([title] if 21 <= i <= 37 else []) + ([mark] if i % 3 == 0 else []) for i in range(40)]
    assert [g["text"] for g in repeated(reads, thumbs)] == ["小z影视"]


def test_text_read_aloud_is_content_not_watermark():
    import numpy as np
    from core.textmark import _sounds, repeated
    thumbs = np.random.default_rng(0).uniform(0, 255, (40, 18, 32)).astype(np.float32)
    reads = [[("開門見山", (.1 + i / 100, .5, .3 + i / 100, .6))] if i % 3 == 0 else [] for i in range(40)]
    assert repeated(reads, thumbs) and repeated(reads, thumbs, _sounds("相反的是直言不讳开门剑山")) == []
