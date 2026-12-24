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

