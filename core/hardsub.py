"""Tìm phụ đề in sẵn trong hình (ngôn ngữ nào cũng được) để che đi và đặt phụ đề tiếng Việt vào đúng chỗ đó."""
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from core.utils import ToolError, log

FPS = 2                     # số khung kiểm tra mỗi giây
TOP = 0.55                  # chỉ tìm trong phần dưới khung hình
Box = Tuple[float, float, float, float]     # x0, y0, x1, y1 theo tỷ lệ khung hình


def _text_boxes(video: str, info: Dict[str, Any]) -> List[List[Box]]:
    """Khung chữ trong phần dưới của từng khung hình lấy mẫu."""
    from rapidocr import RapidOCR

    reader = RapidOCR(params={"Global.log_level": "critical", "Det.limit_type": "max", "Det.limit_side_len": 640,
                              "Det.box_thresh": 0.6})
    w = min(640, info["width"]) // 2 * 2
    h = int(info["height"] * (1 - TOP) * w / info["width"]) // 2 * 2
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-map", "0:v:0", "-vf",
                             f"fps={FPS},crop=iw:ih*{1 - TOP}:0:ih*{TOP},scale={w}:{h}:flags=area", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    out: List[List[Box]] = []
    last = None
    while True:
        raw = proc.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        if last is not None and np.abs(frame.astype(np.int16) - last).max() <= 12:   # hình đứng yên: khỏi dò lại
            out.append(out[-1])
            continue
        last = frame.astype(np.int16)
        found = reader(frame, use_det=True, use_cls=False, use_rec=False).boxes
        out.append([(float(b[:, 0].min()) / w, TOP + float(b[:, 1].min()) / h * (1 - TOP),
                     float(b[:, 0].max()) / w, TOP + float(b[:, 1].max()) / h * (1 - TOP))
                    for b in (found if found is not None else [])])
    proc.stdout.close()
    if proc.wait():
        raise ToolError("FFmpeg không đọc được video khi tìm phụ đề in sẵn.")
    return out


def locate(frames: Sequence[Sequence[Box]], speech: Sequence[Tuple[float, float]], fps: float = FPS) -> Dict[str, Any]:
    """Từ khung chữ của từng thời điểm, tìm dải phụ đề và các quãng có chữ.

    Phụ đề = chữ nằm quanh giữa khung hình, lặp lại ở cùng độ cao, và hiện lên khi có người nói.
    """
    none = {"spans": [], "center": None}
    usable = [[b for b in boxes if 0.2 < (b[0] + b[2]) / 2 < 0.8 and 0.02 < b[3] - b[1] < 0.14 and b[2] - b[0] > 0.04]
              for boxes in frames]
    rows = np.zeros(1000)
    for boxes in usable:
        hit = np.zeros(1000, bool)
        for _, y0, _, y1 in boxes:
            hit[int(y0 * 1000):int(y1 * 1000)] = True
        rows += hit
    if rows.max() < 3:
        return none
    # Dải = các hàng liền nhau quanh đỉnh có chữ đủ thường xuyên (đủ cho phụ đề hai dòng).
    peak, often = int(rows.argmax()), rows >= rows.max() * 0.12
    often = np.convolve(often, np.ones(31), "same") > 0          # bắc qua khe giữa hai dòng
    top = bottom = peak
    while top > 0 and often[top - 1]:
        top -= 1
    while bottom < 999 and often[bottom + 1]:
        bottom += 1
    inside = [[b for b in boxes if top <= (b[1] + b[3]) * 500 <= bottom] for boxes in usable]
    talking = [i for i in range(len(frames)) if any(a <= i / fps <= b for a, b in speech)]
    share = sum(bool(inside[i]) for i in talking) / max(1, len(talking))
    if share < 0.3:
        return none

    spans: List[List[float]] = []
    for i, boxes in enumerate(inside):
        if not boxes:
            continue
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        start, end = max(0.0, (i - 1) / fps), (i + 1) / fps      # nới một nhịp lấy mẫu để không hở đầu/cuối câu
        if spans and start <= spans[-1][1] and max(abs(a - b) for a, b in zip(box, spans[-1][2:])) < 0.03:
            old = spans[-1]
            spans[-1] = [old[0], end, min(old[2], box[0]), min(old[3], box[1]), max(old[4], box[2]), max(old[5], box[3])]
        else:
            spans.append([start, end, *box])
    center = float(np.median([(b[1] + b[3]) / 2 for boxes in inside for b in boxes]))
    return {"spans": [[round(v, 4) for v in s] for s in spans], "center": round(center, 4), "share": round(share, 2)}


def find(video: str, info: Dict[str, Any], setting: Any, speech: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    """setting: "auto" | [trên, dưới] tự chọn | null."""
    if not setting:
        return {"spans": [], "center": None}
    if setting != "auto":
        top, bottom = (float(v) for v in setting)
        return {"spans": [[0.0, info["duration"] + 1, 0.0, top, 1.0, bottom]], "center": (top + bottom) / 2}
    found = locate(_text_boxes(video, info), speech)
    if found["spans"]:
        log(f"Phụ đề in sẵn ở độ cao {found['center']:.0%}, che {len(found['spans'])} quãng.", "Phụ đề")
    else:
        log("Không có phụ đề in sẵn.", "Phụ đề")
    return found
