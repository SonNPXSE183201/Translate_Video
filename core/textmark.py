"""Watermark dạng chữ của kênh gốc: dòng chữ cố định ở bất cứ đâu, hoặc chữ mờ trôi/nhảy khắp khung hình.

find: đọc chữ (OCR) ở vài chục khung rải đều; chữ nào lặp lại qua nhiều cảnh khác nhau là watermark.
      Chữ đứng yên trả về ô cố định; chữ di chuyển thì đọc thêm mỗi giây một khung để có đường đi.
boxes_at: vị trí chữ tại một thời điểm bất kỳ (nội suy giữa các lần đọc được).
"""
import difflib
import re
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from core.glossary import syllables
from core.utils import ToolError, log

SCAN = 40           # số khung quét lần đầu
SHARE = 0.2         # có mặt ở ít nhất từng này số khung thì coi là watermark
SIDE = 960
Box = Tuple[float, float, float, float]


def _reader():
    from rapidocr import RapidOCR

    # Ngưỡng thấp hơn mặc định để thấy cả chữ mờ.
    return RapidOCR(params={"Global.log_level": "critical", "Det.limit_type": "max", "Det.limit_side_len": SIDE,
                            "Det.thresh": 0.2, "Det.box_thresh": 0.4})


def _read(reader: Any, frame: np.ndarray, heights: Tuple[float, float] = None) -> List[Tuple[str, Box]]:
    """Chữ + ô chữ. heights: chỉ đọc nội dung các ô cao trong khoảng này (bỏ qua phụ đề to cho nhanh)."""
    h, w = frame.shape[:2]
    if heights:
        found, out = reader(frame, use_det=True, use_cls=False, use_rec=False).boxes, []
        for b in found if found is not None else []:
            x0, y0, x1, y1 = (float(v) for v in (*b.min(axis=0), *b.max(axis=0)))
            if heights[0] <= (y1 - y0) / h <= heights[1]:
                crop = np.ascontiguousarray(frame[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1])
                read = reader(crop, use_det=False, use_cls=False, use_rec=True)
                if read.txts and read.scores[0] >= 0.6:
                    out.append((re.sub(r"\W", "", read.txts[0]), (x0 / w, y0 / h, x1 / w, y1 / h)))
        return out
    out = reader(frame, use_det=True, use_cls=False, use_rec=True)
    if not out.txts:
        return []
    return [(re.sub(r"\W", "", t), (float(b[:, 0].min()) / w, float(b[:, 1].min()) / h, float(b[:, 0].max()) / w, float(b[:, 1].max()) / h))
            for t, s, b in zip(out.txts, out.scores, out.boxes) if s >= 0.6]


def _shared(a: str, b: str) -> float:
    """Phần chữ của đoạn ngắn hơn có trong đoạn dài hơn (OCR hay đọc thiếu hoặc cắt đôi dòng chữ)."""
    short = min(len(a), len(b))
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    # Câu dài: chỉ tính đoạn trùng liền nhau, nếu không hai câu khác hẳn cũng "giống" nhờ vài chữ rải rác.
    return sum(m.size for m in blocks if short < 6 or m.size >= 2) / max(1, short)


def _frame(video: str, at: float, height: int = 720) -> np.ndarray | None:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.2f}", "-i", video, "-frames:v", "1", "-vf", f"scale=-2:'min({height},ih)':flags=area",
                          "-f", "image2pipe", "-c:v", "bmp", "-"], stdin=subprocess.DEVNULL, capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None


def repeated(reads: Sequence[Sequence[Tuple[str, Box]]], thumbs: np.ndarray, spoken: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Các chuỗi chữ lặp lại ở nhiều khung mà cảnh phía sau đã đổi (chữ trong một cảnh tĩnh thì không tính)."""
    groups: List[Dict[str, Any]] = []
    for i, items in enumerate(reads):
        for text, box in sorted(items, key=lambda item: -len(item[0])):
            if len(text) < 3:
                continue
            group = next((g for g in groups if _shared(text, g["text"]) >= 0.7 and len(text) < 2 * len(g["text"]) + 2), None)
            if group is None:
                group = {"text": text, "hits": {}}
                groups.append(group)
            if len(text) > len(group["text"]):
                group["text"] = text
            group["hits"].setdefault(i, []).append(box)
    out = []
    for g in groups:
        frames = sorted(g["hits"])
        # Watermark có mặt suốt phim; tiêu đề bài học, bảng tên chỉ hiện trong một phần phim.
        if len(frames) < max(4, SHARE * len(reads)) or frames[-1] - frames[0] < len(reads) * 0.6:
            continue
        # Chữ được đọc thành lời (câu đố, bảng từ vựng) là nội dung phim; tên kênh nói một câu nhưng hiện gần như suốt phim.
        if len(frames) < 0.6 * len(reads) and _is_spoken(g["text"], spoken):
            continue
        if float(thumbs[frames].std(axis=0).mean()) < 12:
            continue
        out.append({"text": g["text"], "boxes": [_union(g["hits"][i]) for i in frames]})
    return out


def _sounds(text: str) -> List[str]:
    """Âm từng chữ Hán: so theo âm vì nghe hay ra chữ đồng âm."""
    return list(syllables("".join(re.findall(r"[\u3400-\u9fff]", text))))


def _is_spoken(text: str, spoken: Sequence[str]) -> bool:
    sounds = _sounds(text)
    return difflib.SequenceMatcher(None, sounds, spoken, autojunk=False).find_longest_match().size >= max(3, 0.6 * len(sounds))


def _union(boxes: Sequence[Box]) -> Box:
    a = np.array(boxes)
    return (*a[:, :2].min(axis=0).tolist(), *a[:, 2:].max(axis=0).tolist())


def _whole(boxes: Sequence[Box]) -> List[bool]:
    """Bỏ các lần đọc chỉ được nửa dòng; chạm mép khung thì chữ bị cắt thật nên vẫn nhận."""
    widths = np.array([b[2] - b[0] for b in boxes])
    full = float(np.percentile(widths, 75))
    return [bool(w >= full * 0.85 or b[0] < 0.004 or b[2] > 0.996) for w, b in zip(widths, boxes)]


def find(video: str, duration: float, spoken: str = "") -> Dict[str, Any]:
    """{"static": [{text, box}], "moving": [{text, samples: [[t, x0, y0, x1, y1]...]}]} theo tỷ lệ khung hình."""
    result: Dict[str, Any] = {"static": [], "moving": []}
    reader = _reader()
    frames = [f for t in np.linspace(duration * 0.03, duration * 0.97, SCAN) if (f := _frame(video, float(t))) is not None]
    if len(frames) < 8:
        return result
    thumbs = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    moving, tall = [], []
    for mark in repeated([_read(reader, f) for f in frames], thumbs, _sounds(spoken)):
        boxes = [b for b, ok in zip(mark["boxes"], _whole(mark["boxes"])) if ok]
        a = np.array(boxes)
        middle = np.median(a, axis=0)
        near = np.abs(a - middle).max(axis=1) < 0.015
        if near.mean() > 0.7:
            result["static"].append({"text": mark["text"], "box": _union(a[near].tolist())})
        else:
            moving.append(mark["text"])
            tall += [b[3] - b[1] for b in boxes]
    if moving:
        log(f"Chữ watermark di chuyển: {', '.join(moving)}. Bám theo từng giây...", "Logo")
        tracks: List[List[List[float]]] = [[] for _ in moving]
        for t, frame in _every_second(video):
            items = _read(reader, frame, (min(tall) * .7, max(tall) * 1.3))
            for text, track in zip(moving, tracks):
                hits = [b for s, b in items if len(s) >= 2 and _shared(s, text) >= 0.7 and len(s) <= len(text) * 1.3]
                if hits:
                    track.append([t, *_union(hits)])
        for text, track in zip(moving, tracks):
            kept = [s for s, ok in zip(track, _whole([s[1:] for s in track])) if ok] if track else []
            if kept:
                result["moving"].append({"text": text, "samples": kept})
    return result


def _every_second(video: str):
    probe = _frame(video, 0)
    if probe is None:
        raise ToolError("FFmpeg không đọc được video khi tìm watermark chữ.")
    h, w = probe.shape[:2]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"fps=1:round=up:start_time=0,scale={w}:{h}:flags=area", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    second = 0
    while len(raw := proc.stdout.read(w * h * 3)) == w * h * 3:
        yield float(second), np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        second += 1
    proc.stdout.close()
    if proc.wait():
        raise ToolError("FFmpeg không đọc được video khi tìm watermark chữ.")


def boxes_at(samples: Sequence[Sequence[float]], t: float) -> List[Box]:
    """Ô chữ tại thời điểm t. Trôi đều thì nội suy; vừa nhảy chỗ thì phủ cả chỗ cũ lẫn chỗ mới."""
    times = [s[0] for s in samples]
    i = int(np.searchsorted(times, t, side="right"))
    if i == 0:
        return [tuple(samples[0][1:])] if times[0] - t <= 4 else []
    if i == len(samples):
        return [tuple(samples[-1][1:])] if t - times[-1] <= 4 else []
    a, b = np.array(samples[i - 1]), np.array(samples[i])
    gap = b[0] - a[0]
    speed, between = np.abs(b[1:] - a[1:]).max() / gap, tuple((a + (b - a) * (t - a[0]) / gap)[1:].tolist())
    if speed <= 0.08 and gap <= 20:
        return [between]
    hold = max(1.0, gap / 2) if gap <= 6 else 1.5
    ends = [tuple(s[1:].tolist()) for s in (a, b) if abs(t - s[0]) <= hold]
    return ends + [between] if speed <= 0.25 and gap <= 3 else ends   # trôi nhanh hay nhảy gần: chưa rõ nên phủ cả ba


def still_seen(video: str, duration: float, texts: Sequence[str], samples: int = 10) -> int:
    """Số khung (trong `samples` khung) còn đọc được một trong các chữ watermark: dùng để kiểm lại sau khi xóa."""
    reader, count = _reader(), 0
    for t in np.linspace(duration * 0.06, duration * 0.94, samples):
        frame = _frame(video, float(t))
        items = _read(reader, frame) if frame is not None else []
        count += any(len(s) >= 3 and _shared(s, text) >= 0.7 for s, _ in items for text in texts)
    return count
