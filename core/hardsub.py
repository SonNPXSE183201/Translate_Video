"""Phụ đề in sẵn trong hình.

find: tìm dải phụ đề (ngôn ngữ nào cũng được) để che đi và đặt phụ đề tiếng Việt vào đúng chỗ đó.
read_lines + merge: nếu là phụ đề tiếng Trung thì đọc luôn làm lời thoại, chính xác hơn nghe (nhất là tên riêng).
"""
import difflib
import re
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from core.transcriber import simplified
from core.utils import ToolError, log

FPS = 2                     # số khung kiểm tra mỗi giây
TOP = 0.55                  # chỉ tìm trong phần dưới khung hình
HAN = re.compile(r"[\u3400-\u9fff]")
# Chữ quảng cáo/cảnh báo của kênh gốc hay nhấp nháy ngay vùng phụ đề: che đi nhưng không đọc thành lời thoại.
PROMO = re.compile(r"@|原创|抖音|快手|小红书|公众号|微信|微博|哔哩|优酷|腾讯视频|爱奇艺|最新剧集|观看最新|更多精彩|点赞|订阅|关注我|"
                   r"请勿模仿|虚构|如有雷同|未经授权|版权|搬运|AI ?生成|本集完|全集|https?|www", re.I)
MISREAD = (("千什么", "干什么"), ("千嘛", "干嘛"), ("千吗", "干吗"), ("己经", "已经"))   # chữ gần giống hay bị đọc nhầm
Box = Tuple                 # (x0, y0, x1, y1 theo tỷ lệ khung hình, chữ, độ tin cậy)


def _text_boxes(video: str, info: Dict[str, Any]) -> List[List[Box]]:
    """Khung chữ (kèm nội dung) trong phần dưới của từng khung hình lấy mẫu."""
    import cv2
    from rapidocr import RapidOCR

    reader = RapidOCR(params={"Global.log_level": "critical", "Det.limit_type": "max", "Det.limit_side_len": 640,
                              "Det.box_thresh": 0.6})
    w = min(1280, info["width"]) // 2 * 2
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
        # Dò vị trí trên ảnh thu nhỏ cho nhanh, đọc chữ trên ảnh nét.
        shrink = min(1.0, 640 / w)
        small = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        found = reader(small, use_det=True, use_cls=False, use_rec=False).boxes
        boxes = []
        for b in found if found is not None else []:
            x0, y0, x1, y1 = b[:, 0].min() / shrink, b[:, 1].min() / shrink, b[:, 0].max() / shrink, b[:, 1].max() / shrink
            text, score = "", 0.0
            if 0.2 < (x0 + x1) / 2 / w < 0.8:
                crop = frame[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                read = reader(np.ascontiguousarray(crop), use_det=False, use_cls=False, use_rec=True)
                if read.txts:
                    text, score = read.txts[0], float(read.scores[0])
            boxes.append((float(x0) / w, TOP + float(y0) / h * (1 - TOP), float(x1) / w, TOP + float(y1) / h * (1 - TOP),
                          text, score))
        out.append(boxes)
    proc.stdout.close()
    if proc.wait():
        raise ToolError("FFmpeg không đọc được video khi tìm phụ đề in sẵn.")
    return out


def locate(frames: Sequence[Sequence[Box]], speech: Sequence[Tuple[float, float]], fps: float = FPS) -> Dict[str, Any]:
    """Từ khung chữ của từng thời điểm, tìm dải phụ đề và các quãng có chữ.

    Phụ đề = chữ nằm quanh giữa khung hình, lặp lại ở cùng độ cao, và hiện lên khi có người nói.
    """
    none = {"spans": [], "center": None, "lines": []}
    usable = [[b for b in boxes if 0.2 < (b[0] + b[2]) / 2 < 0.8 and 0.02 < b[3] - b[1] < 0.14 and b[2] - b[0] > 0.04]
              for boxes in frames]
    rows = np.zeros(1000)
    for boxes in usable:
        hit = np.zeros(1000, bool)
        for _, y0, _, y1, *_ in boxes:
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
    return {"spans": [[round(v, 4) for v in s] for s in spans], "center": round(center, 4), "share": round(share, 2),
            "lines": read_lines(inside, fps)}


def read_lines(inside: Sequence[Sequence[Box]], fps: float = FPS) -> List[Dict[str, Any]]:
    """Ghép chữ đọc được ở các khung liên tiếp thành câu thoại. Chỉ lấy dòng tiếng Trung (phụ đề song ngữ bỏ dòng kia)."""
    lines: List[Dict[str, Any]] = []
    for i, boxes in enumerate(inside):
        rows = [b for b in boxes if len(b) > 5 and b[5] >= 0.7 and len(HAN.findall(b[4])) * 2 > len(re.findall(r"\w", b[4]))
                and not PROMO.search(b[4])]
        rows.sort(key=lambda b: (round((b[1] + b[3]) * 12), b[0]))
        text = " ".join(b[4].strip(" ·•・") for b in rows)
        if not HAN.search(text):
            continue
        for wrong, right in MISREAD:
            text = text.replace(wrong, right)
        score, old = min(b[5] for b in rows), lines[-1] if lines else None
        if old and i - old["last"] <= 2 and difflib.SequenceMatcher(None, old["zh"], text).ratio() >= 0.6:
            old["last"] = i
            if score > old["score"]:
                old["zh"], old["score"] = text, score
        else:
            lines.append({"first": i, "last": i, "zh": text, "score": score})
    # Dòng đứng yên quá lâu, hoặc dài mà hiện đi hiện lại nhiều lần, là chú thích/quảng cáo chứ không phải lời thoại.
    same = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio() >= 0.8
    lines = [d for d in lines if len(d["zh"]) < 6 or sum(same(d["zh"], o["zh"]) for o in lines) < 5]
    return [{"start": round(max(0.0, (d["first"] - 0.5) / fps), 2), "end": round((d["last"] + 0.5) / fps, 2), "zh": d["zh"]}
            for d in lines if (d["last"] - d["first"]) / fps < 12]


def _is_running(heard: List[Dict[str, Any]], read: List[Dict[str, Any]]) -> bool:
    """Phụ đề chạy từng 2-6 chữ (kiểu karaoke) mà nghe đã đủ: dịch từng mẩu sẽ vụn nghĩa, câu nghe được tốt hơn."""
    han = lambda lines: ["".join(HAN.findall(simplified(d["zh"]))) for d in lines]
    shown = han(read)
    if float(np.median([len(t) for t in shown])) > 6:
        return False
    text = "".join(shown)
    blocks = difflib.SequenceMatcher(None, "".join(han(heard)), text, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) >= 0.75 * len(text)


def merge(heard: List[Dict[str, Any]], read: List[Dict[str, Any]], share: float) -> List[Dict[str, Any]]:
    """Lời thoại cuối cùng: lấy phụ đề gốc làm chuẩn, chỗ không có phụ đề thì dùng câu nghe được.

    Trả lại nguyên câu nghe được nếu phụ đề gốc không phải tiếng Trung, chỉ có lác đác, hoặc chạy từng mẩu."""
    speech = sum(d["end"] - d["start"] for d in heard)
    covered = sum(max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"])) for a in heard for b in read)
    if share < 0.3 or len(read) < 3 or covered < 0.4 * speech or _is_running(heard, read):
        return heard
    out = []
    for line in read:
        # Khung hình chỉ lấy 2 lần mỗi giây: mượn mốc bắt đầu chính xác hơn của câu nghe được, nếu sát nhau.
        near = [d["start"] for d in heard if abs(d["start"] - line["start"]) < 0.6]
        start = min(near, key=lambda s: abs(s - line["start"])) if near else line["start"]
        out.append({"start": start if start < line["end"] - 0.3 else line["start"], "end": line["end"], "zh": line["zh"]})
    for d in heard:
        inside = sum(max(0.0, min(d["end"], r["end"]) - max(d["start"], r["start"])) for r in read)
        if inside < 0.3 * (d["end"] - d["start"]):
            out.append(d)
    out.sort(key=lambda d: d["start"])
    for a, b in zip(out, out[1:]):
        a["end"] = max(a["start"] + 0.2, min(a["end"], b["start"]))
    return out


def find(video: str, info: Dict[str, Any], setting: Any, speech: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    """setting: "auto" | [trên, dưới] tự chọn | null."""
    if not setting:
        return {"spans": [], "center": None, "lines": []}
    if setting != "auto":
        top, bottom = (float(v) for v in setting)
        return {"spans": [[0.0, info["duration"] + 1, 0.0, top, 1.0, bottom]], "center": (top + bottom) / 2, "lines": []}
    found = locate(_text_boxes(video, info), speech)
    if found["spans"]:
        log(f"Phụ đề in sẵn ở độ cao {found['center']:.0%}, che {len(found['spans'])} quãng.", "Phụ đề")
    else:
        log("Không có phụ đề in sẵn.", "Phụ đề")
    return found
