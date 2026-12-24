"""Phát hiện và xóa logo tĩnh khỏi video.

Dò: lấy trung vị gradient của nhiều khung. Cảnh phim đổi liên tục nên trung vị về 0, chỉ nét của logo còn lại,
    kể cả logo mờ bán trong suốt.
Xóa: chỉ vá các điểm ảnh trong mặt nạ, vùng còn lại giữ nguyên giá trị YUV đã giải mã.
  - lama: model vá ảnh LaMa (Apache-2.0) chạy cục bộ trên GPU, tự vẽ tiếp nền;
  - inpaint: nội suy từ viền (OpenCV), nhanh trên CPU nhưng để lại vệt nhòe.
"""
import functools
import io
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

from core import media, textmark
from core.utils import ToolError, log, run


def _probe(path):
    raw = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,avg_frame_rate,color_space,color_primaries,color_transfer,color_range:format=duration",
               "-of", "json", path])
    data = json.loads(raw)
    stream = data["streams"][0]
    a, b = (int(v) for v in stream["avg_frame_rate"].split("/"))
    rate = f"{a}/{b}" if a and b else "25/1"
    count = int(float(data["format"].get("duration", 0)) * (a / b if a and b else 25))   # ước lượng
    return int(stream["width"]), int(stream["height"]), rate, count, stream


def _manual(regions, width, height):
    mask = np.zeros((height, width), np.uint8)
    result = []
    for box in regions:
        x, y, w, h = box
        x0, y0 = max(0, int(x * width)), max(0, int(y * height))
        x1, y1 = min(width, int((x + w) * width)), min(height, int((y + h) * height))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
            result.append({"x": x0, "y": y0, "w": x1-x0, "h": y1-y0})
    return result, mask


def detect(video_path: str, cfg: dict) -> dict:
    width, height, _, count, _ = _probe(video_path)
    if cfg.get("regions"):
        regions, mask = _manual(cfg["regions"], width, height)
        return {"width": width, "height": height, "regions": regions, "mask": mask}
    scale = min(1.0, float(cfg.get("max_height", 720)) / height)
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    empty = {"width": width, "height": height, "regions": [], "mask": np.zeros((height, width), np.uint8)}
    gray = _sample_gray(video_path, count, max(8, int(cfg.get("samples", 80))), (sw, sh))
    if len(gray) < 5:
        return empty
    if cfg.get("search", "corners") == "full":
        zones = [(0, 0, sw, sh)]
    else:
        zw, zh = int(sw * .36), int(sh * .25)
        zones = [(x, y, zw, zh) for x in (0, sw - zw) for y in (0, sh - zh)]
    strokes = np.zeros((sh, sw), np.uint8)
    for x, y, w, h in zones:
        strokes[y:y+h, x:x+w] = _steady_strokes(gray[:, y:y+h, x:x+w])
    if cfg.get("search") == "full":
        strokes[int(sh*.72):, int(sw*.12):int(sw*.88)] = 0   # chỗ của phụ đề
    # Gom các chữ, nét gần nhau thành một logo.
    near = max(5, round(sh * .025)) | 1
    groups = cv2.morphologyEx(cv2.copyMakeBorder(strokes, near, near, near, near, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE,
                              np.ones((near, near), np.uint8))[near:-near, near:-near]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(groups, connectivity=8)
    mask, regions = np.zeros((sh, sw), np.uint8), []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        own = ((labels == i) & (strokes > 0)).astype(np.uint8) * 255
        # Loại viền đen (dải dài hoặc mảnh sát mép) và đốm lẻ.
        if w > sw * .35 or h > sh * .24 or min(w, h) < sh * .014 or np.count_nonzero(own) < sh * .08:
            continue
        # Chạm mép trong của vùng góc: chữ kéo dài vào giữa khung (phụ đề, tiêu đề), không phải logo góc.
        if len(zones) > 1 and (x < zw - 1 <= x + w or x <= sw - zw < x + w):
            continue
        # Nền quanh logo phải có thay đổi; nếu không thì đó là cảnh tĩnh, không phải logo.
        ring = np.ones((h + 10, w + 10), bool)
        ring[5:-5, 5:-5] = False
        ya, xa = max(0, y - 5), max(0, x - 5)
        area = gray[:, ya:y+h+5, xa:x+w+5].std(axis=0)
        ring = ring[ya-y+5:, xa-x+5:][:area.shape[0], :area.shape[1]]
        if float(area[ring].mean()) < 7.0:
            continue
        # Mặt nạ ôm theo nét: nối cạnh, lấp kín bên trong, nới thêm để phủ viền mờ và bóng.
        link = max(3, round(min(w, h) * .12)) | 1
        shape = cv2.copyMakeBorder(own, link, link, link, link, cv2.BORDER_CONSTANT)
        shape = cv2.morphologyEx(shape, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (link, link)))
        outline, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        shape = cv2.drawContours(shape, outline, -1, 255, -1)
        soft = 2 * max(2, round(sh * .005)) + 1
        shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (soft, soft)))[link:-link, link:-link]
        mask |= shape
        bx, by, bw, bh = cv2.boundingRect(shape)
        regions.append({k: round(v / scale) for k, v in (("x", bx), ("y", by), ("w", bw), ("h", bh))})
    if not regions:
        return empty
    if len(regions) > 4:   # nhiều mảnh rải rác: nền vẽ dùng lại nhiều cảnh, không phải logo
        log(f"Bỏ qua {len(regions)} mảnh hình đứng yên rải rác (giống nền phim hơn là logo).", "Logo")
        return empty
    full = ((cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR) > 64) * 255).astype(np.uint8)
    return {**empty, "regions": regions, "mask": full}


def _glyphs(gray, box_height):
    """Mặt nạ ôm nét chữ sáng (kèm viền) trong ô chữ, để giữ lại chi tiết nằm giữa các nét."""
    size = max(5, int(box_height * .18)) | 1   # nhỏ: chỉ bắt nét mảnh của chữ, không bắt mảng da, áo
    lift = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    mask = _grown(lift, box_height)
    # Chỉ giữ dải ngang có nét trải đều cả dòng: mắt, viền áo nằm sát trên dưới chữ được giữ nguyên.
    parts = np.array_split(mask > 0, max(2, min(8, mask.shape[1] // max(1, box_height))), axis=1)
    rows = np.where(np.mean([p.mean(axis=1) > .3 for p in parts], axis=0) > .5)[0]
    if len(rows) > box_height * .25:
        spare = max(2, box_height // 10)
        mask[:max(0, rows[0] - spare)] = 0
        mask[rows[-1] + 1 + spare:] = 0
    return mask


def _grown(lift, box_height):
    strokes = (lift > max(5.0, .3 * float(np.percentile(lift, 97)))).astype(np.uint8) * 255
    reach = max(3, int(box_height * .15)) | 1
    mask = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    return mask if .05 < (mask > 0).mean() < .8 else np.full_like(mask, 255)


def add_text_marks(found: dict, video_path: str, duration: float, spoken: str = "") -> None:
    """Thêm watermark dạng chữ vào kết quả detect: chữ đứng yên vào mask, chữ di chuyển vào "tracks"."""
    width, height = found["width"], found["height"]
    marks = textmark.find(video_path, duration, spoken)
    pad = max(2, height // 240)
    frames = _sample_gray(video_path, _probe(video_path)[3], 40, (width, height)) if marks["static"] else []
    for mark in marks["static"]:
        x0, y0, x1, y1 = mark["box"]
        x0, y0 = max(0, int(x0 * width) - pad), max(0, int(y0 * height) - pad)
        x1, y1 = min(width, int(x1 * width) + pad), min(height, int(y1 * height) + pad)
        if (found["mask"][y0:y1, x0:x1] > 0).mean() > .3:   # đã được dò theo nét ở góc
            continue
        # Chữ đứng yên: trung vị độ nổi nét qua nhiều cảnh cho ra đúng hình chữ.
        size = max(5, int((y1 - y0) * .4)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        lifts = [cv2.morphologyEx(np.ascontiguousarray(g[y0:y1, x0:x1]), cv2.MORPH_TOPHAT, kernel) for g in frames]
        found["mask"][y0:y1, x0:x1] |= _grown(np.median(lifts, axis=0), y1 - y0) if lifts else 255
        found["regions"].append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "text": mark["text"]})
    found["tracks"] = marks["moving"]
    for mark in marks["moving"]:
        a = np.array(mark["samples"])[:, 1:] * [width, height, width, height]
        x0, y0, x1, y1 = (int(v) for v in (*a[:, :2].min(axis=0), *a[:, 2:].max(axis=0)))
        found["regions"].append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "text": mark["text"], "moving": True})


def _sample_gray(video_path, count, samples, size):
    frames, cap = [], cv2.VideoCapture(video_path)
    for index in np.unique(np.linspace(0, max(0, (count or 100) - 1), samples).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.stack(frames) if frames else np.zeros((0, size[1], size[0]), np.uint8)


def _steady_strokes(gray):
    """Điểm ảnh có gradient cùng hướng ở đa số khung hình."""
    soft = [cv2.GaussianBlur(np.ascontiguousarray(g), (3, 3), 0) for g in gray]
    grad = np.stack([(cv2.Sobel(g, cv2.CV_16S, 1, 0), cv2.Sobel(g, cv2.CV_16S, 0, 1)) for g in soft]).astype(np.float32)
    middle = np.median(grad, axis=0)
    power = (middle ** 2).sum(axis=0)
    agree = ((grad * middle).sum(axis=1) > .25 * power).mean(axis=0)
    return ((power > 14 ** 2) & (agree > .65)).astype(np.uint8) * 255


def save_mask(result: dict, path: str) -> None:
    ok, data = cv2.imencode(".png", result["mask"])
    if not ok:
        raise ToolError("Không mã hóa được mask logo thành PNG.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.png"
    with open(tmp, "wb") as handle:
        handle.write(data.tobytes())
    os.replace(tmp, path)


BATCH = 8


@functools.lru_cache(maxsize=1)
def _lama_model():
    import torch
    from huggingface_hub import hf_hub_download

    return torch.jit.load(hf_hub_download("fashn-ai/LaMa", "big-lama.pt"), map_location="cuda").eval()


class _Lama:
    """Vá theo lô bằng LaMa (TorchScript)."""

    def __init__(self, mask):
        import torch

        self.torch, self.model = torch, _lama_model()
        h, w = mask.shape
        # Thu nhỏ vùng lớn để đủ nhanh; LaMa cần cạnh chia hết cho 8.
        scale = min(1.0, 384 / max(h, w))
        self.size = (max(8, round(h * scale / 8) * 8), max(8, round(w * scale / 8) * 8))
        self.mask = self._shrink([mask])

    def _shrink(self, masks):
        small = np.stack([cv2.resize(m, self.size[::-1], interpolation=cv2.INTER_LINEAR) > 0 for m in masks])
        return self.torch.from_numpy(small.astype(np.float32)).cuda()[:, None]

    def __call__(self, images, masks=None):
        torch, resize = self.torch, self.torch.nn.functional.interpolate
        h, w = images[0].shape[:2]
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
            y = self.model(resize(x, self.size, mode="bilinear", antialias=True), self._shrink(masks) if masks else self.mask.expand(len(images), -1, -1, -1))
            y = resize(y, (h, w), mode="bicubic").clamp(0, 1) * 255
            return list(y.round().byte().permute(0, 2, 3, 1).cpu().numpy())


def _filler(method, mask):
    if method not in ("auto", "lama", "inpaint"):
        raise ToolError("logo.method phải là auto, lama hoặc inpaint.")
    if method != "inpaint":
        import torch

        if torch.cuda.is_available():
            return _Lama(mask)
        if method == "lama":
            raise ToolError("logo.method=lama cần GPU NVIDIA.")
        log("Không có GPU: vá logo bằng nội suy viền, có thể thấy vệt nhòe.", "Cảnh báo")
    return lambda images, masks=None: [cv2.inpaint(im, m, 4, cv2.INPAINT_TELEA) for im, m in zip(images, masks or [mask] * len(images))]


def _drain(stream, keep):
    """Đọc hết stderr ở luồng riêng để ffmpeg không bị kẹt khi in nhiều."""
    worker = threading.Thread(target=lambda: keep.append(stream.read()), daemon=True)
    worker.start()
    return worker


def _clusters(mask):
    """Tách mặt nạ thành từng logo; logo ở xa nhau được vá riêng để giữ độ nét và tốc độ."""
    reach = max(16, mask.shape[0] // 12) | 1
    n, labels = cv2.connectedComponents(cv2.dilate(mask, np.ones((reach, reach), np.uint8)))
    return [np.where(labels == i, mask, 0).astype(np.uint8) for i in range(1, n)]


def _patcher(mask, method):
    """Trả về hàm vá tại chỗ một logo trên lô khung YUV420p."""
    height, width = mask.shape
    ys, xs = np.where(mask > 0)
    # Vùng làm việc: logo + khung cảnh xung quanh để model hiểu nền; tọa độ chẵn vì màu lấy mẫu 2x2.
    pad = max(32, int(min(np.ptp(xs), np.ptp(ys)) * .5))
    x0, y0 = max(0, int(xs.min()) - pad) // 2 * 2, max(0, int(ys.min()) - pad) // 2 * 2
    x1, y1 = min(width, (int(xs.max()) + pad) // 2 * 2), min(height, (int(ys.max()) + pad) // 2 * 2)
    roi_mask = mask[y0:y1, x0:x1]
    fill = _filler(method, roi_mask)
    blend = cv2.GaussianBlur(cv2.dilate(roi_mask, np.ones((5, 5), np.uint8)), (0, 0), 2).astype(np.float32) / 255
    blend[roi_mask > 0] = 1.0
    blend_c = cv2.resize(blend, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    luma, cw = width * height, width // 2
    ch = height // 2

    def views(buf):
        y = buf[:luma].reshape(height, width)[y0:y1, x0:x1]
        u = buf[luma:luma + cw * ch].reshape(ch, cw)[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        v = buf[luma + cw * ch:].reshape(ch, cw)[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        return y, u, v

    # Phim hoạt hình lặp khung và có nhiều cảnh tĩnh: nền quanh logo không đổi thì dùng lại phần vá cũ,
    # nhanh hơn và không nhấp nháy.
    seen = {"key": None, "fill": None}
    near = cv2.resize((roi_mask == 0).astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) > .99

    def fill_changed(planes, images):
        keys = [cv2.resize(y, near.shape[::-1], interpolation=cv2.INTER_AREA)[near].astype(np.int16) for y, _, _ in planes]
        source, last, todo = [], seen["key"], []
        for i, key in enumerate(keys):
            if last is None or np.abs(key - last).max(initial=0) > 3:
                todo.append(i)
                last = key
            source.append(len(todo) - 1)   # -1: dùng phần vá cuối của lô trước
        fresh = fill([images[i] for i in todo]) if todo else []
        out = [fresh[k] if k >= 0 else seen["fill"] for k in source]
        seen["key"], seen["fill"] = last, out[-1]
        return out

    def patch(frames, first=0):
        planes = [views(f) for f in frames]
        images = [cv2.cvtColor(np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)]).reshape(-1, y.shape[1]),
                               cv2.COLOR_YUV2RGB_I420) for y, u, v in planes]
        for (y, u, v), image in zip(planes, fill_changed(planes, images)):
            flat = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2YUV_I420).reshape(-1)
            ny = flat[:y.size].reshape(y.shape)
            nu = flat[y.size:y.size + u.size].reshape(u.shape)
            nv = flat[y.size + u.size:].reshape(v.shape)
            for old, new, k in ((y, ny, blend), (u, nu, blend_c), (v, nv, blend_c)):
                old[:] = np.round(old * (1 - k) + new * k).astype(np.uint8)

    return patch


def _moving_patcher(samples, width, height, fps, method):
    """Hàm vá một dòng chữ di chuyển: cửa sổ cỡ cố định chạy theo chữ."""
    a = np.array(samples)[:, 1:] * [width, height, width, height]
    pad = max(4, height // 120)
    bw, bh = int((a[:, 2] - a[:, 0]).max()) + 2 * pad, int((a[:, 3] - a[:, 1]).max()) + 2 * pad
    w, h = min(width, (bw + 48) // 2 * 2 + 2), min(height, (bh * 3) // 2 * 2 + 2)
    probe = np.zeros((h, w), np.uint8)
    fill = _filler(method, probe)
    luma = width * height
    chroma = luma // 4

    def patch(frames, first=0):
        jobs = []
        for i, buf in enumerate(frames):
            for box in textmark.boxes_at(samples, (first + i) / fps):
                x0, y0 = max(0, int(box[0] * width) - pad), max(0, int(box[1] * height) - pad)
                x1, y1 = min(width, int(box[2] * width) + pad + 1), min(height, int(box[3] * height) + pad + 1)
                left = min(max(0, (x0 + x1 - w) // 2), width - w) // 2 * 2
                top = min(max(0, (y0 + y1 - h) // 2), height - h) // 2 * 2
                y = buf[:luma].reshape(height, width)[top:top + h, left:left + w]
                mask, inside = np.zeros((h, w), np.uint8), np.s_[max(0, y0 - top):y1 - top, max(0, x0 - left):x1 - left]
                if y[inside].size:
                    mask[inside] = _glyphs(np.ascontiguousarray(y[inside]), y1 - y0)
                u, v = (buf[luma + k * chroma:luma + (k + 1) * chroma].reshape(height // 2, width // 2)
                        [top // 2:(top + h) // 2, left // 2:(left + w) // 2] for k in (0, 1))
                image = cv2.cvtColor(np.concatenate([p.reshape(-1) for p in (y, u, v)]).reshape(-1, w), cv2.COLOR_YUV2RGB_I420)
                jobs.append(((y, u, v), image, mask))
        if not jobs:
            return
        for (planes, _, mask), image in zip(jobs, fill([j[1] for j in jobs], [j[2] for j in jobs])):
            flat = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2YUV_I420).reshape(-1)
            soft = np.maximum(cv2.GaussianBlur(mask, (0, 0), 2), mask).astype(np.float32) / 255
            soft_c, at = cv2.resize(soft, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), 0
            for plane, k in zip(planes, (soft, soft_c, soft_c)):
                new = flat[at:at + plane.size].reshape(plane.shape)
                at += plane.size
                plane[:] = np.round(plane * (1 - k) + new * k).astype(np.uint8)

    return patch


def remove_frames(in_path: str, out_path: str, mask_png: str, cfg: dict, tracks=()) -> None:
    width, height, rate, _, stream = _probe(in_path)
    mask = cv2.imdecode(np.fromfile(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (height, width):
        raise ToolError("Mask không đọc được hoặc kích thước không khớp video.")
    if not mask.any() and not tracks:
        raise ToolError("Mask rỗng, không có vùng logo để xóa.")
    if width % 2 or height % 2:
        raise ToolError(f"Video có kích thước lẻ {width}x{height}, không mã hóa được yuv420p.")
    method, luma, (a, b) = cfg.get("method", "auto"), width * height, map(int, rate.split("/"))
    patchers = [_patcher(m, method) for m in _clusters(mask)]
    patchers += [_moving_patcher(t["samples"], width, height, a / b, method) for t in tracks]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".partial.mp4"
    color = []
    for key, flag in (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"),
                      ("color_transfer", "-color_trc"), ("color_range", "-color_range")):
        if stream.get(key) not in (None, "unknown", "reserved"):
            color += [flag, stream[key]]
    # fps cố định: video webm/điện thoại có nhịp khung không đều vẫn khớp thời lượng.
    decoder = subprocess.Popen(["ffmpeg", "-v", "error", "-i", in_path, "-map", "0:v:0", "-vf", f"fps={rate}", "-f",
                                "rawvideo", "-pix_fmt", "yuv420p", "-"], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    encoder = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                                f"{width}x{height}", "-r", rate, "-i", "-", "-an", *media.h264(16, "veryfast"),
                                *color, tmp], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = []
    drains = [_drain(decoder.stderr, errors), _drain(encoder.stderr, errors)]
    reader = io.BufferedReader(decoder.stdout, luma * 3)
    try:
        size, done, started = luma * 3 // 2, 0, time.time()
        while True:
            frames = []
            while len(frames) < BATCH:
                raw = reader.read(size)
                if len(raw) != size:
                    break
                frames.append(np.frombuffer(raw, np.uint8).copy())
            if not frames:
                break
            for patch in patchers:
                patch(frames, done)
            try:
                for frame in frames:
                    encoder.stdin.write(frame)
            except OSError as exc:   # bộ mã hóa đã thoát: báo lý do của ffmpeg thay vì lỗi ống dẫn
                encoder.wait()
                drains[1].join()
                raise ToolError(f"FFmpeg dừng mã hóa ở khung {done} (mã {encoder.returncode}): "
                                + b" ".join(errors).decode("utf-8", "replace")[-800:]) from exc
            done += len(frames)
            if done % (BATCH * 125) == 0:
                log(f"{done} khung, {done / (time.time() - started):.0f} khung/giây", "Logo")
        encoder.stdin.close()
        codes = decoder.wait(), encoder.wait()
        for worker in drains:
            worker.join()
        if any(codes) or not done:
            raise ToolError("FFmpeg lỗi khi xóa logo: " + b" ".join(errors).decode("utf-8", "replace")[-800:])
        os.replace(tmp, out_path)
    except BaseException:
        decoder.kill()
        encoder.kill()
        encoder.wait()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def residual(video_path: str, result: dict, cfg: dict) -> float:
    mask = result["mask"]
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return 0.0
    cap = cv2.VideoCapture(video_path)
    samples = max(3, min(12, int(cfg.get("samples", 80))))
    scores = []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not count:
        count = _probe(video_path)[3]
    for idx in np.linspace(0, max(0, count-1), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, frame = cap.read()
        if not ok: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        patch = gray[ys.min():ys.max()+1, xs.min():xs.max()+1]
        local_mask = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
        edge = cv2.Canny(patch, 65, 155)
        scores.append(edge[local_mask > 0] > 0)
    cap.release()
    if not scores:
        return 0.0
    return float(np.mean(np.mean(np.stack(scores), axis=0) > .5))
