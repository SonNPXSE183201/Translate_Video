"""Phát hiện và xóa logo tĩnh khỏi video.

Dò: logo là phần cạnh nét đứng yên trong khi cảnh phía sau thay đổi.
Xóa: chỉ vá các điểm ảnh trong mặt nạ, vùng còn lại giữ nguyên giá trị YUV đã giải mã.
  - lama: model vá ảnh LaMa (Apache-2.0) chạy cục bộ trên GPU, tự vẽ tiếp nền;
  - inpaint: nội suy từ viền (OpenCV), nhanh trên CPU nhưng để lại vệt nhòe.
"""
import io
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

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
            result.append({"x": x0, "y": y0, "w": x1-x0, "h": y1-y0, "score": 1.0})
    return result, mask


def detect(video_path: str, cfg: dict) -> dict:
    width, height, _, count, _ = _probe(video_path)
    if cfg.get("regions"):
        regions, mask = _manual(cfg["regions"], width, height)
        return {"width": width, "height": height, "regions": regions, "mask": mask}
    scale = min(1.0, float(cfg.get("max_height", 720)) / height)
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    n = max(8, min(int(cfg.get("samples", 80)), count or 80))
    indices = np.linspace(0, max(0, count - 1), n).astype(int) if count else np.linspace(0, 100, n).astype(int)
    frames = []
    cap = cv2.VideoCapture(video_path)
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            if (sw, sh) != (width, height):
                frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    mask_small = np.zeros((sh, sw), np.uint8)
    if len(frames) < 5:
        return {"width": width, "height": height, "regions": [], "mask": np.zeros((height, width), np.uint8)}
    arr = np.stack(frames).astype(np.float32)
    # Cạnh logo giữ nguyên tọa độ; cạnh nền chuyển động thường không.
    edges = np.stack([cv2.Canny(a.astype(np.uint8), 65, 155) > 0 for a in arr])
    persist = edges.mean(axis=0)
    variability = np.std(arr, axis=0)
    # Chỉ xét phần rìa; loại dải letterbox có nền tối phẳng.
    border = max(8, int(min(sw, sh) * .18))
    allowed = np.zeros((sh, sw), bool)
    mode = cfg.get("search", "corners")
    if mode == "full":
        allowed[:] = True
        allowed[int(sh*.72):, int(sw*.12):int(sw*.88)] = False
    else:
        corner_w, corner_h = int(sw * .24), int(sh * .24)
        allowed[:corner_h, :corner_w] = True
        allowed[:corner_h, -corner_w:] = True
        allowed[-corner_h:, :corner_w] = True
        allowed[-corner_h:, -corner_w:] = True
    allowed[:max(4, int(sh*.025)), :] = False
    persistent = ((persist >= .78) & allowed).astype(np.uint8) * 255
    persistent = cv2.morphologyEx(persistent, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    count_cc, labels, stats, centers = cv2.connectedComponentsWithStats(persistent, 8)
    candidates = []
    for i in range(1, count_cc):
        x, y, w, h, area = map(int, stats[i])
        if area < 5 or w < 2 or h < 2 or w > sw*.30 or h > sh*.18:
            continue
        # Không chấp nhận vùng chỉ có cạnh mà nền không thay đổi: shot tĩnh.
        # Kiểm tra nền bao quanh, vì phần logo đục có thể tự nó gần như bất biến.
        xa, ya, xb, yb = max(0, x-5), max(0, y-5), min(sw, x+w+5), min(sh, y+h+5)
        ring = variability[ya:yb, xa:xb].copy()
        ring[y-ya:y-ya+h, x-xa:x-xa+w] = 0
        if float(np.mean(ring)) < 7.0:
            continue
        if mode != "full" and not ((x < border*2 or x+w > sw-border*2) and (y < border or y+h > sh-border)):
            continue
        candidates.append((x, y, w, h, float(np.mean(persist[y:y+h, x:x+w][labels[y:y+h, x:x+w] == i]))))
    regions = []
    grow = max(1, round(float(cfg.get("dilate", 3)) * height / 1080 * scale))
    for x, y, w, h, score in candidates:
        # Mặt nạ ôm theo hình logo: nối các cạnh, lấp kín bên trong, nới thêm để phủ viền mờ và bóng.
        pad = max(grow, round(min(w, h) * .10))
        x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(sw, x+w+pad), min(sh, y+h+pad)
        shape = np.zeros((sh + 2, sw + 2), np.uint8)
        shape[y+1:y+h+1, x+1:x+w+1] = (labels[y:y+h, x:x+w] == i) * 255
        link = max(3, round(min(w, h) * .12)) | 1
        shape = cv2.morphologyEx(shape, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (link, link)))
        outline, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        shape = cv2.drawContours(shape, outline, -1, 255, -1)
        soft = 2 * max(grow, round(sh * .007)) + 1
        shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (soft, soft)))
        mask_small |= shape[1:-1, 1:-1]
        X0, Y0, X1, Y1 = round(x0/scale), round(y0/scale), round(x1/scale), round(y1/scale)
        regions.append({"x": X0, "y": Y0, "w": X1-X0, "h": Y1-Y0, "score": round(score, 3)})
    full_mask = ((cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_LINEAR) > 64) * 255).astype(np.uint8)
    if regions:
        log(f"Đã phát hiện {len(regions)} vùng logo.", "Logo")
    else:
        log("Không tìm thấy logo tĩnh.", "Logo")
    return {"width": width, "height": height, "regions": regions, "mask": full_mask}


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


class _Lama:
    """Vá theo lô bằng LaMa (TorchScript)."""

    def __init__(self, mask):
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.model = torch.jit.load(hf_hub_download("fashn-ai/LaMa", "big-lama.pt"), map_location="cuda").eval()
        h, w = mask.shape
        # Thu nhỏ vùng lớn để đủ nhanh; LaMa cần cạnh chia hết cho 8.
        scale = min(1.0, 512 / max(h, w))
        self.size = (max(8, round(h * scale / 8) * 8), max(8, round(w * scale / 8) * 8))
        small = cv2.resize(mask, self.size[::-1], interpolation=cv2.INTER_LINEAR) > 0
        self.mask = torch.from_numpy(small.astype(np.float32)).cuda()[None, None]

    def __call__(self, images):
        torch, resize = self.torch, self.torch.nn.functional.interpolate
        h, w = images[0].shape[:2]
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
            y = self.model(resize(x, self.size, mode="bilinear", antialias=True), self.mask.expand(len(images), -1, -1, -1))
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
    return lambda images: [cv2.inpaint(im, mask, 4, cv2.INPAINT_TELEA) for im in images]


def _drain(stream, keep):
    """Đọc hết stderr ở luồng riêng để ffmpeg không bị kẹt khi in nhiều."""
    worker = threading.Thread(target=lambda: keep.append(stream.read()), daemon=True)
    worker.start()
    return worker


def remove_frames(in_path: str, out_path: str, mask_png: str, cfg: dict) -> None:
    width, height, rate, _, stream = _probe(in_path)
    mask = cv2.imdecode(np.fromfile(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (height, width):
        raise ToolError("Mask không đọc được hoặc kích thước không khớp video.")
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ToolError("Mask rỗng, không có vùng logo để xóa.")
    if width % 2 or height % 2:
        raise ToolError(f"Video có kích thước lẻ {width}x{height}, không mã hóa được yuv420p.")
    # Vùng làm việc: logo + khung cảnh xung quanh để model hiểu nền; tọa độ chẵn vì màu lấy mẫu 2x2.
    pad = max(32, int(max(np.ptp(xs), np.ptp(ys)) * .5))
    x0, y0 = max(0, int(xs.min()) - pad) // 2 * 2, max(0, int(ys.min()) - pad) // 2 * 2
    x1, y1 = min(width, (int(xs.max()) + pad) // 2 * 2), min(height, (int(ys.max()) + pad) // 2 * 2)
    roi_mask = mask[y0:y1, x0:x1]
    fill = _filler(cfg.get("method", "auto"), roi_mask)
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

    def patch(frames):
        planes = [views(f) for f in frames]
        images = [cv2.cvtColor(np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)]).reshape(-1, y.shape[1]),
                               cv2.COLOR_YUV2RGB_I420) for y, u, v in planes]
        for (y, u, v), image in zip(planes, fill(images)):
            flat = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2YUV_I420).reshape(-1)
            ny = flat[:y.size].reshape(y.shape)
            nu = flat[y.size:y.size + u.size].reshape(u.shape)
            nv = flat[y.size + u.size:].reshape(v.shape)
            for old, new, k in ((y, ny, blend), (u, nu, blend_c), (v, nv, blend_c)):
                old[:] = np.round(old * (1 - k) + new * k).astype(np.uint8)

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
                                f"{width}x{height}", "-r", rate, "-i", "-", "-an", "-c:v", "libx264", "-crf", "16",
                                "-preset", "veryfast", *color, tmp], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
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
            patch(frames)
            for frame in frames:
                encoder.stdin.write(frame)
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
