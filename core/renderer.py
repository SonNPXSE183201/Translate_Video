"""Ghép hình đã xóa logo + tiếng Việt + phụ đề + watermark của người dùng thành file cuối."""
import os
import shutil
from typing import Any, Dict

from core import subtitle
from core.utils import ROOT, run


def video_filter(info: Dict[str, Any], hard: Dict[str, Any], wm: Dict[str, Any]) -> str:
    h = info["height"]
    steps, last = [], "0:v"
    if hard["spans"]:
        # Chỉ làm mờ đúng ô chữ, đúng lúc có chữ; cover.ass vẽ mặt nạ viền mềm
        # (lut kéo trắng 235 lên 255, nếu không chữ gốc còn lọt qua mờ mờ).
        y, band = subtitle.cover_band(hard, h)
        steps.append(f"[{last}]split[base][tmp];[tmp]crop=iw:{band}:0:{y},gblur=sigma={h * 0.03:.1f}:steps=2,"
                     f"lutyuv=y=val*0.75[soft];color=black:s={info['width']}x{band}:r={info['fps']:.5f}:"
                     f"d={info['duration'] + 1:.2f},ass=cover.ass,format=gray,"
                     f"lut=c0='clip((val-32)*255/190,0,255)'[mask];"
                     f"[soft][mask]alphamerge[patch];[base][patch]overlay=0:{y}:shortest=0:eof_action=pass[cov]")
        last = "cov"
    if wm["enabled"] and wm["type"] == "image":
        m = int(h * float(wm["margin"]))
        x = {"left": f"{m}", "right": f"W-w-{m}", "center": "(W-w)/2"}[wm["position"].split("-")[-1]]
        y = {"top": f"{m}", "bottom": f"H-h-{m}", "center": "(H-h)/2"}[wm["position"].split("-")[0]]
        width = max(2, int(info["width"] * float(wm["size"])))
        steps.append(f"[2:v]scale={width}:-1,format=rgba,colorchannelmixer=aa={float(wm['opacity'])}[mark];"
                     f"[{last}][mark]overlay={x}:{y}[wm]")
        last = "wm"
    steps.append(f"[{last}]ass=final.ass:fontsdir=fonts,format=yuv420p[out]")
    return ";".join(steps)


def render(video: str, audio: str, ass_path: str, out_path: str, info: Dict[str, Any], cfg: Dict[str, Any],
           hard: Dict[str, Any]) -> None:
    # Bộ lọc ass không chịu dấu ':' và chữ có dấu trong đường dẫn: chạy ngay trong thư mục làm việc, dùng tên ngắn.
    folder = os.path.dirname(os.path.abspath(ass_path))
    shutil.copytree(os.path.join(ROOT, "assets", "fonts"), os.path.join(folder, "fonts"), dirs_exist_ok=True)
    wm = cfg["watermark"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", os.path.abspath(video), "-i", os.path.abspath(audio)]
    if wm["enabled"] and wm["type"] == "image":
        cmd += ["-i", os.path.abspath(wm["image"])]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp.mp4"
    run(cmd + ["-filter_complex", video_filter(info, hard, wm), "-map", "[out]", "-map", "1:a",
               "-c:v", "libx264", "-preset", cfg["video"]["preset"], "-crf", str(cfg["video"]["crf"]),
               "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", "language=vie", "-movflags", "+faststart", tmp],
        cwd=folder)
    os.replace(tmp, out_path)
