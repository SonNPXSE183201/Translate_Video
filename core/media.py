"""Đọc/ghi âm thanh và hỏi thông tin video qua ffmpeg."""
import functools
import json
import os
import subprocess
from typing import Any, Dict

import numpy as np

from core.utils import ToolError, run

SR = 48_000


def probe(path: str) -> Dict[str, Any]:
    data = json.loads(run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path]))
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if video is None:
        raise ToolError(f"File không có hình: {path}")
    num, den = (int(v) for v in video["avg_frame_rate"].split("/"))
    return {"duration": float(data["format"]["duration"]), "width": int(video["width"]), "height": int(video["height"]),
            "fps": num / den if den else 25.0, "has_audio": audio is not None}


def read_audio(path: str, sr: int, channels: int) -> np.ndarray:
    """-> float32 (mẫu, kênh)."""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ar", str(sr), "-ac",
                           str(channels), "-"], stdin=subprocess.DEVNULL, capture_output=True)
    if proc.returncode != 0:
        raise ToolError(f"Đọc âm thanh lỗi: {proc.stderr.decode('utf-8', 'replace')[-800:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, channels)


def write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    import soundfile

    tmp = path + ".tmp.wav"
    soundfile.write(tmp, np.clip(samples, -1.0, 1.0), sr, subtype="PCM_16")
    os.replace(tmp, path)


@functools.lru_cache(maxsize=None)
def has_nvenc() -> bool:
    """Thử mã hóa thật vài khung: ffmpeg có thể liệt kê h264_nvenc mà driver/GPU không dùng được."""
    return subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x240:d=0.2", "-c:v", "h264_nvenc",
                           "-f", "null", "-"], stdin=subprocess.DEVNULL, capture_output=True).returncode == 0


def h264(crf: int, preset: str) -> list[str]:
    """Tham số mã hóa hình: GPU (NVENC) nếu dùng được, không thì libx264."""
    if has_nvenc():
        return ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-spatial-aq", "1"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
