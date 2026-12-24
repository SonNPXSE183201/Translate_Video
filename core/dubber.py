"""Xếp giọng đọc vào đúng thời điểm và trộn thành track tiếng cuối cùng."""
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import numpy as np

from core.media import SR, read_audio, write_wav
from core.utils import run

GAP = 0.08


def schedule(lines: List[Dict[str, Any]], lengths: List[float], total: float, max_speed: float) -> List[Dict[str, float]]:
    """Mỗi câu -> {start, speed, length}. Câu dài thì đọc nhanh dần tới max_speed, vẫn dài thì đẩy câu sau lùi lại;
    khoảng trống sau đó tự kéo tiếng về khớp hình. Câu không bao giờ chồng nhau và không vượt cuối video."""
    plan: List[Dict[str, float]] = []
    cursor = 0.0
    for i, (line, length) in enumerate(zip(lines, lengths)):
        start = max(line["start"], cursor)
        until = lines[i + 1]["start"] if i + 1 < len(lines) else total
        room = max(until - start - GAP, 0.2)
        speed = min(max(length / room, 1.0), max_speed)
        plan.append({"start": start, "speed": speed, "length": length / speed})
        cursor = start + length / speed + GAP
    # Dồn ngược từ cuối nếu câu chót tràn khỏi video.
    limit = total
    for item in reversed(plan):
        item["start"] = max(0.0, min(item["start"], limit - item["length"]))
        limit = item["start"]
    return plan


def _speed_up(samples: np.ndarray, speed: float) -> np.ndarray:
    if speed < 1.02:
        return samples
    with tempfile.TemporaryDirectory() as folder:
        src, dst = os.path.join(folder, "a.wav"), os.path.join(folder, "b.wav")
        write_wav(src, samples, SR)
        run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", f"atempo={speed:.4f}", dst])
        return read_audio(dst, SR, 1)[:, 0]


def build_voice(clips: List[np.ndarray], plan: List[Dict[str, float]], total: float) -> np.ndarray:
    with ThreadPoolExecutor(4) as pool:
        fitted = list(pool.map(_speed_up, clips, [p["speed"] for p in plan]))
    track = np.zeros(int(round(total * SR)), dtype=np.float32)
    for clip, item in zip(fitted, plan):
        at = int(item["start"] * SR)
        part = clip[:max(0, track.size - at)]
        track[at:at + part.size] += part
    return track


def mix(voice_wav: str, out_wav: str, total: float, cfg: Dict[str, Any], background_wav: str) -> None:
    mode = cfg["background"]
    norm = f"loudnorm=I={cfg['lufs']}:TP=-1.5:LRA=11,aresample={SR},apad,atrim=0:{total:.3f}"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", voice_wav]
    if mode == "remove":
        graph = f"[0:a]aformat=channel_layouts=stereo,{norm}[out]"
    else:
        cmd += ["-i", background_wav] if mode == "keep" else ["-stream_loop", "-1", "-i", cfg["bgm_file"]]
        # Nền được đưa về độ to cố định so với giọng rồi tự nhỏ thêm khi có lời.
        graph = (f"[0:a]aformat=channel_layouts=stereo,asplit[v][key];"
                 f"[1:a]aformat=channel_layouts=stereo:sample_rates={SR},atrim=0:{total:.3f},"
                 f"loudnorm=I={-20 + float(cfg['background_db'])}:TP=-3,aresample={SR}[bg];"
                 f"[bg][key]sidechaincompress=threshold=0.03:ratio=4:attack=20:release=400[duck];"
                 f"[v][duck]amix=inputs=2:duration=first:normalize=0,{norm}[out]")
    tmp = out_wav + ".tmp.wav"
    run(cmd + ["-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_s16le", tmp])
    os.replace(tmp, out_wav)
