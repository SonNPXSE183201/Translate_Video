"""Nhận dạng lời thoại tiếng Trung bằng faster-whisper (Whisper large-v3)."""
import gc
import re
from typing import Any, Dict, List, Tuple

import numpy as np

from core import cuda
from core.media import read_audio
from core.utils import ToolError, log

ENDERS, COMMAS = "。！？!?…；;", "，,、：:"
MAX_CHARS, MAX_SEC, MAX_GAP = 32, 7.0, 0.7


def simplified(text: str) -> str:
    """Whisper trộn phồn/giản thể tùy câu: đưa hết về giản thể để tên không bị viết hai kiểu."""
    from opencc import OpenCC

    return OpenCC("t2s").convert(text)


def _cut_point(words: List[Dict[str, Any]]) -> int:
    """Chỗ ngắt tốt nhất trong câu quá dài: khoảng ngừng lớn nhất, gần giữa câu, không cắt đôi một từ."""
    import jieba

    jieba.setLogLevel("ERROR")
    text = "".join(w["word"].strip() for w in words)
    edges, at = set(), 0
    for token in jieba.cut(text):
        at += len(token)
        edges.add(at)
    best, best_score, pos, middle = 0, -9.0, 0, len(text) / 2
    for i in range(1, len(words)):
        pos += len(words[i - 1]["word"].strip())
        score = (words[i]["start"] - words[i - 1]["end"]) * 3 - abs(pos - middle) / len(text)
        score += 0.6 * (pos in edges) + 0.6 * (words[i - 1]["word"].strip()[-1:] in COMMAS)
        if score > best_score:
            best, best_score = i, score
    return best


def split_words(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Gom các từ (có mốc thời gian) thành câu thoại: ngắt ở dấu câu, chỗ ngừng, cuối đoạn Whisper;
    câu còn quá dài thì chia đôi ở chỗ hợp lý nhất."""
    lines: List[Dict[str, Any]] = []

    def emit(part: List[Dict[str, Any]]) -> None:
        text = "".join(w["word"] for w in part).strip().strip(COMMAS)
        if len(part) > 1 and (len(text) > MAX_CHARS or part[-1]["end"] - part[0]["start"] > MAX_SEC):
            cut = _cut_point(part)
            emit(part[:cut])
            emit(part[cut:])
        elif re.search(r"[\u3400-\u9fff]", text):   # câu không có chữ Hán: tiếng nước khác hoặc tiếng ồn
            lines.append({"start": round(part[0]["start"], 3), "end": round(part[-1]["end"], 3), "zh": text})

    cur: List[Dict[str, Any]] = []
    for word in words:
        if cur and word["start"] - cur[-1]["end"] > MAX_GAP:
            emit(cur)
            cur = []
        cur.append(word)
        size, tail = sum(len(w["word"].strip()) for w in cur), word["word"].strip()[-1:]
        if tail and (tail in ENDERS or (tail in COMMAS and size >= MAX_CHARS // 2) or (word.get("last") and size >= 2)):
            emit(cur)
            cur = []
    if cur:
        emit(cur)
    return lines


# Các câu Whisper học thuộc từ phụ đề YouTube, hay tự "nghe" ra khi chỉ có nhạc.
PHANTOM = re.compile(r"请不吝点赞|明镜与点点|明鏡與點點|字幕志愿者|字幕志願者|字幕由.{0,12}提供|Amara\.org|中文字幕组"
                     r"|[感谢謝]{2}(观看|收看|觀看)|普通话动画的对白|使用简体中文")


def segment_words(seg: Any) -> List[Dict[str, Any]]:
    """Từ của một đoạn. Sau khoảng lặng dài, Whisper hay đặt 1-3 chữ đầu câu TRƯỚC khoảng lặng: kéo chúng về sát câu."""
    words = [{"start": w.start, "end": w.end, "word": w.word} for w in seg.words or []]
    size = 0
    for i in range(len(words) - 1):
        size += len(words[i]["word"].strip())
        if size > 3:
            break
        begin = words[i + 1]["start"]
        if begin - words[i]["end"] > MAX_GAP:
            for back, word in enumerate(reversed(words[:i + 1])):
                word["start"], word["end"] = begin - 0.2 * (back + 1), begin - 0.2 * back
            break
    if words:
        words[-1]["last"] = True
    return words


def is_noise(seg: Any) -> bool:
    """Whisper hay bịa chữ ở đoạn chỉ có nhạc: tự tin thấp, lặp vô hạn, hoặc câu quen thuộc."""
    return bool(PHANTOM.search(seg.text)) or (seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8) or seg.compression_ratio > 2.6


def louder(samples: np.ndarray) -> np.ndarray:
    """Đưa giọng nói về độ to chuẩn bằng MỘT hệ số cho cả phim: phim cũ thu quá nhỏ làm bộ dò giọng bỏ sót.
    (Nén động như dynaudnorm kéo cả tạp âm lên và làm Whisper nghe sai nhiều hơn.)"""
    level = np.sqrt((samples[:samples.size // 400 * 400].reshape(-1, 400) ** 2).mean(axis=1))
    level = level[level > 1e-4]
    return np.clip(samples * (0.12 / np.percentile(level, 95)), -1, 1).astype(np.float32) if level.size else samples


def missed_speech(speech: List[Tuple[float, float]], lines: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Các quãng có tiếng người nhưng chưa có chữ (Whisper đôi khi bỏ trọn một cửa sổ 30 giây), gom thành đoạn <= 25 giây."""
    out: List[Tuple[float, float]] = []
    for start, end in speech:
        covered = sum(max(0.0, min(end, d["end"]) - max(start, d["start"])) for d in lines)
        if end - start < 0.6 or covered > 0.3 * (end - start):
            continue
        if out and start - out[-1][1] < 1.5 and end - out[-1][0] <= 25:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def _attempts(name: str):
    import ctranslate2

    if ctranslate2.get_cuda_device_count():
        yield name, "cuda", "float16" if cuda.free_vram_gb() > 6 else "int8_float16"
        yield "large-v3-turbo", "cuda", "int8_float16"
    yield name, "cpu", "int8"


def transcribe(audio: str, cfg: Dict[str, Any], hotwords: List[str]) -> List[Dict[str, Any]]:
    cuda.prepare()
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    # Đọc bằng ffmpeg (không phụ thuộc phiên bản PyAV).
    samples = louder(read_audio(audio, 16_000, 1)[:, 0])
    vad = {"min_silence_duration_ms": int(cfg["min_silence_ms"])}
    speech = [(s["start"] / 16_000, s["end"] / 16_000) for s in get_speech_timestamps(samples, VadOptions(**vad))]
    error: Exception = ToolError("chưa chạy")
    for name, device, compute in _attempts(cfg["model"]):
        try:
            log(f"Whisper {name} trên {device} ({compute})", "Nghe")
            model = WhisperModel(name, device=device, compute_type=compute)
            common = {"language": "zh", "beam_size": 5, "word_timestamps": True, "condition_on_previous_text": False,
                      "initial_prompt": "以下是普通话动画的对白，使用简体中文和标点符号。",
                      "hotwords": " ".join(hotwords) or None}
            segments, _ = model.transcribe(samples, vad_filter=True, vad_parameters=vad, **common)
            lines = split_words([w for seg in segments if not is_noise(seg) for w in segment_words(seg)])
            extra: List[Dict[str, Any]] = []
            for start, end in missed_speech(speech, lines):
                shift = max(0.0, start - 0.3)
                again, _ = model.transcribe(samples[int(shift * 16_000):int((end + 0.3) * 16_000)], **common)
                words = [w for seg in again if not is_noise(seg) and seg.avg_logprob > -0.9 for w in segment_words(seg)]
                words = [{**w, "start": w["start"] + shift, "end": w["end"] + shift} for w in words]
                extra += split_words([w for w in words if not any(d["start"] <= (w["start"] + w["end"]) / 2 <= d["end"]
                                                                  for d in lines)])
            if extra:
                log(f"Nghe lại chỗ bị bỏ sót: thêm {len(extra)} câu", "Nghe")
            del model
            gc.collect()
            return [{**d, "zh": simplified(d["zh"])} for d in sorted(lines + extra, key=lambda d: d["start"])]
        except RuntimeError as exc:   # hết VRAM hoặc thiếu thư viện CUDA -> lùi cấu hình nhẹ hơn
            log(f"{device} không chạy được: {exc}", "Cảnh báo")
            error = exc
            model = None
            gc.collect()
    raise ToolError(f"Không nhận dạng được lời thoại: {error}")
