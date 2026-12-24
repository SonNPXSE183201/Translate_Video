"""Giọng đọc tiếng Việt VieNeu-TTS v3 Turbo (cùng model đang dùng ở Audio Studio)."""
import os
import time
from typing import Any, Dict, List

import numpy as np

from core.media import SR, read_audio, write_wav
from core.utils import ToolError, fingerprint, log

SILENCE = 0.008


def trim(samples: np.ndarray, pad: float = 0.04) -> np.ndarray:
    """Cắt khoảng lặng đầu/cuối, chừa 40 ms."""
    loud = np.flatnonzero(np.abs(samples) > SILENCE)
    if not loud.size:
        return samples[:0]
    edge = int(pad * SR)
    return samples[max(0, loud[0] - edge):loud[-1] + edge]


def level(samples: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """Đưa mọi câu về cùng độ to."""
    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-9
    gain = min(10 ** (target_db / 20) / rms, 0.95 / (float(np.max(np.abs(samples))) + 1e-9))
    return samples * gain


def synthesize(texts: List[str], folder: str, cfg: Dict[str, Any]) -> List[np.ndarray]:
    """Mỗi câu một file wav, đặt tên theo nội dung + giọng: chạy lại chỉ đọc câu mới."""
    os.makedirs(folder, exist_ok=True)
    paths = [os.path.join(folder, fingerprint(text, cfg["voice"]) + ".wav") for text in texts]
    todo = {p: t for p, t in zip(paths, texts) if not os.path.isfile(p)}
    if todo:
        from vieneu import Vieneu

        tts = Vieneu(mode="v3turbo", backend=cfg["backend"])
        try:
            voice = tts.resolve_voice_name(cfg["voice"])
            if not voice:
                names = ", ".join(str(v[1]) for v in tts.list_preset_voices())
                raise ToolError(f"Không có giọng '{cfg['voice']}'. Có: {names}")
            log(f"Đọc {len(todo)} câu, giọng {voice}, backend {tts.backend}", "Lồng tiếng")
            started = time.time()
            for i, (path, text) in enumerate(todo.items(), 1):
                for _ in range(3):   # model sinh ngẫu nhiên, đôi khi ra câu rỗng
                    wav = trim(np.asarray(tts.infer(text, voice=voice), dtype=np.float32).reshape(-1))
                    if wav.size > 0.15 * SR:
                        break
                else:
                    raise ToolError(f"Không đọc được câu: {text}")
                write_wav(path, level(wav), SR)
                if i % 10 == 0 or i == len(todo):
                    log(f"{i}/{len(todo)} câu, {time.time() - started:.0f}s", "Lồng tiếng")
        finally:
            tts.close()
    return [read_audio(p, SR, 1)[:, 0] for p in paths]
