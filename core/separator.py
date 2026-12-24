"""Tách giọng nói khỏi nhạc nền bằng HTDemucs."""
import numpy as np

from core.media import read_audio, write_wav
from core.utils import log

BLOCK_SEC, CONTEXT_SEC = 120, 4


def separate(video: str, vocals_wav: str, background_wav: str) -> None:
    """Xử lý từng khối 2 phút (có đệm hai đầu) để phim dài không hết RAM."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs")
    model.eval()
    sr, idx = model.samplerate, model.sources.index("vocals")
    mix = read_audio(video, sr, 2)
    vocals = np.zeros_like(mix)
    block, context = BLOCK_SEC * sr, CONTEXT_SEC * sr
    for start in range(0, len(mix), block):
        end = min(len(mix), start + block)
        a, b = max(0, start - context), min(len(mix), end + context)
        wav = torch.from_numpy(mix[a:b].T.copy())
        mean, std = wav.mean(), wav.std() + 1e-8
        with torch.no_grad():
            out = apply_model(model, ((wav - mean) / std)[None], device=device, shifts=0, split=True, overlap=0.25)
        voice = (out[0, idx] * std + mean).cpu().numpy().T
        vocals[start:end] = voice[start - a:end - a]
        log(f"{end / sr:.0f}/{len(mix) / sr:.0f}s ({device})", "Tách nhạc")
    write_wav(vocals_wav, vocals, sr)
    write_wav(background_wav, mix - vocals, sr)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
