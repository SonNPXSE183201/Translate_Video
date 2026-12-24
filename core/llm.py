"""Chạy model GGUF cục bộ bằng llama.cpp (không gọi dịch vụ ngoài)."""
import json
import os
from typing import Any, Dict

from core import cuda
from core.utils import ToolError, log

CONTEXT = 4096


def _gpu_layers(setting: Any, path: str, total_layers: int) -> int:
    """Số tầng vừa VRAM trống, chừa 1 GB cho ngữ cảnh và màn hình."""
    if setting != "auto":
        return int(setting)
    free = cuda.free_vram_gb() - 1.0
    size = os.path.getsize(path) / 1e9
    if free <= 0:
        return 0
    return -1 if free >= size * 1.05 else int(total_layers * free / size)


class LocalLLM:
    def __init__(self, repo: str, file: str, gpu_layers: Any = "auto"):
        cuda.prepare()
        import llama_cpp
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, file)
        layers = _gpu_layers(gpu_layers, path, 32) if llama_cpp.llama_supports_gpu_offload() else 0
        while True:
            try:
                log(f"Nạp {file} ({'toàn bộ' if layers < 0 else layers} tầng trên GPU)", "AI")
                self.llm = llama_cpp.Llama(path, n_ctx=CONTEXT, n_gpu_layers=layers, seed=7, verbose=False)
                return
            except ValueError as exc:   # llama.cpp báo hết VRAM bằng ValueError
                if layers == 0:
                    raise ToolError(f"Không nạp được model {file}: {exc}") from exc
                layers = 0 if layers < 0 else layers // 2

    def chat(self, prompt: str, schema: Dict[str, Any] = None, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        fmt = {"type": "json_object", "schema": schema} if schema else None
        out = self.llm.create_chat_completion([{"role": "user", "content": prompt}], response_format=fmt,
                                              max_tokens=max_tokens, temperature=temperature, top_p=0.6, top_k=20,
                                              repeat_penalty=1.05)
        return (out["choices"][0]["message"]["content"] or "").strip()

    def chat_json(self, prompt: str, schema: Dict[str, Any], max_tokens: int = 1024) -> Any:
        """None nếu model trả JSON dở dang (hết max_tokens)."""
        try:
            return json.loads(self.chat(prompt, schema, max_tokens))
        except json.JSONDecodeError:
            return None

    def close(self) -> None:
        self.llm.close()
