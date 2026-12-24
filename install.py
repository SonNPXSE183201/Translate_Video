"""Cài mọi thứ vào .venv riêng (Windows, Linux, Google Colab). Chạy lại được nhiều lần: python install.py"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TORCH = ["torch==2.14.1", "torchaudio==2.11.0"]
LLAMA = "llama-cpp-python==0.3.36"  # 0.3.37 bản Windows cần AVX-512
LLAMA_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/"


def sh(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "UV_LINK_MODE": "copy"})


def main() -> None:
    uv = shutil.which("uv")
    if not uv:
        sh(sys.executable, "-m", "pip", "install", "-q", "uv")
        uv = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
    python = os.path.join(ROOT, ".venv", *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
    if not os.path.isfile(python):
        sh(uv, "venv", "--python", "3.12", ".venv")
    gpu = shutil.which("nvidia-smi") is not None
    pip = [uv, "pip", "install", "-q", "--python", python]
    sh(*pip, *TORCH, "--index-url", f"https://download.pytorch.org/whl/{'cu126' if gpu else 'cpu'}")
    sh(*pip, "-r", "requirements.txt")
    sh(*pip, LLAMA, "--index", LLAMA_INDEX + ("cu124" if gpu else "cpu"), "--index-strategy", "unsafe-best-match",
       "--only-binary", "llama-cpp-python")
    sh(python, "studio.py", "check")


if __name__ == "__main__":
    main()
