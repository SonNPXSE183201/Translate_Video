"""Cho CTranslate2 và llama.cpp thấy thư viện CUDA cài bằng pip (Windows lẫn Colab)."""
import ctypes
import glob
import os
import sys
import sysconfig

_done = False


def prepare() -> None:
    global _done
    if _done:
        return
    _done = True
    site = sysconfig.get_paths()["purelib"]
    if sys.platform == "win32":
        folders = glob.glob(os.path.join(site, "nvidia", "*", "bin")) + [os.path.join(site, "torch", "lib")]
        for folder in filter(os.path.isdir, folders):
            os.add_dll_directory(folder)
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]
        return
    # Linux: nạp sẵn theo thứ tự phụ thuộc, nạp được cái nào hay cái đó (máy không GPU thì bỏ qua).
    for pattern in ("cuda_runtime/lib/libcudart.so.12", "cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12",
                    "cudnn/lib/libcudnn.so.9", "cudnn/lib/libcudnn_*.so.9"):
        for lib in glob.glob(os.path.join(site, "nvidia", pattern)):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def free_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.mem_get_info()[0] / 1e9
