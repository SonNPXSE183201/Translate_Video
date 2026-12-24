"""Translate Video: một lệnh từ link phim 3D tiếng Trung đến video lồng tiếng + phụ đề tiếng Việt.

    python studio.py run "<link>" [--series "Tên phim"] [--watermark "Tên kênh"] [--set mục=giá_trị]
    python studio.py check
"""
import argparse
import os
import shutil
import sys
import warnings

# Cảnh báo nội bộ của thư viện ngoài, người dùng không cần thấy.
for kind in (SyntaxWarning, FutureWarning, DeprecationWarning):
    warnings.filterwarnings("ignore", category=kind)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv  # noqa: E402

from core.config import load_config  # noqa: E402
from core.utils import BlockedError, ToolError, log  # noqa: E402


def check() -> int:
    from core import cuda

    ok = True
    for tool in ("ffmpeg", "ffprobe", "node"):
        found = shutil.which(tool)
        log(f"{tool}: {found or 'THIẾU'}", "Kiểm tra")
        ok &= bool(found)
    cuda.prepare()
    import ctranslate2
    import llama_cpp

    log(f"VRAM trống {cuda.free_vram_gb():.1f} GB, CTranslate2 thấy {ctranslate2.get_cuda_device_count()} GPU, "
        f"llama.cpp dùng GPU: {llama_cpp.llama_supports_gpu_offload()}", "Kiểm tra")
    log(f"Ổ đĩa còn {shutil.disk_usage('.').free / 1e9:.0f} GB", "Kiểm tra")
    return 0 if ok else 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Lồng tiếng + phụ đề tiếng Việt cho phim 3D tiếng Trung")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="link -> video hoàn chỉnh")
    run.add_argument("url")
    run.add_argument("--series", help="tên bộ phim (mỗi bộ một sổ tên riêng)")
    run.add_argument("--watermark", help="chữ watermark của bạn")
    run.add_argument("--set", action="append", default=[], metavar="MỤC=GIÁ_TRỊ", help="đổi một mục trong config.yaml")
    run.add_argument("--force", action="store_true", help="làm lại mọi bước")
    sub.add_parser("check", help="kiểm tra môi trường")
    args = parser.parse_args()
    try:
        if args.cmd == "check":
            return check()
        cfg = load_config(args.set)
        if args.series:
            cfg["series"] = args.series
        if args.watermark:
            cfg["watermark"].update(type="text", text=args.watermark, enabled=True)
        from core.pipeline import Pipeline

        Pipeline(cfg, args.force).run(args.url)
        return 0
    except BlockedError as exc:
        log(str(exc), "BỊ CHẶN")
        return 2
    except ToolError as exc:
        log(str(exc), "LỖI")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
