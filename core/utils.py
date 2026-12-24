"""Tiện ích dùng chung: log, chạy lệnh, ghi file an toàn, dấu vân cho cache."""
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ToolError(RuntimeError):
    """Lỗi có thông báo dành cho người dùng."""


class BlockedError(ToolError):
    """Rào cản không tự vượt qua được: cần đăng nhập, DRM, video riêng tư/đã xóa."""


def log(message: str, tag: str = "Tool") -> None:
    line = f"[{tag}] {message}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((line + "\n").encode("utf-8", "replace"))
        sys.stdout.flush()


def run(cmd: List[str], cwd: Optional[str] = None) -> str:
    """Chạy lệnh, trả stdout; lỗi thì ném ToolError kèm phần cuối stderr."""
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise ToolError(f"{os.path.basename(str(cmd[0]))} lỗi (mã {proc.returncode}): {proc.stderr.strip()[-1500:]}")
    return proc.stdout


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)


def write_json(path: str, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def fingerprint(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
