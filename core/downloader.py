"""Tải video từ link bằng yt-dlp."""
import glob
import os
import re
import time
from typing import Any, Dict

from core.utils import BlockedError, ToolError, log, read_json, write_json

# Lỗi mà tool không được tự vượt qua -> dừng, báo rõ lý do.
_BLOCKED = (
    (r"\bdrm\b", "video được mã hóa DRM, không thể tải"),
    (r"not a bot|captcha|verify you are human",
     "trang đang bắt xác minh không phải bot với địa chỉ mạng này. Tool không vượt qua bước đó; hãy thử lại sau, dùng "
     "mạng khác, hoặc nguồn khác"),
    (r"private video|video is private", "video ở chế độ riêng tư"),
    (r"\bsign in\b|\blog ?in\b|\bcookies\b|members.only|\bpremium\b|\bvip\b",
     "trang yêu cầu đăng nhập (nếu bạn có quyền xem, đặt TV_COOKIES_FILE trỏ tới cookies.txt)"),
    (r"not available in your country|geo.?restrict", "video bị chặn theo khu vực"),
    (r"has been removed|video unavailable|does not exist", "video không còn tồn tại"),
)


_TEMPORARY = re.compile(r"HTTP Error (403|429|5\d\d)|timed? ?out|connection|incomplete", re.I)
RETRY_WAITS = (5, 20, 60)


def explain(error: str) -> Exception:
    for pattern, reason in _BLOCKED:
        if re.search(pattern, error, re.I):
            return BlockedError(f"Không tải được: {reason}.\nChi tiết: {error}")
    return ToolError(f"Tải video lỗi: {error}")


def _options(cfg: Dict[str, Any]) -> Dict[str, Any]:
    height = int(cfg["max_height"])
    opts: Dict[str, Any] = {
        "format": f"bv*[height<={height}]+ba/b[height<={height}]/bv*+ba/b",
        "format_sort": ["res", "vcodec:h264"],
        "merge_output_format": "mkv",
        "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
        "retries": 10, "fragment_retries": 10, "concurrent_fragment_downloads": 4,
        "js_runtimes": {"node": {}, "deno": {}},
    }
    cookies = os.environ.get("TV_COOKIES_FILE") or cfg.get("cookies_file")
    if cookies:
        opts["cookiefile"] = cookies
    return opts


def resolve(url: str, work_dir: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Như probe(), nhưng link đã tải xong thì lấy thông tin đã lưu, không hỏi lại trang nguồn."""
    index = os.path.join(work_dir, "links.json")
    known = read_json(index) if os.path.isfile(index) else {}
    meta = known.get(url)
    if meta and os.path.isfile(os.path.join(work_dir, meta["key"], "source.json")):
        return meta
    known[url] = probe(url, cfg)
    write_json(index, known)
    return known[url]


def probe(url: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thông tin video (chưa tải): id dùng làm tên thư mục làm việc."""
    import yt_dlp

    if not re.match(r"https?://", url):
        raise ToolError(f"Đây không phải link http(s): {url}")
    try:
        with yt_dlp.YoutubeDL(_options(cfg)) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise explain(str(exc)) from exc
    if info.get("_type") == "playlist":
        entries = [e for e in info.get("entries") or [] if e]
        if len(entries) != 1:
            raise ToolError("Link là danh sách nhiều video; hãy đưa link của từng video.")
        info = entries[0]
    if info.get("is_live"):
        raise ToolError("Link là buổi phát trực tiếp, chưa có video để xử lý.")
    key = re.sub(r"[^\w-]", "_", f"{info.get('extractor_key', 'web')}_{info['id']}", flags=re.ASCII)[:80]
    return {"key": key, "url": info.get("webpage_url") or url, "title": info.get("title") or key,
            "license": info.get("license"), "uploader": info.get("uploader"), "site": info.get("extractor_key")}


def download(url: str, folder: str, cfg: Dict[str, Any]) -> str:
    import yt_dlp

    done = os.path.join(folder, "source.json")
    if os.path.isfile(done):
        path = os.path.join(folder, read_json(done)["file"])
        if os.path.isfile(path):
            log("Đã có video gốc, không tải lại.", "Tải")
            return path
    os.makedirs(folder, exist_ok=True)
    opts = {**_options(cfg), "outtmpl": os.path.join(folder.replace("%", "%%"), "source.%(ext)s")}
    for wait in (*RETRY_WAITS, None):   # lỗi mạng tạm thời: mỗi lượt hỏi lại trang để lấy địa chỉ tải mới
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            break
        except yt_dlp.utils.DownloadError as exc:
            error = explain(str(exc))
            if wait is None or isinstance(error, BlockedError) or not _TEMPORARY.search(str(exc)):
                raise error from exc
            log(f"Lỗi tạm thời, thử lại sau {wait}s: {exc}", "Tải")
            time.sleep(wait)
    files = [f for f in glob.glob(os.path.join(glob.escape(folder), "source.*"))
             if not f.endswith((".json", ".part", ".ytdl"))]
    if len(files) != 1:
        raise ToolError(f"Không xác định được file vừa tải trong {folder}: {files}")
    write_json(done, {"file": os.path.basename(files[0])})
    return files[0]
