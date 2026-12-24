"""Đọc config.yaml, chồng config.local.yaml và các lựa chọn --set."""
import os
from typing import Any, Dict, Iterable

import yaml

from core.utils import ROOT, ToolError

POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right", "center")


def _merge(base: Dict[str, Any], extra: Dict[str, Any], path: str = "") -> None:
    for key, value in extra.items():
        name = f"{path}{key}"
        if key not in base:
            raise ToolError(f"Cấu hình không có mục '{name}'.")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ToolError(f"Mục '{name}' phải là một nhóm cấu hình.")
            _merge(base[key], value, name + ".")
        else:
            base[key] = value


def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _check(cfg: Dict[str, Any]) -> None:
    wm, audio = cfg["watermark"], cfg["audio"]
    if wm["position"] not in POSITIONS:
        raise ToolError(f"watermark.position phải là một trong: {', '.join(POSITIONS)}")
    if not 0 <= float(wm["opacity"]) <= 1:
        raise ToolError("watermark.opacity phải từ 0 đến 1.")
    if wm["type"] not in ("text", "image"):
        raise ToolError("watermark.type phải là text hoặc image.")
    if wm["enabled"] and wm["type"] == "image" and not os.path.isfile(str(wm["image"])):
        raise ToolError(f"Không thấy ảnh watermark: {wm['image']}")
    if wm["enabled"] and wm["type"] == "text" and not str(wm["text"]).strip():
        raise ToolError("watermark.text đang trống.")
    if cfg["translate"]["setting"] not in ("auto", "co_trang", "hien_dai"):
        raise ToolError("translate.setting phải là auto, co_trang hoặc hien_dai.")
    cover = cfg["subtitles"]["cover_original"]
    if cover not in (None, "auto") and not (isinstance(cover, list) and len(cover) == 2 and 0 <= cover[0] < cover[1] <= 1):
        raise ToolError("subtitles.cover_original phải là auto, null hoặc [trên, dưới] trong khoảng 0..1.")
    if audio["background"] not in ("remove", "keep", "replace"):
        raise ToolError("audio.background phải là remove, keep hoặc replace.")
    if audio["background"] == "replace" and not os.path.isfile(str(audio["bgm_file"])):
        raise ToolError(f"Không thấy nhạc nền thay thế: {audio['bgm_file']}")


def load_config(overrides: Iterable[str] = ()) -> Dict[str, Any]:
    cfg = _load(os.path.join(ROOT, "config.yaml"))
    local = os.path.join(ROOT, "config.local.yaml")
    if os.path.isfile(local):
        _merge(cfg, _load(local))
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ToolError(f"--set cần dạng mục=giá_trị, nhận được: {item}")
        value: Any = yaml.safe_load(raw)
        for part in reversed(key.strip().split(".")):
            value = {part: value}
        _merge(cfg, value)
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = os.path.join(ROOT, os.path.expanduser(value))
    _check(cfg)
    return cfg
