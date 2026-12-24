"""Phụ đề .srt và .ass (kèm watermark chữ của người dùng)."""
import textwrap
from typing import Any, Dict, List

FONT = "Be Vietnam Pro"
ALIGN = {"top-left": 7, "top-right": 9, "bottom-left": 1, "bottom-right": 3, "center": 5}
CHARS_PER_ROW, ROWS = 42, 2


def cues(lines: List[Dict[str, Any]], plan: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    """Phụ đề bám theo giọng đọc; câu dài tách thành nhiều lượt, mỗi lượt tối đa 2 dòng."""
    out: List[Dict[str, Any]] = []
    for line, item in zip(lines, plan):
        rows = textwrap.wrap(line["vi"], CHARS_PER_ROW, break_long_words=False)
        groups = [rows[i:i + ROWS] for i in range(0, len(rows), ROWS)]
        total, at = sum(len("".join(g)) for g in groups), item["start"]
        for group in groups:
            end = at + item["length"] * len("".join(group)) / total
            out.append({"start": at, "end": end, "rows": group})
            at = end
    for cur, nxt in zip(out, out[1:] + [None]):   # giữ chữ tối thiểu 1 giây nếu còn chỗ
        limit = nxt["start"] if nxt else cur["end"] + 1.0
        cur["end"] = max(cur["end"], min(cur["start"] + 1.0, limit))
    return out


def _clock(seconds: float, sep: str, digits: int) -> str:
    unit = 10 ** digits
    ticks = int(round(seconds * unit))
    s, frac = divmod(ticks, unit)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}{sep}{frac:0{digits}d}"


def to_srt(items: List[Dict[str, Any]]) -> str:
    return "\n".join(f"{i}\n{_clock(c['start'], ',', 3)} --> {_clock(c['end'], ',', 3)}\n" + "\n".join(c["rows"]) + "\n"
                     for i, c in enumerate(items, 1))


def _escape(text: str) -> str:
    return text.replace("\\", "＼").replace("{", "(").replace("}", ")").replace("\n", " ")


def to_ass(items: List[Dict[str, Any]], info: Dict[str, Any], sub: Dict[str, Any], wm: Dict[str, Any]) -> str:
    w, h, total = info["width"], info["height"], info["duration"]
    short = min(w, h)   # video dọc: tính theo cạnh ngắn để chữ không tràn
    size, border = short * float(sub["size"]), short * 0.004
    box = bool(sub["box"])
    styles = [f"Style: Sub,{FONT},{size:.0f},&H00FFFFFF,&H00FFFFFF,{'&H80000000' if box else '&H00000000'},&H80000000,"
              f"-1,0,0,0,100,100,0,0,{3 if box else 1},{border * 2 if box else border:.1f},0,2,"
              f"{w * 0.08:.0f},{w * 0.08:.0f},{h * float(sub['margin']):.0f},1"]
    events = []
    if wm["enabled"] and wm["type"] == "text":
        alpha = f"{round(255 * (1 - float(wm['opacity']))):02X}"
        margin = h * float(wm["margin"])
        styles.append(f"Style: Mark,{FONT},{short * float(wm['size']):.0f},&H{alpha}FFFFFF,&H{alpha}FFFFFF,&H{alpha}000000,"
                      f"&H{alpha}000000,-1,0,0,0,100,100,0,0,1,{border / 2:.1f},0,{ALIGN[wm['position']]},"
                      f"{margin:.0f},{margin:.0f},{margin:.0f},1")
        events.append(f"Dialogue: 0,0:00:00.00,{_clock(total + 1, '.', 2)[1:]},Mark,,0,0,0,,{_escape(str(wm['text']))}")
    if sub["burn"]:
        events += [f"Dialogue: 1,{_clock(c['start'], '.', 2)[1:]},{_clock(c['end'], '.', 2)[1:]},Sub,,0,0,0,,"
                   + r"\N".join(_escape(r) for r in c["rows"]) for c in items]
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding", *styles, "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *events, ""])
