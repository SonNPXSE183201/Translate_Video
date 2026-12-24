"""Sổ tên Hán Việt dùng chung cho các dòng thoại."""
import ast
import csv
import os
import re
import unicodedata
from collections import defaultdict

from pypinyin import Style, lazy_pinyin
import jieba
from opencc import OpenCC

from core.utils import ToolError, read_json, write_json

TYPES = ("character", "place", "organization", "title", "technique", "item", "other")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_ROOT, "assets", "hanviet", "hanviet.csv")
_CC = OpenCC("s2t")
_TC = OpenCC("t2s")
_READINGS = defaultdict(dict)
with open(_DATA, encoding="utf-8-sig", newline="") as _f:
    for _row in csv.DictReader(_f):
        try:
            _values = ast.literal_eval(_row["hanviet"])
        except (ValueError, SyntaxError):
            continue
        if _values:
            _READINGS[_row["char"]][_row["pinyin"]] = _values[0]


# Địa danh thật đã có tên quen dùng, khác với âm Hán Việt từng chữ.
_KNOWN = {"欧洲": "Châu Âu", "亚洲": "Châu Á", "非洲": "Châu Phi", "美洲": "Châu Mỹ", "美国": "Mỹ", "英国": "Anh",
          "法国": "Pháp", "德国": "Đức", "俄国": "Nga", "俄罗斯": "Nga", "意大利": "Ý", "西班牙": "Tây Ban Nha",
          "韩国": "Hàn Quốc", "日本": "Nhật Bản", "泰国": "Thái Lan", "印度": "Ấn Độ", "埃及": "Ai Cập", "希腊": "Hy Lạp",
          "罗马": "La Mã", "巴黎": "Paris", "伦敦": "London", "纽约": "New York", "东京": "Tokyo", "梵蒂冈": "Vatican",
          "美洲新大陆": "Tân Thế Giới", "新大陆": "Tân Thế Giới", "印第安": "Anh-điêng", "清教徒": "Thanh giáo", "五月花号": "Mayflower",
          "约书亚": "Giô-suê", "亚伦": "A-rôn", "法老": "Pha-ra-ông", "西奈山": "Núi Sinai", "红海": "Biển Đỏ", "耶和华": "Giê-hô-va",
          "恒河": "Sông Hằng", "以色列": "Israel", "耶路撒冷": "Jerusalem", "耶稣": "Giê-su", "摩西": "Môi-se", "上帝": "Thượng Đế", "撒旦": "Satan"}


def syllables(text, tone=False):
    style = Style.TONE3 if tone else Style.NORMAL
    return tuple(lazy_pinyin(text, style=style, errors=lambda x: list(x)))


def pinyin(text: str) -> str:
    return "".join(syllables(text))


def usual_name(zh: str) -> str | None:
    """Tên Việt quen dùng của địa danh, nhân vật nổi tiếng; None nếu không có trong bảng."""
    return _KNOWN.get(_TC.convert(zh))


def hanviet(text: str) -> str | None:
    """Âm Hán Việt từng chữ, chọn theo pinyin trong ngữ cảnh; None nếu có chữ không tra được."""
    trad = _CC.convert(text)
    result = []
    for char, py in zip(trad, syllables(trad, tone=True)):
        readings = _READINGS.get(char) or _READINGS.get(_TC.convert(char))
        if not readings:
            return None
        result.append((readings.get(py) or next(iter(readings.values()))).title())
    return " ".join(result) or None


def _is_common_word(text):
    if not jieba.dt.initialized:
        jieba.setLogLevel("ERROR")
        jieba.initialize()
    return jieba.dt.FREQ.get(text, 0) > 0   # FREQ chứa cả tiền tố với tần suất 0


def _plain(text):
    """Bỏ dấu, hạ chữ thường; giữ nguyên số ký tự để dò vị trí."""
    text = unicodedata.normalize("NFC", text)
    return "".join(unicodedata.normalize("NFD", c)[0].lower() for c in text).replace("đ", "d")


class Glossary:
    """Sổ tên bền vững qua nhiều video."""
    def __init__(self, path: str):
        self.path = path
        self.entries = []
        if os.path.exists(path):
            try:
                value = read_json(path)
                if not isinstance(value, list):
                    raise ValueError("gốc JSON phải là danh sách")
                for item in value:
                    self._validate(item)
                self.entries = value
            except Exception as exc:
                raise ToolError(f"Không đọc được sổ tên {path}: {exc}") from exc

    @staticmethod
    def _validate(item):
        if (not isinstance(item, dict) or not isinstance(item.get("zh"), str)
                or not isinstance(item.get("vi"), str) or item.get("type") not in TYPES
                or not isinstance(item.get("aliases", []), list)):
            raise ValueError("mục sổ tên không hợp lệ")

    def find(self, zh) -> dict | None:
        for entry in self.entries:
            if zh == entry["zh"] or zh in entry.get("aliases", []):
                return entry
        try:
            target = _CC.convert(zh)
            for entry in self.entries:
                if target == _CC.convert(entry["zh"]) or target in {_CC.convert(a) for a in entry.get("aliases", [])}:
                    return entry
        except Exception:
            pass
        py = syllables(zh)
        if len(zh) >= 2:
            for entry in self.entries:
                if len(entry["zh"]) == len(zh) and syllables(entry["zh"]) == py:
                    return entry
        return None

    def add(self, zh, type="other", vi=None, video="") -> dict:
        if type not in TYPES:
            raise ToolError(f"Loại tên không hợp lệ: {type}")
        hit = self.find(zh)
        if hit:
            hit["count"] = int(hit.get("count", 0)) + 1
            if zh != hit["zh"] and zh not in hit.setdefault("aliases", []):
                hit["aliases"].append(zh)
            return hit
        value = vi if vi is not None else usual_name(zh) or hanviet(zh)
        if not value:   # chữ hiếm không có trong bảng: dùng pinyin, không bao giờ để sót chữ Hán
            value = re.sub(r"[\u3400-\u9fff]", "", " ".join(syllables(zh))).strip().title() or "Vô Danh"
        entry = {"zh": zh, "vi": value, "type": type, "aliases": [], "locked": False,
                 "source": "user" if vi is not None else "hanviet", "first_video": video, "count": 1}
        self.entries.append(entry)
        return entry

    def canonicalize(self, text: str) -> str:
        """Đưa cách viết khác của tên (alias, chữ đồng âm ASR nghe nhầm) về chữ chuẩn trong sổ."""
        result = text
        for entry in sorted(self.entries, key=lambda e: len(e["zh"]), reverse=True):
            canonical = entry["zh"]
            for alias in sorted(entry.get("aliases", []), key=len, reverse=True):
                if len(alias) >= 2 and alias not in canonical:
                    result = result.replace(alias, canonical)
            size = len(canonical)
            if size < 2:
                continue
            target, i = syllables(canonical, tone=True), 0
            while i + size <= len(result):
                part = result[i:i + size]
                if part != canonical and syllables(part, tone=True) == target and self._free_span(result, i, i + size):
                    result = result[:i] + canonical + result[i + size:]
                    i += size
                else:
                    i += 1
        return result

    def _free_span(self, text, start, end):
        """Đoạn đồng âm chỉ được coi là tên khi không phải từ thường, không cắt ngang một từ khác,
        và không đè lên một tên đã có trong sổ."""
        if _is_common_word(text[start:end]) or self._exact(text[start:end]):
            return False
        at = 0
        for token in jieba.cut(text, HMM=False):
            stop = at + len(token)
            if at < end and stop > start and (at < start or stop > end):
                return False
            at = stop
        return True

    def _exact(self, part):
        return next((e for e in self.entries if part == e["zh"] or part in e.get("aliases", [])), None)

    def terms_in(self, text: str) -> list[tuple[str, str]]:
        """Tên có trong câu, mỗi tên một lần, tên dài trước; tên nằm lọt trong tên dài hơn thì bỏ."""
        spellings = sorted(((w, e) for e in self.entries for w in {e["zh"], *e.get("aliases", []),
                            _CC.convert(e["zh"]), _TC.convert(e["zh"])}), key=lambda x: (-len(x[0]), x[0]))
        found, rest = {}, text
        for word, entry in spellings:
            if word and word in rest:
                found.setdefault(entry["zh"], entry["vi"])
                rest = rest.replace(word, "\0")
        return list(found.items())

    def enforce(self, source: str, translated: str) -> tuple[str, list[str]]:
        """Bảo đảm mỗi tên trong câu gốc hiện đúng dạng Việt. Trả (câu đã sửa, các tên vẫn thiếu)."""
        fixed = unicodedata.normalize("NFC", translated)
        missing = []
        for zh, vi in self.terms_in(source):
            entry, tokens = self._exact(zh), syllables(zh)
            for word in sorted({zh, *entry.get("aliases", [])}, key=len, reverse=True):
                fixed = fixed.replace(word, vi)
            for word in (" ".join(tokens), "".join(tokens)):
                if len(tokens) > 1 and word.casefold() != vi.casefold():
                    fixed = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", vi, fixed, flags=re.I)
            fixed = re.sub(rf"(?<!\w){re.escape(vi)}(?!\w)", vi, fixed, flags=re.I)
            # Sai dấu: chỉ sửa cụm viết hoa như tên riêng, hoặc cụm chỉ lệch đúng một âm tiết.
            pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, _plain(vi).split())) + r"(?!\w)"
            for match in reversed(list(re.finditer(pattern, _plain(fixed)))):
                words = fixed[match.start():match.end()].split()
                wrong = sum(w.lower() != v.lower() for w, v in zip(words, vi.split()))
                if all(w[0].isupper() for w in words) or (wrong == 1 and len(words) > 1):
                    fixed = fixed[:match.start()] + vi + fixed[match.end():]
            if vi not in fixed:
                missing.append(zh)
        return fixed, missing

    def hotwords(self, limit: int = 40) -> list[str]:
        return [e["zh"] for e in sorted(self.entries, key=lambda e: (-int(e.get("count", 0)), e["zh"]))[:limit]]

    def save(self) -> None:
        write_json(self.path, self.entries)
