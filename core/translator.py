"""Dịch lời thoại Trung -> Việt bằng model cục bộ, giữ tên riêng theo sổ tên.

1. find_names: model nhỏ chỉ ra tên nhân vật / địa danh / môn phái... trong lời thoại -> ghi vào sổ.
   Tên Việt KHÔNG do model bịa: lấy âm Hán-Việt theo bảng, nên lần nào cũng như nhau.
2. translate_lines: Hy-MT3 dịch theo lô, kèm bảng tên bắt buộc và lời thoại phía trước làm ngữ cảnh.
3. Kiểm lại từng câu: sót chữ Hán, sai tên, quá dài thì dịch lại riêng câu đó.
"""
import json
import re
from typing import Any, Dict, List

from core.glossary import Glossary, pinyin, usual_name
from core.utils import ToolError, log

HAN = re.compile(r"[\u3400-\u9fff]")
NAME_TYPES = ("character", "organization", "place", "title", "technique", "item")
NAME_BATCH = 40


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[{}]", "", str(text))).strip()
    text = re.sub(r"(?<!\w)'([^']*)'(?!\w)", r"\1", text)   # ngoặc đơn quanh lời nói, máy đọc không cần
    return text.strip('"“”「」').strip()


# ------------------------------------------------------------------ tên riêng
def _name_prompt(lines: List[str], title: str) -> str:
    body = "\n".join(lines)
    return (
        "下面是一部中国动画的对白（语音识别结果）。请逐类找出其中全部专有名词，每一类都要检查，不要遗漏：\n"
        "character：人物的姓名、带姓的称呼、固定绰号，如 韩立、张长老、小明\n"
        "place：地名，如 国名、城名、山名、河名、秘境（天南国、青云山、长安城）\n"
        "organization：宗门、门派、家族、军队、公司（青云门、黄枫谷、韩家）\n"
        "title：专有头衔或封号（齐天大圣）\n"
        "technique：功法、招式、法术（大衍决、降龙掌）\n"
        "item：有专名的法宝、武器、丹药（金箍棒、筑基丹）\n"
        "规则：必须与原文逐字相同，只列对白里真正出现的；不要列普通名词、代词、亲属称呼（妈妈、哥哥、师父）、"
        "动物或物品的通称、语气词。某一类没有就给空列表。\n"
        f"片名：{title}\n对白：\n{body}")


_ANIMALS = "熊猫|猫|狗|熊|老虎|虎|狐狸|狐|鸟|狼|驴|毛驴|牛|马|羊|猪|兔子|兔|鼠|老鼠|猴子|猴|鸡|鸭|鹅|鱼|龟|蛇|狮子|象|蜜蜂|苍蝇|蝴蝶|青蛙"
_GENERIC = re.compile(rf"[小大老]?[花黑白灰红黄]?(?:{_ANIMALS}|桃树|大树|孩|姑娘|伙子|先生|太太|师傅|朋友|乡)"
                      r"|(?P<nha>[哥姐弟妹爸妈爷奶叔伯姑舅姨嫂公婆])(?P=nha)|侄[子女]|老?祖宗|深海|.+酋长|驱魔师?|[降除斩捉]妖(?:除魔|师)?|[除伏]魔|妖[怪魔]|大[海地陆]|天空|森林|村[庄子]|.+(?:时代|时期|年间)|恶[魔鬼]|魔鬼|鬼魂")


_NUMBERS = "一二两三四五六七八九十百千万"


def is_ordinary(zh: str) -> bool:
    """Danh từ chung (mèo hoa nhỏ, lão tiên sinh) để model dịch theo nghĩa, không đưa vào sổ tên."""
    import jieba.posseg

    if re.fullmatch(r"[大小][牛虎]", zh):   # tên gọi người rất hay gặp trong phim (Đại Ngưu, Tiểu Hổ)
        return False
    if _GENERIC.fullmatch(zh) or zh in TERMS or "的" in zh or zh[-1] in "了吗呢吧啊呀嘛":
        return True
    jieba.setLogLevel("ERROR")
    jieba.posseg.dt.initialize()
    jieba.initialize()
    parts = jieba.lcut(zh, HMM=False)   # ghép toàn từ rất thông dụng (现实世界, 中国互联网) thì không phải tên riêng
    noun = lambda w: len(w) > 1 and jieba.dt.FREQ.get(w, 0) > 100 and jieba.posseg.dt.word_tag_tab.get(w, "") == "n"
    if len(parts) > 1 and (all(map(noun, parts)) or (parts[-1] in "树林叶棚" and all(map(noun, parts[:-1])))):   # 槟榔树叶, 地狱领主
        return True
    if len(parts) > 1 and all(w in ("中国", "欧洲", "美国", "日本") or len(w) > 1 and jieba.dt.FREQ.get(w, 0) > 1000 and
                              jieba.posseg.dt.word_tag_tab.get(w, "")[:2] not in ("nr", "ns", "nt", "nz") for w in parts):
        return True
    tag = jieba.posseg.dt.word_tag_tab.get(zh, "")
    return bool(tag) and not tag.startswith(("nr", "ns", "nt", "nz", "j", "x"))


def _is_count(zh: str, lines: List[str]) -> bool:
    """八钉 khi trong phim còn có 第一钉, 第二钉: đếm đồ vật chứ không phải tên."""
    return len(zh) == 2 and zh[0] in _NUMBERS and any(
        re.search(f"第?[{_NUMBERS.replace(zh[0], '')}]{zh[1]}", line) for line in lines)


def find_names(llm: Any, lines: List[str], title: str) -> List[Dict[str, str]]:
    kinds = {k: {"type": "array", "maxItems": 15, "items": {"type": "string", "maxLength": 12}} for k in NAME_TYPES}
    schema = {"type": "object", "required": list(kinds), "properties": kinds}
    found: Dict[str, str] = {}
    for i in range(0, len(lines), NAME_BATCH):
        batch = lines[i:i + NAME_BATCH]
        text, here = "\n".join(batch), []
        for again in (False, True):   # lượt hai chỉ hỏi phần còn sót; lượt một không có gì thì thôi
            prompt = _name_prompt(batch, title)
            if again:
                prompt += f"\n\n已经找到：{'、'.join(here)}。请再检查一遍，只列出还遗漏的专有名词，尤其是人物姓名。"
            data = llm.chat_json(prompt, schema) or {}
            for kind in NAME_TYPES:
                for zh in map(str.strip, data.get(kind, [])):
                    # Phải có thật trong lời thoại: chặn tên model tự nghĩ ra (kể cả chép từ ví dụ).
                    if 2 <= len(zh) <= 8 and re.fullmatch(r"[\u3400-\u9fff·]+", zh) and zh in text and not is_ordinary(zh) and not _is_count(zh, lines):
                        found.setdefault(zh, kind)
                        here.append(zh)
            if not here:
                break
    return [{"zh": zh, "type": kind} for zh, kind in found.items()]


# Phim có bối cảnh phương Tây thì tên phiên âm được trả về chữ Latin, kể cả phim lịch sử.
WESTERN = re.compile("英国|法国|美国|德国|西班牙|荷兰|欧洲|美洲|印第安|清教徒|教堂|耶稣")


def latin_names(llm: Any, names: List[str], title: str) -> Dict[str, str]:
    """Tên phương Tây phiên âm ra chữ Hán -> chữ Latin gốc (伊内斯 -> Ines). Tên Trung hoặc không chắc thì bỏ qua."""
    if not names:
        return {}
    schema = {"type": "object", "required": names, "properties": {n: {"type": "string", "maxLength": 30} for n in names}}
    data = llm.chat_json(
        "下面是一部动画里的专有名词。如果某个名词是外国人名、地名、船名等的音译或意译，请写出它的原文拉丁字母拼写"
        "（如 约翰→John，巴黎→Paris）；如果是中国的名字（如 王林、阿文、青云门、海龙王）或不确定，写 \"无\"。不要写拼音。\n"
        f"片名：{title}\n" + "\n".join(names), schema) or {}
    plain = lambda t: re.sub(r"[^a-z]", "", t.lower())
    return {zh: v.strip() for zh, v in data.items()   # một từ, viết hoa, không phải pinyin
            if zh in names and re.fullmatch(r"[A-Z][a-z]{2,}(?:-[A-Z][a-z]+)?", v.strip())
            and v.strip().lower() not in ("none", "null", "unknown") and plain(v) != pinyin(zh)}


def update_glossary(llm: Any, glossary: Glossary, lines: List[str], title: str, video: str, foreign: bool = False) -> None:
    names = find_names(llm, lines, title)
    fresh = [n["zh"] for n in names if n["type"] in ("character", "place", "item") and not glossary.find(n["zh"]) and not usual_name(n["zh"])]
    latin = latin_names(llm, fresh, title) if foreign else {}
    for name in names:
        known = glossary.find(name["zh"])
        entry = glossary.add(name["zh"], name["type"], vi=latin.get(name["zh"]), video=video)
        log(f"{'dùng lại' if known else 'tên mới'}: {name['zh']} -> {entry['vi']}", "Sổ tên")


# ------------------------------------------------------------------ dịch
# Từ quen thuộc của phim cổ trang/tiên hiệp mà model hay dịch nghĩa đen; chỉ gợi ý trong đề bài, không ép vào câu.
TERMS = dict(pair.split("=") for pair in (
    "末将=mạt tướng|本将=bản tướng|领命=tuân lệnh|遵命=tuân mệnh|属下=thuộc hạ|在下=tại hạ|前辈=tiền bối|晚辈=vãn bối|师兄=sư huynh|"
    "师姐=sư tỷ|师弟=sư đệ|师妹=sư muội|师父=sư phụ|师傅=sư phụ|师尊=sư tôn|弟子=đệ tử|掌门=chưởng môn|宗主=tông chủ|长老=trưởng lão|"
    "老祖=lão tổ|本座=bổn tọa|本尊=bổn tôn|本王=bổn vương|朕=trẫm|陛下=bệ hạ|殿下=điện hạ|公子=công tử|姑娘=cô nương|道友=đạo hữu|"
    "修士=tu sĩ|修为=tu vi|灵气=linh khí|灵石=linh thạch|丹药=đan dược|炼气=Luyện Khí|练气=Luyện Khí|筑基=Trúc Cơ|金丹=Kim Đan|"
    "元婴=Nguyên Anh|化神=Hóa Thần|渡劫=độ kiếp|闭关=bế quan|出关=xuất quan|封印=phong ấn|结界=kết giới|法宝=pháp bảo|阵法=trận pháp|"
    "神识=thần thức|魔族=ma tộc|妖族=yêu tộc|邪修=tà tu|仙人=tiên nhân|驱魔师=thầy trừ tà|驱魔=trừ tà|将军=tướng quân|八岐大蛇=Bát Kỳ Đại Xà|八岐=Bát Kỳ|十万年=mười vạn năm|法老=Pha-ra-ông|希伯来人=người Do Thái|希伯来=Do Thái|摇篮曲=bài hát ru").split("|"))


def _terms_block(glossary: Glossary, text: str) -> str:
    terms = glossary.terms_in(text)
    rest = text
    for zh, _ in terms:
        rest = rest.replace(zh, " ")
    for zh in sorted(TERMS, key=len, reverse=True):
        if zh in rest:
            terms.append((zh, TERMS[zh]))
            rest = rest.replace(zh, " ")
    if not terms:
        return ""
    return "参考下面的翻译：\n" + "\n".join(f"{zh} 翻译成 {vi}" for zh, vi in terms) + "\n\n"


def _context_block(done: List[Dict[str, Any]]) -> str:
    if not done:
        return ""
    return "【背景信息】前面的对白：\n" + "\n".join(f"{d['zh']} => {d['vi']}" for d in done[-5:]) + "\n\n"


# Mỗi bộ phim chỉ dùng một cặp xưng hô, để một nhân vật không lúc "ta" lúc "tôi".
SETTINGS = {"co_trang": ("ta", "ngươi", "“我”一律译为 ta，“你”译为 ngươi（对长辈用 ông、ngài），不要用 tôi、cậu、mày、tao、mình"),
            "hien_dai": ("tôi", "cậu", "“我”一律译为 tôi，“你”译为 cậu（对长辈用 ông、bà），不要用 ta、ngươi、mày、tao、mình")}
STYLE = "这是动画片的配音台词，译文要口语自然、简短、人物称呼前后一致；"
_YOU_RUDE = r"(?<!lông )(?<!chân )(?<!đôi )\bmày\b(?! mò| râu| đay)"
_I_RUDE = r"(?<!thanh )\btao\b(?! nhã| đàn| ngộ)"
_SWAP = {
    "co_trang": [(r"\b(?:chúng|bọn) (?:tôi|tao)\b", "bọn ta"), (r"\b(?:chúng|bọn) mày\b", "các ngươi"), (_YOU_RUDE, "ngươi"), (_I_RUDE, "ta"),
                 (r"(?<!bề )(?<!vua )(?<!quân )\btôi\b(?! tớ| luyện| tối)", "ta"), (r"\bcác cậu\b", "các ngươi")],
    "hien_dai": [(r"\b(?:chúng|bọn) tao\b", "bọn tôi"), (r"\b(?:chúng|bọn) mày\b", "các cậu"), (_YOU_RUDE, "cậu"), (_I_RUDE, "tôi"),
                 (r"(?<!con )\bngươi\b", "cậu")],
}


# Gọi thẳng bề trên rồi nói "你/您": không dùng ngươi/cậu.
_ELDERS = [(re.compile(rf"(?:^|[，,。！!？?\s好是啊])(?:{who})[，,！!\s]*[你您]"), word) for who, word in (
    ("师父|师傅|师尊|师祖|老祖|老师", "người"), ("前辈|大人|陛下|殿下|将军|先生|长官", "ngài"), ("爷爷|外公|老爷爷", "ông"),
    ("奶奶|外婆|老奶奶", "bà"), ("爸爸|爹|父亲", "cha"), ("妈妈|娘|母亲", "mẹ"))] + [(re.compile("您"), "ngài")]


def polite(vi: str, setting: str = "co_trang", zh: str = "") -> str:
    """Ép đúng cặp xưng hô của bộ phim, bỏ mày/tao mà model hay lẫn vào giữa chừng."""
    elder = next((word for pattern, word in _ELDERS if pattern.search(zh)), None)
    if elder and "你们" not in zh:
        vi = re.sub(r"(?<!con )(?<!các )\b(?:ngươi|cậu|mày)\b", lambda m: elder.capitalize() if m[0][0].isupper() else elder, vi, flags=re.I)
    for pattern, word in _SWAP[setting]:
        vi = re.sub(pattern, lambda m: word.capitalize() if m[0][0].isupper() else word, vi, flags=re.I)
    return vi


def find_setting(llm: Any, lines: List[str], title: str) -> str:
    """Bối cảnh của bộ phim: cổ trang/thần thoại (ta - ngươi) hay hiện đại (tôi - cậu)."""
    if sum(len(re.findall("同学们|小朋友|同學們", line)) for line in lines) >= 2:   # người dẫn nói với các em xem phim
        return "hien_dai"
    schema = {"type": "object", "required": ["背景"], "properties": {"背景": {"type": "string", "enum": ["古代", "现代"]}}}
    data = llm.chat_json("判断下面这部动画的故事背景。古代：古装、武侠、仙侠、玄幻、历史、神话、古代寓言、成语典故、圣经故事。"
                         "现代：现代城市、学校、家庭、科幻、当代儿童生活、儿歌、幼儿习惯养成教育。\n"
                         f"片名：{title}\n对白：\n" + "\n".join(lines[:60]), schema) or {}
    return "hien_dai" if data.get("背景") == "现代" else "co_trang"


def _translate_batch(llm: Any, batch: List[Dict[str, Any]], glossary: Glossary, done: List[Dict[str, Any]],
                     style: str) -> List[str]:
    source = {str(i + 1): line["zh"] for i, line in enumerate(batch)}
    text = json.dumps(source, ensure_ascii=False, indent=0)
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in source}, "required": list(source)}
    prompt = (_context_block(done) + _terms_block(glossary, text) +
              f"将下方 JSON 数据中的值翻译为越南语，键名和条数保持不变，每个键只翻译对应的那一句。{style}。"
              f"只输出翻译后的 JSON，不要额外解释：\n\n{text}")
    data = llm.chat_json(prompt, schema, max_tokens=2048) or {}
    return [clean(data.get(k, "")) for k in source]


def _translate_one(llm: Any, zh: str, glossary: Glossary, done: List[Dict[str, Any]], style: str, short: bool = False,
                   embed_names: bool = False) -> str:
    terms = _terms_block(glossary, zh)
    if embed_names:   # đưa thẳng tên Việt vào câu gốc: model gần như luôn chép lại nguyên văn
        for name, vi in glossary.terms_in(zh):
            zh = zh.replace(name, f" {vi} ")
    extra = "，尽量简短，字数越少越好" if short else ""
    prompt = (_context_block(done) + terms + f"将以下文本翻译为越南语，{style}{extra}。"
              f"注意只需要输出翻译后的结果，不要额外解释：\n\n{zh}")
    return clean(llm.chat(prompt, max_tokens=256))


def problem(zh: str, vi: str, missing: List[str]) -> str:
    """Lý do phải dịch lại câu này; rỗng nếu đạt."""
    if not re.search(r"\w", vi):
        return "trống"
    if HAN.search(vi):
        return "còn chữ Hán"
    if missing:
        return "thiếu tên " + ", ".join(missing)
    if len(vi) > 40 + 12 * len(zh):
        return "dài bất thường"
    if len(HAN.findall(zh)) >= 6 and len(vi) < 2 * len(HAN.findall(zh)):   # câu dịch đủ ý có ít nhất chừng này chữ
        return "cụt"
    return ""


def _passable(why: str) -> bool:
    """Lỗi chỉ đáng dịch lại và cảnh báo, không đáng dừng cả phim."""
    return "tên" in why or why == "cụt"


def translate_lines(llm: Any, lines: List[Dict[str, Any]], glossary: Glossary, cfg: Dict[str, Any],
                    setting: str = "co_trang") -> List[Dict[str, Any]]:
    """Mỗi dòng {start, end, zh} -> thêm 'vi'. Ném ToolError nếu có câu không dịch nổi."""
    done: List[Dict[str, Any]] = []
    size, style = int(cfg["batch_lines"]), STYLE + SETTINGS[setting][2]
    for start in range(0, len(lines), size):
        batch = lines[start:start + size]
        for offset, (line, raw) in enumerate(zip(batch, _translate_batch(llm, batch, glossary, done, style))):
            zh = line["zh"]
            vi, missing = glossary.enforce(zh, raw)
            why = problem(zh, vi, missing)
            for embed in (False, True):
                if not why:
                    break
                log(f"dịch lại ({why}): {zh}", "Dịch")
                retry, missing = glossary.enforce(zh, _translate_one(llm, zh, glossary, done, style, embed_names=embed))
                left = problem(zh, retry, missing)
                if not left or _passable(left) or not vi:
                    vi, why = retry, left
            if why and not _passable(why):
                raise ToolError(f"Không dịch được câu ({why}): {zh} -> {vi!r}")
            if why:
                log(f"câu này {why}, hãy xem lại: {zh} -> {vi}", "Cảnh báo")
            # Câu dài hơn khung hình: thử bản ngắn hơn trước khi phải đọc nhanh.
            index = start + offset
            until = lines[index + 1]["start"] if index + 1 < len(lines) else line["end"] + 1.0
            limit = max(line["end"], until) - line["start"]
            if len(vi) > 20 and len(vi) / max(limit, 0.3) > float(cfg["chars_per_sec"]):
                short, missing = glossary.enforce(zh, _translate_one(llm, zh, glossary, done, style, short=True))
                if len(short) < len(vi) and not problem(zh, short, missing):
                    vi = short
            done.append({**line, "vi": polite(vi, setting, zh) if cfg["polite"] else vi})
        log(f"{len(done)}/{len(lines)} câu", "Dịch")
    return done
