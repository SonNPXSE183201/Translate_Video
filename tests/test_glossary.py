"""Kiểm thử sổ tên bền vững và chuẩn hóa Hán Việt."""
import json

import pytest

from core.glossary import Glossary, hanviet
from core.utils import ToolError


def test_reading_and_unknown_character():
    assert hanviet("王林") == "Vương Lâm"
    assert hanviet("王琳") == "Vương Lâm"
    assert hanviet("😀") is None


def test_two_video_homophone_persistence(tmp_path):
    path = tmp_path / "names.json"
    first = Glossary(str(path))
    item = first.add("王林", type="character", video="tap-1")
    first.save()
    second = Glossary(str(path))
    same = second.add("王琳", type="character", video="tap-2")
    second.save()
    again = Glossary(str(path))
    assert len(again.entries) == 1
    assert same["zh"] == "王林" and same["vi"] == "Vương Lâm"
    assert "王琳" in same["aliases"] and same["count"] == 2
    assert again.find("汪林")["zh"] == "王林"


def test_find_length_and_pinyin_distinctions(tmp_path):
    book = Glossary(str(tmp_path / "names.json"))
    book.add("王林")
    assert book.find("王琳")
    assert book.find("王") is None
    assert book.find("王明") is None


def test_canonicalize_alias_and_avoid_common_word(tmp_path):
    book = Glossary(str(tmp_path / "names.json"))
    book.add("王林")
    book.add("景李")
    book.add("王林", vi="Vương Lâm")
    book.entries[0]["aliases"].append("汪林")
    assert book.canonicalize("汪林来到，王林在旁。") == "王林来到，王林在旁。"
    assert book.canonicalize("经理今天来了") == "经理今天来了"
    assert book.canonicalize("王琳来了") == "王林来了"


def test_terms_longest_first_and_enforce(tmp_path):
    book = Glossary(str(tmp_path / "names.json"))
    book.add("王林", vi="Vương Lâm", type="character")
    book.add("王林宗", vi="Vương Lâm Tông", type="character")
    assert book.terms_in("王林宗遇到王林") == [("王林宗", "Vương Lâm Tông"), ("王林", "Vương Lâm")]
    fixed, missing = book.enforce("王林来了", "vương lam said Wang Lin。")
    assert fixed == "Vương Lâm said Vương Lâm。"
    assert missing == []
    fixed, missing = book.enforce("王林来了", "他来了")
    assert fixed == "他来了" and missing == ["王林"]


def test_locked_entry_and_hotwords(tmp_path):
    path = tmp_path / "names.json"
    path.write_text(json.dumps([{"zh":"王林", "vi":"Edited Name", "type":"character", "aliases":[], "locked":True, "source":"user", "first_video":"one", "count":2}], ensure_ascii=False), encoding="utf-8")
    book = Glossary(str(path))
    entry = book.add("王琳", type="other", vi="Wrong", video="two")
    assert entry["vi"] == "Edited Name" and entry["type"] == "character"
    assert entry["count"] == 3 and entry["aliases"] == ["王琳"]
    assert book.hotwords(1) == ["王林"]


def test_corrupt_json_is_not_overwritten(tmp_path):
    path = tmp_path / "names.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ToolError):
        Glossary(str(path))
    assert path.read_text(encoding="utf-8") == "{bad"


# ------------------------------------------------------------------ các bẫy hay gặp trong phim thật
def _book(tmp_path, *names):
    book = Glossary(str(tmp_path / "names.json"))
    for name in names:
        book.add(name, "character")
    return book


def test_homophone_across_word_boundary_is_not_a_name(tmp_path):
    book = _book(tmp_path, "李伟")
    for text in ("这里未必安全", "那里为什么没人"):
        assert book.canonicalize(text) == text
    assert book.terms_in("这里未必安全") == []


def test_unknown_homophone_is_repaired(tmp_path):
    assert _book(tmp_path, "王林").canonicalize("王琳，你来了。") == "王林，你来了。"


def test_wrong_accents_fixed_even_after_another_word(tmp_path):
    book = _book(tmp_path, "王林", "大牛")
    assert book.enforce("王林来了", "Kìa Vuong Lam đến rồi") == ("Kìa Vương Lâm đến rồi", [])
    assert book.enforce("王林来了", "hôm nay vượng lắm") == ("hôm nay vượng lắm", ["王林"])
    assert book.enforce("大牛来了", "Dai Nguu đến rồi") == ("Đại Ngưu đến rồi", [])


def test_every_name_gets_a_non_chinese_form(tmp_path):
    book = _book(tmp_path, "王㐂", "云海宗", "贝乐虎", "萧炎")
    assert all(e["vi"] and not any("\u3400" <= c <= "\u9fff" for c in e["vi"]) for e in book.entries)
    assert [e["vi"] for e in book.entries[1:]] == ["Vân Hải Tông", "Bối Lạc Hổ", "Tiêu Viêm"]


def test_repeated_and_nested_names_listed_once(tmp_path):
    book = _book(tmp_path, "云海", "云海宗")
    assert book.terms_in("云海宗在哪？云海宗在此。") == [("云海宗", "Vân Hải Tông")]


def test_common_phrases_are_not_names_but_real_names_stay(tmp_path):
    from core.translator import is_ordinary
    for word in ("马上了", "驱魔", "驱魔师", "现实世界", "中国互联网", "妖怪", "大海", "迦叶佛陀时代", "末将", "槟榔树叶", "槟榔林", "地狱领主", "哥哥", "梁杰姑的哥哥", "祖宗", "印第安酋长"):
        assert is_ordinary(word), word
    for name in ("王林", "孙长老", "恒岳派", "朱雀城", "黑炎掌", "天逆珠子", "青云山", "长安城", "阿斯摩代", "欧洲", "摩西", "海龙王", "大明", "东海龙宫", "昆仑仙境", "逍遥山庄"):
        assert not is_ordinary(name), name
    assert Glossary(str(tmp_path / "g.json")).add("歐洲", "place")["vi"] == "Châu Âu"


def test_western_names_get_latin_spelling_only_when_sure():
    from core.translator import latin_names

    class Fake:
        def chat_json(self, prompt, schema):
            return {"伊内斯": "Ines", "豪格": "Haoge", "阿文": "无", "酋长": "No", "红山": "Red Hill"}

    assert latin_names(Fake(), ["伊内斯", "豪格", "阿文", "酋长", "红山"], "t") == {"伊内斯": "Ines"}


def test_counted_things_are_not_names():
    from core.translator import _is_count
    lines = ["八钉不可同时动", "第二钉解身", "九宗公约也在与他们争权"]
    assert _is_count("八钉", lines) and not _is_count("九宗", lines) and not _is_count("东海", lines)


def test_deleted_book_is_built_again(tmp_path):
    from core.pipeline import Pipeline
    line = Pipeline.__new__(Pipeline)
    line.folder, line.force, line.times = str(tmp_path), False, {}
    book, runs = tmp_path / "sổ" / "phim.json", []
    book.parent.mkdir()

    def work():
        runs.append(1)
        (tmp_path / "dialogue.json").write_text("[]", encoding="utf-8")
        Glossary(str(book)).save()
    for _ in range(2):
        line.step("ten_rieng", ["v"], ["dialogue.json", str(book)], work)
    assert len(runs) == 1
    book.unlink()
    line.step("ten_rieng", ["v"], ["dialogue.json", str(book)], work)
    assert len(runs) == 2 and book.is_file()
