"""Test phần không cần model: cấu hình, chia câu, dịch (model giả), xếp giọng, phụ đề, dựng hình."""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from core import downloader, dubber, media, renderer, subtitle, transcriber, translator
from core.config import load_config
from core.glossary import Glossary
from core.utils import BlockedError, ToolError


# ------------------------------------------------------------------ cấu hình
def test_config_override_and_validation():
    cfg = load_config(['watermark.text="A: B"', "watermark.opacity=0.3", "tts.max_speed=1.2"])
    assert (cfg["watermark"]["text"], cfg["watermark"]["opacity"], cfg["tts"]["max_speed"]) == ("A: B", 0.3, 1.2)
    for bad in ("watermark.opacity=2", "watermark.position=giua", "khong.co=1", "audio.background=xyz",
                "watermark.type=image", "thieu_dau_bang", "subtitles.cover_original=[0.9, 0.2]"):
        with pytest.raises(ToolError):
            load_config([bad])


@pytest.mark.parametrize("message", ["This video is DRM protected", "Private video. Sign in if you have access",
                                     "Fresh cookies are needed",
                                     "Sign in to confirm you’re not a bot"])
def test_blocked_sources_are_reported(message):
    assert isinstance(downloader.explain(message), BlockedError)


def test_ordinary_error_is_not_blocked():
    error = downloader.explain("HTTP Error 503 for https://x.y/watch?v=vipLogIn")
    assert isinstance(error, ToolError) and not isinstance(error, BlockedError)


def test_non_link_rejected():
    with pytest.raises(ToolError):
        downloader.probe("C:/phim.mp4", {"max_height": 1080})


# ------------------------------------------------------------------ chia câu
def words(*items):
    return [{"word": w, "start": a, "end": b} for w, a, b in items]


def test_split_on_punctuation_gap_and_length():
    out = transcriber.split_words(words(("你好。", 0, 1), ("王林", 1.1, 1.5), ("走了", 3.0, 3.5), ("，", 3.5, 3.6)))
    assert [d["zh"] for d in out] == ["你好。", "王林", "走了"]
    assert (out[1]["start"], out[1]["end"]) == (1.1, 1.5)
    long = transcriber.split_words(words(*[("字", i * 0.1, i * 0.1 + 0.1) for i in range(80)]))
    assert max(len(d["zh"]) for d in long) <= transcriber.MAX_CHARS
    assert "".join(d["zh"] for d in long) == "字" * 80


def seg(text, *items):
    return SimpleNamespace(text=text, no_speech_prob=0.1, avg_logprob=-0.2, compression_ratio=1.0,
                           words=[SimpleNamespace(word=w, start=a, end=b) for w, a, b in items])


def test_first_word_stranded_before_silence_rejoins_its_line():
    got = transcriber.segment_words(seg("老先生你好", ("老", 285.0, 285.4), ("先生", 317.1, 317.6), ("你好", 317.6, 318)))
    assert [d["zh"] for d in transcriber.split_words(got)] == ["老先生你好"]
    assert got[0]["start"] > 316


def test_whisper_phantom_credits_dropped_but_real_call_kept():
    assert transcriber.is_noise(seg("请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"))
    assert not transcriber.is_noise(seg("快来订阅我们吧"))


def test_traditional_becomes_simplified():
    assert transcriber.simplified("老鄉啊,我救了狼") == "老乡啊,我救了狼"


# ------------------------------------------------------------------ dịch bằng model giả
class FakeLLM:
    def __init__(self, batch, single=()):
        self.batch, self.single, self.prompts = list(batch), list(single), []

    def chat_json(self, prompt, schema, max_tokens=0):
        self.prompts.append(prompt)
        return self.batch.pop(0)

    def chat(self, prompt, schema=None, max_tokens=0, temperature=0):
        self.prompts.append(prompt)
        return self.single.pop(0)


CFG = {"batch_lines": 10, "chars_per_sec": 17, "polite": True}


def line(zh, start=0.0, end=5.0):
    return {"start": start, "end": end, "zh": zh}


@pytest.fixture
def glossary(tmp_path):
    book = Glossary(str(tmp_path / "so.json"))
    book.add("王林", "character")
    return book


def test_names_must_really_appear(tmp_path):
    book = Glossary(str(tmp_path / "so.json"))
    llm = FakeLLM([{"character": ["王林", "李慕婉", "他"], "place": []}, {"place": ["赵国", "长安城"]}])
    translator.update_glossary(llm, book, ["王林走了", "他是谁", "这里是赵国"], "phim", "v1")
    assert [(e["zh"], e["vi"], e["type"]) for e in book.entries] == [
        ("王林", "Vương Lâm", "character"), ("赵国", "Triệu Quốc", "place")]
    assert "已经找到：王林" in llm.prompts[1]


def test_common_nouns_are_not_names():
    assert [w for w in ("小花猫", "大熊", "老先生", "小毛驴", "妈妈", "苍蝇") if not translator.is_ordinary(w)] == []
    names = ("王林", "李慕婉", "萧炎", "云岚宗", "贝乐虎", "东郭先生", "北京", "长安", "乌坦城", "大牛")
    assert [w for w in names if translator.is_ordinary(w)] == []


def test_terms_are_sent_and_wrong_name_is_fixed(glossary):
    llm = FakeLLM([{"1": "Wang Lin đi rồi."}])
    out = translator.translate_lines(llm, [line("王林走了。")], glossary, CFG)
    assert out[0]["vi"] == "Vương Lâm đi rồi."
    assert "王林 翻译成 Vương Lâm" in llm.prompts[0]


def test_missing_line_and_leftover_chinese_are_retried(glossary):
    llm = FakeLLM([{"1": "", "2": "Chạy 快 lên"}], ["Xin chào.", "Chạy nhanh lên."])
    out = translator.translate_lines(llm, [line("你好。"), line("快跑。", 5, 9)], glossary, CFG)
    assert [d["vi"] for d in out] == ["Xin chào.", "Chạy nhanh lên."]


def test_name_still_missing_embeds_vietnamese_name(glossary):
    llm = FakeLLM([{"1": "Anh ấy đi rồi."}], ["Hắn đi rồi.", "Vương Lâm đi rồi."])
    assert translator.translate_lines(llm, [line("王林走了。")], glossary, CFG)[0]["vi"] == "Vương Lâm đi rồi."
    assert "Vương Lâm 走了" in llm.prompts[-1]


def test_untranslatable_line_stops_instead_of_silently_dropping(glossary):
    with pytest.raises(ToolError):
        translator.translate_lines(FakeLLM([{}], ["", "你好"]), [line("你好。")], glossary, CFG)


def test_too_long_line_gets_shorter_version(glossary):
    llm = FakeLLM([{"1": "Chúng ta phải nhanh chóng rời khỏi nơi này."}], ["Phải mau rời khỏi đây!"])
    out = translator.translate_lines(llm, [line("我们得赶快离开这里。", 0, 1), line("好。", 1, 2)][:1], glossary, CFG)
    assert out[0]["vi"] == "Phải mau rời khỏi đây!"


def test_cut_off_line_is_retried_but_never_stops_the_film(glossary):
    zh = "叫做愚公移山"
    good = "Gọi là Ngu Công dời núi"
    assert translator.translate_lines(FakeLLM([{"1": "Gọi là"}], [good]), [line(zh, 0, 9)], glossary, CFG)[0]["vi"] == good
    assert translator.translate_lines(FakeLLM([{"1": "Gọi là"}], ["Gọi là", "Gọi là"]), [line(zh, 0, 9)], glossary, CFG)[0]["vi"] == "Gọi là"
    # Bản rút ngắn làm mất ý thì giữ bản đủ ý.
    assert translator.translate_lines(FakeLLM([{"1": good}], ["Gọi là"]), [line(zh, 0, 0.5)], glossary, CFG)[0]["vi"] == good


# ------------------------------------------------------------------ xếp giọng
def test_schedule_never_overlaps_and_stays_inside_video():
    lines = [line("a", 1, 2), line("b", 2, 3), line("c", 9, 10)]
    plan = dubber.schedule(lines, [3.0, 1.0, 2.0], 10.0, 1.35)
    for cur, nxt in zip(plan, plan[1:]):
        assert cur["start"] + cur["length"] <= nxt["start"] + 1e-6
    assert plan[0]["start"] == 1 and plan[0]["speed"] == 1.35
    assert plan[-1]["start"] + plan[-1]["length"] <= 10.0 + 1e-6
    assert all(1 <= p["speed"] <= 1.35 for p in plan)


def test_build_voice_places_clip():
    tone = np.sin(np.arange(media.SR) * 0.05).astype(np.float32) * 0.5
    track = dubber.build_voice([tone], [{"start": 2.0, "speed": 1.25, "length": 0.8}], 5.0)
    assert track.size == 5 * media.SR
    active = np.flatnonzero(np.abs(track) > 0.05) / media.SR
    assert 1.95 < active[0] < 2.1 and 2.7 < active[-1] < 2.9


# ------------------------------------------------------------------ phụ đề
def test_cues_split_long_text_and_srt_clock():
    text = " ".join(["từ"] * 80)
    items = subtitle.cues([{"vi": text}], [{"start": 3599.5, "length": 8.0}])
    assert all(len(c["rows"]) <= 2 for c in items) and len(items) > 1
    assert " ".join(r for c in items for r in c["rows"]) == text
    assert items[-1]["end"] == pytest.approx(3607.5)
    assert "00:59:59,500 -->" in subtitle.to_srt(items)


# ------------------------------------------------------------------ dựng hình thật bằng ffmpeg
def clip(path, extra=()):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=25:d=2", *extra,
                    str(path)], check=True)


def frame(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(360, 640).astype(int)


@pytest.mark.parametrize("kind", ["text", "image"])
def test_render_burns_subtitle_and_watermark(tmp_path, kind):
    folder = tmp_path / "Dự án [phim]"
    folder.mkdir()
    clip(folder / "in.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", str(folder / "a.wav")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=80x40", "-frames:v", "1",
                    str(folder / "logo.png")], check=True)
    cfg = load_config([])
    cfg["watermark"].update(type=kind, text="Kênh Thử", image=str(folder / "logo.png"), size=0.1, opacity=1.0)
    info = media.probe(str(folder / "in.mp4"))
    items = [{"start": 0.0, "end": 2.0, "rows": ["Xin chào các bạn"]}]
    ass = folder / "final.ass"
    ass.write_text(subtitle.to_ass(items, info, cfg["subtitles"], cfg["watermark"]), encoding="utf-8")
    out = folder / "ra.mp4"
    renderer.render(str(folder / "in.mp4"), str(folder / "a.wav"), str(ass), str(out), info, cfg, {"spans": [], "center": None})
    image = frame(out)
    assert image[270:, 480:].max() > 180                     # watermark góc dưới phải
    assert image[290:350, 200:440].max() > 180               # phụ đề giữa dưới
    assert image[:180, :320].max() < 80                      # chỗ khác giữ nguyên
    done = media.probe(str(out))
    assert done["has_audio"] and abs(done["duration"] - 2) < 0.1


@pytest.mark.parametrize("mode", ["remove", "keep", "replace"])
def test_mix_modes(tmp_path, mode):
    t = np.arange(4 * media.SR) / media.SR
    voice = np.where(t < 2, 0.3 * np.sin(2 * np.pi * 300 * t), 0).astype(np.float32)
    media.write_wav(str(tmp_path / "v.wav"), voice, media.SR)
    media.write_wav(str(tmp_path / "bg.wav"), (0.3 * np.sin(2 * np.pi * 2000 * t)).astype(np.float32), media.SR)
    cfg = {"background": mode, "bgm_file": str(tmp_path / "bg.wav"), "background_db": -16, "lufs": -14}
    dubber.mix(str(tmp_path / "v.wav"), str(tmp_path / "o.wav"), 4.0, cfg, str(tmp_path / "bg.wav"))
    out = media.read_audio(str(tmp_path / "o.wav"), media.SR, 1)[:, 0]
    assert abs(out.size / media.SR - 4) < 0.01
    tail = np.abs(np.fft.rfft(out[int(2.5 * media.SR):int(3.5 * media.SR)]))[1950:2050].max()
    assert (tail < 5) if mode == "remove" else (tail > 50)   # remove: tuyệt đối không còn tiếng nền


def test_two_row_cue_is_balanced():
    text = "Một con gấu to không tắm, người bốc mùi hôi"
    rows = subtitle.cues([{"vi": text}], [{"start": 0.0, "length": 2.0}])[0]["rows"]
    assert " ".join(rows) == text and len(rows) == 2 and abs(len(rows[0]) - len(rows[1])) <= 8


def test_polite_pronouns_keep_other_words():
    assert translator.polite("Mày lừa tao, tao không tin mày.") == "Ngươi lừa ta, ta không tin ngươi."
    assert translator.polite("Lông mày thanh tao, tại sao mày mò?") == "Lông mày thanh tao, tại sao mày mò?"


def test_missed_speech_is_found_and_grouped():
    lines = [{"start": 10.0, "end": 12.0}, {"start": 30.0, "end": 31.0}]
    speech = [(2.0, 4.0), (4.5, 6.0), (9.9, 12.2), (20.0, 20.3), (29.0, 31.0)]
    assert transcriber.missed_speech(speech, lines) == [(2.0, 6.0)]   # đã có chữ hoặc quá ngắn thì bỏ qua


@pytest.mark.parametrize("text,bad", [("使用简体中文和标点符号。", True), ("感谢观看,下次见!", True), ("谢谢观看", True),
                                      ("谢谢你救了我", False), ("我们下次见", False)])
def test_phantom_lines(text, bad):
    seg = SimpleNamespace(text=text, no_speech_prob=0.1, avg_logprob=-0.3, compression_ratio=1.0)
    assert transcriber.is_noise(seg) is bad


def test_quiet_film_is_raised_and_silence_kept():
    t = np.arange(16_000 * 4) / 16_000
    speech = np.where(t < 2, np.sin(2 * np.pi * 200 * t), 0).astype(np.float32)
    quiet, normal = transcriber.louder(speech * 0.004), transcriber.louder(speech * 0.4)
    assert abs(np.sqrt((quiet[:32_000] ** 2).mean()) - 0.12) < 0.01 and np.allclose(quiet, normal, atol=1e-3)
    assert not transcriber.louder(np.zeros(16_000, np.float32)).any()


def test_one_pronoun_pair_for_the_whole_film():
    assert translator.polite("Tôi không cưỡi ngươi nữa, chúng tôi đi đây.") == "Ta không cưỡi ngươi nữa, bọn ta đi đây."
    assert translator.polite("Bề tôi nghe lệnh, trời tối rồi.") == "Bề tôi nghe lệnh, trời tối rồi."
    assert translator.polite("Ngươi chờ tao, chúng ta cùng đi.", "hien_dai") == "Cậu chờ tôi, chúng ta cùng đi."
    assert translator.polite("Con ngươi của nó sáng lên.", "hien_dai") == "Con ngươi của nó sáng lên."


@pytest.mark.parametrize("message, tries", [("HTTP Error 403: Forbidden", 3), ("Sign in to confirm you're not a bot", 1)])
def test_download_retries_only_temporary_errors(tmp_path, monkeypatch, message, tries):
    import yt_dlp
    calls = []

    class Fake:
        def __init__(self, opts): self.out = opts["outtmpl"]
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def download(self, urls):
            calls.append(1)
            if len(calls) < 3:
                raise yt_dlp.utils.DownloadError(message)
            open(self.out.replace("%(ext)s", "mkv"), "w").close()

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    monkeypatch.setattr(downloader, "RETRY_WAITS", (0, 0, 0))
    if tries == 1:
        with pytest.raises(ToolError):
            downloader.download("https://x/y", str(tmp_path), {"max_height": 1080})
    else:
        assert downloader.download("https://x/y", str(tmp_path), {"max_height": 1080}).endswith("source.mkv")
    assert len(calls) == tries


def test_period_terms_are_hinted_but_names_win(tmp_path):
    from core.glossary import Glossary
    book = Glossary(str(tmp_path / "g.json"))
    book.add("孙长老", "character")
    block = translator._terms_block(book, "末将领命，孙长老。")
    assert "末将 翻译成 mạt tướng" in block and "领命 翻译成 tuân lệnh" in block and "\n长老 翻译成" not in block


@pytest.mark.parametrize("zh, vi, want", [
    ("好师傅你小心", "Được rồi sư phụ, cậu cẩn thận nhé", "Được rồi sư phụ, người cẩn thận nhé"),
    ("你师傅在哪", "Sư phụ cậu ở đâu", "Sư phụ cậu ở đâu"),
    ("您想起来了", "Cậu nhớ ra rồi", "Ngài nhớ ra rồi"),
    ("妈妈，你看", "Mẹ ơi, cậu xem", "Mẹ ơi, mẹ xem")])
def test_elders_are_not_called_cau(zh, vi, want):
    assert translator.polite(vi, "hien_dai", zh) == want
