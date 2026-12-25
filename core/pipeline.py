"""Điều phối từ link đến video hoàn chỉnh. Mỗi bước có cache: chạy lại thì làm tiếp chỗ dở."""
import os
import re
import time
from typing import Any, Callable, Dict, List

from core import downloader, dubber, hardsub, logo, media, renderer, separator, subtitle, transcriber, translator, tts
from core.glossary import Glossary
from core.llm import LocalLLM
from core.utils import ToolError, fingerprint, log, read_json, write_json, write_text


def safe_name(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", text).strip(" .")[:80] or "video"


class Pipeline:
    def __init__(self, cfg: Dict[str, Any], force: bool = False):
        self.cfg, self.force = cfg, force
        self.folder = ""
        self.times: Dict[str, float] = {}

    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def step(self, name: str, inputs: Any, outputs: List[str], work: Callable[[], None]) -> str:
        """Chạy work() nếu đầu vào đã đổi hoặc thiếu file kết quả. Trả dấu vân để bước sau phụ thuộc vào."""
        mark, stamp = fingerprint(name, inputs), self.path(f".{name}.done")
        fresh = os.path.isfile(stamp) and read_json(stamp) == mark and all(os.path.isfile(self.path(o)) for o in outputs)
        if fresh and not self.force:
            log(f"{name}: đã có, bỏ qua", "Bước")
            return mark
        log(name, "Bước")
        started = time.time()
        work()
        write_json(stamp, mark)
        self.times[name] = round(time.time() - started, 1)
        return mark

    # ------------------------------------------------------------------ các bước
    def _transcribe(self, glossary: Glossary) -> None:
        lines = transcriber.transcribe(self.path("vocals.wav"), self.cfg["asr"], glossary.hotwords())
        if not lines:
            raise ToolError("Không nghe thấy lời thoại tiếng Trung nào trong video.")
        write_json(self.path("transcript.json"), lines)
        log(f"{len(lines)} câu thoại", "Nghe")

    def _hardsub(self, video: str, info: Dict[str, Any]) -> None:
        heard = read_json(self.path("transcript.json"))
        found = hardsub.find(video, info, self.cfg["subtitles"]["cover_original"], [(d["start"], d["end"]) for d in heard])
        write_json(self.path("hardsub.json"), found)
        script = [{**d, "zh": transcriber.simplified(d["zh"])} for d in hardsub.merge(heard, found["lines"], found.get("share", 0))]
        write_json(self.path("script.json"), script)
        if script != heard:
            log(f"Đọc phụ đề tiếng Trung in sẵn làm lời thoại: {len(script)} câu (nghe được {len(heard)})", "Phụ đề")

    def _names(self, glossary: Glossary, meta: Dict[str, Any]) -> None:
        cfg = self.cfg["translate"]
        lines = [{**d, "zh": glossary.canonicalize(d["zh"])} for d in read_json(self.path("script.json"))]
        llm = LocalLLM(cfg["names_repo"], cfg["names_file"], cfg["gpu_layers"])
        try:
            texts = [d["zh"] for d in lines]
            if self.cfg["translate"]["setting"] == "auto" and not os.path.isfile(self.setting_file):
                write_text(self.setting_file, translator.find_setting(llm, texts, meta["title"]))
            # Phim cổ trang giữ âm Hán Việt; phim hiện đại hoặc bối cảnh phương Tây thì trả tên Tây về chữ Latin.
            translator.update_glossary(llm, glossary, texts, meta["title"], meta["key"], foreign=self._setting() == "hien_dai" or bool(translator.WESTERN.search("".join(texts))))
        finally:
            llm.close()
        glossary.save()
        # Tên vừa học được dùng để sửa luôn các câu nghe nhầm chữ đồng âm.
        write_json(self.path("dialogue.json"), [{**d, "zh": glossary.canonicalize(d["zh"])} for d in lines])

    @property
    def setting_file(self) -> str:
        return os.path.join(self.cfg["paths"]["glossary_dir"], safe_name(self.cfg["series"]) + ".xung-ho.txt")

    def _setting(self) -> str:
        """Xưng hô của bộ phim: theo cấu hình, hoặc theo lựa chọn đã ghi cạnh sổ tên từ tập đầu."""
        value = self.cfg["translate"]["setting"]
        if value == "auto" and os.path.isfile(self.setting_file):
            with open(self.setting_file, encoding="utf-8") as f:
                value = f.read().strip()
        return value if value in translator.SETTINGS else "co_trang"

    def _translate(self, glossary: Glossary) -> None:
        cfg = self.cfg["translate"]
        llm = LocalLLM(cfg["repo"], cfg["file"], cfg["gpu_layers"])
        try:
            lines = translator.translate_lines(llm, read_json(self.path("dialogue.json")), glossary, cfg, self._setting())
        finally:
            llm.close()
        write_json(self.path("translated.json"), lines)

    def _dub(self, info: Dict[str, Any]) -> None:
        lines, audio = read_json(self.path("translated.json")), self.cfg["audio"]
        clips = tts.synthesize([d["vi"] for d in lines], self.path("tts"), self.cfg["tts"])
        plan = dubber.schedule(lines, [c.size / media.SR for c in clips], info["duration"], float(self.cfg["tts"]["max_speed"]))
        media.write_wav(self.path("voice.wav"), dubber.build_voice(clips, plan, info["duration"]), media.SR)
        dubber.mix(self.path("voice.wav"), self.path("audio.wav"), info["duration"], audio, self.path("background.wav"))
        write_json(self.path("plan.json"), plan)

    def _clean_video(self, source: str) -> None:
        cfg = self.cfg["logo"]
        found = logo.detect(source, cfg)
        duration = media.probe(source)["duration"]
        if cfg["text"] and not cfg["regions"]:
            logo.add_text_marks(found, source, duration, "".join(d["zh"] for d in read_json(self.path("transcript.json"))))
        write_json(self.path("logo.json"), found["regions"])
        out = self.path("clean.mp4")
        if not found["regions"]:
            log("Không thấy logo hay watermark nào.", "Logo")
            if os.path.isfile(out):
                os.remove(out)
            return
        log(f"Xóa {len(found['regions'])} vùng: {found['regions']}", "Logo")
        logo.save_mask(found, self.path("logo_mask.png"))
        logo.remove_frames(source, out, self.path("logo_mask.png"), cfg, found.get("tracks", ()))
        before, after = logo.residual(source, found, cfg), logo.residual(out, found, cfg)
        log(f"Độ lộ logo {before:.2f} -> {after:.2f}", "Logo")
        texts = [r["text"] for r in found["regions"] if r.get("text")]
        if texts:
            log(f"Chữ watermark còn đọc được ở {logo.textmark.still_seen(out, duration, texts)}/10 khung kiểm tra.", "Logo")

    # ------------------------------------------------------------------ toàn bộ
    def run(self, url: str) -> Dict[str, Any]:
        cfg = self.cfg
        meta = downloader.resolve(url, cfg["paths"]["work_dir"], cfg["download"])
        log(f"{meta['title']} ({meta['site']}, giấy phép: {meta['license'] or 'không ghi'})", "Tải")
        self.folder = os.path.join(cfg["paths"]["work_dir"], meta["key"])
        source = downloader.download(meta["url"], self.folder, cfg["download"])
        info = media.probe(source)
        if not info["has_audio"]:
            raise ToolError("Video không có tiếng nên không có gì để lồng tiếng.")
        glossary = Glossary(os.path.join(cfg["paths"]["glossary_dir"], safe_name(cfg["series"]) + ".json"))

        a = self.step("tach_nhac", meta["key"], ["vocals.wav", "background.wav"], lambda: separator.separate(
            source, self.path("vocals.wav"), self.path("background.wav")))
        b = self.step("nghe", [a, cfg["asr"], "nghe lại chỗ sót, âm lượng chuẩn"], ["transcript.json"], lambda: self._transcribe(glossary))
        f, video = "", source
        if cfg["logo"]["enabled"]:
            f = self.step("xoa_logo", [meta["key"], cfg["logo"], "vá theo nét 2"], ["logo.json"], lambda: self._clean_video(source))
            if read_json(self.path("logo.json")):
                video = self.path("clean.mp4")
        g = self.step("phu_de_goc", [b, f, cfg["subtitles"]["cover_original"], "đọc chữ, bỏ quảng cáo, phụ đề chạy chữ"], ["hardsub.json", "script.json"],
                      lambda: self._hardsub(video, info))
        hard = read_json(self.path("hardsub.json"))
        t = cfg["translate"]
        c = self.step("ten_rieng", [g, t["names_file"], cfg["series"], "hai lượt, lọc từ thường 7, tên Tây, xưng hô"], ["dialogue.json", os.path.abspath(glossary.path)], lambda: self._names(glossary, meta))
        # Sửa tay một tên trong sổ -> chỉ các bước từ dịch trở đi chạy lại.
        names = glossary.terms_in("\n".join(d["zh"] for d in read_json(self.path("dialogue.json"))))
        d = self.step("dich", [c, names, self._setting(), "từ cổ trang 2, bề trên, câu cụt", {k: v for k, v in t.items() if k not in ("gpu_layers", "names_repo", "names_file")}],
                      ["translated.json"], lambda: self._translate(glossary))
        e = self.step("long_tieng", [d, cfg["tts"], cfg["audio"]], ["audio.wav", "plan.json"], lambda: self._dub(info))

        out = os.path.join(cfg["paths"]["output_dir"], f"{safe_name(meta['title'])} [{meta['key']}].mp4")

        def finish() -> None:
            items = subtitle.cues(read_json(self.path("translated.json")), read_json(self.path("plan.json")))
            write_text(os.path.splitext(out)[0] + ".srt", subtitle.to_srt(items))
            write_text(self.path("final.ass"), subtitle.to_ass(
                items, info, cfg["subtitles"], cfg["watermark"], hard["center"]))
            if hard["spans"]:
                write_text(self.path("cover.ass"), subtitle.cover_ass(hard, info))
            renderer.render(video, self.path("audio.wav"), self.path("final.ass"), out, info, cfg, hard)

        if not os.path.isfile(out):
            self.force = True
        self.step("dung_phim", [e, g, cfg["subtitles"], cfg["watermark"], cfg["video"]], [], finish)
        final = media.probe(out)
        if abs(final["duration"] - info["duration"]) > 0.5 or not final["has_audio"]:
            raise ToolError(f"Video ra không khớp video gốc: {final} so với {info}")
        log(f"XONG: {out}", "Tool")
        return {"output": out, "folder": self.folder, "times": self.times, "info": final}
