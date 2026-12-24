"""Đo chất lượng một video đã chạy xong: python qa/check.py <mã thư mục trong work/> [thư mục output]
-> work/qa/<mã>.json (số đo + toàn bộ câu dịch) và work/qa/<mã>.jpg (hàng 1, 3 là bản gốc; hàng 2, 4 là bản ra)."""
import difflib
import glob
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
from core import media

key = sys.argv[1]; d = f"work/{key}"
os.makedirs("work/qa", exist_ok=True)
rd = lambda n: json.load(open(f"{d}/{n}", encoding="utf-8"))
out = next(p for p in glob.glob((sys.argv[2] if len(sys.argv) > 2 else "output") + "/*.mp4") if f"[{key}]" in p)
src = next(p for p in glob.glob(f"{d}/source.*") if not p.endswith((".json", ".part")))
a, b = media.probe(src), media.probe(out)
lines, plan, hard = rd("translated.json"), rd("plan.json"), rd("hardsub.json")
r = {"key": key, "seconds": round(a["duration"], 1), "size": [b["width"], b["height"]], "duration_diff": round(b["duration"] - a["duration"], 2),
     "lines": len(lines), "han_left": [x["vi"] for x in lines if re.search(r"[\u4e00-\u9fff]", x["vi"])],
     "logo_regions": rd("logo.json"), "hardsub_share": hard.get("share"), "hardsub_spans": len(hard["spans"])}
late = [p["start"] - x["start"] for p, x in zip(plan, lines)]
r["late_over_1s"] = sum(v > 1 for v in late); r["max_late"] = round(max(late), 2)
r["overlaps"] = sum(q["start"] < p["start"] + p["length"] - 0.02 for p, q in zip(plan, plan[1:]))
cps = [len(x["vi"]) / max(p["length"], .1) for x, p in zip(lines, plan)]
r["chars_per_sec_p95"] = round(float(np.percentile(cps, 95)), 1)
loud = subprocess.run(["ffmpeg", "-hide_banner", "-i", out, "-af", "ebur128=peak=true", "-vn", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
r["lufs"] = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", loud)[-1]); r["peak"] = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", loud)[-1])
from faster_whisper import WhisperModel
wave, first = media.read_audio(out, 16000, 1)[:, 0], max((p["start"] for p in plan), key=lambda t: sum(t <= q["start"] < t + 120 for q in plan))   # 2 phút nhiều thoại nhất
seg, info = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4).transcribe(wave[int(first * 16000):int((first + 120) * 16000)], beam_size=1, language=None)
heard = " ".join(s.text for s in seg); said = " ".join(x["vi"] for x, p in zip(lines, plan) if first <= p["start"] and p["start"] + p["length"] <= first + 120)
norm = lambda t: re.findall(r"\w+", t.lower())
r["heard_language"] = [info.language, round(info.language_probability, 2)]
r["heard_match"] = round(difflib.SequenceMatcher(None, norm(said), norm(heard), autojunk=False).ratio(), 2)
r["dialogue"] = [[round(x["start"], 1), x["zh"], x["vi"]] for x in lines]
json.dump(r, open(f"work/qa/{key}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# Ảnh so sánh: hàng trên bản gốc, hàng dưới bản ra, cùng thời điểm (giữa một câu thoại).
at = [lines[int(i)]["start"] + .4 for i in np.linspace(0, len(lines) - 1, 6)]
grab = lambda f, t: subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", f, "-frames:v", "1", "-vf", "scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
im = lambda f, t: np.frombuffer(grab(f, t), np.uint8).reshape(270, 480, 3)
rows = [np.hstack([im(f, t) for t in at[i:i + 3]]) for i in (0, 3) for f in (src, out)]
cv2.imencode(".jpg", np.vstack(rows))[1].tofile(f"work/qa/{key}.jpg")
print(json.dumps({k: v for k, v in r.items() if k != "dialogue"}, ensure_ascii=False))
