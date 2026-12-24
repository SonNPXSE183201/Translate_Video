"""Chạy thử nhiều phim liên tiếp rồi đo chất lượng: python qa/run_batch.py [thư mục kết quả] [file danh sách]"""
import json
import os
import re
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base = sys.argv[1] if len(sys.argv) > 1 else "."
rows = [r.split("|") for r in open(sys.argv[2] if len(sys.argv) > 2 else "qa/videos.txt", encoding="utf-8")
        if r.strip() and not r.startswith("#")]
os.makedirs("work/qa", exist_ok=True)
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": os.getcwd()}
for i, (link, series) in enumerate(((a.strip(), b.strip()) for a, b in rows), 1):
    started, logfile = time.time(), f"work/qa/{link.rsplit("/", 1)[-1][-11:]}.log"
    with open(logfile, "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, "studio.py", "run", link, "--series", "QA " + series, "--watermark", "Kênh Thử Nghiệm",
                               "--set", f"paths.output_dir={os.path.join(base, 'output')}",
                               "--set", f"paths.glossary_dir={os.path.join(base, 'glossary')}"], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    text = open(logfile, encoding="utf-8").read()
    names = re.findall(r"\[Sổ tên\] (.+)", text)
    print(f"== {i} {series} {link}: mã {code}, {time.time() - started:.0f}s", flush=True)
    if code:
        print("\n".join(line for line in text.splitlines() if "[LỖI]" in line or "[BỊ CHẶN]" in line) or text[-600:], flush=True)
        continue
    print("tên:", "; ".join(names) or "không có", flush=True)
    key = re.search(r"XONG: .*\[([^\[\]]+)\]\.mp4", text).group(1)
    subprocess.run([sys.executable, "-W", "ignore", "qa/check.py", key, os.path.join(base, "output")], env=env)
