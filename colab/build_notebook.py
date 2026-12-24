"""Sinh Translate_Video_Colab.ipynb từ mã bên dưới: python colab/build_notebook.py"""
import json
import os

INTRO = """# 🎬 Translate Video: link phim 3D tiếng Trung → video lồng tiếng + phụ đề tiếng Việt

1. `Runtime → Change runtime type → T4 GPU`
2. Dán link vào ô 2 rồi `Runtime → Run all`, cho phép kết nối Drive khi được hỏi.

Video, phụ đề và **sổ tên nhân vật** nằm trong `Dự án truyện/Translate Video` trên Drive nên lần sau tên vẫn giữ nguyên.
Mọi AI chạy ngay trên máy Colab, không cần khóa API. Chỉ dùng với video bạn có quyền chỉnh sửa."""

SETUP = '''#@title 1. Kết nối Drive + cài tool (vài phút ở lần đầu mỗi phiên)
import os, subprocess
LUU_VAO_DRIVE = True  #@param {type:"boolean"}
THU_MUC_DRIVE = "Dự án truyện/Translate Video"  #@param {type:"string"}
TOOL = "/content/Translate_Video"
REPO = "https://github.com/SonNPXSE183201/Translate_Video.git"
if LUU_VAO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA = os.path.join("/content/drive/MyDrive", THU_MUC_DRIVE)
    if not os.path.isdir(DATA):
        raise SystemExit(f"Không thấy thư mục trên Drive: {DATA}. Sửa THU_MUC_DRIVE cho đúng.")
else:
    DATA = "/content/ket_qua"
if os.path.isdir(TOOL + "/.git"):
    subprocess.run(["git", "-C", TOOL, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, TOOL], check=True)
%cd {TOOL}
!python install.py'''

RUN = '''#@title 2. Dán link và chạy
LINK = ""  #@param {type:"string"}
TEN_BO_PHIM = "chung"  #@param {type:"string"}
WATERMARK = "Kênh của tôi"  #@param {type:"string"}
VI_TRI = "bottom-right"  #@param ["top-left", "top-right", "bottom-left", "bottom-right", "center"]
DO_MO = 0.6  #@param {type:"slider", min:0, max:1, step:0.05}
GIONG_DOC = "Ngọc Huyền"  #@param {type:"string"}
NHAC_NEN = "remove"  #@param ["remove", "keep"]
import subprocess
if not LINK.strip():
    raise SystemExit("Hãy dán link video vào ô LINK.")
cmd = [".venv/bin/python", "-u", "studio.py", "run", LINK.strip(), "--series", TEN_BO_PHIM, "--watermark", WATERMARK,
       "--set", f"watermark.position={VI_TRI}", "--set", f"watermark.opacity={DO_MO}",
       "--set", f"tts.voice={GIONG_DOC}", "--set", f"audio.background={NHAC_NEN}",
       "--set", f"paths.output_dir={DATA}/output", "--set", f"paths.glossary_dir={DATA}/glossary"]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
for line in proc.stdout:
    print(line, end="")
if proc.wait():
    raise SystemExit(f"Dừng với mã {proc.returncode}, xem dòng [LỖI] / [BỊ CHẶN] ở trên.")'''


def cell(kind: str, source: str) -> dict:
    base = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


if __name__ == "__main__":
    book = {"nbformat": 4, "nbformat_minor": 0, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [cell("markdown", INTRO), cell("code", SETUP), cell("code", RUN)]}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Translate_Video_Colab.ipynb")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(book, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
