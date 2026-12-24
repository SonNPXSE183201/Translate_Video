#!/bin/bash
# Colab (đã kết nối Drive): chạy thử các phim trong qa/videos.txt ở chế độ nền, lưu vào "<thư mục Drive>/Chạy thử".
cd /content/Translate_Video || exit 1
DATA="/content/drive/MyDrive/Dự án truyện/Translate Video"
[ -d "$DATA" ] || { echo "Không thấy thư mục Drive: $DATA"; exit 1; }
OUT="$DATA/Chạy thử"
mkdir -p "$OUT/so_do"
pkill -f qa/run_batch.py; pkill -f "studio.py run"; sleep 2
rm -f "$OUT"/glossary/QA*   # sổ tên của lần chạy thử trước
nohup setsid .venv/bin/python -u qa/run_batch.py "$OUT" > /content/batch.log 2>&1 &
# Chép số đo + ảnh so sánh + nhật ký sang Drive mỗi phút.
nohup setsid bash -c 'while true; do cp -u work/qa/* "$0/so_do/"; cp /content/batch.log "$0/so_do/batch.txt"; pgrep -f qa/run_batch.py > /dev/null || break; sleep 60; done; cp -u work/qa/* "$0/so_do/"; cp /content/batch.log "$0/so_do/batch.txt"' "$OUT" > /dev/null 2>&1 &
sleep 5; ls "$DATA"; pgrep -af "studio.py run" | head -2
