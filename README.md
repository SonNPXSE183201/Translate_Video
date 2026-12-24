# 🎬 Translate Video

Một lệnh: **link phim hoạt hình 3D tiếng Trung → video lồng tiếng Việt + phụ đề tiếng Việt**, đã bỏ nhạc nền và logo gốc, có watermark của bạn.
Mọi AI chạy cục bộ (máy bạn hoặc Google Colab), không cần khóa API, không tốn phí dịch.

> Chỉ dùng với video bạn có quyền chỉnh sửa. Gỡ logo/watermark của người khác khi chưa được phép có thể vi phạm bản quyền.

## Chạy trên Google Colab

Mở [colab/Translate_Video_Colab.ipynb](https://colab.research.google.com/github/SonNPXSE183201/Translate_Video/blob/main/colab/Translate_Video_Colab.ipynb), chọn GPU T4, dán link, `Run all`.
Video, phụ đề và sổ tên nằm trong Drive `Dự án truyện/Translate Video/` (`output/`, `glossary/`).

## Chạy trên máy (Windows / Linux, cần ffmpeg, Node.js; nên có GPU NVIDIA)

```bash
python install.py                       # tạo .venv và cài mọi thứ
.venv\Scripts\python studio.py run "<link>" --series "Tên bộ phim" --watermark "Tên kênh"
.venv\Scripts\python studio.py check    # kiểm tra môi trường
.venv\Scripts\python -m pytest -q       # test
.venv\Scripts\python qa/run_batch.py    # chạy thử 10 phim trong qa/videos.txt rồi đo chất lượng
```

Trên Linux thay `.venv\Scripts\python` bằng `.venv/bin/python`. Lần đầu tải khoảng 12 GB model.
Kết quả: `output/<tên> [<mã>].mp4` và `.srt`. Chạy lại cùng link thì làm tiếp từ bước dở.

## Các bước

| Bước | Công cụ | Ghi chú |
|---|---|---|
| Tải | yt-dlp | mọi trang yt-dlp hỗ trợ; gặp DRM, đăng nhập, xác minh bot thì dừng và báo lý do |
| Tách giọng | HTDemucs | giọng sạch giúp nghe đúng hơn |
| Nghe | Whisper large-v3 (faster-whisper) | được mớm sẵn tên trong sổ tên |
| Tên riêng | Qwen3.5-4B + bảng âm Hán-Việt | model chỉ *tìm* tên; cách đọc Việt lấy từ bảng nên không bao giờ đổi |
| Dịch | Hy-MT3-7B | dịch theo ngữ cảnh, kiểm lại từng câu: sót chữ Hán, sai tên, quá dài thì dịch lại |
| Lồng tiếng | VieNeu-TTS v3 Turbo | câu dài đọc nhanh tối đa 1,35 lần, không chồng câu |
| Xóa logo, watermark | trung vị gradient + RapidOCR + LaMa | logo ở bốn góc (cả logo mờ, nhiều logo); **chữ watermark ở bất cứ đâu, kể cả chữ mờ trôi khắp hình**: đọc chữ lặp lại qua nhiều cảnh rồi bám theo để vá; máy không có GPU dùng nội suy viền (nhòe hơn) |
| Phụ đề in sẵn | RapidOCR | nếu là chữ Trung thì **đọc luôn làm lời thoại** (đúng chữ, đúng tên hơn nghe), Whisper chỉ bù chỗ không có phụ đề; phụ đề chạy từng 2–6 chữ thì dùng câu nghe được; dòng quảng cáo của kênh gốc bị che nhưng không đọc; sau đó làm mờ đúng ô chữ, phụ đề Việt nằm đúng chỗ đó |
| Dựng | ffmpeg | phụ đề in vào hình + watermark của bạn |

## Sổ tên riêng: một nhân vật chỉ có một tên

Mỗi bộ phim (`--series`) có một file `glossary/<tên bộ phim>.json`, dùng lại cho mọi tập:

```json
{ "zh": "王林", "vi": "Vương Lâm", "type": "character", "aliases": ["王琳"], "locked": false }
```

- Xưng hô cũng thống nhất: tập đầu tự nhận bối cảnh cổ trang (ta – ngươi) hay hiện đại (tôi – cậu), ghi vào `glossary/<tên bộ phim>.xung-ho.txt`; đổi bằng `translate.setting`.
- Gặp lại tên cũ thì dùng đúng tên Việt đã ghi. Whisper nghe ra chữ đồng âm (王琳) cũng được nhận về 王林 và ghi vào `aliases`.
- Tên Trung ghi theo âm Hán Việt (阿文 → A Văn); tên phương Tây trong phim hiện đại hoặc bối cảnh Âu Mỹ trả về chữ Latin (伊内斯 → Ines).
- Muốn đổi tên: sửa `vi`, đặt `"locked": true`, chạy lại link. Chỉ các bước từ dịch trở đi làm lại.
- Hai nhân vật khác nhau nhưng đồng âm: tự thêm một mục riêng cho mỗi người.
- Các tập của cùng một phim phải dùng **cùng `--series`**.

## Cấu hình

Mọi tham số nằm trong [config.yaml](config.yaml) (có chú thích). Đổi tạm bằng `--set`, đổi lâu dài bằng `config.local.yaml` (không lên git):

```bash
--set watermark.position=top-right --set watermark.opacity=0.4 --set watermark.size=0.04
--set watermark.type=image --set watermark.image=logo.png --set watermark.size=0.12
--set tts.voice="Xuân Vĩnh"
--set audio.background=keep                  # giữ nhạc + hiệu ứng gốc (watermark âm thanh có thể còn)
--set audio.background=replace --set audio.bgm_file=nhac.mp3
--set logo.regions="[[0.02, 0.03, 0.15, 0.1]]"   # tự chỉ vùng logo nếu dò sót
--set subtitles.cover_original=null              # giữ phụ đề in sẵn (mặc định auto: tự tìm và che)
--set subtitles.cover_original="[0.84, 0.95]"    # tự chỉ dải cần che nếu dò sót
```

Video cần đăng nhập (và bạn có quyền xem): chép `.env.example` thành `.env`, đặt `TV_COOKIES_FILE`.

## Giới hạn

- Logo hình (không phải chữ) mà di chuyển thì chưa tự gỡ được; logo hình đứng yên ngoài bốn góc cần `logo.regions`.
- Chữ watermark nằm đè đúng lên mắt, miệng nhân vật thì chỗ vá có thể hơi lệch nét.
- Phụ đề gốc được che bằng ô mờ, không vẽ lại nền phía sau chữ.
- Một giọng đọc cho cả phim, chưa phân vai.
- Mặc định bỏ toàn bộ tiếng gốc nên hiệu ứng âm thanh cũng mất.

## Thành phần bên thứ ba

yt-dlp, Whisper, HTDemucs, VieNeu-TTS, Hy-MT3 và Qwen3.5 (Apache-2.0), LaMa và RapidOCR (Apache-2.0), font Be Vietnam Pro (OFL),
bảng Hán-Việt [ph0ngp/hanviet-pinyin-wordlist](https://github.com/ph0ngp/hanviet-pinyin-wordlist) (MIT).
