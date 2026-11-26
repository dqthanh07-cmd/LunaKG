# LunaKG

<img src="branding/LunaMedia-logo.png" alt="Logo LunaKG" width="100">

LunaKG là ứng dụng Windows để phát nhạc, xem video, xử lý watermark và lồng tiếng từ văn bản hoặc phụ đề.

## Tải xuống

**Phiên bản mới nhất: 1.0.0** · Windows x64

[Tải bộ cài LunaKG-Setup.exe](https://github.com/dqthanh07-cmd/LunaKG/releases/download/v1.0.0/LunaKG-Setup.exe) · [Xem các bản phát hành](https://github.com/dqthanh07-cmd/LunaKG/releases)

<p align="center">
  <a href="https://github.com/dqthanh07-cmd/LunaKG/releases/download/v1.0.0/LunaKG-Setup.exe"><img src="branding/LunaKG-download-qr.png" alt="QR tải bộ cài LunaKG 1.0.0 cho Windows x64" width="180"></a><br>
  Quét mã bằng điện thoại để tải bộ cài Windows x64.
</p>

- **Trình phát** dùng LibVLC, có playlist, mục yêu thích, lời bài hát `.lrc`, EQ 10 dải và hẹn giờ ngủ.
- **YouTube** hỗ trợ tìm kiếm, phát và tải qua `yt-dlp` và FFmpeg.
- **Xóa watermark** hỗ trợ khoanh vùng, nhận diện theo thời gian và ba chế độ xử lý Siêu Tốc, Cân Bằng và AI.
- **Voice Studio** hỗ trợ đọc văn bản, lồng tiếng video, ghi âm từ micro và lưu hồ sơ giọng mẫu.

## Chạy từ mã nguồn

Cần Windows x64 và .NET 10 SDK có hỗ trợ WPF. Các thư viện .NET được khôi phục từ NuGet khi build.

```powershell
dotnet run --project .\src\LunaMedia.Player\LunaMedia.Player.csproj
```

Tính năng YouTube, xóa watermark và Voice Studio có thêm phụ thuộc. Cài Python, `ffmpeg` và `ffprobe` để chạy từ `PATH` khi cần các tính năng đó. Các gói Python được liệt kê trong [Watermark Remover](tools/watermark_remover/requirements.txt) và [Voice Studio](tools/voice_studio/requirements.txt). Chế độ AI của Watermark Remover dùng Git khi tải ProPainter trong lần thiết lập đầu tiên.

## Xóa watermark

Chế độ AI cần Python có cài PyTorch và các gói trong `tools/watermark_remover/requirements.txt`. Nếu thiếu PyTorch, ứng dụng sẽ hiện hướng dẫn cài bằng đúng Python đang được gọi; mã ProPainter và model weights chỉ được tải sau khi kiểm tra này thành công.

Chế độ AI xử lý theo vùng và có thể chạy chậm khi thiếu GPU CUDA. Thời gian xử lý phụ thuộc vào độ dài video, độ phân giải, kích thước vùng khoanh và phần cứng. Nhật ký `[Perf]` cho biết thời gian xử lý và thời gian chờ đọc hoặc ghi.

Cả hai nút “Quét toàn khung” và “Trong vùng khoanh” đều quét kỹ nhiều mốc dọc video (nút sau chỉ quét bên trong vùng đã khoanh). Các watermark xuất hiện ở những thời điểm khác nhau (ví dụ chữ mở đầu và logo cố định về sau) được tách thành vùng riêng, mỗi vùng có khoảng giây riêng, thay vì gộp thành một hộp lớn. Logo đứng yên không bị đánh dấu “chuyển động” chỉ vì bộ dò trượt nhầm vài khung lúc chuyển cảnh, và các vùng chưa được dò xác nhận theo thời gian sẽ không bị áp lên toàn video. Watermark lặp lại ở nhiều mốc được ưu tiên hơn mảng nhiễu do nền chuyển động, và hộp được nới để ôm cả icon sáng màu đứng cạnh chữ (ví dụ biểu tượng cạnh tên thương hiệu). Khi camera đứng yên, vật trong cảnh (chậu cây, tranh treo tường…) cũng đứng yên giống watermark. Vì vậy mỗi vùng được kiểm tra xem có phải lớp phủ không:
- **Được giữ:** vùng giữ nguyên trong khi xung quanh thay đổi, hoặc vùng xuất hiện/biến mất trong khi xung quanh không đổi.
- **Bị bỏ:** vùng luôn thay đổi cùng xung quanh.
- **Bị đẩy xuống cuối danh sách:** vùng chỉ thấy ở một mốc, vì không đủ bằng chứng.

Trường hợp video chỉ có một cảnh và logo hiện suốt thì không phân biệt được bằng cách này, nên hãy kiểm tra lại danh sách vùng trước khi xử lý.

Tùy chọn nâng cao: bộ dò có thể dùng mô hình ONNX đặt trong `tools/watermark_remover/models/` (tên tệp chứa `watermark`, `yolo`, `det`, `ocr` hoặc `dbnet`, cần `onnxruntime`). Các mô hình ONNX tùy chọn do người dùng cung cấp.

Góc phải thanh tiêu đề cửa sổ Xóa Watermark hiển thị % CPU, RAM và GPU toàn hệ thống, cập nhật mỗi giây (vàng khi ≥ 70%, đỏ khi ≥ 90%; di chuột để xem chi tiết GB RAM). Số liệu lấy từ API Windows (GetSystemTimes, GlobalMemoryStatusEx và bộ đếm hiệu năng "GPU Engine" giống Task Manager); nếu máy không có bộ đếm GPU, ô GPU hiện “—”.

## Voice Studio (giọng đọc AI)

Voice Studio đọc văn bản hoặc phụ đề `.srt` thành giọng nói và có thể lồng tiếng vào video. Có 3 engine; mỗi engine chỉ được cài khi bạn bấm nút “Cài đặt” tương ứng (gói trong `tools/voice_studio/requirements.txt`):

| Engine | Cách chạy | Giọng có sẵn |
|---|---|---|
| **Piper** | Offline, chạy trên CPU | **Tiếng Việt:** Vais1000, 25h Single.<br>**Tiếng Anh:** Kristin, Norman, Joe (Mỹ); Cori, Alba (Anh) |
| **Edge-TTS** | Cần Internet | **Tiếng Việt:** Hoài My, Nam Minh.<br>**Tiếng Anh:** Ava, Andrew, Emma, Brian, Jenny, Aria, Guy (Mỹ); Sonia, Ryan (Anh); Natasha (Úc).<br>**Khác:** Nhật, Hàn |
| **OmniVoice** | Chạy cục bộ sau khi có mô hình, ưu tiên GPU CUDA | Tạo giọng từ mẫu 3–15 giây hoặc mô tả giọng bằng chữ, hỗ trợ tiếng Việt và tiếng Anh |

- **Piper:** mỗi giọng được tải từ Hugging Face (`rhasspy/piper-voices`) ở lần dùng đầu, khoảng 60–110 MB, và lưu tại `%LOCALAPPDATA%\LunaMedia\models\voice\piper`.
  - Giọng tiếng Anh chỉ gồm loại có giấy phép thoáng: Kristin, Norman, Cori là public domain; Joe là CC0; Alba là CC BY 4.0.
  - Các giọng `lessac` (và giọng train tiếp từ nó, như `libritts_r`) chỉ được dùng cho nghiên cứu, phi thương mại, nên không được đưa vào.
- **Edge-TTS:** gửi văn bản tới dịch vụ đọc của Microsoft, nên cần mạng.
  - Các giọng ghi “đọc được Việt + Anh” (Ava, Andrew, Emma, Brian) là giọng Multilingual, đọc tự nhiên câu trộn hai thứ tiếng.
- **Ghi âm giọng mẫu:** trong mục OmniVoice, bấm **Ghi âm** để thu từ micro mặc định của Windows. Nói ít nhất 3 giây rồi bấm **Dừng ghi** hoặc chờ tự dừng sau 15 giây. Voice Studio chọn bản thu WAV làm mẫu. Bấm **Lưu hồ sơ** để giữ mẫu cho lần sau.
- **Lồng tiếng theo `.srt`:** model Piper/OmniVoice chỉ được nạp một lần cho cả tệp phụ đề, thay vì nạp lại ở mỗi câu.

## Định dạng âm thanh hỗ trợ

LunaKG hỗ trợ hơn 25 định dạng âm thanh từ phổ thông đến audiophile lossless và chiptune. Tệp MP4 có thể được mở trong thư viện; ứng dụng phát track âm thanh và hiển thị hình ngay trong cửa sổ chính nếu tệp có track video.
- **Phổ thông & Nén**: MP3, M4A, AAC, WMA, OGG (Vorbis), OPUS, MPC, SPX.
- **Lossless & Hi-Fi**: FLAC, ALAC, WAV, AIFF, APE (Monkey's Audio), WavPack (WV), TTA.
- **Audiophile High-Res DSD**: DSF, DFF (Direct Stream Digital DSD64/128/256).
- **Nhạc điện tử & Synthesizer**: MIDI (.mid, .midi), KAR, MKA.
- **Âm thanh đa kênh**: AC3, DTS, WEBA.

## Tạo file cài đặt EXE

Trên Windows x64, cài Inno Setup 7 rồi chạy lệnh sau từ thư mục gốc của dự án.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\installer\build.ps1
```

Nếu `ISCC.exe` nằm ở nơi khác, truyền đường dẫn đầy đủ qua tham số `-InnoSetupCompiler`. Bộ cài `dist\LunaKG-Setup.exe` chứa .NET runtime và LibVLC x64. Bản chạy trực tiếp nằm tại `dist\payload\LunaKG.exe` và dùng các tệp trong cùng thư mục. Playlist được lưu tại `%AppData%\LunaMedia\playlist_state.json` để giữ dữ liệu từ các bản trước.

## Kiểm thử

Xem [hướng dẫn kiểm thử](tests/README.md) và [danh sách testcase](tests/TEST_CASES.md). Báo cáo tự động được ghi vào `tests/reports/latest_report.md` trên máy chạy test.

## Đưa dự án lên GitHub

Đưa mã nguồn, tài liệu và tập lệnh build lên kho Git. `.gitignore` loại trừ file build, cache, báo cáo cục bộ và mô hình tải về. Nếu phát hành bộ cài, dùng GitHub Releases và kiểm tra điều kiện phân phối của các thư viện đi kèm. [Giới hạn tệp trên GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github#distributing-large-binaries)

## Giấy phép

Mã nguồn LunaKG dùng [MIT](LICENSE), © 2026 LunaCompany. Công cụ và mô hình bên thứ ba có giấy phép riêng. ProPainter được lấy riêng khi thiết lập tính năng AI và dùng [giấy phép S-Lab](https://github.com/sczhou/ProPainter/blob/main/LICENSE), có giới hạn với mục đích thương mại.

## Cấu trúc thư mục

```text
LunaKG/
├── src/LunaMedia.Player/       # Ứng dụng WPF
├── tools/                     # Voice Studio và xử lý watermark
├── tests/                     # Test tự động và danh sách testcase
├── branding/                  # Logo và icon Windows
├── installer/                 # Script build và cấu hình Inno Setup
└── LunaMedia.sln              # Solution Visual Studio
```
