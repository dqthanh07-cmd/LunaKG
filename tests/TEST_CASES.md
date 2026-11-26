# Danh Sách 45 Test Case Kiểm Thử LunaMedia

Tài liệu này tổng hợp toàn bộ **45 Test Case (`TC-01` → `TC-45`)** thuộc **7 phân hệ** của ứng dụng **LunaMedia**, phân tách rõ giữa kiểm thử tự động (`.NET xUnit`, `Python unittest`, `PowerShell`) và kiểm thử thủ công trên giao diện/thiết bị thực.

> **Lưu ý chỉnh sửa**: Bạn có thể trực tiếp cập nhật cột **Trạng thái**, bổ sung kịch bản mới hoặc chỉnh thông số kỳ vọng trong bảng bên dưới mà không ảnh hưởng đến mã nguồn ứng dụng.

---

## 1. Phân hệ Phát nhạc, Video & Bộ cân bằng EQ (`TC-01` – `TC-04`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-01` | Phát nhạc & Video | Thủ công (UI) | Phát, Tạm dừng, Tiếp tục và Dừng các định dạng MP3, FLAC, WAV, OPUS, MP4 qua LibVLC. | Âm thanh/video phát mượt, nút Play/Pause, thanh tiến độ và thời lượng đồng bộ đúng. | Chưa chạy tự động |
| `TC-02` | Phát nhạc & Video | Thủ công (UI) | Kéo thanh tua (Seek), nhấn Trước/Sau, bật chế độ Lặp (Off / All / One). | Vị trí phát nhảy đúng mốc tua, chuyển bài không lỗi, chế độ lặp hoạt động đúng chu kỳ. | Chưa chạy tự động |
| `TC-03` | Phát nhạc & Video | Tự động (xUnit) | Khởi tạo `Track` với đường dẫn rỗng, bật `IsFavorite`, cập nhật `Duration = 125s`. | Tên mặc định `"Không có tiêu đề"`, định dạng `"AUDIO"`, `FormattedDuration == "2:05"`, bắn `PropertyChanged` đầy đủ (`PlaylistAndMetadataTests`). | Tự động (xUnit) |
| `TC-04` | Phát nhạc & Video | Thủ công (UI) | Mở tab `Bộ cân bằng EQ`, bật EQ, đổi preset (`Vocal`, `BassBoost`), kéo slider dải tần rồi nhấn Reset. | Âm sắc thay đổi theo preset, nhãn badge EQ cập nhật trên sidebar, Reset đưa mọi thanh về `0 dB`. | Chưa chạy tự động |

---

## 2. Phân hệ Lời bài hát & Hẹn giờ ngủ (`TC-05` – `TC-08`, `TC-12` – `TC-13`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-05` | Lời bài hát & Hẹn giờ | Tự động (xUnit) | Phân tích chuỗi `.lrc` có đa mốc `[00:10.00][00:25.50]`, thẻ `[offset:500]` và nạp tệp `.lrc` UTF-8 có BOM đi kèm bài hát. | Sắp xếp đúng thứ tự thời gian tăng dần, giữ nguyên tiếng Việt có dấu, tìm kiếm nhị phân trả đúng dòng hiện tại (`LyricsAndSleepTimerTests`). | Tự động (xUnit) |
| `TC-06` | Lời bài hát & Hẹn giờ | Tự động (xUnit) | Phân tích `.lrc` chứa mốc lỗi `[99:ab]`, chuỗi trắng, dòng không có timestamp hoặc tệp nhạc không tồn tại. | Không ném ngoại lệ; bỏ qua mốc lỗi, giữ lời thuần nếu có và trả `TrackLyrics.Empty` với tệp thiếu (`LyricsAndSleepTimerTests`). | Tự động (xUnit) |
| `TC-07` | Lời bài hát & Hẹn giờ | Thủ công (UI) | Đang phát bài có `.lrc` đồng bộ, nhấp chuột trực tiếp vào một dòng lời bất kỳ trên Sân khấu. | Nhạc tua ngay tới mốc thời gian của câu đó và thanh sáng lời di chuyển theo. | Chưa chạy tự động |
| `TC-08` | Lời bài hát & Hẹn giờ | Thủ công (UI) | Phát tệp nhạc không có `.lrc` và không có lời nhúng trong metadata. | Sân khấu hiển thị trạng thái chờ thân thiện, không giữ lại lời của bài hát trước. | Chưa chạy tự động |
| `TC-12` | Lời bài hát & Hẹn giờ | Tự động (xUnit) | Khởi chạy `SleepTimerService.StartCountdown(2s)` trên STA Dispatcher và chờ hết giờ. | Sự kiện `TimerExpired` được kích hoạt đúng hạn, `IsActive == false` và `Mode == SleepTimerMode.Off` (`LyricsAndSleepTimerTests`). | Tự động (xUnit) |
| `TC-13` | Lời bài hát & Hẹn giờ | Tự động (xUnit) | Khởi chạy `SleepTimerService.StartCountdown(6s)`, chờ `Tick` giảm dần rồi gọi `Cancel()`. | Thời gian còn lại giảm đúng, `TimerCancelled` được kích hoạt và trạng thái về `Off` (`LyricsAndSleepTimerTests`). | Tự động (xUnit) |

---

## 3. Phân hệ Danh sách phát & Metadata (`TC-09` – `TC-11`, `TC-14` – `TC-15`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-09` | Danh sách phát & Metadata | Tự động (xUnit) | Tuần tự hóa `PlaylistState` (UTF-8 tiếng Việt, `IsFavorite=true/false`) qua JSON tạm và gọi `RestoreTracks`. | Phục hồi nguyên vẹn tên/nghệ sĩ tiếng Việt, cờ `IsFavorite` và tự loại bỏ tệp không còn trên đĩa (`PlaylistAndMetadataTests`). | Tự động (xUnit) |
| `TC-10` | Danh sách phát & Metadata | Tự động (xUnit) | Kiểm tra tệp JSON playlist bị cắt cụt/hỏng và `PlaylistState.Tracks == null`. | JSON lỗi phát hiện được `JsonException`; `RestoreTracks` trả danh sách rỗng an toàn không sập ứng dụng (`PlaylistAndMetadataTests`). | Tự động (xUnit) |
| `TC-11` | Danh sách phát & Metadata | Tự động (xUnit) | Gọi `MetadataService.ExtractMetadata` / `PopulateTrackAsync` trên tệp thiếu, tệp `.mp3` rác, WAV hợp lệ và `CreateBitmapImage` với byte rác. | Tệp lỗi/thiếu trả fallback an toàn không lỗi; WAV đọc được thời lượng > 0.9s; ảnh hỏng trả `null` (`PlaylistAndMetadataTests`). | Tự động (xUnit) |
| `TC-14` | Danh sách phát & Metadata | Thủ công (UI) | Nhấn `Ctrl+K` nhập từ khóa tên bài/nghệ sĩ/định dạng hoặc bấm bộ lọc `♥ Yêu thích`. | Ô tìm kiếm được focus ngay, danh sách lọc chính xác và giữ nguyên trạng thái tim hồng. | Chưa chạy tự động |
| `TC-15` | Danh sách phát & Metadata | Thủ công (UI) | Kéo thả thư mục chứa nhiều tệp nhạc vào cửa sổ ứng dụng. | UI không bị treo đơ khi quét metadata nền, hiển thị tiến trình và bài đầu sẵn sàng phát. | Chưa chạy tự động |

---

## 4. Phân hệ YouTube Stream & Tải xuống (`TC-16` – `TC-18`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-16` | YouTube | Thủ công (UI) | Mở tab `▶ YouTube`, tìm kiếm theo từ khóa hoặc dán trực tiếp URL YouTube. | Hiển thị danh sách kết quả kèm ảnh thu nhỏ, thời lượng và tùy chọn chất lượng phát/tải. | Chưa chạy tự động |
| `TC-17` | YouTube | Thủ công (UI) | Bấm phát trực tiếp một video YouTube ở chế độ audio-only hoặc video DASH. | LibVLC phát mượt không quảng cáo, tự mở khung Video khi phát kèm hình và không ghi vào `playlist_state.json`. | Chưa chạy tự động |
| `TC-18` | YouTube | Thủ công (UI) | Bấm tải xuống tệp `.mp4`/`.m4a`, thử hủy giữa chừng và bật tùy chọn tự thêm vào danh sách phát. | Thanh tiến trình tải cập nhật mượt, hủy sạch tiến trình nền, tải xong thêm vào hàng đợi nếu bật tùy chọn. | Chưa chạy tự động |

---

## 5. Phân hệ Xóa Watermark & Hardware Profiler (`TC-19` – `TC-33`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-19` | Xóa Watermark | Tự động (Python) | Chạy `classify_hardware_tier` giả lập 5 hạng phần cứng `Tier 0..4` với `eco`, `auto`, `max` và GPU GTX SM 6.1. | Phân hạng đúng `0..4`, hạ ngưỡng hợp lý ở `eco` hoặc VRAM thấp, tắt FP16/TF32 cho SM <= 6.1 (`test_hardware_profiler.py`). | Tự động (Python) |
| `TC-20` | Xóa Watermark | Tự động (Python) | Chạy CLI `hardware_profiler.py --json --perf_profile auto`. | Thoát mã `0`, stdout là đúng 1 dòng JSON UTF-8 hợp lệ đủ khóa `tier`, `summary_text`, `recommended_mode` (`test_hardware_profiler.py`). | Tự động (Python) |
| `TC-21` | Xóa Watermark | Tự động (xUnit) | Gọi `WatermarkRemoverService.DetectHardwareProfileAsync` và `AutoDetectRegionsAsync` trên video không tồn tại. | Profiler trả `Tier` hợp lệ `0..4`; Auto-Detect trả `Success == false` kèm thông báo lỗi tiếng Việt rõ ràng (`WatermarkServiceTests`). | Tự động (xUnit) |
| `TC-22` | Xóa Watermark | Thủ công (UI) | Tua `PreviewTimeSlider` trong `WatermarkRemoverWindow` và bấm `[ Đặt đầu`, `Đặt cuối ]`, `Toàn video`. | Khung mẫu cập nhật mượt không giật, thanh highlight vàng thể hiện đúng khoảng giây vùng chọn. | Chưa chạy tự động |
| `TC-23` | Xóa Watermark | Tự động (Python) | Video tổng hợp có logo góc + logo giữa; chạy `auto_detector.py` với `--scope full` và với `--roi_box` quanh logo giữa. | `--scope full` bắt được logo; `--roi_box` chỉ trả về hộp bó sát logo giữa và bỏ qua logo góc (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-24` | Xóa Watermark | Tự động (Python) | Chạy `auto_detector.py --roi_box` khoanh vào vùng nền chuyển động sạch hoàn toàn. | Trả về `regions == []`, 0 dương tính giả (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-25` | Xóa Watermark | Tự động (Python) | Chạy `auto_detector.py --roi_box` trên video có chữ/logo xoay dọc 90°. | Bắt trọn vùng chữ dọc bên trong ROI với độ phủ hợp lệ (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-26` | Xóa Watermark | Tự động (Python) | Logo bán trong suốt đặt trên cảnh chuyển gắt từ nền tối sang nền sáng. | Bộ dò giữ lại đúng vùng logo, không loại nhầm vì cảnh chuyển (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-27` | Xóa Watermark | Tự động (Python) | Logo xuất hiện 2 đoạn (`0.4–1.8s`, `3.0–4.4s`) có dịch vị trí; chạy với `--save_track`. | Tạo `track_cache.json` + `.npz`, đủ 2 `segments`, đủ 100% số khung hình (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-28` | Xóa Watermark | Tự động (Python) | Gọi `dynamic_tracker.load_track_cache` nạp lại tệp cache từ `TC-27`. | Nạp lại khớp 100% `fps`, `total_frames`, tọa độ theo khung hình và `samples_key` (`test_auto_detector_roi.py`). | Tự động (Python) |
| `TC-29` | Xóa Watermark | Tự động (xUnit) | Gọi `WatermarkRemoverService.LoadTrackCache` và `RemoveRegionFromTrackCache` trên cache 2 vùng + tệp `.npz`. | Xóa vùng 0 giữ nguyên `samples_key` của vùng còn lại và giữ `.npz`; xóa nốt vùng cuối sẽ xóa sạch `.json` + `.npz` (`WatermarkServiceTests`). | Tự động (xUnit) |
| `TC-30` | Xóa Watermark | Tự động (Python) | Chạy `clean_watermark.py --mode fast --track_json` với cache tạo sẵn. | Nạp trực tiếp từ track cache (không dò lại) và xuất tệp MP4 phát được qua `ffprobe` (`test_watermark_pipeline.py`). | Tự động (Python) |
| `TC-31` | Xóa Watermark | Tự động (Python) | Chạy `clean_watermark.py --mode balanced --track_json` trên hộp chạm biên/ROI vừa. | Xuất MP4 hợp lệ, `0.000%` pixel `NaN`, không tạo mảng đen bệt `[0, 0, 0]` trong vùng xóa (`test_watermark_pipeline.py`). | Tự động (Python) |
| `TC-32` | Xóa Watermark | Tự động (Python) | Chạy `clean_watermark.py --track_json` với toàn bộ khung `present == 0` (`total_present == 0`). | Sao chép nguyên gốc nhanh gọn, không lỗi, giữ nguyên video + âm thanh (`test_watermark_pipeline.py`). | Tự động (Python) |
| `TC-33` | Xóa Watermark | Thủ công (UI/E2E) | Chạy chế độ AI 3.0 (ProPainter GPU CUDA) trên video thực tế và thử bấm `✕ Hủy` giữa chừng. | Logo được khôi phục tự nhiên không bóng ma; bấm Hủy kết thúc toàn bộ tiến trình Python/FFmpeg con. | Chưa chạy tự động |

---

## 6. Phân hệ Voice Studio & Lồng tiếng Video (`TC-34` – `TC-41`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-34` | Voice Studio | Tự động (Python) | Chạy CLI `tools/voice_studio/voice_cli.py --check_env --json`. | Xuất đúng 1 dòng JSON UTF-8 hợp lệ đủ thông tin `hardware_tier`, `use_cuda`, `ffmpeg_available`, `engines` (`test_voice_studio.py`). | Tự động (Python) |
| `TC-35` | Voice Studio | Tự động (Python) | Thực hiện `--save_profile`, `--list_profiles`, `--delete_profile` và thử `--delete_profile --profile_id ../evil`. | Lưu/liệt kê/xóa hồ sơ sạch sẽ; đường dẫn traversal `../evil` bị chặn (`exit != 0`, `ok: false`) (`test_voice_studio.py`). | Tự động (Python) |
| `TC-36` | Voice Studio | Tự động (Python) | Gọi `video_dubber.parse_srt_file` với tệp `.srt` UTF-8 BOM, CRLF, thẻ HTML `<i>` và tiếng Việt có dấu. | Tách đúng mốc `(start_sec, end_sec, text)`, loại bỏ thẻ HTML và giữ nguyên dấu tiếng Việt (`test_voice_studio.py`). | Tự động (Python) |
| `TC-37` | Voice Studio | Tự động (Python) | Chạy `assemble_srt_timeline_wav` + `mux_audio_into_video` cho cả `replace` và `duck` (`orig_volume=0.2`) trên clip MP4 tạm 3s. | Tạo timeline WAV đúng độ dài, MP4 xuất ra có đủ luồng `video` + `audio` qua `ffprobe` (`test_voice_studio.py`). | Tự động (Python) |
| `TC-38` | Voice Studio | Tự động (Python) | Chạy `voice_cli.py --generate --engine piper` với văn bản rỗng hoặc khi thiếu gói tùy chọn. | Trả exit code `1` và JSON `{"ok": false, "error": "..."}` tiếng Việt rõ ràng không crash traceback (`test_voice_studio.py`). | Tự động (Python) |
| `TC-39` | Voice Studio | Tự động (xUnit) | Gọi `VoiceStudioService.Instance.CheckEnvironmentAsync()`. | `Success == true`, `HardwareTier` trong `0..4`, đủ 3 khóa `piper`/`omnivoice`/`edge` (`VoiceStudioServiceTests`). | Tự động (xUnit) |
| `TC-40` | Voice Studio | Tự động (xUnit) | Gọi `VoiceStudioService.GenerateVoiceAsync` với văn bản rỗng, `.srt` thiếu hoặc `OutputPath` rỗng. | Trả `Ok == false` và `ErrorMessage` tiếng Việt rõ ràng trước khi gọi tiến trình Python (`VoiceStudioServiceTests`). | Tự động (xUnit) |
| `TC-41` | Voice Studio | Thủ công (UI) | Mở cửa sổ `◈ Giọng nói AI`, nạp `.txt`/`.srt`, chọn động cơ, tạo file và bấm `▶ Nghe thử` / `＋ Thêm vào danh sách phát`. | Giao diện hiển thị đúng trạng thái cài đặt, tiến độ cập nhật mượt, thêm và phát thử ngay trong trình phát chính. | Chưa chạy tự động |

---

## 7. Phân hệ Build, Đóng gói & Toàn vẹn Giao diện (`TC-42` – `TC-45`)

| Mã TC | Phân hệ | Loại | Kịch bản | Kết quả mong đợi | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TC-42` | Build & Đóng gói | Tự động (Script PS) | Chạy `dotnet build .\src\LunaMedia.Player\LunaMedia.Player.csproj --no-incremental`. | Biên dịch sạch hoàn toàn với **0 Warning(s)** và **0 Error(s)**. | Tự động (Script PS) |
| `TC-43` | Build & Đóng gói | Tự động (Script PS) | Đối chiếu mã băm SHA-256 của toàn bộ tệp trong `tools\watermark_remover\*` và `tools\voice_studio\*` với thư mục build `bin\Debug\net10.0-windows\`. | Khớp **100%** tên tệp và SHA-256 ở cả hai thư mục công cụ. | Tự động (Script PS) |
| `TC-44` | Build & Đóng gói | Tự động (Script PS) | Kiểm tra mã hóa UTF-8 nghiêm ngặt, ký tự lỗi `U+FFFD` và emoji surrogate `>= U+1F900` trên C#, XAML, Python và test. | 100% UTF-8 hợp lệ, 0 `U+FFFD` và 0 emoji surrogate codepoint cao gây lỗi ô vuông tofu. | Tự động (Script PS) |
| `TC-45` | Build & Đóng gói | Tự động (Script PS) | Quét toàn bộ `{StaticResource ...}` trong `MainWindow.xaml`, `WatermarkRemoverWindow.xaml`, `VoiceStudioWindow.xaml` đối chiếu với `App.xaml` và local resources. | 100% resource key được định nghĩa đầy đủ, không thiếu key gây lỗi runtime. | Tự động (Script PS) |
