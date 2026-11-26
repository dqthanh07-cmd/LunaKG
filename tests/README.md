# Bộ Kiểm Thử Tự Động & Danh Sách Test Case — LunaMedia

Thư mục `tests/` chứa toàn bộ tài liệu Test Case, test đơn vị .NET (xUnit), test tích hợp Python (`unittest`) và script chạy tổng hợp một lệnh.

## Cấu trúc thư mục

- [TEST_CASES.md](TEST_CASES.md): Bảng chi tiết 45 testcase (`TC-01` → `TC-45`) chia theo 7 phân hệ.
- [run_all_tests.ps1](run_all_tests.ps1): Script PowerShell 5.1 chạy build sạch, kiểm tra SHA-256, UTF-8 và tài nguyên XAML, sau đó chạy .NET xUnit và Python unittest.
- `dotnet/LunaMedia.Player.Tests/`: Project xUnit kiểm thử các Service và Model C# (`PlaylistAndMetadataTests.cs`, `LyricsAndSleepTimerTests.cs`, `WatermarkServiceTests.cs`, `VoiceStudioServiceTests.cs`).
- `python/`: Bộ `unittest` kiểm thử lõi xử lý Python (`test_hardware_profiler.py`, `test_auto_detector_roi.py`, `test_watermark_pipeline.py`, `test_voice_studio.py`).
- `reports/latest_report.md`: Báo cáo cục bộ sinh sau mỗi lần chạy. Các thao tác UI, micro và thiết bị thực được kiểm tra riêng.

## Cách chạy nhanh

Chạy toàn bộ kiểm tra từ thư mục gốc của dự án. Cần .NET 10 SDK, Python, FFmpeg và FFprobe, cùng các thư viện Python trong [requirements.txt](../tools/watermark_remover/requirements.txt).

```powershell
powershell -ExecutionPolicy Bypass -File .\tests\run_all_tests.ps1
```

Hoặc chạy riêng từng phần:

```powershell
# Chỉ chạy unit test C# (xUnit)
dotnet test .\tests\dotnet\LunaMedia.Player.Tests\LunaMedia.Player.Tests.csproj

# Chỉ chạy unit/integration test Python
python -m unittest discover -s tests/python -v
```

> **An toàn dữ liệu**: Mọi test tự động chỉ tạo dữ liệu tổng hợp trong thư mục tạm của hệ thống (`%TEMP%`) và tự xóa sạch sau khi chạy; không chạm tới thư viện nhạc, video cá nhân hoặc `%AppData%\LunaMedia\playlist_state.json`.
