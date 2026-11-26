using System.Collections.Concurrent;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace LunaMedia.Player.Services;

/// <summary>
/// Mức phân tải CPU · RAM · GPU cho công cụ xóa watermark.
/// </summary>
public enum WatermarkPerfProfile
{
    Auto,
    Eco,
    Max
}

/// <summary>
/// Hồ sơ phần cứng tự nhận diện cục bộ (5 hạng Tier 0..4) từ hardware_profiler.py.
/// </summary>
public sealed class HardwareProfileInfo
{
    public int Tier { get; init; }
    public string TierLabel { get; init; } = "Hạng 0 · Chưa có Python AI (dùng FFmpeg)";
    public string SummaryText { get; init; } = "Hạng 0 · Chưa có Python AI (dùng FFmpeg)";
    public string RecommendedMode { get; init; } = "fast";
    public string GpuName { get; init; } = string.Empty;
    public int CpuThreads { get; init; }
    public double TotalRamGb { get; init; }
    public double AvailRamGb { get; init; }
    public string EncoderLabel { get; init; } = "libx264";
    public int CudaStreams { get; init; }
    public bool HybridCpuGpuEnabled { get; init; }
    public IReadOnlyList<string> Warnings { get; init; } = Array.Empty<string>();
    public bool IsFallback { get; init; }

    public static HardwareProfileInfo CreateFallback(string? reason = null) => new()
    {
        Tier = 0,
        TierLabel = "Hạng 0 · Chưa có Python AI (dùng FFmpeg)",
        SummaryText = string.IsNullOrWhiteSpace(reason)
            ? "Hạng 0 · Chưa có Python AI (dùng FFmpeg)"
            : $"Hạng 0 · {reason}",
        RecommendedMode = "fast",
        EncoderLabel = "libx264",
        IsFallback = true
    };
}

/// <summary>
/// Phạm vi quét khi tự động nhận diện vùng watermark.
/// </summary>
public enum AutoDetectScope
{
    FullVideo,
    CurrentFrame
}

/// <summary>
/// Một đoạn thời gian [StartSeconds, EndSeconds] mà watermark hiện diện.
/// </summary>
public readonly record struct TrackSegmentRange(double StartSeconds, double EndSeconds);

/// <summary>
/// Quỹ đạo tọa độ từng khung hình đã quét sẵn cho một vùng watermark (dùng để xem trước trên timeline).
/// </summary>
public sealed class TrackRegionTimeline
{
    public int BoxIndex { get; init; }
    public IReadOnlyList<TrackSegmentRange> Segments { get; init; } = Array.Empty<TrackSegmentRange>();
    public int[] X { get; init; } = Array.Empty<int>();
    public int[] Y { get; init; } = Array.Empty<int>();
    public int[] W { get; init; } = Array.Empty<int>();
    public int[] H { get; init; } = Array.Empty<int>();
    public bool[] Present { get; init; } = Array.Empty<bool>();

    public int FrameCount => Present.Length;

    public bool TryGetFrame(int frameIndex, out int x, out int y, out int w, out int h)
    {
        if (Present.Length == 0)
        {
            x = y = w = h = 0;
            return false;
        }
        var idx = Math.Clamp(frameIndex, 0, Present.Length - 1);
        x = X[idx];
        y = Y[idx];
        w = W[idx];
        h = H[idx];
        return Present[idx];
    }
}

/// <summary>
/// Dữ liệu track cache đọc từ tệp JSON do auto_detector.py sinh ra.
/// </summary>
public sealed class WatermarkTrackCacheData
{
    public string TrackJsonPath { get; init; } = string.Empty;
    public double Fps { get; init; } = 30.0;
    public int TotalFrames { get; init; }
    public double DurationSeconds { get; init; }
    public IReadOnlyList<TrackRegionTimeline> Regions { get; init; } = Array.Empty<TrackRegionTimeline>();
}

/// <summary>
/// Một vùng watermark được tự động phát hiện bởi auto_detector.py.
/// </summary>
public sealed class DetectedWatermarkRegion
{
    public int X { get; init; }
    public int Y { get; init; }
    public int W { get; init; }
    public int H { get; init; }
    public double? StartSeconds { get; init; }
    public double? EndSeconds { get; init; }
    public IReadOnlyList<TrackSegmentRange> Segments { get; init; } = Array.Empty<TrackSegmentRange>();
    public bool IsDynamic { get; init; }
    public double Confidence { get; init; }
    public string Kind { get; init; } = "logo";
    public string Label { get; init; } = string.Empty;

    public WatermarkBox ToWatermarkBox() => new(X, Y, W, H, StartSeconds, EndSeconds);
}

/// <summary>
/// Kết quả tự động nhận diện vùng watermark từ auto_detector.py.
/// </summary>
public sealed class AutoDetectWatermarkResult
{
    public IReadOnlyList<DetectedWatermarkRegion> Regions { get; init; } = Array.Empty<DetectedWatermarkRegion>();
    public bool SuggestDynamic { get; init; }
    public string SummaryText { get; init; } = string.Empty;
    public string Backend { get; init; } = "tier1_temporal_edge";
    public bool UsedOnnx { get; init; }
    public string? TrackFilePath { get; init; }
    public double Fps { get; init; }
    public int TotalFrames { get; init; }
    public bool Success { get; init; }
    public string? ErrorMessage { get; init; }

    public static AutoDetectWatermarkResult CreateFailure(string errorMessage) => new()
    {
        Success = false,
        ErrorMessage = errorMessage,
        SummaryText = errorMessage
    };
}

/// <summary>
/// Đại diện một vùng chữ nhật watermark theo tọa độ pixel gốc của video,
/// kèm khoảng thời gian áp dụng tùy chọn (StartSeconds / EndSeconds; null = không giới hạn).
/// </summary>
public readonly record struct WatermarkBox(
    int X,
    int Y,
    int W,
    int H,
    double? StartSeconds = null,
    double? EndSeconds = null);

/// <summary>
/// Dịch vụ xử lý xóa watermark / logo chuyên nghiệp cho video trong LunaMedia.
/// Hỗ trợ cả 2 chế độ:
/// 1. Fast Mode (Siêu Tốc 2.0 / Smart Contour + dự phòng FFmpeg Delogo) với lossless audio stream copy (-c:a copy).
/// 2. AI Mode (ProPainter 2.0 / 3.0 Video Inpainting) qua script Python, hỗ trợ đa logo &amp; theo dõi watermark động.
/// Xử lý an toàn, không ném ngoại lệ làm gián đoạn ứng dụng.
/// </summary>
public sealed class WatermarkRemoverService
{
    private static readonly Lazy<WatermarkRemoverService> _lazyInstance = new(() => new WatermarkRemoverService());
    public static WatermarkRemoverService Instance => _lazyInstance.Value;

    private static readonly Regex TimeRegex = new(@"time=(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)", RegexOptions.Compiled);

    /// <summary>
    /// Tự nhận diện phần cứng cục bộ (CPU, RAM trống, GPU/VRAM, Encoder) và phân hạng 0..4 qua hardware_profiler.py.
    /// Không gọi mạng; nếu máy thiếu Python trả về hồ sơ dự phòng Hạng 0 an toàn.
    /// </summary>
    public async Task<HardwareProfileInfo> DetectHardwareProfileAsync(
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var profilerPath = FindToolScriptPath("hardware_profiler.py");
        if (string.IsNullOrEmpty(profilerPath) || !File.Exists(profilerPath))
        {
            return HardwareProfileInfo.CreateFallback();
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "python",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                WorkingDirectory = Path.GetDirectoryName(profilerPath) ?? string.Empty
            };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONUNBUFFERED"] = "1";
            psi.ArgumentList.Add(profilerPath);
            psi.ArgumentList.Add("--json");
            psi.ArgumentList.Add("--perf_profile");
            psi.ArgumentList.Add(ToCliPerfProfile(perfProfile));

            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(15), cancellationToken)
                .ConfigureAwait(false);

            if (result.TimedOut || result.ExitCode != 0 || string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                return HardwareProfileInfo.CreateFallback();
            }

            return ParseHardwareProfileJson(result.StandardOutput);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return HardwareProfileInfo.CreateFallback();
        }
    }

    /// <summary>
    /// Tự động phân tích video để nhận diện vùng logo, watermark bán trong suốt hoặc chữ cứng qua auto_detector.py.
    /// </summary>
    public Task<AutoDetectWatermarkResult> AutoDetectRegionsAsync(
        string videoPath,
        double refTimeSeconds = 1.0,
        AutoDetectScope scope = AutoDetectScope.FullVideo,
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        CancellationToken cancellationToken = default)
        => AutoDetectRegionsAsync(videoPath, refTimeSeconds, scope, perfProfile, roiBox: null, cancellationToken);

    /// <summary>
    /// Tự động phân tích toàn khung hình hoặc chỉ bên trong vùng <paramref name="roiBox"/> người dùng đã khoanh.
    /// </summary>
    public Task<AutoDetectWatermarkResult> AutoDetectRegionsAsync(
        string videoPath,
        double refTimeSeconds,
        AutoDetectScope scope,
        WatermarkPerfProfile perfProfile,
        WatermarkBox? roiBox,
        CancellationToken cancellationToken = default)
        => AutoDetectRegionsAsync(
            videoPath,
            refTimeSeconds,
            scope,
            perfProfile,
            roiBox,
            saveTrackCache: scope == AutoDetectScope.FullVideo,
            timeRange: null,
            cancellationToken);

    public Task<AutoDetectWatermarkResult> AutoDetectRegionsAsync(
        string videoPath,
        double refTimeSeconds,
        AutoDetectScope scope,
        WatermarkPerfProfile perfProfile,
        WatermarkBox? roiBox,
        bool saveTrackCache,
        (double? StartSeconds, double? EndSeconds)? timeRange,
        CancellationToken cancellationToken = default)
        => AutoDetectRegionsAsync(
            videoPath,
            refTimeSeconds,
            scope,
            perfProfile,
            roiBox,
            saveTrackCache,
            timeRange,
            progress: null,
            cancellationToken);

    /// <summary>
    /// Tự động phân tích toàn khung hình hoặc chỉ bên trong vùng <paramref name="roiBox"/>,
    /// quét trọn thời lượng video để lưu sẵn tọa độ theo từng frame (--save_track) và báo tiến độ trực tiếp.
    /// </summary>
    public async Task<AutoDetectWatermarkResult> AutoDetectRegionsAsync(
        string videoPath,
        double refTimeSeconds,
        AutoDetectScope scope,
        WatermarkPerfProfile perfProfile,
        WatermarkBox? roiBox,
        bool saveTrackCache,
        (double? StartSeconds, double? EndSeconds)? timeRange,
        IProgress<(int Percent, string Status)>? progress,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
        {
            return AutoDetectWatermarkResult.CreateFailure("Không tìm thấy tệp video để tự nhận diện.");
        }

        var detectorPath = FindToolScriptPath("auto_detector.py");
        if (string.IsNullOrEmpty(detectorPath) || !File.Exists(detectorPath))
        {
            return AutoDetectWatermarkResult.CreateFailure("Không tìm thấy bộ nhận diện tự động (auto_detector.py).");
        }

        var safeRefTime = double.IsFinite(refTimeSeconds) ? Math.Max(0.0, refTimeSeconds) : 1.0;
        var scopeArg = scope == AutoDetectScope.CurrentFrame ? "frame" : "full";
        string? candidateTrackPath = null;
        if (saveTrackCache && scope == AutoDetectScope.FullVideo)
        {
            candidateTrackPath = Path.Combine(Path.GetTempPath(), $"luna_wm_track_{Guid.NewGuid():N}.json");
        }

        Process? runningProcess = null;
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "python",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                WorkingDirectory = Path.GetDirectoryName(detectorPath) ?? string.Empty
            };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONUNBUFFERED"] = "1";

            psi.ArgumentList.Add(detectorPath);
            psi.ArgumentList.Add("--video");
            psi.ArgumentList.Add(videoPath);
            psi.ArgumentList.Add("--ref_time");
            psi.ArgumentList.Add(safeRefTime.ToString("0.###", CultureInfo.InvariantCulture));
            psi.ArgumentList.Add("--scope");
            psi.ArgumentList.Add(scopeArg);
            psi.ArgumentList.Add("--perf_profile");
            psi.ArgumentList.Add(ToCliPerfProfile(perfProfile));
            psi.ArgumentList.Add("--max_boxes");
            psi.ArgumentList.Add("6");
            if (roiBox is WatermarkBox roi && roi.W > 4 && roi.H > 4)
            {
                psi.ArgumentList.Add("--roi_box");
                psi.ArgumentList.Add(roi.X.ToString(CultureInfo.InvariantCulture));
                psi.ArgumentList.Add(roi.Y.ToString(CultureInfo.InvariantCulture));
                psi.ArgumentList.Add(roi.W.ToString(CultureInfo.InvariantCulture));
                psi.ArgumentList.Add(roi.H.ToString(CultureInfo.InvariantCulture));
            }
            if (timeRange is { } tr && (tr.StartSeconds.HasValue || tr.EndSeconds.HasValue))
            {
                psi.ArgumentList.Add("--time_range");
                psi.ArgumentList.Add(tr.StartSeconds.HasValue
                    ? tr.StartSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture)
                    : "-1");
                psi.ArgumentList.Add(tr.EndSeconds.HasValue
                    ? tr.EndSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture)
                    : "-1");
            }
            if (!string.IsNullOrEmpty(candidateTrackPath))
            {
                psi.ArgumentList.Add("--save_track");
                psi.ArgumentList.Add(candidateTrackPath);
            }
            psi.ArgumentList.Add("--json");

            using var process = new Process { StartInfo = psi };
            runningProcess = process;
            var stdoutBuilder = new StringBuilder();
            var stderrBuilder = new StringBuilder();
            var stdoutClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var stderrClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    stdoutClosed.TrySetResult(true);
                    return;
                }
                lock (stdoutBuilder)
                {
                    stdoutBuilder.AppendLine(e.Data);
                }
            };

            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    stderrClosed.TrySetResult(true);
                    return;
                }

                if (e.Data.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                {
                    var parts = e.Data.Split('|', 3);
                    if (parts.Length == 3 && int.TryParse(parts[1], out var pct))
                    {
                        progress?.Report((Math.Clamp(pct, 0, 99), parts[2]));
                    }
                    return;
                }

                lock (stderrBuilder)
                {
                    stderrBuilder.AppendLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(TimeSpan.FromMinutes(15));
            var timedOut = false;

            using (timeoutCts.Token.Register(() => TryKillProcessTree(process)))
            {
                try
                {
                    await process.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
                {
                    timedOut = true;
                    TryKillProcessTree(process);
                    await process.WaitForExitAsync().ConfigureAwait(false);
                }
            }

            await Task.WhenAll(stdoutClosed.Task, stderrClosed.Task).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            var stdOut = stdoutBuilder.ToString();
            var stdErr = stderrBuilder.ToString();

            if (timedOut)
            {
                TryDeleteTrackCacheFiles(candidateTrackPath);
                return AutoDetectWatermarkResult.CreateFailure("Tự nhận diện quá thời gian chờ (15 phút).");
            }

            if (process.ExitCode != 0)
            {
                TryDeleteTrackCacheFiles(candidateTrackPath);
                var errDetail = !string.IsNullOrWhiteSpace(stdErr) ? stdErr.Trim() : stdOut.Trim();
                if (errDetail.Length > 260)
                {
                    errDetail = errDetail[^260..];
                }

                return AutoDetectWatermarkResult.CreateFailure(string.IsNullOrWhiteSpace(errDetail)
                    ? $"Tự nhận diện thất bại (mã thoát {process.ExitCode})."
                    : $"Tự nhận diện thất bại: {errDetail}");
            }

            if (string.IsNullOrWhiteSpace(stdOut))
            {
                TryDeleteTrackCacheFiles(candidateTrackPath);
                return AutoDetectWatermarkResult.CreateFailure("Bộ tự nhận diện không trả về dữ liệu JSON.");
            }

            return ParseAutoDetectJson(stdOut);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            TryDeleteTrackCacheFiles(candidateTrackPath);
            throw;
        }
        catch (Exception ex)
        {
            TryDeleteTrackCacheFiles(candidateTrackPath);
            return AutoDetectWatermarkResult.CreateFailure($"Không thể chạy bộ tự nhận diện: {ex.Message}");
        }
    }

    /// <summary>
    /// Trích xuất khung hình mặc định (giây thứ 1, dự phòng giây 0) của video ra tệp ảnh tạm (JPEG).
    /// </summary>
    public Task<string> ExtractPreviewFrameAsync(string videoPath, CancellationToken cancellationToken = default)
        => ExtractPreviewFrameAtAsync(videoPath, 1.0, cancellationToken);

    /// <summary>
    /// Trích xuất một khung hình xem trước tại mốc thời gian chỉ định (giây) ra tệp ảnh tạm JPEG.
    /// Nếu mốc thời gian &gt; 0 không đọc được khung hình, tự động thử lại tại giây 0.
    /// </summary>
    public async Task<string> ExtractPreviewFrameAtAsync(string videoPath, double seconds, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
        {
            return string.Empty;
        }

        var safeSeconds = double.IsFinite(seconds) ? Math.Max(0.0, seconds) : 0.0;
        var tempDir = Path.GetTempPath();
        var outputPath = Path.Combine(tempDir, $"luna_preview_{Guid.NewGuid():N}.jpg");

        try
        {
            async Task<(bool Succeeded, bool TimedOut)> ExtractAtAsync(string timestamp)
            {
                var psi = CreateToolStartInfo("ffmpeg",
                    "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", timestamp, "-i", videoPath,
                    "-frames:v", "1", "-an", "-sn", "-dn", "-q:v", "2", outputPath);
                var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(30), cancellationToken)
                    .ConfigureAwait(false);
                var succeeded = result.ExitCode == 0 && File.Exists(outputPath) && new FileInfo(outputPath).Length > 0;
                return (succeeded, result.TimedOut);
            }

            var requestedTimestamp = safeSeconds.ToString("0.###", CultureInfo.InvariantCulture);
            var firstAttempt = await ExtractAtAsync(requestedTimestamp).ConfigureAwait(false);
            if (firstAttempt.Succeeded)
            {
                return outputPath;
            }

            if (firstAttempt.TimedOut || cancellationToken.IsCancellationRequested)
            {
                TryDeleteFile(outputPath);
                return string.Empty;
            }

            if (safeSeconds > 0.0)
            {
                // Video ngắn hơn mốc giây yêu cầu hoặc không có frame tại vị trí cuối: thử lại tại mốc 0.
                var fallbackAttempt = await ExtractAtAsync("0").ConfigureAwait(false);
                if (fallbackAttempt.Succeeded)
                {
                    return outputPath;
                }
            }

            TryDeleteFile(outputPath);
            return string.Empty;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryDeleteFile(outputPath);
            throw;
        }
        catch
        {
            TryDeleteFile(outputPath);
            return string.Empty;
        }
    }

    /// <summary>
    /// Lấy kích thước khung hình gốc (Width, Height) của video bằng công cụ ffprobe.
    /// </summary>
    public async Task<(int Width, int Height)> GetVideoDimensionsAsync(string videoPath, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
        {
            return (1280, 720);
        }

        try
        {
            var psi = CreateToolStartInfo("ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", videoPath);
            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(15), cancellationToken)
                .ConfigureAwait(false);
            var output = result.StandardOutput;
            if (!string.IsNullOrWhiteSpace(output))
            {
                var parts = output.Trim().Split(new[] { 'x', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 2 &&
                    int.TryParse(parts[0], out var width) &&
                    int.TryParse(parts[1], out var height) &&
                    width > 0 && height > 0)
                {
                    return (width, height);
                }
            }
        }
        catch
        {
        }

        return (1280, 720);
    }

    /// <summary>
    /// Lấy tổng thời lượng (giây) của video để tính toán thanh tiến trình.
    /// </summary>
    public async Task<double> GetVideoDurationSecondsAsync(string videoPath, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
        {
            return 0.0;
        }

        try
        {
            var psi = CreateToolStartInfo("ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", videoPath);
            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(15), cancellationToken)
                .ConfigureAwait(false);
            var output = result.StandardOutput;
            if (!string.IsNullOrWhiteSpace(output) &&
                double.TryParse(output.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out var duration))
            {
                return duration;
            }
        }
        catch
        {
        }

        return 0.0;
    }

    /// <summary>
    /// Xóa watermark siêu tốc 2.0 (1 vùng tĩnh) — giữ tương thích ngược với caller cũ.
    /// </summary>
    public Task<bool> RemoveWatermarkFastAsync(
        string inputVideo,
        string outputVideo,
        int x, int y, int w, int h,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default,
        IProgress<string>? logProgress = null)
        => RemoveWatermarkFastAsync(
            inputVideo,
            outputVideo,
            new[] { new WatermarkBox(x, y, w, h) },
            isDynamicTracking: false,
            refTimeSeconds: 1.0,
            progress: progress,
            logProgress: logProgress,
            cancellationToken: cancellationToken);

    /// <summary>
    /// Xóa watermark siêu tốc 2.0 / 3.0 hỗ trợ nhiều vùng logo đồng thời và theo dõi watermark động (--tracking dynamic).
    /// Ưu tiên pipeline Python Smart Contour &amp; Inverse Alpha (--mode fast), tự động chuyển về FFmpeg Delogo dự phòng
    /// khi chạy chế độ tĩnh và môi trường Python chưa sẵn sàng.
    /// </summary>
    public async Task<bool> RemoveWatermarkFastAsync(
        string inputVideo,
        string outputVideo,
        IReadOnlyList<WatermarkBox> boxes,
        bool isDynamicTracking = false,
        double refTimeSeconds = 1.0,
        IProgress<double>? progress = null,
        IProgress<string>? logProgress = null,
        CancellationToken cancellationToken = default,
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        string? trackJsonPath = null)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(inputVideo) || !File.Exists(inputVideo) || boxes is null || boxes.Count == 0)
        {
            return false;
        }

        var (vidW, vidH) = await GetVideoDimensionsAsync(inputVideo, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        if (vidW < 4 || vidH < 4)
        {
            return false;
        }

        var clampedBoxes = ClampBoxes(boxes, vidW, vidH);
        if (clampedBoxes.Count == 0)
        {
            return false;
        }

        var outputDir = Path.GetDirectoryName(outputVideo);
        if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
        {
            Directory.CreateDirectory(outputDir);
        }

        // 1. Ưu tiên chạy pipeline Smart Contour & Inverse Alpha (--mode fast) qua clean_watermark.py
        var scriptPath = FindScriptPath();
        if (!string.IsNullOrEmpty(scriptPath) && File.Exists(scriptPath))
        {
            var pythonFastSucceeded = await TryRunPythonFastModeAsync(
                scriptPath,
                inputVideo,
                outputVideo,
                clampedBoxes,
                isDynamicTracking,
                refTimeSeconds,
                perfProfile,
                trackJsonPath,
                progress,
                logProgress,
                cancellationToken).ConfigureAwait(false);

            if (pythonFastSucceeded)
            {
                progress?.Report(1.0);
                return true;
            }
        }

        cancellationToken.ThrowIfCancellationRequested();

        // Chế độ theo dõi watermark động yêu cầu pipeline Python Tracker (FFmpeg delogo chỉ xử lý vùng tĩnh).
        if (isDynamicTracking)
        {
            return false;
        }

        // 2. Dự phòng tự động: FFmpeg Delogo (chỉ áp dụng lề 4px trên nhánh delogo dự phòng, nối nhiều vùng bằng dấu phẩy)
        const int delogoEdgeMargin = 4;
        if (vidW <= delogoEdgeMargin * 2 + 2 || vidH <= delogoEdgeMargin * 2 + 2)
        {
            return false;
        }

        var delogoBoxes = clampedBoxes
            .Where(b =>
                b.X >= delogoEdgeMargin &&
                b.Y >= delogoEdgeMargin &&
                (long)b.X + b.W <= vidW - delogoEdgeMargin &&
                (long)b.Y + b.H <= vidH - delogoEdgeMargin)
            .ToList();

        if (delogoBoxes.Count == 0)
        {
            return false;
        }

        logProgress?.Report("Chuyển sang bộ lọc dự phòng FFmpeg Delogo...");

        Process? runningProcess = null;
        try
        {
            var totalDuration = await GetVideoDurationSecondsAsync(inputVideo, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            var filter = string.Join(",", delogoBoxes.Select(BuildDelogoFilter));

            var psi = new ProcessStartInfo
            {
                FileName = "ffmpeg",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true,
                RedirectStandardOutput = true
            };
            psi.ArgumentList.Add("-y");
            psi.ArgumentList.Add("-i");
            psi.ArgumentList.Add(inputVideo);
            psi.ArgumentList.Add("-vf");
            psi.ArgumentList.Add(filter);
            psi.ArgumentList.Add("-c:v");
            psi.ArgumentList.Add("libx264");
            psi.ArgumentList.Add("-preset");
            psi.ArgumentList.Add("fast");
            psi.ArgumentList.Add("-crf");
            psi.ArgumentList.Add("18");
            psi.ArgumentList.Add("-pix_fmt");
            psi.ArgumentList.Add("yuv420p");
            psi.ArgumentList.Add("-c:a");
            psi.ArgumentList.Add("copy");
            psi.ArgumentList.Add(outputVideo);

            using var process = new Process { StartInfo = psi };
            runningProcess = process;

            process.ErrorDataReceived += (s, e) =>
            {
                if (cancellationToken.IsCancellationRequested || string.IsNullOrEmpty(e.Data) || totalDuration <= 0.0)
                {
                    return;
                }

                var match = TimeRegex.Match(e.Data);
                if (match.Success)
                {
                    if (int.TryParse(match.Groups[1].Value, out var hours) &&
                        int.TryParse(match.Groups[2].Value, out var mins) &&
                        double.TryParse(match.Groups[3].Value, NumberStyles.Any, CultureInfo.InvariantCulture, out var secs))
                    {
                        var currentSeconds = (hours * 3600) + (mins * 60) + secs;
                        var ratio = Math.Clamp(currentSeconds / totalDuration, 0.0, 1.0);
                        progress?.Report(ratio);
                    }
                }
            };

            // FFmpeg writes progress to stderr; drain stdout too so its pipe cannot block the process.
            process.OutputDataReceived += (_, _) => { };

            process.Start();
            process.BeginErrorReadLine();
            process.BeginOutputReadLine();

            using (cancellationToken.Register(() => TryKillProcessTree(process)))
            {
                await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
            }

            cancellationToken.ThrowIfCancellationRequested();

            if (process.ExitCode == 0 && File.Exists(outputVideo) && new FileInfo(outputVideo).Length > 0)
            {
                progress?.Report(1.0);
                return true;
            }

            return false;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch
        {
            if (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(runningProcess);
                throw new OperationCanceledException(cancellationToken);
            }

            return false;
        }
    }

    private async Task<bool> TryRunPythonFastModeAsync(
        string scriptPath,
        string inputVideo,
        string outputVideo,
        IReadOnlyList<WatermarkBox> boxes,
        bool isDynamicTracking,
        double refTimeSeconds,
        WatermarkPerfProfile perfProfile,
        string? trackJsonPath,
        IProgress<double>? progress,
        IProgress<string>? logProgress,
        CancellationToken cancellationToken)
    {
        Process? runningProcess = null;
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "python",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? string.Empty
            };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONUNBUFFERED"] = "1";

            var sharedProPainterDir = FindSharedProPainterDir(scriptPath);
            if (!string.IsNullOrWhiteSpace(sharedProPainterDir))
            {
                psi.Environment["LUNAMEDIA_PROPAINTER_DIR"] = sharedProPainterDir;
            }

            AppendCleanWatermarkArguments(
                psi.ArgumentList,
                scriptPath,
                mode: "fast",
                inputVideo,
                outputVideo,
                boxes,
                isDynamicTracking,
                refTimeSeconds,
                perfProfile,
                trackJsonPath);

            using var process = new Process { StartInfo = psi };
            runningProcess = process;
            var standardOutputClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var standardErrorClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            void HandleLine(string? line)
            {
                if (string.IsNullOrEmpty(line) || cancellationToken.IsCancellationRequested)
                {
                    return;
                }

                logProgress?.Report(line);

                if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                {
                    var parts = line.Split('|', 3);
                    if (parts.Length >= 2 && int.TryParse(parts[1], out var percent))
                    {
                        var clampedPercent = Math.Clamp(percent, 0, 99);
                        progress?.Report(clampedPercent / 100.0);
                    }
                }
            }

            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardOutputClosed.TrySetResult(true);
                }
                else
                {
                    HandleLine(e.Data);
                }
            };
            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardErrorClosed.TrySetResult(true);
                }
                else
                {
                    HandleLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using (cancellationToken.Register(() => TryKillProcessTree(process)))
            {
                await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
            }

            cancellationToken.ThrowIfCancellationRequested();
            await Task.WhenAll(standardOutputClosed.Task, standardErrorClosed.Task).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            return process.ExitCode == 0 && File.Exists(outputVideo) && new FileInfo(outputVideo).Length > 0;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch
        {
            if (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(runningProcess);
                throw new OperationCanceledException(cancellationToken);
            }

            return false;
        }
    }

    /// <summary>
    /// Xóa watermark Chế độ Cân Bằng 3.5 (Lai CPU + GPU — Work-Stealing + Temporal Median/Flow) qua clean_watermark.py --mode balanced.
    /// Hỗ trợ đầy đủ đa vùng, khoảng giây (StartSeconds/EndSeconds), theo dõi watermark động và mức phân tải.
    /// </summary>
    public async Task<bool> RemoveWatermarkBalancedAsync(
        string inputVideo,
        string outputVideo,
        IReadOnlyList<WatermarkBox> boxes,
        bool isDynamicTracking = false,
        double refTimeSeconds = 1.0,
        IProgress<double>? progress = null,
        IProgress<string>? logProgress = null,
        CancellationToken cancellationToken = default,
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        string? trackJsonPath = null)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(inputVideo) || !File.Exists(inputVideo))
        {
            logProgress?.Report("Không tìm thấy tệp video đầu vào.");
            return false;
        }

        if (boxes is null || boxes.Count == 0)
        {
            logProgress?.Report("Chưa có vùng chọn watermark hợp lệ.");
            return false;
        }

        var scriptPath = FindScriptPath();
        if (string.IsNullOrEmpty(scriptPath) || !File.Exists(scriptPath))
        {
            logProgress?.Report($"Không tìm thấy tệp script xử lý: {scriptPath}");
            return false;
        }

        var (vidW, vidH) = await GetVideoDimensionsAsync(inputVideo, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        var clampedBoxes = ClampBoxes(boxes, vidW, vidH);
        if (clampedBoxes.Count == 0)
        {
            logProgress?.Report("Vùng chọn watermark không hợp lệ so với kích thước video.");
            return false;
        }

        Process? runningProcess = null;
        try
        {
            var outputDir = Path.GetDirectoryName(outputVideo);
            if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }

            logProgress?.Report($"Khởi động Chế độ Cân Bằng 3.5 (Lai CPU + GPU): {scriptPath}");

            var psi = new ProcessStartInfo
            {
                FileName = "python",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? string.Empty
            };
            psi.Environment["PYTHONUTF8"] = "1";
            psi.Environment["PYTHONUNBUFFERED"] = "1";

            var sharedProPainterDir = FindSharedProPainterDir(scriptPath);
            if (!string.IsNullOrWhiteSpace(sharedProPainterDir))
            {
                psi.Environment["LUNAMEDIA_PROPAINTER_DIR"] = sharedProPainterDir;
            }

            AppendCleanWatermarkArguments(
                psi.ArgumentList,
                scriptPath,
                mode: "balanced",
                inputVideo,
                outputVideo,
                clampedBoxes,
                isDynamicTracking,
                refTimeSeconds,
                perfProfile,
                trackJsonPath);

            using var process = new Process { StartInfo = psi };
            runningProcess = process;
            var outputLines = new ConcurrentQueue<string>();
            var standardOutputClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var standardErrorClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            void CaptureOutputLine(string? line)
            {
                if (string.IsNullOrEmpty(line) || cancellationToken.IsCancellationRequested)
                {
                    return;
                }

                outputLines.Enqueue(line);
                while (outputLines.Count > 8)
                {
                    outputLines.TryDequeue(out _);
                }

                logProgress?.Report(line);

                if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                {
                    var parts = line.Split('|', 3);
                    if (parts.Length >= 2 && int.TryParse(parts[1], out var percent))
                    {
                        var clampedPercent = Math.Clamp(percent, 0, 99);
                        progress?.Report(clampedPercent / 100.0);
                    }
                }
            }

            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardOutputClosed.TrySetResult(true);
                }
                else
                {
                    CaptureOutputLine(e.Data);
                }
            };
            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardErrorClosed.TrySetResult(true);
                }
                else
                {
                    CaptureOutputLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using (cancellationToken.Register(() => TryKillProcessTree(process)))
            {
                await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
            }

            cancellationToken.ThrowIfCancellationRequested();
            await Task.WhenAll(standardOutputClosed.Task, standardErrorClosed.Task).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            if (process.ExitCode == 0 && File.Exists(outputVideo) && new FileInfo(outputVideo).Length > 0)
            {
                progress?.Report(1.0);
                logProgress?.Report("Chế độ Cân Bằng 3.5 hoàn tất thành công 100%!");
                return true;
            }

            var detail = string.Join(" | ", outputLines);
            if (detail.Length > 1200)
            {
                detail = detail[^1200..];
            }

            logProgress?.Report(string.IsNullOrWhiteSpace(detail)
                ? $"LỖI AI: Tiến trình Cân Bằng kết thúc với mã {process.ExitCode} và không trả về chi tiết lỗi."
                : $"LỖI AI: Tiến trình Cân Bằng kết thúc với mã {process.ExitCode}. {detail}");
            return false;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch (Exception ex)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(runningProcess);
                throw new OperationCanceledException(cancellationToken);
            }

            logProgress?.Report($"LỖI AI: Không thể chạy Chế độ Cân Bằng: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Xóa watermark nâng cao bằng ProPainter AI (1 vùng tĩnh) — giữ tương thích ngược với caller cũ.
    /// </summary>
    public Task<bool> RemoveWatermarkAiAsync(
        string inputVideo,
        string outputVideo,
        int x, int y, int w, int h,
        IProgress<string>? logProgress = null,
        CancellationToken cancellationToken = default)
        => RemoveWatermarkAiAsync(
            inputVideo,
            outputVideo,
            new[] { new WatermarkBox(x, y, w, h) },
            isDynamicTracking: false,
            refTimeSeconds: 1.0,
            logProgress: logProgress,
            cancellationToken: cancellationToken);

    /// <summary>
    /// Xóa watermark nâng cao sử dụng mạng nơ-ron sâu ProPainter AI (ICCV 2023) qua script Python.
    /// Hỗ trợ nhiều vùng logo đồng thời, khoảng giây, theo dõi watermark động và mức phân tải.
    /// </summary>
    public async Task<bool> RemoveWatermarkAiAsync(
        string inputVideo,
        string outputVideo,
        IReadOnlyList<WatermarkBox> boxes,
        bool isDynamicTracking = false,
        double refTimeSeconds = 1.0,
        IProgress<string>? logProgress = null,
        CancellationToken cancellationToken = default,
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        string? trackJsonPath = null)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(inputVideo) || !File.Exists(inputVideo))
        {
            logProgress?.Report("Không tìm thấy tệp video đầu vào.");
            return false;
        }

        if (boxes is null || boxes.Count == 0)
        {
            logProgress?.Report("Chưa có vùng chọn watermark hợp lệ.");
            return false;
        }

        var scriptPath = FindScriptPath();
        if (string.IsNullOrEmpty(scriptPath) || !File.Exists(scriptPath))
        {
            logProgress?.Report($"Không tìm thấy tệp script AI: {scriptPath}");
            return false;
        }

        var (vidW, vidH) = await GetVideoDimensionsAsync(inputVideo, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        var clampedBoxes = ClampBoxes(boxes, vidW, vidH);
        if (clampedBoxes.Count == 0)
        {
            logProgress?.Report("Vùng chọn watermark không hợp lệ so với kích thước video.");
            return false;
        }

        Process? runningProcess = null;
        try
        {
            var outputDir = Path.GetDirectoryName(outputVideo);
            if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }

            logProgress?.Report($"Khởi động tiến trình AI ProPainter bằng Python: {scriptPath}");

            var psi = new ProcessStartInfo
            {
                FileName = "python",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? string.Empty
            };
            psi.Environment["PYTHONUTF8"] = "1";
            // stdout bị chuyển hướng qua pipe nên Python mặc định gom bộ đệm; tắt để log/tiến độ tới UI ngay.
            psi.Environment["PYTHONUNBUFFERED"] = "1";

            var sharedProPainterDir = FindSharedProPainterDir(scriptPath);
            if (!string.IsNullOrWhiteSpace(sharedProPainterDir))
            {
                psi.Environment["LUNAMEDIA_PROPAINTER_DIR"] = sharedProPainterDir;
            }

            AppendCleanWatermarkArguments(
                psi.ArgumentList,
                scriptPath,
                mode: "ai",
                inputVideo,
                outputVideo,
                clampedBoxes,
                isDynamicTracking,
                refTimeSeconds,
                perfProfile,
                trackJsonPath);

            using var process = new Process { StartInfo = psi };
            runningProcess = process;
            var outputLines = new ConcurrentQueue<string>();
            var standardOutputClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var standardErrorClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            void CaptureOutputLine(string? line)
            {
                if (!string.IsNullOrEmpty(line) && !cancellationToken.IsCancellationRequested)
                {
                    outputLines.Enqueue(line);
                    while (outputLines.Count > 8)
                    {
                        outputLines.TryDequeue(out _);
                    }

                    logProgress?.Report(line);
                }
            }

            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardOutputClosed.TrySetResult(true);
                }
                else
                {
                    CaptureOutputLine(e.Data);
                }
            };
            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    standardErrorClosed.TrySetResult(true);
                }
                else
                {
                    CaptureOutputLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using (cancellationToken.Register(() => TryKillProcessTree(process)))
            {
                await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
            }

            cancellationToken.ThrowIfCancellationRequested();
            await Task.WhenAll(standardOutputClosed.Task, standardErrorClosed.Task).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            if (process.ExitCode == 0 && File.Exists(outputVideo) && new FileInfo(outputVideo).Length > 0)
            {
                logProgress?.Report("Quá trình AI Inpainting hoàn tất thành công 100%!");
                return true;
            }

            var detail = string.Join(" | ", outputLines);
            if (detail.Length > 1200)
            {
                detail = detail[^1200..];
            }

            logProgress?.Report(string.IsNullOrWhiteSpace(detail)
                ? $"LỖI AI: Tiến trình kết thúc với mã {process.ExitCode} và không trả về chi tiết lỗi."
                : $"LỖI AI: Tiến trình kết thúc với mã {process.ExitCode}. {detail}");
            return false;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch (Exception ex)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(runningProcess);
                throw new OperationCanceledException(cancellationToken);
            }

            logProgress?.Report($"LỖI AI: Không thể chạy công cụ AI: {ex.Message}");
            return false;
        }
    }

    private static string BuildDelogoFilter(WatermarkBox box)
    {
        var baseFilter = $"delogo=x={box.X}:y={box.Y}:w={box.W}:h={box.H}";

        if (box.StartSeconds.HasValue && box.EndSeconds.HasValue)
        {
            var start = box.StartSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture);
            var end = box.EndSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture);
            return $"{baseFilter}:enable='between(t,{start},{end})'";
        }

        if (box.StartSeconds.HasValue)
        {
            var start = box.StartSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture);
            return $"{baseFilter}:enable='gte(t,{start})'";
        }

        if (box.EndSeconds.HasValue)
        {
            var end = box.EndSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture);
            return $"{baseFilter}:enable='lte(t,{end})'";
        }

        return baseFilter;
    }

    private static List<WatermarkBox> ClampBoxes(IReadOnlyList<WatermarkBox> boxes, int vidW, int vidH)
    {
        var result = new List<WatermarkBox>(boxes.Count);
        var seen = new HashSet<WatermarkBox>();

        foreach (var box in boxes)
        {
            if (box.W < 2 || box.H < 2)
            {
                continue;
            }

            var safeX = Math.Clamp(box.X, 0, Math.Max(0, vidW - 2));
            var safeY = Math.Clamp(box.Y, 0, Math.Max(0, vidH - 2));
            var safeW = Math.Clamp(box.W, 2, Math.Max(2, vidW - safeX));
            var safeH = Math.Clamp(box.H, 2, Math.Max(2, vidH - safeY));

            double? safeStart = box.StartSeconds is double s && double.IsFinite(s) && s >= 0.0
                ? Math.Round(s, 3)
                : null;
            double? safeEnd = box.EndSeconds is double e && double.IsFinite(e) && e >= 0.0
                ? Math.Round(e, 3)
                : null;

            if (safeStart.HasValue && safeEnd.HasValue && safeEnd.Value <= safeStart.Value)
            {
                continue;
            }

            var normalized = new WatermarkBox(safeX, safeY, safeW, safeH, safeStart, safeEnd);
            if (seen.Add(normalized))
            {
                result.Add(normalized);
            }
        }

        return result;
    }

    private static void AppendCleanWatermarkArguments(
        Collection<string> args,
        string scriptPath,
        string mode,
        string inputVideo,
        string outputVideo,
        IReadOnlyList<WatermarkBox> boxes,
        bool isDynamicTracking,
        double refTimeSeconds,
        WatermarkPerfProfile perfProfile = WatermarkPerfProfile.Auto,
        string? trackJsonPath = null)
    {
        args.Add(scriptPath);
        args.Add("--mode");
        args.Add(mode);
        args.Add("--perf_profile");
        args.Add(ToCliPerfProfile(perfProfile));
        args.Add("--tracking");
        args.Add(isDynamicTracking ? "dynamic" : "static");
        args.Add("--ref_time");
        var safeRefTime = double.IsFinite(refTimeSeconds) ? Math.Max(0.0, refTimeSeconds) : 0.0;
        args.Add(safeRefTime.ToString("0.###", CultureInfo.InvariantCulture));
        args.Add("--video");
        args.Add(inputVideo);
        args.Add("--output");
        args.Add(outputVideo);

        foreach (var box in boxes)
        {
            args.Add("--box");
            args.Add(box.X.ToString(CultureInfo.InvariantCulture));
            args.Add(box.Y.ToString(CultureInfo.InvariantCulture));
            args.Add(box.W.ToString(CultureInfo.InvariantCulture));
            args.Add(box.H.ToString(CultureInfo.InvariantCulture));
        }

        if (boxes.Any(b => b.StartSeconds.HasValue || b.EndSeconds.HasValue))
        {
            foreach (var box in boxes)
            {
                args.Add("--time_range");
                args.Add(box.StartSeconds.HasValue
                    ? box.StartSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture)
                    : "-1");
                args.Add(box.EndSeconds.HasValue
                    ? box.EndSeconds.Value.ToString("0.###", CultureInfo.InvariantCulture)
                    : "-1");
            }
        }

        if (!string.IsNullOrWhiteSpace(trackJsonPath) && File.Exists(trackJsonPath))
        {
            args.Add("--track_json");
            args.Add(trackJsonPath);
        }
    }

    private static string ToCliPerfProfile(WatermarkPerfProfile perfProfile) => perfProfile switch
    {
        WatermarkPerfProfile.Eco => "eco",
        WatermarkPerfProfile.Max => "max",
        _ => "auto"
    };

    private static bool TryParseJsonObject(string rawOutput, out JsonDocument? document, out JsonElement root)
    {
        document = null;
        root = default;

        var trimmed = rawOutput.Trim();
        var startIdx = trimmed.IndexOf('{');
        var endIdx = trimmed.LastIndexOf('}');
        if (startIdx < 0 || endIdx <= startIdx)
        {
            return false;
        }

        var jsonSlice = trimmed.Substring(startIdx, endIdx - startIdx + 1);
        var parsed = JsonDocument.Parse(jsonSlice);
        if (parsed.RootElement.ValueKind != JsonValueKind.Object)
        {
            parsed.Dispose();
            return false;
        }

        document = parsed;
        root = parsed.RootElement;
        return true;
    }

    private static int ReadJsonInt(JsonElement obj, string prop, int fallback = 0)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out var v)) return v;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var d) && double.IsFinite(d)) return (int)Math.Round(d);
        return fallback;
    }

    private static double ReadJsonDouble(JsonElement obj, string prop, double fallback = 0.0)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var d) && double.IsFinite(d)
            ? d
            : fallback;
    }

    private static double? ReadJsonNullableDouble(JsonElement obj, string prop)
    {
        if (!obj.TryGetProperty(prop, out var el)) return null;
        if (el.ValueKind == JsonValueKind.Null || el.ValueKind == JsonValueKind.Undefined) return null;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var d) && double.IsFinite(d) && d >= 0.0)
        {
            return Math.Round(d, 3);
        }
        return null;
    }

    private static string ReadJsonString(JsonElement obj, string prop, string fallback = "")
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind == JsonValueKind.String ? (el.GetString() ?? fallback) : fallback;
    }

    private static bool ReadJsonBool(JsonElement obj, string prop, bool fallback = false)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => fallback
        };
    }

    private static HardwareProfileInfo ParseHardwareProfileJson(string rawOutput)
    {
        try
        {
            if (!TryParseJsonObject(rawOutput, out var doc, out var root) || doc is null)
            {
                return HardwareProfileInfo.CreateFallback();
            }

            using var _ = doc;

            var warnings = new List<string>();
            if (root.TryGetProperty("warnings", out var warnEl) && warnEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in warnEl.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        var text = item.GetString();
                        if (!string.IsNullOrWhiteSpace(text))
                        {
                            warnings.Add(text);
                        }
                    }
                }
            }

            var tier = Math.Clamp(ReadJsonInt(root, "tier", 0), 0, 4);
            var tierLabel = ReadJsonString(root, "tier_label", $"Hạng {tier}");
            var summaryText = ReadJsonString(root, "summary_text", tierLabel);
            var recommendedMode = ReadJsonString(root, "recommended_mode", tier == 0 ? "fast" : (tier == 1 ? "balanced" : "ai"))
                .Trim()
                .ToLowerInvariant();
            if (recommendedMode is not ("fast" or "balanced" or "ai"))
            {
                recommendedMode = tier == 0 ? "fast" : (tier == 1 ? "balanced" : "ai");
            }

            return new HardwareProfileInfo
            {
                Tier = tier,
                TierLabel = tierLabel,
                SummaryText = string.IsNullOrWhiteSpace(summaryText) ? tierLabel : summaryText,
                RecommendedMode = recommendedMode,
                GpuName = ReadJsonString(root, "gpu_name"),
                CpuThreads = ReadJsonInt(root, "cpu_threads"),
                TotalRamGb = ReadJsonDouble(root, "total_ram_gb"),
                AvailRamGb = ReadJsonDouble(root, "avail_ram_gb"),
                EncoderLabel = ReadJsonString(root, "encoder_label", "libx264"),
                CudaStreams = ReadJsonInt(root, "cuda_streams"),
                HybridCpuGpuEnabled = ReadJsonBool(root, "hybrid_cpu_gpu_enabled"),
                Warnings = warnings,
                IsFallback = false
            };
        }
        catch
        {
            return HardwareProfileInfo.CreateFallback();
        }
    }

    private static AutoDetectWatermarkResult ParseAutoDetectJson(string rawOutput)
    {
        try
        {
            if (!TryParseJsonObject(rawOutput, out var doc, out var root) || doc is null)
            {
                return AutoDetectWatermarkResult.CreateFailure("Dữ liệu trả về từ bộ tự nhận diện không hợp lệ.");
            }

            using var _ = doc;

            var regions = new List<DetectedWatermarkRegion>();
            if (root.TryGetProperty("regions", out var regionsEl) && regionsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in regionsEl.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }

                    var x = Math.Max(0, ReadJsonInt(item, "x", 0));
                    var y = Math.Max(0, ReadJsonInt(item, "y", 0));
                    var w = ReadJsonInt(item, "w", 0);
                    var h = ReadJsonInt(item, "h", 0);
                    if (w <= 4 || h <= 4)
                    {
                        continue;
                    }

                    var startSec = ReadJsonNullableDouble(item, "start_seconds");
                    var endSec = ReadJsonNullableDouble(item, "end_seconds");
                    if (startSec.HasValue && endSec.HasValue && endSec.Value <= startSec.Value)
                    {
                        startSec = null;
                        endSec = null;
                    }

                    var segments = new List<TrackSegmentRange>();
                    if (item.TryGetProperty("segments", out var segsEl) && segsEl.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var segItem in segsEl.EnumerateArray())
                        {
                            if (segItem.ValueKind != JsonValueKind.Array || segItem.GetArrayLength() < 2)
                            {
                                continue;
                            }
                            var sVal = segItem[0].ValueKind == JsonValueKind.Number ? segItem[0].GetDouble() : -1.0;
                            var eVal = segItem[1].ValueKind == JsonValueKind.Number ? segItem[1].GetDouble() : -1.0;
                            if (double.IsFinite(sVal) && double.IsFinite(eVal) && eVal > sVal && sVal >= 0.0)
                            {
                                segments.Add(new TrackSegmentRange(Math.Round(sVal, 3), Math.Round(eVal, 3)));
                            }
                        }
                    }

                    var confidence = Math.Clamp(ReadJsonDouble(item, "confidence", 0.0), 0.0, 1.0);
                    var isDynamic = ReadJsonBool(item, "is_dynamic", false);
                    var kind = ReadJsonString(item, "kind", "logo");
                    var label = ReadJsonString(item, "label");

                    regions.Add(new DetectedWatermarkRegion
                    {
                        X = x,
                        Y = y,
                        W = w,
                        H = h,
                        StartSeconds = startSec,
                        EndSeconds = endSec,
                        Segments = segments,
                        IsDynamic = isDynamic,
                        Confidence = confidence,
                        Kind = string.IsNullOrWhiteSpace(kind) ? "logo" : kind,
                        Label = label
                    });

                    if (regions.Count >= 6)
                    {
                        break;
                    }
                }
            }

            var suggestDynamic = ReadJsonBool(root, "suggest_dynamic", regions.Any(r => r.IsDynamic));
            var backend = ReadJsonString(root, "backend", "tier1_temporal_edge");
            var usedOnnx = ReadJsonBool(root, "used_onnx", false);
            var trackFile = ReadJsonString(root, "track_file");
            var fps = ReadJsonDouble(root, "fps", 0.0);
            var totalFrames = ReadJsonInt(root, "total_frames", 0);
            var summaryText = ReadJsonString(root, "summary_text");
            if (string.IsNullOrWhiteSpace(summaryText))
            {
                summaryText = regions.Count == 0
                    ? "Không phát hiện watermark nổi bật — bạn có thể thử bật 'Chỉ quét tại khung hình đang xem' hoặc tự khoanh thủ công."
                    : $"Đã nhận diện {regions.Count} vùng watermark. Kiểm tra lại trước khi bấm Bắt đầu.";
            }

            return new AutoDetectWatermarkResult
            {
                Regions = regions,
                SuggestDynamic = suggestDynamic,
                SummaryText = summaryText,
                Backend = backend,
                UsedOnnx = usedOnnx,
                TrackFilePath = string.IsNullOrWhiteSpace(trackFile) ? null : trackFile,
                Fps = fps,
                TotalFrames = totalFrames,
                Success = true
            };
        }
        catch (Exception ex)
        {
            return AutoDetectWatermarkResult.CreateFailure($"Lỗi phân tích kết quả tự nhận diện: {ex.Message}");
        }
    }

    /// <summary>
    /// Đọc dữ liệu tọa độ từng khung hình từ tệp track_cache.json để UI hiển thị và tua xem trước.
    /// </summary>
    public static WatermarkTrackCacheData? LoadTrackCache(string? trackJsonPath)
    {
        if (string.IsNullOrWhiteSpace(trackJsonPath) || !File.Exists(trackJsonPath))
        {
            return null;
        }

        try
        {
            var json = File.ReadAllText(trackJsonPath, Encoding.UTF8);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return null;
            }

            var fps = ReadJsonDouble(root, "fps", 30.0);
            if (fps <= 0.1) fps = 30.0;
            var totalFrames = ReadJsonInt(root, "total_frames", 0);
            var duration = ReadJsonDouble(root, "duration", 0.0);
            var regions = new List<TrackRegionTimeline>();

            if (root.TryGetProperty("regions", out var regionsEl) && regionsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var reg in regionsEl.EnumerateArray())
                {
                    var boxIndex = ReadJsonInt(reg, "box_index", regions.Count);
                    var segs = new List<TrackSegmentRange>();
                    if (reg.TryGetProperty("segments", out var segsEl) && segsEl.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var segItem in segsEl.EnumerateArray())
                        {
                            if (segItem.ValueKind != JsonValueKind.Array || segItem.GetArrayLength() < 2)
                            {
                                continue;
                            }
                            var sVal = segItem[0].ValueKind == JsonValueKind.Number ? segItem[0].GetDouble() : -1.0;
                            var eVal = segItem[1].ValueKind == JsonValueKind.Number ? segItem[1].GetDouble() : -1.0;
                            if (double.IsFinite(sVal) && double.IsFinite(eVal) && eVal > sVal && sVal >= 0.0)
                            {
                                segs.Add(new TrackSegmentRange(sVal, eVal));
                            }
                        }
                    }

                    if (!reg.TryGetProperty("tracks", out var tracksEl) || tracksEl.ValueKind != JsonValueKind.Array)
                    {
                        continue;
                    }

                    var len = tracksEl.GetArrayLength();
                    var xs = new int[len];
                    var ys = new int[len];
                    var ws = new int[len];
                    var hs = new int[len];
                    var pres = new bool[len];
                    var idx = 0;
                    foreach (var row in tracksEl.EnumerateArray())
                    {
                        if (row.ValueKind == JsonValueKind.Array && row.GetArrayLength() >= 5)
                        {
                            xs[idx] = row[0].GetInt32();
                            ys[idx] = row[1].GetInt32();
                            ws[idx] = row[2].GetInt32();
                            hs[idx] = row[3].GetInt32();
                            pres[idx] = row[4].GetInt32() != 0;
                        }
                        idx++;
                    }

                    regions.Add(new TrackRegionTimeline
                    {
                        BoxIndex = boxIndex,
                        Segments = segs,
                        X = xs,
                        Y = ys,
                        W = ws,
                        H = hs,
                        Present = pres
                    });
                }
            }

            return new WatermarkTrackCacheData
            {
                TrackJsonPath = trackJsonPath,
                Fps = fps,
                TotalFrames = totalFrames,
                DurationSeconds = duration,
                Regions = regions
            };
        }
        catch
        {
            return null;
        }
    }

    public static void TryDeleteTrackCacheFiles(string? trackJsonPath)
    {
        if (string.IsNullOrWhiteSpace(trackJsonPath))
        {
            return;
        }

        TryDeleteFile(trackJsonPath);
        try
        {
            var npzPath = Path.ChangeExtension(trackJsonPath, ".npz");
            TryDeleteFile(npzPath);
        }
        catch
        {
        }
    }

    /// <summary>
    /// Gỡ bỏ 1 vùng khỏi tệp track_cache.json (giữ nguyên samples_key trong .npz cho các vùng còn lại)
    /// để khi người dùng bấm X bỏ qua vùng không cần xóa, bước xóa vẫn dùng được cache tốc độ cao.
    /// </summary>
    public static WatermarkTrackCacheData? RemoveRegionFromTrackCache(WatermarkTrackCacheData? cache, int regionIndex)
    {
        if (cache is null || string.IsNullOrWhiteSpace(cache.TrackJsonPath) || !File.Exists(cache.TrackJsonPath))
        {
            return null;
        }

        if (regionIndex < 0 || regionIndex >= cache.Regions.Count)
        {
            return cache;
        }

        if (cache.Regions.Count <= 1)
        {
            TryDeleteTrackCacheFiles(cache.TrackJsonPath);
            return null;
        }

        try
        {
            var raw = File.ReadAllText(cache.TrackJsonPath, Encoding.UTF8);
            var rootNode = System.Text.Json.Nodes.JsonNode.Parse(raw) as System.Text.Json.Nodes.JsonObject;
            if (rootNode?["regions"] is not System.Text.Json.Nodes.JsonArray regionsArr
                || regionIndex >= regionsArr.Count)
            {
                TryDeleteTrackCacheFiles(cache.TrackJsonPath);
                return null;
            }

            regionsArr.RemoveAt(regionIndex);
            for (int i = 0; i < regionsArr.Count; i++)
            {
                if (regionsArr[i] is System.Text.Json.Nodes.JsonObject regObj)
                {
                    regObj["box_index"] = i;
                }
            }

            File.WriteAllText(cache.TrackJsonPath, rootNode.ToJsonString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

            var remaining = cache.Regions
                .Where((_, idx) => idx != regionIndex)
                .Select((r, newIdx) => new TrackRegionTimeline
                {
                    BoxIndex = newIdx,
                    Segments = r.Segments,
                    X = r.X,
                    Y = r.Y,
                    W = r.W,
                    H = r.H,
                    Present = r.Present
                })
                .ToList();

            return new WatermarkTrackCacheData
            {
                TrackJsonPath = cache.TrackJsonPath,
                Fps = cache.Fps,
                TotalFrames = cache.TotalFrames,
                DurationSeconds = cache.DurationSeconds,
                Regions = remaining
            };
        }
        catch
        {
            TryDeleteTrackCacheFiles(cache.TrackJsonPath);
            return null;
        }
    }

    private static string? FindSharedProPainterDir(string scriptPath)
    {
        var candidates = new List<string>();

        var configured = Environment.GetEnvironmentVariable("LUNAMEDIA_PROPAINTER_DIR");
        if (!string.IsNullOrWhiteSpace(configured))
        {
            candidates.Add(configured);
        }

        var scriptDir = Path.GetDirectoryName(scriptPath);
        if (!string.IsNullOrWhiteSpace(scriptDir))
        {
            candidates.Add(Path.Combine(scriptDir, "ProPainter"));
        }

        var baseDir = AppDomain.CurrentDomain.BaseDirectory;
        if (!string.IsNullOrWhiteSpace(baseDir))
        {
            candidates.Add(Path.Combine(baseDir, "tools", "watermark_remover", "ProPainter"));

            // Duyệt ngược các thư mục cha từ BaseDirectory (bin\Debug\net10.0-windows -> repo root)
            try
            {
                var current = new DirectoryInfo(baseDir);
                for (int depth = 0; depth < 6 && current.Parent != null; depth++)
                {
                    current = current.Parent;
                    candidates.Add(Path.Combine(current.FullName, "tools", "watermark_remover", "ProPainter"));
                }
            }
            catch
            {
            }
        }

        candidates.Add(Path.Combine(Directory.GetCurrentDirectory(), "tools", "watermark_remover", "ProPainter"));

        var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            candidates.Add(Path.Combine(localAppData, "Programs", "LunaMedia", "tools", "watermark_remover", "ProPainter"));
        }

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var normalizedCandidates = new List<string>();
        foreach (var raw in candidates)
        {
            try
            {
                var full = Path.GetFullPath(raw);
                if (seen.Add(full))
                {
                    normalizedCandidates.Add(full);
                }
            }
            catch
            {
            }
        }

        // Ưu tiên thư mục đã có sẵn trọng số ProPainter.pth
        foreach (var dir in normalizedCandidates)
        {
            try
            {
                if (File.Exists(Path.Combine(dir, "weights", "ProPainter.pth")))
                {
                    return dir;
                }
            }
            catch
            {
            }
        }

        // Dự phòng: thư mục đã clone mã nguồn ProPainter
        foreach (var dir in normalizedCandidates)
        {
            try
            {
                if (File.Exists(Path.Combine(dir, "inference_propainter.py")))
                {
                    return dir;
                }
            }
            catch
            {
            }
        }

        return null;
    }

    private static void TryKillProcessTree(Process? process)
    {
        if (process is null)
        {
            return;
        }

        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch
        {
        }
    }

    private static string FindScriptPath() => FindToolScriptPath("clean_watermark.py");

    private static string FindToolScriptPath(string scriptFileName)
    {
        var baseDir = AppDomain.CurrentDomain.BaseDirectory;
        var candidates = new List<string>
        {
            Path.Combine(baseDir, "tools", "watermark_remover", scriptFileName),
            Path.Combine(baseDir, "..", "..", "..", "..", "tools", "watermark_remover", scriptFileName),
            Path.Combine(Directory.GetCurrentDirectory(), "tools", "watermark_remover", scriptFileName)
        };

        try
        {
            var current = new DirectoryInfo(baseDir);
            for (int depth = 0; depth < 6 && current.Parent != null; depth++)
            {
                current = current.Parent;
                candidates.Add(Path.Combine(current.FullName, "tools", "watermark_remover", scriptFileName));
            }
        }
        catch
        {
        }

        foreach (var c in candidates)
        {
            try
            {
                if (File.Exists(c))
                {
                    return Path.GetFullPath(c);
                }
            }
            catch
            {
            }
        }

        return candidates[0];
    }

    private static ProcessStartInfo CreateToolStartInfo(string fileName, params string[] arguments)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };

        foreach (var argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        return startInfo;
    }

    private static async Task<(int ExitCode, string StandardOutput, string StandardError, bool TimedOut)>
        RunCapturedProcessAsync(ProcessStartInfo startInfo, TimeSpan timeout, CancellationToken cancellationToken)
    {
        using var process = new Process { StartInfo = startInfo };
        process.Start();

        // Drain both redirected streams concurrently; otherwise FFmpeg can block when a pipe fills.
        var standardOutputTask = process.StandardOutput.ReadToEndAsync();
        var standardErrorTask = process.StandardError.ReadToEndAsync();
        using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutSource.CancelAfter(timeout);

        var timedOut = false;
        try
        {
            await process.WaitForExitAsync(timeoutSource.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (timeoutSource.IsCancellationRequested)
        {
            timedOut = !cancellationToken.IsCancellationRequested;
            try
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                }
            }
            catch
            {
            }

            await process.WaitForExitAsync().ConfigureAwait(false);
            if (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
        }

        var standardOutput = await standardOutputTask.ConfigureAwait(false);
        var standardError = await standardErrorTask.ConfigureAwait(false);
        return (timedOut ? -1 : process.ExitCode, standardOutput, standardError, timedOut);
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch
        {
        }
    }
}
