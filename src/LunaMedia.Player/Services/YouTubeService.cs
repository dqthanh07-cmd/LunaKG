using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using LunaMedia.Player.Models;

namespace LunaMedia.Player.Services;

/// <summary>
/// Dịch vụ tích hợp YouTube công khai cho LunaMedia sử dụng yt-dlp và FFmpeg cục bộ.
/// Hỗ trợ tìm kiếm video, nạp metadata từ liên kết công khai, trích xuất luồng HTTPS phát trực tiếp qua LibVLC
/// và tải video/nhạc chất lượng cao với báo cáo tiến độ và hủy tác vụ an toàn.
/// </summary>
public sealed class YouTubeService
{
    private static readonly Lazy<YouTubeService> _lazyInstance = new(() => new YouTubeService());
    public static YouTubeService Instance => _lazyInstance.Value;

    private static readonly HashSet<string> AllowedYouTubeHosts = new(StringComparer.OrdinalIgnoreCase)
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be"
    };

    private static readonly HashSet<string> ReservedWindowsNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"
    };

    private static readonly Regex AnsiEscapeRegex = new(@"\x1B\[[0-9;]*[A-Za-z]", RegexOptions.Compiled);
    private static readonly Regex MultiWhitespaceRegex = new(@"\s+", RegexOptions.Compiled);
    private static readonly Regex VideoIdRegex = new(@"^[A-Za-z0-9_-]{6,20}$", RegexOptions.Compiled);
    private static readonly Regex TempFragmentSuffixRegex = new(@"\.f\d+\.[A-Za-z0-9]{2,5}$", RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private readonly object _runnerLock = new();
    private (string Executable, string[] PrefixArgs)? _cachedRunner;

    /// <summary>
    /// Kiểm tra chuỗi đầu vào có phải liên kết YouTube công khai HTTPS hợp lệ hay không.
    /// </summary>
    public static bool IsValidYouTubeUrl(string? input)
    {
        if (string.IsNullOrWhiteSpace(input))
        {
            return false;
        }

        var trimmed = input.Trim();
        foreach (var ch in trimmed)
        {
            if (char.IsControl(ch))
            {
                return false;
            }
        }

        if (!Uri.TryCreate(trimmed, UriKind.Absolute, out var uri))
        {
            return false;
        }

        if (!string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        if (!uri.IsDefaultPort || !string.IsNullOrEmpty(uri.UserInfo))
        {
            return false;
        }

        return AllowedYouTubeHosts.Contains(uri.Host);
    }

    /// <summary>
    /// Chuẩn hóa tên tệp tải về an toàn theo quy ước Windows, loại bỏ ký tự cấm và giới hạn độ dài.
    /// </summary>
    public static string SanitizeFileName(string? title, string fallback = "LunaMedia_YouTube")
    {
        if (string.IsNullOrWhiteSpace(title))
        {
            return fallback;
        }

        var invalidChars = Path.GetInvalidFileNameChars();
        var sb = new StringBuilder(title.Length);
        foreach (var ch in title)
        {
            if (char.IsControl(ch) || Array.IndexOf(invalidChars, ch) >= 0)
            {
                sb.Append(' ');
            }
            else
            {
                sb.Append(ch);
            }
        }

        var cleaned = MultiWhitespaceRegex.Replace(sb.ToString(), " ").Trim();
        cleaned = cleaned.Replace("..", "_", StringComparison.Ordinal);
        cleaned = cleaned.Trim(' ', '.');

        if (cleaned.Length > 90)
        {
            cleaned = cleaned[..90].Trim(' ', '.');
        }

        if (string.IsNullOrWhiteSpace(cleaned))
        {
            return fallback;
        }

        if (ReservedWindowsNames.Contains(cleaned))
        {
            cleaned = "_" + cleaned;
        }

        return cleaned;
    }

    /// <summary>
    /// Tìm kiếm video YouTube theo từ khóa hoặc nạp siêu dữ liệu từ một liên kết YouTube công khai.
    /// </summary>
    public async Task<IReadOnlyList<YouTubeVideoItem>> SearchOrResolveAsync(
        string queryOrUrl,
        int maxResults = 15,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(queryOrUrl))
        {
            return Array.Empty<YouTubeVideoItem>();
        }

        var trimmed = queryOrUrl.Trim();
        var clampedMax = Math.Clamp(maxResults, 1, 30);

        if (IsValidYouTubeUrl(trimmed))
        {
            var args = new[]
            {
                "--dump-single-json",
                "--no-playlist",
                "--skip-download",
                "--no-warnings",
                "--",
                trimmed
            };

            var result = await RunYtDlpCapturedAsync(args, TimeSpan.FromSeconds(30), ct).ConfigureAwait(false);
            if (result.ExitCode != 0 || string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                throw new InvalidOperationException(MapYtDlpError(result.StandardError, result.TimedOut, "Không thể nạp thông tin video YouTube."));
            }

            var item = ParseSingleVideoJson(result.StandardOutput, trimmed);
            return item != null ? new[] { item } : Array.Empty<YouTubeVideoItem>();
        }

        if (LooksLikeNonYouTubeUrl(trimmed))
        {
            throw new InvalidOperationException("Chỉ hỗ trợ liên kết YouTube công khai (https://youtube.com hoặc https://youtu.be).");
        }

        var searchArgs = new[]
        {
            "--flat-playlist",
            "--dump-single-json",
            "--no-warnings",
            "--",
            $"ytsearch{clampedMax}:{trimmed}"
        };

        var searchResult = await RunYtDlpCapturedAsync(searchArgs, TimeSpan.FromSeconds(30), ct).ConfigureAwait(false);
        if (searchResult.ExitCode != 0 || string.IsNullOrWhiteSpace(searchResult.StandardOutput))
        {
            throw new InvalidOperationException(MapYtDlpError(searchResult.StandardError, searchResult.TimedOut, "Không thể tìm kiếm video trên YouTube."));
        }

        return ParseSearchResultsJson(searchResult.StandardOutput);
    }

    /// <summary>
    /// Phân giải liên kết luồng phát HTTPS trực tiếp cho video YouTube (hỗ trợ 1080p DASH, 720p và Chỉ âm thanh).
    /// </summary>
    public async Task<YouTubeStreamResult> ResolvePlayableStreamAsync(
        YouTubeVideoItem item,
        YouTubeStreamQuality quality,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();

        if (item == null)
        {
            throw new ArgumentNullException(nameof(item));
        }

        var targetUrl = ResolveValidatedVideoPageUrl(item);
        if (string.IsNullOrEmpty(targetUrl))
        {
            throw new InvalidOperationException("Liên kết video YouTube không hợp lệ.");
        }

        var selector = quality switch
        {
            YouTubeStreamQuality.AudioOnly => "bestaudio[ext=m4a]/bestaudio/best",
            YouTubeStreamQuality.Hd720 => "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/best[height<=720]/bestvideo[height<=720]+bestaudio/best",
            _ => "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best"
        };

        var args = new[]
        {
            "--dump-single-json",
            "--no-playlist",
            "--no-warnings",
            "-f",
            selector,
            "--",
            targetUrl
        };

        var result = await RunYtDlpCapturedAsync(args, TimeSpan.FromSeconds(35), ct).ConfigureAwait(false);
        if (result.ExitCode != 0 || string.IsNullOrWhiteSpace(result.StandardOutput))
        {
            throw new InvalidOperationException(MapYtDlpError(result.StandardError, result.TimedOut, "Không thể trích xuất luồng phát cho video này."));
        }

        return ParsePlayableStreamJson(result.StandardOutput, item, quality);
    }

    /// <summary>
    /// Tải video MP4 chất lượng cao hoặc trích xuất nhạc (MP3 320k / M4A / FLAC) về thư mục chỉ định.
    /// Không ghi đè tệp sẵn có; hỗ trợ báo cáo tiến độ thời gian thực và hủy tác vụ an toàn kèm dọn tệp tạm.
    /// </summary>
    public async Task<YouTubeDownloadResult> DownloadAsync(
        YouTubeVideoItem item,
        YouTubeDownloadPreset preset,
        string outputFolder,
        IProgress<YouTubeDownloadProgress>? progress = null,
        CancellationToken ct = default)
    {
        if (item == null)
        {
            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = "Không có thông tin video để tải xuống."
            };
        }

        var targetUrl = ResolveValidatedVideoPageUrl(item);
        if (string.IsNullOrEmpty(targetUrl))
        {
            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = "Liên kết YouTube không hợp lệ (chỉ hỗ trợ video công khai HTTPS)."
            };
        }

        if (ct.IsCancellationRequested)
        {
            return new YouTubeDownloadResult
            {
                Success = false,
                WasCanceled = true,
                ErrorMessage = "Đã hủy tác vụ tải xuống."
            };
        }

        var effectiveFolder = string.IsNullOrWhiteSpace(outputFolder)
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), "LunaMedia")
            : outputFolder.Trim();

        string fullOutputFolder;
        try
        {
            fullOutputFolder = Path.GetFullPath(effectiveFolder);
            if (!Directory.Exists(fullOutputFolder))
            {
                Directory.CreateDirectory(fullOutputFolder);
            }
        }
        catch (Exception ex)
        {
            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = $"Không thể tạo hoặc truy cập thư mục lưu tệp: {ex.Message}"
            };
        }

        var expectedExtension = GetExpectedExtension(preset);
        var sanitizedBaseName = SanitizeFileName(item.Title, string.IsNullOrWhiteSpace(item.VideoId) ? "LunaMedia_YouTube" : $"YouTube_{item.VideoId}");
        var uniqueBaseName = BuildUniqueBaseName(fullOutputFolder, sanitizedBaseName, expectedExtension);
        var basePath = Path.Combine(fullOutputFolder, uniqueBaseName);

        // Chống path traversal: bảo đảm đường dẫn đầu ra nằm trong đúng thư mục đích.
        if (!IsPathInsideDirectory(basePath, fullOutputFolder))
        {
            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = "Đường dẫn tệp đầu ra không hợp lệ."
            };
        }

        var args = new List<string>
        {
            "--newline",
            "--progress",
            "--no-playlist",
            "--no-warnings",
            "--no-overwrites",
            "--progress-template",
            "download:LUNAMEDIA_YT|%(progress._percent_str)s|%(progress._speed_str)s|%(progress._eta_str)s",
            "--progress-template",
            "postprocess:LUNAMEDIA_PP|%(progress.status)s",
            "--print",
            "after_move:LUNAMEDIA_FILE|%(filepath)s"
        };

        AppendPresetArguments(args, preset);

        args.Add("-o");
        args.Add($"{basePath}.%(ext)s");
        args.Add("--");
        args.Add(targetUrl);

        progress?.Report(new YouTubeDownloadProgress
        {
            Percent = 0,
            StageText = "Đang kết nối và chuẩn bị tải xuống...",
            IsIndeterminate = true
        });

        Process? runningProcess = null;
        string? capturedFilePath = null;
        var errorLines = new ConcurrentQueue<string>();

        try
        {
            var psi = CreateYtDlpStartInfo(args);
            using var process = new Process { StartInfo = psi };
            runningProcess = process;

            var stdoutClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var stderrClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            void HandleStdoutLine(string line)
            {
                if (ct.IsCancellationRequested || string.IsNullOrWhiteSpace(line))
                {
                    return;
                }

                var cleanLine = StripAnsi(line).Trim();

                if (cleanLine.StartsWith("LUNAMEDIA_YT|", StringComparison.Ordinal))
                {
                    var parts = cleanLine.Split('|', 4);
                    var percent = ParsePercent(parts.Length > 1 ? parts[1] : string.Empty);
                    var speed = NormalizeMetric(parts.Length > 2 ? parts[2] : string.Empty);
                    var eta = NormalizeMetric(parts.Length > 3 ? parts[3] : string.Empty);

                    progress?.Report(new YouTubeDownloadProgress
                    {
                        Percent = percent,
                        SpeedText = speed,
                        EtaText = eta,
                        StageText = "Đang tải xuống...",
                        IsIndeterminate = false
                    });
                    return;
                }

                if (cleanLine.StartsWith("LUNAMEDIA_FILE|", StringComparison.Ordinal))
                {
                    var reportedPath = cleanLine["LUNAMEDIA_FILE|".Length..].Trim();
                    if (!string.IsNullOrWhiteSpace(reportedPath))
                    {
                        capturedFilePath = reportedPath;
                    }
                    return;
                }

                if (cleanLine.StartsWith("LUNAMEDIA_PP|", StringComparison.Ordinal) ||
                    cleanLine.StartsWith("[Merger]", StringComparison.OrdinalIgnoreCase) ||
                    cleanLine.StartsWith("[ExtractAudio]", StringComparison.OrdinalIgnoreCase) ||
                    cleanLine.StartsWith("[Metadata]", StringComparison.OrdinalIgnoreCase) ||
                    cleanLine.StartsWith("[EmbedThumbnail]", StringComparison.OrdinalIgnoreCase) ||
                    cleanLine.StartsWith("[Fixup", StringComparison.OrdinalIgnoreCase))
                {
                    progress?.Report(new YouTubeDownloadProgress
                    {
                        Percent = 99,
                        StageText = "Đang ghép luồng và hoàn thiện tệp (FFmpeg)...",
                        IsIndeterminate = true
                    });
                }
            }

            void HandleStderrLine(string line)
            {
                if (string.IsNullOrWhiteSpace(line))
                {
                    return;
                }

                var cleanLine = StripAnsi(line).Trim();
                errorLines.Enqueue(cleanLine);
                while (errorLines.Count > 12)
                {
                    errorLines.TryDequeue(out _);
                }
            }

            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    stdoutClosed.TrySetResult(true);
                }
                else
                {
                    HandleStdoutLine(e.Data);
                }
            };

            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    stderrClosed.TrySetResult(true);
                }
                else
                {
                    HandleStderrLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            using (ct.Register(() => TryKillProcessTree(process)))
            {
                await process.WaitForExitAsync(ct).ConfigureAwait(false);
            }

            if (ct.IsCancellationRequested)
            {
                TryKillProcessTree(process);
                CleanupLeftoverTempFiles(fullOutputFolder, uniqueBaseName);
                return new YouTubeDownloadResult
                {
                    Success = false,
                    WasCanceled = true,
                    ErrorMessage = "Đã hủy tác vụ tải xuống."
                };
            }

            await Task.WhenAll(stdoutClosed.Task, stderrClosed.Task).ConfigureAwait(false);

            if (process.ExitCode == 0)
            {
                var finalPath = ResolveDownloadedOutputPath(capturedFilePath, fullOutputFolder, uniqueBaseName, expectedExtension);
                if (!string.IsNullOrEmpty(finalPath) && File.Exists(finalPath))
                {
                    progress?.Report(new YouTubeDownloadProgress
                    {
                        Percent = 100,
                        StageText = "Tải xuống hoàn tất!",
                        IsIndeterminate = false
                    });

                    return new YouTubeDownloadResult
                    {
                        Success = true,
                        OutputFilePath = finalPath
                    };
                }

                return new YouTubeDownloadResult
                {
                    Success = false,
                    ErrorMessage = "Tác vụ tải hoàn tất nhưng không tìm thấy tệp đầu ra trong thư mục lưu."
                };
            }

            CleanupLeftoverTempFiles(fullOutputFolder, uniqueBaseName);
            var combinedStderr = string.Join(" | ", errorLines);
            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = MapYtDlpError(combinedStderr, timedOut: false, "Tải tệp từ YouTube thất bại.")
            };
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            CleanupLeftoverTempFiles(fullOutputFolder, uniqueBaseName);
            return new YouTubeDownloadResult
            {
                Success = false,
                WasCanceled = true,
                ErrorMessage = "Đã hủy tác vụ tải xuống."
            };
        }
        catch (Exception ex)
        {
            TryKillProcessTree(runningProcess);
            CleanupLeftoverTempFiles(fullOutputFolder, uniqueBaseName);

            if (ct.IsCancellationRequested)
            {
                return new YouTubeDownloadResult
                {
                    Success = false,
                    WasCanceled = true,
                    ErrorMessage = "Đã hủy tác vụ tải xuống."
                };
            }

            return new YouTubeDownloadResult
            {
                Success = false,
                ErrorMessage = MapProcessStartError(ex, "Không thể chạy công cụ tải YouTube (yt-dlp).")
            };
        }
    }

    private static void AppendPresetArguments(List<string> args, YouTubeDownloadPreset preset)
    {
        switch (preset)
        {
            case YouTubeDownloadPreset.BestMp4:
                args.Add("-f");
                args.Add("bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best");
                args.Add("--merge-output-format");
                args.Add("mp4");
                break;

            case YouTubeDownloadPreset.Mp41080:
                args.Add("-f");
                args.Add("bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best");
                args.Add("--merge-output-format");
                args.Add("mp4");
                break;

            case YouTubeDownloadPreset.Mp4720:
                args.Add("-f");
                args.Add("bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[height<=720]/best");
                args.Add("--merge-output-format");
                args.Add("mp4");
                break;

            case YouTubeDownloadPreset.Mp3320:
                args.Add("-f");
                args.Add("bestaudio/best");
                args.Add("-x");
                args.Add("--audio-format");
                args.Add("mp3");
                args.Add("--audio-quality");
                args.Add("320K");
                args.Add("--embed-thumbnail");
                args.Add("--add-metadata");
                break;

            case YouTubeDownloadPreset.M4aAudio:
                args.Add("-f");
                args.Add("bestaudio[ext=m4a]/bestaudio/best");
                args.Add("-x");
                args.Add("--audio-format");
                args.Add("m4a");
                args.Add("--audio-quality");
                args.Add("0");
                // Không bật --embed-thumbnail cho M4A vì khi thiếu mutagen, FFmpeg 9 có thể lỗi khi nhúng ảnh PNG vào container M4A.
                args.Add("--add-metadata");
                break;

            case YouTubeDownloadPreset.FlacAudio:
                args.Add("-f");
                args.Add("bestaudio/best");
                args.Add("-x");
                args.Add("--audio-format");
                args.Add("flac");
                args.Add("--audio-quality");
                args.Add("0");
                // Lưu ý: nhúng ảnh bìa vào FLAC yêu cầu gói Python mutagen; bỏ qua để đảm bảo ổn định với FFmpeg thuần.
                args.Add("--add-metadata");
                break;

            default:
                args.Add("-f");
                args.Add("bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best");
                args.Add("--merge-output-format");
                args.Add("mp4");
                break;
        }
    }

    private static string GetExpectedExtension(YouTubeDownloadPreset preset) => preset switch
    {
        YouTubeDownloadPreset.Mp3320 => ".mp3",
        YouTubeDownloadPreset.M4aAudio => ".m4a",
        YouTubeDownloadPreset.FlacAudio => ".flac",
        _ => ".mp4"
    };

    private (string Executable, string[] PrefixArgs) ResolveRunner()
    {
        lock (_runnerLock)
        {
            if (_cachedRunner.HasValue)
            {
                return _cachedRunner.Value;
            }

            var ytDlpOnPath = FindExecutableOnPath("yt-dlp.exe") ?? FindExecutableOnPath("yt-dlp");
            if (!string.IsNullOrEmpty(ytDlpOnPath))
            {
                _cachedRunner = (ytDlpOnPath, Array.Empty<string>());
                return _cachedRunner.Value;
            }

            _cachedRunner = ("python", new[] { "-m", "yt_dlp" });
            return _cachedRunner.Value;
        }
    }

    private static string? FindExecutableOnPath(string executableName)
    {
        var pathVar = Environment.GetEnvironmentVariable("PATH");
        if (string.IsNullOrWhiteSpace(pathVar))
        {
            return null;
        }

        foreach (var rawDir in pathVar.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                var dir = rawDir.Trim().Trim('"');
                if (string.IsNullOrWhiteSpace(dir))
                {
                    continue;
                }

                var candidate = Path.Combine(dir, executableName);
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
            catch
            {
            }
        }

        return null;
    }

    private ProcessStartInfo CreateYtDlpStartInfo(IEnumerable<string> arguments)
    {
        var (executable, prefixArgs) = ResolveRunner();
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);

        var psi = new ProcessStartInfo
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = utf8NoBom,
            StandardErrorEncoding = utf8NoBom
        };

        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONUNBUFFERED"] = "1";

        foreach (var arg in prefixArgs)
        {
            psi.ArgumentList.Add(arg);
        }

        foreach (var arg in arguments)
        {
            psi.ArgumentList.Add(arg);
        }

        return psi;
    }

    private async Task<(int ExitCode, string StandardOutput, string StandardError, bool TimedOut)>
        RunYtDlpCapturedAsync(IEnumerable<string> arguments, TimeSpan timeout, CancellationToken ct)
    {
        Process? runningProcess = null;
        try
        {
            var psi = CreateYtDlpStartInfo(arguments);
            using var process = new Process { StartInfo = psi };
            runningProcess = process;
            process.Start();

            // Đọc đồng thời cả stdout và stderr để tránh treo bộ đệm pipe.
            var stdoutTask = process.StandardOutput.ReadToEndAsync();
            var stderrTask = process.StandardError.ReadToEndAsync();

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout);

            var timedOut = false;
            try
            {
                await process.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested)
            {
                timedOut = !ct.IsCancellationRequested;
                TryKillProcessTree(process);
                try
                {
                    await process.WaitForExitAsync().ConfigureAwait(false);
                }
                catch
                {
                }

                if (ct.IsCancellationRequested)
                {
                    throw new OperationCanceledException(ct);
                }
            }

            var stdout = await stdoutTask.ConfigureAwait(false);
            var stderr = await stderrTask.ConfigureAwait(false);
            return (timedOut ? -1 : process.ExitCode, stdout, stderr, timedOut);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch (Exception ex)
        {
            TryKillProcessTree(runningProcess);
            throw new InvalidOperationException(MapProcessStartError(ex, "Không thể khởi chạy yt-dlp."), ex);
        }
    }

    private static YouTubeVideoItem? ParseSingleVideoJson(string json, string fallbackUrl)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            return ParseVideoElement(doc.RootElement, fallbackUrl);
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Dữ liệu trả về từ yt-dlp không hợp lệ: {ex.Message}", ex);
        }
    }

    private static IReadOnlyList<YouTubeVideoItem> ParseSearchResultsJson(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (!root.TryGetProperty("entries", out var entries) || entries.ValueKind != JsonValueKind.Array)
            {
                var single = ParseVideoElement(root, null);
                return single != null ? new[] { single } : Array.Empty<YouTubeVideoItem>();
            }

            var results = new List<YouTubeVideoItem>();
            foreach (var entry in entries.EnumerateArray())
            {
                if (entry.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }

                var item = ParseVideoElement(entry, null);
                if (item != null && !string.IsNullOrWhiteSpace(item.WebPageUrl))
                {
                    results.Add(item);
                }
            }

            return results;
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Không thể đọc danh sách kết quả tìm kiếm YouTube: {ex.Message}", ex);
        }
    }

    private static YouTubeVideoItem? ParseVideoElement(JsonElement element, string? fallbackUrl)
    {
        var id = GetStringProperty(element, "id") ?? string.Empty;
        var title = GetStringProperty(element, "title");
        if (string.IsNullOrWhiteSpace(title))
        {
            return null;
        }

        var channel = GetStringProperty(element, "channel")
            ?? GetStringProperty(element, "uploader")
            ?? GetStringProperty(element, "channel_id")
            ?? "YouTube";

        var durationSeconds = GetDoubleProperty(element, "duration");
        var duration = durationSeconds is > 0
            ? TimeSpan.FromSeconds(durationSeconds.Value)
            : TimeSpan.Zero;

        var webPageUrl = GetStringProperty(element, "webpage_url");
        if (!IsValidYouTubeUrl(webPageUrl))
        {
            var entryUrl = GetStringProperty(element, "url");
            if (IsValidYouTubeUrl(entryUrl))
            {
                webPageUrl = entryUrl;
            }
            else if (IsValidYouTubeUrl(fallbackUrl))
            {
                webPageUrl = fallbackUrl;
            }
            else if (VideoIdRegex.IsMatch(id))
            {
                webPageUrl = $"https://www.youtube.com/watch?v={id}";
            }
            else
            {
                webPageUrl = string.Empty;
            }
        }

        var thumbnailUrl = ExtractBestThumbnailUrl(element, id);
        var viewCount = GetLongProperty(element, "view_count");
        var viewCountText = FormatViewCount(viewCount);

        return new YouTubeVideoItem
        {
            VideoId = id,
            Title = title.Trim(),
            Channel = channel.Trim(),
            Duration = duration,
            ThumbnailUrl = thumbnailUrl,
            WebPageUrl = webPageUrl ?? string.Empty,
            ViewCountText = viewCountText
        };
    }

    private static YouTubeStreamResult ParsePlayableStreamJson(string json, YouTubeVideoItem originalItem, YouTubeStreamQuality requestedQuality)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            string? primaryUrl = null;
            string? audioSlaveUrl = null;
            int? videoHeight = null;
            string? formatExt = null;
            bool isAudioOnly = requestedQuality == YouTubeStreamQuality.AudioOnly;

            if (root.TryGetProperty("requested_formats", out var requestedFormats) &&
                requestedFormats.ValueKind == JsonValueKind.Array &&
                requestedFormats.GetArrayLength() > 0)
            {
                JsonElement? videoFmt = null;
                JsonElement? audioFmt = null;

                foreach (var fmt in requestedFormats.EnumerateArray())
                {
                    if (fmt.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }

                    var vcodec = GetStringProperty(fmt, "vcodec");
                    var acodec = GetStringProperty(fmt, "acodec");
                    var hasVideo = !string.IsNullOrWhiteSpace(vcodec) && !string.Equals(vcodec, "none", StringComparison.OrdinalIgnoreCase);
                    var hasAudio = !string.IsNullOrWhiteSpace(acodec) && !string.Equals(acodec, "none", StringComparison.OrdinalIgnoreCase);

                    if (hasVideo && videoFmt is null)
                    {
                        videoFmt = fmt;
                    }
                    else if (hasAudio && !hasVideo && audioFmt is null)
                    {
                        audioFmt = fmt;
                    }
                }

                if (videoFmt.HasValue)
                {
                    primaryUrl = GetStringProperty(videoFmt.Value, "url");
                    videoHeight = (int?)GetLongProperty(videoFmt.Value, "height");
                    formatExt = GetStringProperty(videoFmt.Value, "ext");
                    audioSlaveUrl = audioFmt.HasValue ? GetStringProperty(audioFmt.Value, "url") : null;
                    isAudioOnly = false;
                }
                else
                {
                    var first = requestedFormats[0];
                    primaryUrl = GetStringProperty(first, "url");
                    videoHeight = (int?)GetLongProperty(first, "height");
                    formatExt = GetStringProperty(first, "ext");
                    var vcodec = GetStringProperty(first, "vcodec");
                    isAudioOnly = string.IsNullOrWhiteSpace(vcodec) || string.Equals(vcodec, "none", StringComparison.OrdinalIgnoreCase);
                }
            }
            else
            {
                primaryUrl = GetStringProperty(root, "url");
                videoHeight = (int?)GetLongProperty(root, "height");
                formatExt = GetStringProperty(root, "ext");
                var vcodec = GetStringProperty(root, "vcodec");
                if (string.Equals(vcodec, "none", StringComparison.OrdinalIgnoreCase))
                {
                    isAudioOnly = true;
                }
            }

            if (!IsValidHttpsUrl(primaryUrl))
            {
                throw new InvalidOperationException("Không tìm thấy luồng phát HTTPS hợp lệ cho video này.");
            }

            if (!string.IsNullOrWhiteSpace(audioSlaveUrl) && !IsValidHttpsUrl(audioSlaveUrl))
            {
                throw new InvalidOperationException("Luồng âm thanh phụ không có địa chỉ HTTPS hợp lệ.");
            }

            var resolvedItem = ParseVideoElement(root, originalItem.WebPageUrl);
            var finalItem = resolvedItem != null
                ? new YouTubeVideoItem
                {
                    VideoId = !string.IsNullOrWhiteSpace(resolvedItem.VideoId) ? resolvedItem.VideoId : originalItem.VideoId,
                    Title = !string.IsNullOrWhiteSpace(resolvedItem.Title) ? resolvedItem.Title : originalItem.Title,
                    Channel = !string.IsNullOrWhiteSpace(resolvedItem.Channel) ? resolvedItem.Channel : originalItem.Channel,
                    Duration = resolvedItem.Duration > TimeSpan.Zero ? resolvedItem.Duration : originalItem.Duration,
                    ThumbnailUrl = !string.IsNullOrWhiteSpace(resolvedItem.ThumbnailUrl) ? resolvedItem.ThumbnailUrl : originalItem.ThumbnailUrl,
                    WebPageUrl = !string.IsNullOrWhiteSpace(resolvedItem.WebPageUrl) ? resolvedItem.WebPageUrl : originalItem.WebPageUrl,
                    ViewCountText = !string.IsNullOrWhiteSpace(resolvedItem.ViewCountText) ? resolvedItem.ViewCountText : originalItem.ViewCountText
                }
                : originalItem;

            var extLabel = !string.IsNullOrWhiteSpace(formatExt) ? formatExt.ToUpperInvariant() : (isAudioOnly ? "AUDIO" : "MP4");
            var qualityLabel = isAudioOnly
                ? $"Chỉ âm thanh ({extLabel})"
                : videoHeight is > 0
                    ? $"{videoHeight}p ({extLabel})"
                    : requestedQuality == YouTubeStreamQuality.Hd720 ? "720p HD" : "1080p Full HD";

            return new YouTubeStreamResult
            {
                VideoItem = finalItem,
                PrimaryUrl = primaryUrl!,
                AudioSlaveUrl = audioSlaveUrl,
                QualityLabel = qualityLabel,
                IsAudioOnly = isAudioOnly
            };
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Không thể phân tích thông tin luồng phát YouTube: {ex.Message}", ex);
        }
    }

    private static string ExtractBestThumbnailUrl(JsonElement element, string videoId)
    {
        string? bestRasterUrl = null;
        long bestRasterScore = -1;
        string? fallbackAnyUrl = null;

        if (element.TryGetProperty("thumbnails", out var thumbs) && thumbs.ValueKind == JsonValueKind.Array)
        {
            foreach (var thumb in thumbs.EnumerateArray())
            {
                if (thumb.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }

                var url = GetStringProperty(thumb, "url");
                if (!IsValidHttpsUrl(url))
                {
                    continue;
                }

                fallbackAnyUrl = url;

                // WPF BitmapImage hỗ trợ ổn định JPG/PNG; ưu tiên tránh WebP nếu có bản JPEG.
                if (IsLikelyWebp(url!))
                {
                    continue;
                }

                var width = GetLongProperty(thumb, "width") ?? 0;
                var height = GetLongProperty(thumb, "height") ?? 0;
                var score = width > 0 && height > 0 ? width * height : (bestRasterScore + 1);
                if (score >= bestRasterScore)
                {
                    bestRasterScore = score;
                    bestRasterUrl = url;
                }
            }
        }

        if (!string.IsNullOrEmpty(bestRasterUrl))
        {
            return bestRasterUrl;
        }

        var topThumb = GetStringProperty(element, "thumbnail");
        if (IsValidHttpsUrl(topThumb) && !IsLikelyWebp(topThumb!))
        {
            return topThumb!;
        }

        if (VideoIdRegex.IsMatch(videoId))
        {
            return $"https://i.ytimg.com/vi/{videoId}/hqdefault.jpg";
        }

        return fallbackAnyUrl ?? topThumb ?? string.Empty;
    }

    private static bool IsLikelyWebp(string url)
    {
        return url.Contains(".webp", StringComparison.OrdinalIgnoreCase) ||
               url.Contains("/vi_webp/", StringComparison.OrdinalIgnoreCase);
    }

    private static string? ResolveValidatedVideoPageUrl(YouTubeVideoItem item)
    {
        if (IsValidYouTubeUrl(item.WebPageUrl))
        {
            return item.WebPageUrl.Trim();
        }

        if (!string.IsNullOrWhiteSpace(item.VideoId) && VideoIdRegex.IsMatch(item.VideoId.Trim()))
        {
            var constructed = $"https://www.youtube.com/watch?v={item.VideoId.Trim()}";
            return IsValidYouTubeUrl(constructed) ? constructed : null;
        }

        return null;
    }

    private static bool IsValidHttpsUrl(string? url)
    {
        if (string.IsNullOrWhiteSpace(url))
        {
            return false;
        }

        foreach (var ch in url)
        {
            if (char.IsControl(ch))
            {
                return false;
            }
        }

        return Uri.TryCreate(url.Trim(), UriKind.Absolute, out var uri) &&
               string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase) &&
               !string.IsNullOrWhiteSpace(uri.Host);
    }

    private static bool LooksLikeNonYouTubeUrl(string input)
    {
        return (input.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                input.StartsWith("https://", StringComparison.OrdinalIgnoreCase)) &&
               !IsValidYouTubeUrl(input);
    }

    private static string BuildUniqueBaseName(string outputFolder, string baseName, string expectedExtension)
    {
        bool ExistsConflict(string candidateBase)
        {
            var target = Path.Combine(outputFolder, candidateBase + expectedExtension);
            if (File.Exists(target))
            {
                return true;
            }

            // Tránh xung đột nếu cùng tên nhưng khác phần mở rộng container video/audio tạm
            var alternates = new[] { ".mp4", ".mkv", ".webm", ".mp3", ".m4a", ".flac" };
            foreach (var ext in alternates)
            {
                if (File.Exists(Path.Combine(outputFolder, candidateBase + ext)))
                {
                    return true;
                }
            }

            return false;
        }

        if (!ExistsConflict(baseName))
        {
            return baseName;
        }

        for (int index = 1; index <= 9999; index++)
        {
            var suffix = $"_{index}";
            var trimmedBase = baseName.Length + suffix.Length > 95
                ? baseName[..(95 - suffix.Length)].TrimEnd(' ', '.')
                : baseName;
            var candidate = trimmedBase + suffix;
            if (!ExistsConflict(candidate))
            {
                return candidate;
            }
        }

        return $"{baseName}_{Guid.NewGuid():N}"[..Math.Min(95, baseName.Length + 9)];
    }

    private static bool IsPathInsideDirectory(string filePath, string rootDirectory)
    {
        try
        {
            var fullFile = Path.GetFullPath(filePath);
            var fullRoot = Path.GetFullPath(rootDirectory)
                .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            return fullFile.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    private static string? ResolveDownloadedOutputPath(
        string? capturedFilePath,
        string outputFolder,
        string uniqueBaseName,
        string expectedExtension)
    {
        if (!string.IsNullOrWhiteSpace(capturedFilePath) && File.Exists(capturedFilePath))
        {
            return Path.GetFullPath(capturedFilePath);
        }

        var expected = Path.Combine(outputFolder, uniqueBaseName + expectedExtension);
        if (File.Exists(expected))
        {
            return Path.GetFullPath(expected);
        }

        try
        {
            foreach (var file in Directory.EnumerateFiles(outputFolder, $"{uniqueBaseName}.*", SearchOption.TopDirectoryOnly))
            {
                if (!IsTempFile(file))
                {
                    return Path.GetFullPath(file);
                }
            }
        }
        catch
        {
        }

        return null;
    }

    private static void CleanupLeftoverTempFiles(string outputFolder, string uniqueBaseName)
    {
        try
        {
            if (!Directory.Exists(outputFolder))
            {
                return;
            }

            foreach (var file in Directory.EnumerateFiles(outputFolder, $"{uniqueBaseName}*", SearchOption.TopDirectoryOnly))
            {
                if (IsTempFile(file))
                {
                    try
                    {
                        File.Delete(file);
                    }
                    catch
                    {
                    }
                }
            }
        }
        catch
        {
        }
    }

    private static bool IsTempFile(string filePath)
    {
        var name = Path.GetFileName(filePath);
        return name.EndsWith(".part", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".ytdl", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".temp", StringComparison.OrdinalIgnoreCase) ||
               name.Contains(".temp.", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".webp", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
               name.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
               TempFragmentSuffixRegex.IsMatch(name);
    }

    private static double ParsePercent(string raw)
    {
        var cleaned = raw.Replace("%", string.Empty, StringComparison.Ordinal).Trim();
        if (double.TryParse(cleaned, NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
        {
            return Math.Clamp(value, 0.0, 100.0);
        }

        return 0.0;
    }

    private static string NormalizeMetric(string raw)
    {
        var cleaned = raw.Trim();
        if (string.IsNullOrEmpty(cleaned) ||
            string.Equals(cleaned, "NA", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(cleaned, "N/A", StringComparison.OrdinalIgnoreCase) ||
            cleaned.StartsWith("Unknown", StringComparison.OrdinalIgnoreCase))
        {
            return string.Empty;
        }

        return cleaned;
    }

    private static string StripAnsi(string value) => AnsiEscapeRegex.Replace(value, string.Empty);

    private static string? GetStringProperty(JsonElement element, string propertyName)
    {
        if (element.TryGetProperty(propertyName, out var prop) && prop.ValueKind == JsonValueKind.String)
        {
            return prop.GetString();
        }

        return null;
    }

    private static double? GetDoubleProperty(JsonElement element, string propertyName)
    {
        if (!element.TryGetProperty(propertyName, out var prop))
        {
            return null;
        }

        if (prop.ValueKind == JsonValueKind.Number && prop.TryGetDouble(out var number))
        {
            return number;
        }

        return null;
    }

    private static long? GetLongProperty(JsonElement element, string propertyName)
    {
        if (!element.TryGetProperty(propertyName, out var prop))
        {
            return null;
        }

        if (prop.ValueKind == JsonValueKind.Number)
        {
            if (prop.TryGetInt64(out var int64Val))
            {
                return int64Val;
            }

            if (prop.TryGetDouble(out var dblVal))
            {
                return (long)dblVal;
            }
        }

        return null;
    }

    private static string FormatViewCount(long? views)
    {
        if (views is null || views <= 0)
        {
            return string.Empty;
        }

        var v = views.Value;
        if (v >= 1_000_000_000)
        {
            return $"{v / 1_000_000_000.0:0.#} Tỷ lượt xem";
        }

        if (v >= 1_000_000)
        {
            return $"{v / 1_000_000.0:0.#} Tr lượt xem";
        }

        if (v >= 1_000)
        {
            return $"{v / 1_000.0:0.#} N lượt xem";
        }

        return $"{v:N0} lượt xem";
    }

    private static string MapYtDlpError(string? stderr, bool timedOut, string fallbackMessage)
    {
        if (timedOut)
        {
            return "Quá thời gian phản hồi từ YouTube. Vui lòng kiểm tra kết nối mạng và thử lại.";
        }

        var err = StripAnsi(stderr ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(err))
        {
            return fallbackMessage;
        }

        if (err.Contains("No module named yt_dlp", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("is not recognized", StringComparison.OrdinalIgnoreCase))
        {
            return "Chưa cài đặt công cụ yt-dlp trên máy. Hãy chạy lệnh: python -m pip install -U yt-dlp";
        }

        if (err.Contains("Private video", StringComparison.OrdinalIgnoreCase))
        {
            return "Video này ở chế độ riêng tư (Private) nên không thể xem hoặc tải xuống.";
        }

        if (err.Contains("Video unavailable", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("This video is unavailable", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("has been removed", StringComparison.OrdinalIgnoreCase))
        {
            return "Video không khả dụng hoặc đã bị xóa khỏi YouTube.";
        }

        if (err.Contains("Sign in to confirm your age", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("age-restricted", StringComparison.OrdinalIgnoreCase))
        {
            return "Video bị giới hạn độ tuổi và yêu cầu đăng nhập YouTube (LunaMedia chỉ hỗ trợ video công khai).";
        }

        if (err.Contains("Join this channel", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("members-only", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("DRM", StringComparison.OrdinalIgnoreCase))
        {
            return "Video dành riêng cho hội viên hoặc có bảo vệ bản quyền DRM nên không được hỗ trợ.";
        }

        if (err.Contains("Sign in to confirm you’re not a bot", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("Sign in to confirm you're not a bot", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("HTTP Error 429", StringComparison.OrdinalIgnoreCase))
        {
            return "YouTube đang tạm giới hạn truy cập (chống bot / quá nhiều yêu cầu). Vui lòng thử lại sau ít phút.";
        }

        if (err.Contains("Unable to download webpage", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("getaddrinfo failed", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("timed out", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("Failed to resolve", StringComparison.OrdinalIgnoreCase))
        {
            return "Không thể kết nối tới YouTube. Vui lòng kiểm tra kết nối mạng Internet.";
        }

        if (err.Contains("No space left on device", StringComparison.OrdinalIgnoreCase) ||
            err.Contains("Disk full", StringComparison.OrdinalIgnoreCase))
        {
            return "Ổ đĩa không đủ dung lượng trống để lưu tệp tải xuống.";
        }

        if (err.Contains("ffmpeg", StringComparison.OrdinalIgnoreCase) &&
            (err.Contains("not found", StringComparison.OrdinalIgnoreCase) || err.Contains("not installed", StringComparison.OrdinalIgnoreCase)))
        {
            return "Không tìm thấy FFmpeg để ghép luồng video/âm thanh chất lượng cao.";
        }

        // Lấy dòng ERROR gần nhất nếu có để báo rõ ràng nhưng gọn gàng.
        var lastErrorLine = err
            .Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
            .LastOrDefault(l => l.Contains("ERROR:", StringComparison.OrdinalIgnoreCase))
            ?? err.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).LastOrDefault();

        if (!string.IsNullOrWhiteSpace(lastErrorLine))
        {
            if (lastErrorLine.Length > 240)
            {
                lastErrorLine = lastErrorLine[..240] + "...";
            }

            return $"{fallbackMessage} ({lastErrorLine})";
        }

        return fallbackMessage;
    }

    private static string MapProcessStartError(Exception ex, string fallbackMessage)
    {
        if (ex is System.ComponentModel.Win32Exception)
        {
            return "Không tìm thấy yt-dlp hoặc Python trên hệ thống. Hãy cài đặt bằng lệnh: python -m pip install -U yt-dlp";
        }

        return $"{fallbackMessage} {ex.Message}";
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
}
