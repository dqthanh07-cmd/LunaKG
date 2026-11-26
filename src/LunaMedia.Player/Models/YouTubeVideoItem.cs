namespace LunaMedia.Player.Models;

/// <summary>
/// Mức chất lượng khi phát trực tuyến video/âm thanh YouTube qua LibVLC.
/// </summary>
public enum YouTubeStreamQuality
{
    FullHd1080,
    Hd720,
    AudioOnly
}

/// <summary>
/// Cấu hình định dạng và chất lượng khi tải video hoặc tách nhạc từ YouTube.
/// </summary>
public enum YouTubeDownloadPreset
{
    BestMp4,
    Mp41080,
    Mp4720,
    Mp3320,
    M4aAudio,
    FlacAudio
}

/// <summary>
/// Thông tin một video YouTube công khai từ kết quả tìm kiếm hoặc liên kết trực tiếp.
/// </summary>
public sealed class YouTubeVideoItem
{
    public string VideoId { get; init; } = string.Empty;

    public string Title { get; init; } = string.Empty;

    public string Channel { get; init; } = string.Empty;

    public TimeSpan Duration { get; init; } = TimeSpan.Zero;

    public string FormattedDuration => Duration <= TimeSpan.Zero
        ? "--:--"
        : Duration.TotalHours >= 1
            ? Duration.ToString(@"h\:mm\:ss")
            : Duration.ToString(@"m\:ss");

    public string ThumbnailUrl { get; init; } = string.Empty;

    public string WebPageUrl { get; init; } = string.Empty;

    public string ViewCountText { get; init; } = string.Empty;

    public string ChannelAndViews => string.IsNullOrWhiteSpace(ViewCountText)
        ? Channel
        : string.IsNullOrWhiteSpace(Channel)
            ? ViewCountText
            : $"{Channel} · {ViewCountText}";
}

/// <summary>
/// Kết quả phân giải luồng phát trực tiếp từ YouTube (hỗ trợ cả luồng gộp và luồng DASH tách hình/tiếng).
/// </summary>
public sealed class YouTubeStreamResult
{
    public YouTubeVideoItem VideoItem { get; init; } = new();

    public string PrimaryUrl { get; init; } = string.Empty;

    public string? AudioSlaveUrl { get; init; }

    public string QualityLabel { get; init; } = string.Empty;

    public bool IsAudioOnly { get; init; }
}

/// <summary>
/// Tiến độ tải xuống và xử lý hậu kỳ tệp YouTube theo thời gian thực.
/// </summary>
public sealed class YouTubeDownloadProgress
{
    public double Percent { get; init; }

    public string SpeedText { get; init; } = string.Empty;

    public string EtaText { get; init; } = string.Empty;

    public string StageText { get; init; } = string.Empty;

    public bool IsIndeterminate { get; init; }
}

/// <summary>
/// Kết quả hoàn tất của một tác vụ tải video/âm thanh từ YouTube.
/// </summary>
public sealed class YouTubeDownloadResult
{
    public bool Success { get; init; }

    public string? OutputFilePath { get; init; }

    public string? ErrorMessage { get; init; }

    public bool WasCanceled { get; init; }
}
