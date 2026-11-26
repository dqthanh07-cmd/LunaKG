using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace LunaMedia.Player.Services;

/// <summary>
/// Đại diện cho một dòng lời bài hát có kèm mốc thời gian đồng bộ (Timestamp).
/// </summary>
public sealed class LyricLine
{
    public LyricLine(TimeSpan timestamp, string text)
    {
        Timestamp = timestamp;
        Text = text ?? string.Empty;
    }

    public TimeSpan Timestamp { get; }
    public string Text { get; }

    public override string ToString() => $"[{Timestamp:mm\\:ss\\.ff}] {Text}";
}

/// <summary>
/// Tập hợp toàn bộ lời bài hát của một bản nhạc, hỗ trợ cả lời đồng bộ (LRC) và lời thuần (Plain Text).
/// </summary>
public sealed class TrackLyrics
{
    public static TrackLyrics Empty { get; } = new(Array.Empty<LyricLine>());

    public TrackLyrics(IReadOnlyList<LyricLine> lines, string plainLyrics = "")
    {
        Lines = lines ?? Array.Empty<LyricLine>();
        PlainLyrics = plainLyrics ?? string.Empty;
    }

    public IReadOnlyList<LyricLine> Lines { get; }
    public string PlainLyrics { get; }
    public bool HasLyrics => Lines.Count > 0 || !string.IsNullOrWhiteSpace(PlainLyrics);
    public bool IsSynced => Lines.Count > 0;

    /// <summary>
    /// Tìm vị trí (index) của câu lời bài hát tương ứng với mốc thời gian hiện tại.
    /// Dùng Binary Search để đạt hiệu năng tối đa khi phát nhạc.
    /// </summary>
    public int GetCurrentLineIndex(TimeSpan position)
    {
        if (Lines.Count == 0)
        {
            return -1;
        }

        int low = 0;
        int high = Lines.Count - 1;
        int result = -1;

        while (low <= high)
        {
            int mid = low + ((high - low) / 2);
            if (Lines[mid].Timestamp <= position)
            {
                result = mid;
                low = mid + 1; // Tiếp tục tìm câu gần nhất tiếp theo
            }
            else
            {
                high = mid - 1;
            }
        }

        return result;
    }

    /// <summary>
    /// Lấy câu lời bài hát hiện tại tương ứng với thời gian phát.
    /// </summary>
    public LyricLine? GetCurrentLine(TimeSpan position)
    {
        var index = GetCurrentLineIndex(position);
        return index >= 0 && index < Lines.Count ? Lines[index] : null;
    }

    /// <summary>
    /// Lấy câu lời bài hát tiếp theo để hiển thị dự kiến (Next lyric).
    /// </summary>
    public LyricLine? GetNextLine(TimeSpan position)
    {
        var index = GetCurrentLineIndex(position);
        var nextIndex = index + 1;
        return nextIndex >= 0 && nextIndex < Lines.Count ? Lines[nextIndex] : null;
    }
}

/// <summary>
/// Dịch vụ tìm nạp và phân tích lời bài hát từ tệp .lrc cục bộ hoặc metadata nhúng trong tệp âm thanh (TagLibSharp).
/// </summary>
public sealed class LyricsService
{
    private static readonly Lazy<LyricsService> _lazyInstance = new(() => new LyricsService());
    public static LyricsService Instance => _lazyInstance.Value;

    private static readonly Regex TimestampRegex = new(@"\[(\d{1,2}):(\d{2})(?:[\.:](\d{1,3}))?\]", RegexOptions.Compiled);
    private static readonly Regex OffsetRegex = new(@"\[offset:\s*([+-]?\d+)\s*\]", RegexOptions.Compiled | RegexOptions.IgnoreCase);

    /// <summary>
    /// Tải lời bài hát bất đồng bộ cho tệp âm thanh chỉ định.
    /// Ưu tiên tìm tệp .lrc cùng tên trong cùng thư mục, sau đó đến lời bài hát nhúng trong thẻ ID3/Metadata.
    /// </summary>
    public async Task<TrackLyrics> LoadLyricsAsync(string filePath, CancellationToken cancellationToken = default)
    {
        return await Task.Run(() => LoadLyrics(filePath), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Tải lời bài hát đồng bộ từ tệp .lrc hoặc metadata tệp.
    /// </summary>
    public TrackLyrics LoadLyrics(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
        {
            return TrackLyrics.Empty;
        }

        // 1. Thử tìm tệp .lrc cùng thư mục
        try
        {
            var lrcPath = Path.ChangeExtension(filePath, ".lrc");
            if (File.Exists(lrcPath))
            {
                var lrcText = ReadTextSafe(lrcPath);
                if (!string.IsNullOrWhiteSpace(lrcText))
                {
                    var parsed = ParseLrc(lrcText);
                    if (parsed.HasLyrics)
                    {
                        return parsed;
                    }
                }
            }
            else
            {
                // Thử tìm tệp hoa thường không phân biệt trong thư mục
                var directory = Path.GetDirectoryName(filePath);
                var baseName = Path.GetFileNameWithoutExtension(filePath);
                if (!string.IsNullOrEmpty(directory) && Directory.Exists(directory))
                {
                    var match = Directory.EnumerateFiles(directory, $"{baseName}.*", SearchOption.TopDirectoryOnly)
                        .FirstOrDefault(f => string.Equals(Path.GetExtension(f), ".lrc", StringComparison.OrdinalIgnoreCase));

                    if (match != null && File.Exists(match))
                    {
                        var lrcText = ReadTextSafe(match);
                        if (!string.IsNullOrWhiteSpace(lrcText))
                        {
                            var parsed = ParseLrc(lrcText);
                            if (parsed.HasLyrics)
                            {
                                return parsed;
                            }
                        }
                    }
                }
            }
        }
        catch
        {
        }

        // 2. Thử đọc thẻ nhúng (Embedded Lyrics) qua TagLibSharp
        try
        {
            using var file = TagLib.File.Create(filePath);
            var embedded = file.Tag?.Lyrics;
            if (!string.IsNullOrWhiteSpace(embedded))
            {
                return ParseLrc(embedded);
            }
        }
        catch
        {
        }

        return TrackLyrics.Empty;
    }

    /// <summary>
    /// Phân tích cú pháp chuỗi định dạng LRC hoặc lời văn bản thô.
    /// Hỗ trợ nhiều nhãn timestamp trên một dòng ([00:12.34][01:23.45]Lời), tag [offset:+/-ms], và căn chỉnh sắp xếp.
    /// </summary>
    public TrackLyrics ParseLrc(string lrcContent)
    {
        if (string.IsNullOrWhiteSpace(lrcContent))
        {
            return TrackLyrics.Empty;
        }

        var lines = new List<LyricLine>();
        int offsetMs = 0;

        // Kiểm tra xem có thẻ [offset: +/-ms] không
        var offsetMatch = OffsetRegex.Match(lrcContent);
        if (offsetMatch.Success && int.TryParse(offsetMatch.Groups[1].Value, out var parsedOffset))
        {
            offsetMs = parsedOffset;
        }

        using var reader = new StringReader(lrcContent);
        string? rawLine;
        var plainBuilder = new StringBuilder();

        while ((rawLine = reader.ReadLine()) != null)
        {
            var trimmed = rawLine.Trim();
            if (string.IsNullOrEmpty(trimmed))
            {
                continue;
            }

            var matches = TimestampRegex.Matches(trimmed);
            if (matches.Count > 0)
            {
                // Lấy phần lời sau khi loại bỏ các thẻ timestamp
                var text = TimestampRegex.Replace(trimmed, string.Empty).Trim();

                foreach (Match match in matches)
                {
                    if (int.TryParse(match.Groups[1].Value, out var minutes) &&
                        int.TryParse(match.Groups[2].Value, out var seconds))
                    {
                        int milliseconds = 0;
                        if (match.Groups[3].Success)
                        {
                            var msStr = match.Groups[3].Value;
                            if (msStr.Length == 1) msStr += "00";
                            else if (msStr.Length == 2) msStr += "0";
                            else if (msStr.Length > 3) msStr = msStr.Substring(0, 3);

                            int.TryParse(msStr, out milliseconds);
                        }

                        var totalMs = (minutes * 60 * 1000) + (seconds * 1000) + milliseconds + offsetMs;
                        if (totalMs < 0) totalMs = 0;

                        var timestamp = TimeSpan.FromMilliseconds(totalMs);
                        lines.Add(new LyricLine(timestamp, text));
                    }
                }

                if (!string.IsNullOrWhiteSpace(text))
                {
                    plainBuilder.AppendLine(text);
                }
            }
            else
            {
                // Bỏ qua các thẻ metadata như [ti:...], [ar:...], [by:...], [al:...]
                if (!trimmed.StartsWith("[") || !trimmed.EndsWith("]"))
                {
                    plainBuilder.AppendLine(trimmed);
                }
            }
        }

        // Sắp xếp các dòng lời theo mốc thời gian tăng dần
        lines.Sort((a, b) => a.Timestamp.CompareTo(b.Timestamp));

        var plainLyrics = plainBuilder.ToString().Trim();
        return new TrackLyrics(lines, plainLyrics);
    }

    private static string ReadTextSafe(string path)
    {
        try
        {
            // Tự động phát hiện UTF-8 có BOM hoặc không BOM, hoặc fallback ANSI
            using var fileStream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var reader = new StreamReader(fileStream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }
        catch
        {
            return string.Empty;
        }
    }
}
