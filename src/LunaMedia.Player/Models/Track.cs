using System.ComponentModel;
using System.IO;
using System.Runtime.CompilerServices;
using System.Windows.Media;

namespace LunaMedia.Player.Models;

/// <summary>
/// Đại diện cho một bài hát / tệp âm thanh trong danh sách phát LunaMedia.
/// Hỗ trợ đầy đủ thông tin metadata, ảnh bìa album, trạng thái yêu thích và thông báo thay đổi thuộc tính (INotifyPropertyChanged).
/// </summary>
public sealed class Track : INotifyPropertyChanged
{
    private string _title;
    private string _artist;
    private TimeSpan _duration;
    private string _format;
    private ImageSource? _albumArt;
    private byte[]? _albumArtData;
    private bool _isFavorite;

    public Track(string filePath)
    {
        FilePath = filePath;
        _title = SafeGetFileNameWithoutExtension(filePath);
        _artist = "Tệp âm thanh trên thiết bị này";
        _duration = TimeSpan.Zero;
        _format = SafeGetFormatFromPath(filePath);
        _isFavorite = false;
    }

    public Track(
        string filePath,
        string? title = null,
        string? artist = null,
        TimeSpan? duration = null,
        string? format = null,
        ImageSource? albumArt = null,
        byte[]? albumArtData = null,
        bool isFavorite = false)
    {
        FilePath = filePath;
        _title = !string.IsNullOrWhiteSpace(title) ? title : SafeGetFileNameWithoutExtension(filePath);
        _artist = !string.IsNullOrWhiteSpace(artist) ? artist : "Nghệ sĩ không xác định";
        _duration = duration ?? TimeSpan.Zero;
        _format = !string.IsNullOrWhiteSpace(format)
            ? format.ToUpperInvariant()
            : SafeGetFormatFromPath(filePath);
        _albumArt = albumArt;
        _albumArtData = albumArtData;
        _isFavorite = isFavorite;
    }

    public string FilePath { get; init; }

    /// <summary>
    /// Cho biết Track này là luồng phát trực tuyến tạm thời (không lưu vào playlist_state.json).
    /// </summary>
    public bool IsStream { get; init; }

    /// <summary>
    /// Đường dẫn luồng âm thanh phụ (:input-slave) khi phát luồng video DASH tách hình/tiếng.
    /// </summary>
    public string? StreamAudioUrl { get; init; }

    public string Title
    {
        get => _title;
        set => SetField(ref _title, value);
    }

    public string Artist
    {
        get => _artist;
        set => SetField(ref _artist, value);
    }

    public TimeSpan Duration
    {
        get => _duration;
        set
        {
            if (SetField(ref _duration, value))
            {
                OnPropertyChanged(nameof(FormattedDuration));
            }
        }
    }

    public string Format
    {
        get => _format;
        set => SetField(ref _format, value);
    }

    public ImageSource? AlbumArt
    {
        get => _albumArt;
        set => SetField(ref _albumArt, value);
    }

    public byte[]? AlbumArtData
    {
        get => _albumArtData;
        set => SetField(ref _albumArtData, value);
    }

    public bool IsFavorite
    {
        get => _isFavorite;
        set => SetField(ref _isFavorite, value);
    }

    public string FormattedDuration => Duration.TotalHours >= 1
        ? Duration.ToString(@"h\:mm\:ss")
        : Duration.ToString(@"m\:ss");

    /// <summary>
    /// Cập nhật nhanh thông tin metadata của bài hát sau khi quét bất đồng bộ.
    /// </summary>
    public void UpdateMetadata(string? title, string? artist, TimeSpan duration, ImageSource? albumArt, byte[]? albumArtData = null)
    {
        if (!string.IsNullOrWhiteSpace(title))
        {
            Title = title;
        }

        if (!string.IsNullOrWhiteSpace(artist))
        {
            Artist = artist;
        }

        if (duration > TimeSpan.Zero)
        {
            Duration = duration;
        }

        if (albumArt != null)
        {
            AlbumArt = albumArt;
        }

        if (albumArtData != null)
        {
            AlbumArtData = albumArtData;
        }
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    private bool SetField<T>(ref T field, T value, [CallerMemberName] string? propertyName = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
        {
            return false;
        }

        field = value;
        OnPropertyChanged(propertyName);
        return true;
    }

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));

    private static string SafeGetFileNameWithoutExtension(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            return "Không có tiêu đề";
        }

        try
        {
            var name = Path.GetFileNameWithoutExtension(filePath);
            return string.IsNullOrWhiteSpace(name) ? filePath : name;
        }
        catch
        {
            return filePath;
        }
    }

    private static string SafeGetFormatFromPath(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            return "AUDIO";
        }

        try
        {
            var ext = Path.GetExtension(filePath).TrimStart('.').ToUpperInvariant();
            return string.IsNullOrEmpty(ext) || ext.Length > 8 ? "AUDIO" : ext;
        }
        catch
        {
            return "AUDIO";
        }
    }
}
