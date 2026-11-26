using System.ComponentModel;
using System.Runtime.CompilerServices;

namespace LunaMedia.Player.Models;

/// <summary>
/// Đại diện một dòng lời bài hát hiển thị trên giao diện sân khấu đồng bộ (Synchronized Lyrics).
/// Hỗ trợ trạng thái nổi bật dòng hiện tại (IsActive), độ gần (IsNear) và nhấp để tua nhanh theo mốc thời gian.
/// </summary>
public sealed class LyricLineItem : INotifyPropertyChanged
{
    private bool _isActive;
    private bool _isNear;

    public LyricLineItem(TimeSpan timestamp, string text, bool isTimed = true)
    {
        Timestamp = timestamp;
        Text = text ?? string.Empty;
        IsTimed = isTimed;
    }

    public TimeSpan Timestamp { get; }

    public string Text { get; }

    public bool IsTimed { get; }

    public string FormattedTimestamp => IsTimed
        ? (Timestamp.TotalHours >= 1 ? Timestamp.ToString(@"h\:mm\:ss") : Timestamp.ToString(@"m\:ss"))
        : string.Empty;

    public string? SeekToolTip => IsTimed
        ? $"Nhấp để tua tới {FormattedTimestamp}"
        : null;

    public bool IsActive
    {
        get => _isActive;
        set => SetField(ref _isActive, value);
    }

    public bool IsNear
    {
        get => _isNear;
        set => SetField(ref _isNear, value);
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    private bool SetField<T>(ref T field, T value, [CallerMemberName] string? propertyName = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
        {
            return false;
        }

        field = value;
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
        return true;
    }
}
