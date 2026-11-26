using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using LunaMedia.Player.Models;

namespace LunaMedia.Player.Services;

/// <summary>
/// Dữ liệu lưu trữ trạng thái của từng bài hát trong danh sách phát.
/// </summary>
public sealed class TrackStateItem
{
    public string FilePath { get; set; } = string.Empty;
    public string? Title { get; set; }
    public string? Artist { get; set; }
    public double DurationSeconds { get; set; }
    public string? Format { get; set; }
    public bool IsFavorite { get; set; }
}

/// <summary>
/// Trạng thái lưu trữ toàn diện của trình phát LunaMedia (danh sách phát, bài đang nghe, vị trí, âm lượng).
/// </summary>
public sealed class PlaylistState
{
    public int Version { get; set; } = 1;
    public string? CurrentTrackPath { get; set; }
    public double LastPositionSeconds { get; set; }
    public int Volume { get; set; } = 100;
    public bool IsMuted { get; set; }
    public List<TrackStateItem> Tracks { get; set; } = new();
}

/// <summary>
/// Dịch vụ lưu trữ và phục hồi trạng thái danh sách phát, bài đang nghe và danh sách bài hát yêu thích ra tệp JSON.
/// Lưu tại %AppData%/LunaMedia/playlist_state.json với cơ chế ghi atomic an toàn, tránh hỏng dữ liệu khi mất điện hoặc tắt máy đột ngột.
/// </summary>
public sealed class PlaylistStorageService
{
    private static readonly Lazy<PlaylistStorageService> _lazyInstance = new(() => new PlaylistStorageService());
    public static PlaylistStorageService Instance => _lazyInstance.Value;

    private readonly string _storageDirectory;
    private readonly string _stateFilePath;
    private readonly JsonSerializerOptions _jsonOptions;
    private readonly object _ioLock = new();

    public PlaylistStorageService()
    {
        var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        _storageDirectory = Path.Combine(appData, "LunaMedia");
        _stateFilePath = Path.Combine(_storageDirectory, "playlist_state.json");

        _jsonOptions = new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            PropertyNameCaseInsensitive = true
        };
    }

    public string StorageDirectory => _storageDirectory;
    public string StateFilePath => _stateFilePath;

    /// <summary>
    /// Lưu trạng thái danh sách phát bất đồng bộ với cơ chế ghi atomic an toàn.
    /// </summary>
    public async Task SaveStateAsync(
        IEnumerable<Track> tracks,
        Track? currentTrack,
        TimeSpan position,
        int volume,
        bool isMuted,
        CancellationToken cancellationToken = default)
    {
        var state = BuildState(tracks, currentTrack, position, volume, isMuted);
        await Task.Run(() => SaveStateCore(state), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Lưu trạng thái danh sách phát đồng bộ với cơ chế ghi atomic an toàn.
    /// </summary>
    public void SaveState(
        IEnumerable<Track> tracks,
        Track? currentTrack,
        TimeSpan position,
        int volume,
        bool isMuted)
    {
        var state = BuildState(tracks, currentTrack, position, volume, isMuted);
        SaveStateCore(state);
    }

    /// <summary>
    /// Tải trạng thái danh sách phát bất đồng bộ từ đĩa.
    /// </summary>
    public async Task<PlaylistState> LoadStateAsync(CancellationToken cancellationToken = default)
    {
        return await Task.Run(LoadStateCore, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Tải trạng thái danh sách phát đồng bộ từ đĩa.
    /// </summary>
    public PlaylistState LoadState()
    {
        return LoadStateCore();
    }

    /// <summary>
    /// Chuyển đổi PlaylistState thành danh sách các đối tượng Track khả dụng (chỉ giữ các tệp còn tồn tại trên đĩa).
    /// </summary>
    public List<Track> RestoreTracks(PlaylistState state)
    {
        var result = new List<Track>();
        if (state?.Tracks == null)
        {
            return result;
        }

        foreach (var item in state.Tracks)
        {
            if (string.IsNullOrWhiteSpace(item.FilePath) || !File.Exists(item.FilePath))
            {
                continue;
            }

            var track = new Track(
                filePath: item.FilePath,
                title: item.Title,
                artist: item.Artist,
                duration: item.DurationSeconds > 0 ? TimeSpan.FromSeconds(item.DurationSeconds) : null,
                format: item.Format,
                isFavorite: item.IsFavorite
            );

            result.Add(track);
        }

        return result;
    }

    private PlaylistState BuildState(
        IEnumerable<Track> tracks,
        Track? currentTrack,
        TimeSpan position,
        int volume,
        bool isMuted)
    {
        var persistedCurrentTrack = currentTrack != null && !currentTrack.IsStream
            ? currentTrack
            : null;

        var state = new PlaylistState
        {
            CurrentTrackPath = persistedCurrentTrack?.FilePath,
            LastPositionSeconds = persistedCurrentTrack != null && position.TotalSeconds > 0 ? position.TotalSeconds : 0.0,
            Volume = volume,
            IsMuted = isMuted,
            Tracks = tracks
                .Where(t => t != null && !t.IsStream)
                .Select(t => new TrackStateItem
                {
                    FilePath = t.FilePath,
                    Title = t.Title,
                    Artist = t.Artist,
                    DurationSeconds = t.Duration.TotalSeconds,
                    Format = t.Format,
                    IsFavorite = t.IsFavorite
                }).ToList()
        };

        return state;
    }

    private void SaveStateCore(PlaylistState state)
    {
        lock (_ioLock)
        {
            string? tempFilePath = null;
            try
            {
                if (!Directory.Exists(_storageDirectory))
                {
                    Directory.CreateDirectory(_storageDirectory);
                }

                var json = JsonSerializer.Serialize(state, _jsonOptions);

                // Cơ chế Ghi Atomic an toàn theo AGENTS.md:
                // Ghi ra file tạm thời trên cùng thư mục/ổ đĩa, sau đó di chuyển đè lên file đích
                tempFilePath = Path.Combine(_storageDirectory, $"playlist_state.{Guid.NewGuid():N}.tmp");
                File.WriteAllText(tempFilePath, json);

                File.Move(tempFilePath, _stateFilePath, overwrite: true);
                tempFilePath = null; // Đã chuyển thành công
            }
            catch
            {
                // Bảo vệ không làm hỏng file cũ nếu xảy ra lỗi ghi/dung lượng đĩa
            }
            finally
            {
                if (tempFilePath != null && File.Exists(tempFilePath))
                {
                    try
                    {
                        File.Delete(tempFilePath);
                    }
                    catch
                    {
                    }
                }
            }
        }
    }

    private PlaylistState LoadStateCore()
    {
        lock (_ioLock)
        {
            try
            {
                if (!File.Exists(_stateFilePath))
                {
                    return new PlaylistState();
                }

                var json = File.ReadAllText(_stateFilePath);
                if (string.IsNullOrWhiteSpace(json))
                {
                    return new PlaylistState();
                }

                var state = JsonSerializer.Deserialize<PlaylistState>(json, _jsonOptions);
                return state ?? new PlaylistState();
            }
            catch
            {
                // Nếu tệp bị hỏng, trả về trạng thái mặc định an toàn
                return new PlaylistState();
            }
        }
    }
}
