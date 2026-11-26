using System.IO;
using System.Windows.Media.Imaging;
using LunaMedia.Player.Models;

namespace LunaMedia.Player.Services;

/// <summary>
/// Chứa thông tin siêu dữ liệu (metadata) được trích xuất từ tệp âm thanh.
/// </summary>
public sealed record TrackMetadata(
    string Title,
    string Artist,
    string Album,
    TimeSpan Duration,
    string Format,
    byte[]? AlbumArtData,
    BitmapImage? AlbumArtImage
);

/// <summary>
/// Dịch vụ trích xuất metadata và ảnh bìa từ các tệp âm thanh sử dụng TagLibSharp.
/// Xử lý bất đồng bộ, bảo đảm giao diện không bị gián đoạn và an toàn với tệp lỗi / không hỗ trợ tag.
/// </summary>
public sealed class MetadataService
{
    private static readonly Lazy<MetadataService> _lazyInstance = new(() => new MetadataService());
    public static MetadataService Instance => _lazyInstance.Value;

    /// <summary>
    /// Trích xuất siêu dữ liệu từ tệp âm thanh một cách bất đồng bộ trên luồng nền (Task.Run).
    /// </summary>
    public async Task<TrackMetadata> ExtractMetadataAsync(string filePath, CancellationToken cancellationToken = default)
    {
        return await Task.Run(() => ExtractMetadata(filePath), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Trích xuất siêu dữ liệu từ tệp âm thanh.
    /// Nếu tệp bị hỏng, bị khóa, hoặc không hỗ trợ đọc tag (như MIDI), trả về thông tin mặc định an toàn.
    /// </summary>
    public TrackMetadata ExtractMetadata(string filePath)
    {
        var fallbackTitle = !string.IsNullOrWhiteSpace(filePath)
            ? Path.GetFileNameWithoutExtension(filePath)
            : "Tệp không xác định";

        var format = !string.IsNullOrWhiteSpace(filePath)
            ? Path.GetExtension(filePath).TrimStart('.').ToUpperInvariant()
            : "AUDIO";

        if (string.IsNullOrEmpty(format))
        {
            format = "AUDIO";
        }

        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
        {
            return new TrackMetadata(
                Title: fallbackTitle,
                Artist: "Tệp âm thanh trên thiết bị này",
                Album: "Chưa phân loại",
                Duration: TimeSpan.Zero,
                Format: format,
                AlbumArtData: null,
                AlbumArtImage: null
            );
        }

        try
        {
            using var file = TagLib.File.Create(filePath);

            var title = file.Tag?.Title;
            if (string.IsNullOrWhiteSpace(title))
            {
                title = fallbackTitle;
            }

            string? artist = null;
            if (file.Tag?.Performers != null && file.Tag.Performers.Length > 0)
            {
                var validPerformers = file.Tag.Performers.Where(p => !string.IsNullOrWhiteSpace(p)).ToArray();
                if (validPerformers.Length > 0)
                {
                    artist = string.Join(", ", validPerformers);
                }
            }

            if (string.IsNullOrWhiteSpace(artist))
            {
                artist = file.Tag?.FirstAlbumArtist ?? file.Tag?.FirstComposer;
            }

            if (string.IsNullOrWhiteSpace(artist))
            {
                artist = "Nghệ sĩ không xác định";
            }

            var album = !string.IsNullOrWhiteSpace(file.Tag?.Album) ? file.Tag.Album : "Chưa phân loại";
            var duration = file.Properties?.Duration ?? TimeSpan.Zero;

            byte[]? albumArtData = null;
            BitmapImage? albumArtImage = null;

            if (file.Tag?.Pictures != null && file.Tag.Pictures.Length > 0)
            {
                var picture = file.Tag.Pictures[0];
                if (picture.Data != null && picture.Data.Data != null && picture.Data.Data.Length > 0)
                {
                    albumArtData = picture.Data.Data;
                    albumArtImage = CreateBitmapImage(albumArtData);
                }
            }

            return new TrackMetadata(
                Title: title,
                Artist: artist,
                Album: album,
                Duration: duration,
                Format: format,
                AlbumArtData: albumArtData,
                AlbumArtImage: albumArtImage
            );
        }
        catch
        {
            // Dự phòng an toàn tuyệt đối theo AGENTS.md: không gây sập ứng dụng vì lỗi giải mã metadata
            return new TrackMetadata(
                Title: fallbackTitle,
                Artist: "Tệp âm thanh trên thiết bị này",
                Album: "Chưa phân loại",
                Duration: TimeSpan.Zero,
                Format: format,
                AlbumArtData: null,
                AlbumArtImage: null
            );
        }
    }

    /// <summary>
    /// Điền siêu dữ liệu bất đồng bộ vào đối tượng Track đã có sẵn.
    /// </summary>
    public async Task PopulateTrackAsync(Track track, CancellationToken cancellationToken = default)
    {
        if (track == null || string.IsNullOrWhiteSpace(track.FilePath) || !File.Exists(track.FilePath))
        {
            return;
        }

        var metadata = await ExtractMetadataAsync(track.FilePath, cancellationToken).ConfigureAwait(false);
        track.UpdateMetadata(
            metadata.Title,
            metadata.Artist,
            metadata.Duration,
            metadata.AlbumArtImage,
            metadata.AlbumArtData
        );
    }

    /// <summary>
    /// Tạo mới một Track và điền siêu dữ liệu bất đồng bộ.
    /// </summary>
    public async Task<Track> CreateTrackAsync(string filePath, CancellationToken cancellationToken = default)
    {
        var track = new Track(filePath);
        await PopulateTrackAsync(track, cancellationToken).ConfigureAwait(false);
        return track;
    }

    /// <summary>
    /// Chuyển đổi dữ liệu byte[] ảnh bìa thành BitmapImage đóng băng (Frozen) an toàn cho đa luồng và WPF Binding.
    /// </summary>
    public static BitmapImage? CreateBitmapImage(byte[]? data)
    {
        if (data == null || data.Length == 0)
        {
            return null;
        }

        try
        {
            var image = new BitmapImage();
            using (var stream = new MemoryStream(data))
            {
                image.BeginInit();
                image.CreateOptions = BitmapCreateOptions.PreservePixelFormat;
                image.CacheOption = BitmapCacheOption.OnLoad;
                image.StreamSource = stream;
                image.EndInit();
            }

            if (image.CanFreeze)
            {
                image.Freeze();
            }

            return image;
        }
        catch
        {
            return null;
        }
    }
}
