using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LunaMedia.Player.Models;
using LunaMedia.Player.Services;
using Xunit;

namespace LunaMedia.Player.Tests;

public sealed class PlaylistAndMetadataTests : IDisposable
{
    private readonly string _tempDir;

    public PlaylistAndMetadataTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"LunaMedia_PlaylistMetaTests_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
            {
                Directory.Delete(_tempDir, recursive: true);
            }
        }
        catch
        {
        }
    }

    [Fact(DisplayName = "TC-03: Track model notifies IsFavorite & handles invalid path safely")]
    public void TrackModel_NotifiesFavoriteChangesAndHandlesEdgePaths()
    {
        var track = new Track(string.Empty);
        Assert.Equal("Không có tiêu đề", track.Title);
        Assert.Equal("AUDIO", track.Format);
        Assert.Equal("0:00", track.FormattedDuration);

        var changedProps = new List<string?>();
        track.PropertyChanged += (_, e) => changedProps.Add(e.PropertyName);

        track.IsFavorite = true;
        track.Duration = TimeSpan.FromSeconds(125);

        Assert.True(track.IsFavorite);
        Assert.Contains(nameof(Track.IsFavorite), changedProps);
        Assert.Contains(nameof(Track.Duration), changedProps);
        Assert.Contains(nameof(Track.FormattedDuration), changedProps);
        Assert.Equal("2:05", track.FormattedDuration);
    }

    [Fact(DisplayName = "TC-09: RestoreTracks preserves UTF-8 metadata, IsFavorite and skips missing files")]
    public void PlaylistState_RestoreTracks_PreservesUtf8AndFavoritesInTempJson()
    {
        var wav1 = CreateValidSilentWav(Path.Combine(_tempDir, "Đêm Trăng Sông Hương.wav"), durationSeconds: 1.0);
        var wav2 = CreateValidSilentWav(Path.Combine(_tempDir, "Bản Nhạc Nhẹ.wav"), durationSeconds: 0.5);
        var missingFile = Path.Combine(_tempDir, "khong_ton_tai.mp3");

        var originalState = new PlaylistState
        {
            Version = 1,
            CurrentTrackPath = wav1,
            LastPositionSeconds = 0.42,
            Volume = 85,
            IsMuted = false,
            Tracks =
            [
                new TrackStateItem
                {
                    FilePath = wav1,
                    Title = "Đêm Trăng Sông Hương (Hi-Res)",
                    Artist = "Nghệ Sĩ Ưu Tú",
                    DurationSeconds = 1.0,
                    Format = "WAV",
                    IsFavorite = true
                },
                new TrackStateItem
                {
                    FilePath = wav2,
                    Title = "Bản Nhạc Nhẹ",
                    Artist = "Luna Studio",
                    DurationSeconds = 0.5,
                    Format = "WAV",
                    IsFavorite = false
                },
                new TrackStateItem
                {
                    FilePath = missingFile,
                    Title = "Tệp đã xóa",
                    Artist = "Ẩn danh",
                    DurationSeconds = 10.0,
                    Format = "MP3",
                    IsFavorite = true
                }
            ]
        };

        var jsonPath = Path.Combine(_tempDir, "playlist_state_temp.json");
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            PropertyNameCaseInsensitive = true
        };

        var json = JsonSerializer.Serialize(originalState, options);
        File.WriteAllText(jsonPath, json, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

        var loadedJson = File.ReadAllText(jsonPath, Encoding.UTF8);
        var restoredState = JsonSerializer.Deserialize<PlaylistState>(loadedJson, options);
        Assert.NotNull(restoredState);

        var restoredTracks = PlaylistStorageService.Instance.RestoreTracks(restoredState!);
        Assert.Equal(2, restoredTracks.Count);

        Assert.Equal(wav1, restoredTracks[0].FilePath);
        Assert.Equal("Đêm Trăng Sông Hương (Hi-Res)", restoredTracks[0].Title);
        Assert.Equal("Nghệ Sĩ Ưu Tú", restoredTracks[0].Artist);
        Assert.True(restoredTracks[0].IsFavorite);

        Assert.Equal(wav2, restoredTracks[1].FilePath);
        Assert.False(restoredTracks[1].IsFavorite);
    }

    [Fact(DisplayName = "TC-10: PlaylistState handles corrupted JSON and null track list gracefully")]
    public void PlaylistState_CorruptJsonAndNullTracks_FailSafely()
    {
        var corruptJsonPath = Path.Combine(_tempDir, "corrupt_state.json");
        File.WriteAllText(corruptJsonPath, "{ \"Version\": 1, \"Tracks\": [ { \"FilePath\": ", Encoding.UTF8);

        Assert.ThrowsAny<JsonException>(() =>
        {
            var raw = File.ReadAllText(corruptJsonPath, Encoding.UTF8);
            JsonSerializer.Deserialize<PlaylistState>(raw);
        });

        var emptyState = new PlaylistState { Tracks = null! };
        var restored = PlaylistStorageService.Instance.RestoreTracks(emptyState);
        Assert.Empty(restored);
    }

    [Fact(DisplayName = "TC-11: MetadataService returns safe fallback on corrupt/missing files and reads valid WAV")]
    public async Task MetadataService_HandlesCorruptMissingAndValidAudioSafely()
    {
        var missingPath = Path.Combine(_tempDir, "Khúc Hát Mùa Thu.flac");
        var missingMeta = MetadataService.Instance.ExtractMetadata(missingPath);
        Assert.Equal("Khúc Hát Mùa Thu", missingMeta.Title);
        Assert.Equal("FLAC", missingMeta.Format);
        Assert.Equal(TimeSpan.Zero, missingMeta.Duration);
        Assert.Null(missingMeta.AlbumArtImage);

        var corruptMp3 = Path.Combine(_tempDir, "hong_file.mp3");
        File.WriteAllBytes(corruptMp3, Encoding.UTF8.GetBytes("NOT_A_VALID_MP3_STREAM_DATA_0000"));
        var corruptMeta = await MetadataService.Instance.ExtractMetadataAsync(corruptMp3);
        Assert.Equal("hong_file", corruptMeta.Title);
        Assert.Equal("MP3", corruptMeta.Format);
        Assert.Null(corruptMeta.AlbumArtImage);

        var validWav = CreateValidSilentWav(Path.Combine(_tempDir, "valid_tone.wav"), durationSeconds: 1.0);
        var track = new Track(validWav);
        await MetadataService.Instance.PopulateTrackAsync(track);
        Assert.True(track.Duration.TotalSeconds >= 0.9, $"Expected >=0.9s WAV duration, got {track.Duration.TotalSeconds}");

        Assert.Null(MetadataService.CreateBitmapImage(null));
        Assert.Null(MetadataService.CreateBitmapImage(new byte[] { 1, 2, 3, 4 }));
    }

    private static string CreateValidSilentWav(string filePath, double durationSeconds)
    {
        const int sampleRate = 16000;
        const short channels = 1;
        const short bitsPerSample = 16;
        var numSamples = Math.Max(1, (int)(sampleRate * durationSeconds));
        var dataSize = numSamples * channels * (bitsPerSample / 8);

        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.ASCII);

        bw.Write("RIFF"u8);
        bw.Write(36 + dataSize);
        bw.Write("WAVE"u8);
        bw.Write("fmt "u8);
        bw.Write(16);
        bw.Write((short)1); // PCM
        bw.Write(channels);
        bw.Write(sampleRate);
        bw.Write(sampleRate * channels * (bitsPerSample / 8));
        bw.Write((short)(channels * (bitsPerSample / 8)));
        bw.Write(bitsPerSample);
        bw.Write("data"u8);
        bw.Write(dataSize);
        bw.Write(new byte[dataSize]);

        return filePath;
    }
}
