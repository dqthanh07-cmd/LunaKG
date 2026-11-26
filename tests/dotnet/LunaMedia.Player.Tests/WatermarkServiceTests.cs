using System.IO;
using System.Text;
using LunaMedia.Player.Services;
using Xunit;

namespace LunaMedia.Player.Tests;

public sealed class WatermarkServiceTests : IDisposable
{
    private readonly string _tempDir;

    public WatermarkServiceTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"LunaMedia_WatermarkTests_{Guid.NewGuid():N}");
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

    [Fact(DisplayName = "TC-29: LoadTrackCache & RemoveRegionFromTrackCache preserve companion cache until last region removed")]
    public void WatermarkTrackCache_LoadAndRemoveRegion_WorksCorrectly()
    {
        var jsonPath = Path.Combine(_tempDir, "test_track_cache.json");
        var npzPath = Path.ChangeExtension(jsonPath, ".npz");
        File.WriteAllBytes(npzPath, new byte[] { 0x50, 0x4B, 0x03, 0x04 }); // companion .npz marker

        const string cacheJson = """
            {
              "fps": 25.0,
              "total_frames": 4,
              "duration": 0.16,
              "regions": [
                {
                  "box_index": 0,
                  "samples_key": "reg_0_samples",
                  "segments": [[0.0, 0.08]],
                  "tracks": [
                    [10, 20, 100, 40, 1],
                    [12, 20, 100, 40, 1],
                    [12, 20, 100, 40, 0],
                    [12, 20, 100, 40, 0]
                  ]
                },
                {
                  "box_index": 1,
                  "samples_key": "reg_1_samples",
                  "segments": [[0.08, 0.16]],
                  "tracks": [
                    [500, 600, 80, 30, 0],
                    [500, 600, 80, 30, 0],
                    [502, 602, 80, 30, 1],
                    [504, 602, 80, 30, 1]
                  ]
                }
              ]
            }
            """;

        File.WriteAllText(jsonPath, cacheJson, new UTF8Encoding(false));

        var cache = WatermarkRemoverService.LoadTrackCache(jsonPath);
        Assert.NotNull(cache);
        Assert.Equal(25.0, cache!.Fps);
        Assert.Equal(4, cache.TotalFrames);
        Assert.Equal(2, cache.Regions.Count);

        Assert.True(cache.Regions[0].TryGetFrame(1, out var x1, out var y1, out var w1, out var h1));
        Assert.Equal((12, 20, 100, 40), (x1, y1, w1, h1));
        Assert.False(cache.Regions[0].TryGetFrame(2, out _, out _, out _, out _));

        // Remove region 0 -> region 1 becomes index 0, JSON preserves samples_key, companion .npz stays intact
        var afterFirstRemoval = WatermarkRemoverService.RemoveRegionFromTrackCache(cache, 0);
        Assert.NotNull(afterFirstRemoval);
        Assert.Single(afterFirstRemoval!.Regions);
        Assert.Equal(0, afterFirstRemoval.Regions[0].BoxIndex);
        Assert.True(File.Exists(jsonPath));
        Assert.True(File.Exists(npzPath));

        var persistedJson = File.ReadAllText(jsonPath, Encoding.UTF8);
        Assert.Contains("reg_1_samples", persistedJson);
        Assert.DoesNotContain("reg_0_samples", persistedJson);

        // Remove the last remaining region -> deletes both .json and .npz and returns null
        var afterSecondRemoval = WatermarkRemoverService.RemoveRegionFromTrackCache(afterFirstRemoval, 0);
        Assert.Null(afterSecondRemoval);
        Assert.False(File.Exists(jsonPath));
        Assert.False(File.Exists(npzPath));

        // Corrupt JSON & missing path handling
        var corruptJson = Path.Combine(_tempDir, "bad_cache.json");
        File.WriteAllText(corruptJson, "{ broken_json", Encoding.UTF8);
        Assert.Null(WatermarkRemoverService.LoadTrackCache(corruptJson));
        Assert.Null(WatermarkRemoverService.LoadTrackCache(Path.Combine(_tempDir, "nope.json")));
    }

    [Fact(DisplayName = "TC-21: DetectHardwareProfileAsync returns valid tier & AutoDetectRegionsAsync fails gracefully on missing file")]
    public async Task WatermarkService_HardwareProbeAndMissingVideoAutoDetect_WorkSafely()
    {
        var profile = await WatermarkRemoverService.Instance.DetectHardwareProfileAsync(WatermarkPerfProfile.Auto);
        Assert.NotNull(profile);
        Assert.InRange(profile.Tier, 0, 4);
        Assert.False(string.IsNullOrWhiteSpace(profile.SummaryText));
        Assert.Contains(profile.RecommendedMode, new[] { "fast", "balanced", "ai" });

        var missingVideo = Path.Combine(_tempDir, "khong_ton_tai.mp4");
        var detectResult = await WatermarkRemoverService.Instance.AutoDetectRegionsAsync(missingVideo);
        Assert.False(detectResult.Success);
        Assert.False(string.IsNullOrWhiteSpace(detectResult.ErrorMessage));
        Assert.Empty(detectResult.Regions);
    }
}
