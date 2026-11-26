using System.IO;
using LunaMedia.Player.Services;
using Xunit;

namespace LunaMedia.Player.Tests;

public sealed class VoiceStudioServiceTests : IDisposable
{
    private readonly string _tempDir;

    public VoiceStudioServiceTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"LunaMedia_VoiceStudioTests_{Guid.NewGuid():N}");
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

    [Fact(DisplayName = "TC-39: VoiceStudioService.CheckEnvironmentAsync parses CLI JSON environment info")]
    public async Task VoiceStudioService_CheckEnvironmentAsync_ReturnsValidInfo()
    {
        var env = await VoiceStudioService.Instance.CheckEnvironmentAsync();
        Assert.NotNull(env);
        Assert.True(env.Success, env.ErrorMessage ?? "CheckEnvironmentAsync returned Success=false");
        Assert.InRange(env.HardwareTier, 0, 4);
        Assert.False(string.IsNullOrWhiteSpace(env.HardwareSummary));
        Assert.Contains("piper", env.Engines.Keys);
        Assert.Contains("omnivoice", env.Engines.Keys);
        Assert.Contains("edge", env.Engines.Keys);
        Assert.Contains(env.RecommendedEngine, new[] { "piper", "omnivoice", "edge" });
    }

    [Fact(DisplayName = "TC-40: VoiceStudioService.GenerateVoiceAsync returns clear Vietnamese errors on empty/missing inputs")]
    public async Task VoiceStudioService_GenerateVoiceAsync_InvalidInputsReturnClearError()
    {
        var outFile = Path.Combine(_tempDir, "out.wav");

        // 1. Empty text
        var emptyTextResult = await VoiceStudioService.Instance.GenerateVoiceAsync(new VoiceGenerationRequest
        {
            Engine = "piper",
            Text = "   ",
            OutputPath = outFile
        });
        Assert.False(emptyTextResult.Ok);
        Assert.False(string.IsNullOrWhiteSpace(emptyTextResult.ErrorMessage));

        // 2. Missing SRT file
        var missingSrtResult = await VoiceStudioService.Instance.GenerateVoiceAsync(new VoiceGenerationRequest
        {
            Engine = "piper",
            SrtFile = Path.Combine(_tempDir, "missing_sub.srt"),
            OutputPath = outFile
        });
        Assert.False(missingSrtResult.Ok);
        Assert.False(string.IsNullOrWhiteSpace(missingSrtResult.ErrorMessage));

        // 3. Empty OutputPath
        var missingOutResult = await VoiceStudioService.Instance.GenerateVoiceAsync(new VoiceGenerationRequest
        {
            Engine = "piper",
            Text = "Xin chào LunaMedia",
            OutputPath = string.Empty
        });
        Assert.False(missingOutResult.Ok);
        Assert.False(string.IsNullOrWhiteSpace(missingOutResult.ErrorMessage));
    }
}
