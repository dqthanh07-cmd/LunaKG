using System.IO;
using System.Text;
using System.Windows.Threading;
using LunaMedia.Player.Services;
using Xunit;

namespace LunaMedia.Player.Tests;

public sealed class LyricsAndSleepTimerTests : IDisposable
{
    private readonly string _tempDir;

    public LyricsAndSleepTimerTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"LunaMedia_LyricsSleepTests_{Guid.NewGuid():N}");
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

    [Fact(DisplayName = "TC-05: LyricsService parses standard & multi-timestamp LRC, UTF-8 BOM and binary search")]
    public void LyricsService_ParseAndLoadBomUtf8Lrc_WorksCorrectly()
    {
        const string lrcContent = """
            [ti:Ánh Trăng Khuya]
            [ar:LunaMedia]
            [offset:500]
            [00:10.00][00:25.50]Điệp khúc ngân vang dưới ánh trăng
            [00:02.00]Câu mở đầu nhẹ nhàng
            """;

        var parsed = LyricsService.Instance.ParseLrc(lrcContent);
        Assert.True(parsed.HasLyrics);
        Assert.True(parsed.IsSynced);
        Assert.Equal(3, parsed.Lines.Count);

        // Verify ascending timestamp sort + [offset:500] applied
        Assert.Equal(TimeSpan.FromMilliseconds(2500), parsed.Lines[0].Timestamp);
        Assert.Equal("Câu mở đầu nhẹ nhàng", parsed.Lines[0].Text);
        Assert.Equal(TimeSpan.FromMilliseconds(10500), parsed.Lines[1].Timestamp);
        Assert.Equal(TimeSpan.FromMilliseconds(26000), parsed.Lines[2].Timestamp);

        // Binary search lookup
        Assert.Equal(-1, parsed.GetCurrentLineIndex(TimeSpan.FromSeconds(1)));
        Assert.Equal(0, parsed.GetCurrentLineIndex(TimeSpan.FromMilliseconds(2500)));
        Assert.Equal(1, parsed.GetCurrentLineIndex(TimeSpan.FromSeconds(15)));
        Assert.Equal("Điệp khúc ngân vang dưới ánh trăng", parsed.GetCurrentLine(TimeSpan.FromSeconds(27))?.Text);
        Assert.Null(parsed.GetNextLine(TimeSpan.FromSeconds(27)));

        // Sidecar .lrc loading with UTF-8 BOM
        var audioPath = Path.Combine(_tempDir, "Nhạc Việt.mp3");
        var lrcPath = Path.Combine(_tempDir, "Nhạc Việt.lrc");
        File.WriteAllBytes(audioPath, new byte[] { 0x00, 0x01 });
        File.WriteAllText(lrcPath, "[00:01.00]Dòng lời có dấu tiếng Việt", new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));

        var loaded = LyricsService.Instance.LoadLyrics(audioPath);
        Assert.True(loaded.IsSynced);
        Assert.Single(loaded.Lines);
        Assert.Equal("Dòng lời có dấu tiếng Việt", loaded.Lines[0].Text);
    }

    [Fact(DisplayName = "TC-06: LyricsService handles malformed lines, empty input & missing files safely")]
    public void LyricsService_MalformedAndMissingFiles_NeverThrows()
    {
        const string messyLrc = """
            [99:ab]Dòng timestamp lỗi
            [ti:Metadata Only]
            
            Lời thuần không có timestamp
            [00:05.5]   
            """;

        var parsed = LyricsService.Instance.ParseLrc(messyLrc);
        Assert.True(parsed.HasLyrics);
        Assert.Single(parsed.Lines); // [00:05.5]
        Assert.Contains("Lời thuần không có timestamp", parsed.PlainLyrics);

        Assert.False(LyricsService.Instance.ParseLrc("   ").HasLyrics);
        Assert.False(LyricsService.Instance.LoadLyrics(Path.Combine(_tempDir, "missing.mp3")).HasLyrics);
    }

    [Fact(DisplayName = "TC-12 & TC-13: SleepTimerService counts down and supports clean cancellation")]
    public void SleepTimerService_CountdownAndCancel_OnStaDispatcher()
    {
        Exception? threadEx = null;
        bool cancelledEventFired = false;
        bool expiredEventFired = false;
        int tickCount = 0;

        var staThread = new Thread(() =>
        {
            try
            {
                var dispatcher = Dispatcher.CurrentDispatcher;
                using var service = new SleepTimerService();

                service.Tick += (_, _) => tickCount++;
                service.TimerCancelled += (_, _) => cancelledEventFired = true;
                service.TimerExpired += (_, _) => expiredEventFired = true;

                // Part 1: Start 6s countdown, wait ~1.3s for tick, then cancel (TC-13)
                service.StartCountdown(TimeSpan.FromSeconds(6), enableFadeOut: false);
                Assert.True(service.IsActive);
                Assert.Equal(SleepTimerMode.Countdown, service.Mode);

                PumpDispatcherUntil(dispatcher, () => tickCount >= 2, TimeSpan.FromSeconds(3));
                Assert.True(service.RemainingTime < TimeSpan.FromSeconds(6));

                service.Cancel();
                Assert.False(service.IsActive);
                Assert.Equal(SleepTimerMode.Off, service.Mode);
                Assert.True(cancelledEventFired);
                Assert.False(expiredEventFired);

                // Part 2: Short 2s countdown expires cleanly (TC-12)
                service.StartCountdown(TimeSpan.FromSeconds(2), enableFadeOut: false);
                Assert.True(service.IsActive);

                PumpDispatcherUntil(dispatcher, () => expiredEventFired, TimeSpan.FromSeconds(5));
                Assert.True(expiredEventFired);
                Assert.False(service.IsActive);
                Assert.Equal(SleepTimerMode.Off, service.Mode);
            }
            catch (Exception ex)
            {
                threadEx = ex;
            }
        });

        staThread.SetApartmentState(ApartmentState.STA);
        staThread.Start();
        Assert.True(staThread.Join(TimeSpan.FromSeconds(25)), "SleepTimer STA test timed out.");

        if (threadEx != null)
        {
            throw new Xunit.Sdk.XunitException($"SleepTimer STA failure: {threadEx}");
        }
    }

    private static void PumpDispatcherUntil(Dispatcher dispatcher, Func<bool> condition, TimeSpan timeout)
    {
        var frame = new DispatcherFrame();
        var timer = new DispatcherTimer(DispatcherPriority.Background, dispatcher)
        {
            Interval = TimeSpan.FromMilliseconds(50)
        };
        var deadline = DateTime.UtcNow + timeout;

        timer.Tick += (_, _) =>
        {
            if (condition() || DateTime.UtcNow >= deadline)
            {
                timer.Stop();
                frame.Continue = false;
            }
        };

        timer.Start();
        Dispatcher.PushFrame(frame);
        timer.Stop();
    }
}
