using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace LunaMedia.Player.Services;

/// <summary>
/// Trạng thái sẵn sàng của một động cơ tổng hợp giọng nói trong Voice Studio.
/// </summary>
public sealed class VoiceEngineStatus
{
    public string EngineId { get; init; } = string.Empty;
    public bool Available { get; init; }
    public string Label { get; init; } = string.Empty;
    public string InstallHint { get; init; } = string.Empty;
}

/// <summary>
/// Thông tin môi trường phần cứng và trạng thái các động cơ giọng nói từ voice_cli.py --check_env.
/// </summary>
public sealed class VoiceEnvironmentInfo
{
    public int HardwareTier { get; init; }
    public string HardwareSummary { get; init; } = "Hạng 0 · Chưa kiểm tra được môi trường Python";
    public bool UseCuda { get; init; }
    public double VramGb { get; init; }
    public bool FfmpegAvailable { get; init; }
    public IReadOnlyDictionary<string, VoiceEngineStatus> Engines { get; init; } =
        new Dictionary<string, VoiceEngineStatus>(StringComparer.OrdinalIgnoreCase);
    public string RecommendedEngine { get; init; } = "piper";
    public string ProfilesDir { get; init; } = string.Empty;
    public string ModelsDir { get; init; } = string.Empty;
    public bool Success { get; init; }
    public string? ErrorMessage { get; init; }

    public static VoiceEnvironmentInfo CreateFailure(string errorMessage) => new()
    {
        HardwareTier = 0,
        HardwareSummary = errorMessage,
        RecommendedEngine = "piper",
        Success = false,
        ErrorMessage = errorMessage,
        Engines = new Dictionary<string, VoiceEngineStatus>(StringComparer.OrdinalIgnoreCase)
        {
            ["piper"] = new() { EngineId = "piper", Available = false, Label = "Chưa sẵn sàng", InstallHint = "pip install piper-tts" },
            ["omnivoice"] = new() { EngineId = "omnivoice", Available = false, Label = "Chưa sẵn sàng", InstallHint = "pip install omnivoice soundfile" },
            ["edge"] = new() { EngineId = "edge", Available = false, Label = "Chưa sẵn sàng", InstallHint = "pip install edge-tts" }
        }
    };
}

/// <summary>
/// Hồ sơ giọng mẫu (3–15 giây) để nhân bản giọng nói Zero-shot trong OmniVoice.
/// </summary>
public sealed class VoiceProfileInfo
{
    public string Id { get; init; } = string.Empty;
    public string Name { get; init; } = string.Empty;
    public string AudioPath { get; init; } = string.Empty;
    public string RefText { get; init; } = string.Empty;
    public string Language { get; init; } = "vi";
    public string CreatedAt { get; init; } = string.Empty;

    public string DisplayName => string.IsNullOrWhiteSpace(Name) ? Id : Name;
}

/// <summary>
/// Tham số yêu cầu tạo giọng nói hoặc lồng tiếng video gửi tới voice_cli.py --generate.
/// </summary>
public sealed class VoiceGenerationRequest
{
    public string Engine { get; init; } = "piper";
    public string? Text { get; init; }
    public string? TextFile { get; init; }
    public string? SrtFile { get; init; }
    public string? Voice { get; init; }
    public double Speed { get; init; } = 1.0;
    public int PitchHz { get; init; }
    public string? VoiceDesign { get; init; }
    public string? RefAudioPath { get; init; }
    public string? RefText { get; init; }
    public string? VideoPath { get; init; }
    public string MixMode { get; init; } = "replace";
    public double OrigVolume { get; init; } = 0.2;
    public string OutputPath { get; init; } = string.Empty;
}

/// <summary>
/// Kết quả tạo giọng nói / lồng tiếng video từ voice_cli.py --generate.
/// </summary>
public sealed class VoiceGenerationResult
{
    public bool Ok { get; init; }
    public string OutputPath { get; init; } = string.Empty;
    public string Engine { get; init; } = string.Empty;
    public double DurationSeconds { get; init; }
    public bool IsVideo { get; init; }
    public string SummaryText { get; init; } = string.Empty;
    public string? ErrorMessage { get; init; }

    public static VoiceGenerationResult CreateFailure(string errorMessage) => new()
    {
        Ok = false,
        ErrorMessage = errorMessage,
        SummaryText = errorMessage
    };
}

/// <summary>
/// Dịch vụ giao tiếp với CLI backend Python tại tools/voice_studio/voice_cli.py.
/// Hỗ trợ kiểm tra phần cứng/engine, quản lý hồ sơ giọng mẫu, cài đặt engine theo yêu cầu và tạo giọng nói/lồng tiếng.
/// </summary>
public sealed class VoiceStudioService
{
    public const int MaxReferenceRecordingSeconds = 15;
    private const int ReferenceSampleRate = 16000;
    private const int ReferenceBlockAlign = 2;
    private const int ReferenceBytesPerSecond = ReferenceSampleRate * ReferenceBlockAlign;

    private static readonly Lazy<VoiceStudioService> _lazyInstance = new(() => new VoiceStudioService());
    public static VoiceStudioService Instance => _lazyInstance.Value;

    private VoiceStudioService()
    {
    }

    public Task<TimeSpan> RecordReferenceAsync(
        string outputPath, Action onStarted, CancellationToken stopToken, CancellationToken cancellationToken)
        => Task.Run(() =>
        {
            var audio = CaptureReferenceAudio(onStarted, stopToken, cancellationToken);
            if (audio.Length < ReferenceBytesPerSecond * 3)
            {
                throw new InvalidOperationException("Bản thu quá ngắn hoặc micro không thu được âm thanh. Hãy thử lại và nói ít nhất 3 giây.");
            }

            cancellationToken.ThrowIfCancellationRequested();
            using var writer = new BinaryWriter(new FileStream(outputPath, FileMode.CreateNew, FileAccess.Write));
            writer.Write("RIFF"u8);
            writer.Write(36 + audio.Length);
            writer.Write("WAVEfmt "u8);
            writer.Write(16);
            writer.Write((ushort)1); // PCM
            writer.Write((ushort)1); // Mono
            writer.Write(ReferenceSampleRate);
            writer.Write(ReferenceBytesPerSecond);
            writer.Write((ushort)ReferenceBlockAlign);
            writer.Write((ushort)16);
            writer.Write("data"u8);
            writer.Write(audio.Length);
            writer.Write(audio);
            return TimeSpan.FromSeconds((double)audio.Length / ReferenceBytesPerSecond);
        }, cancellationToken);

    private static byte[] CaptureReferenceAudio(Action onStarted, CancellationToken stopToken, CancellationToken cancellationToken)
    {
        const uint waveMapper = uint.MaxValue;
        const uint callbackEvent = 0x00050000;
        const uint headerDone = 1;
        const int capacity = ReferenceBytesPerSecond * MaxReferenceRecordingSeconds;
        var format = new WaveFormat
        {
            FormatTag = 1, Channels = 1, SamplesPerSecond = ReferenceSampleRate,
            BytesPerSecond = ReferenceBytesPerSecond, BlockAlign = ReferenceBlockAlign, BitsPerSample = 16
        };
        var headerSize = (uint)Marshal.SizeOf<WaveHeader>();
        var buffer = IntPtr.Zero;
        var device = IntPtr.Zero;
        var prepared = false;
        using var ready = new AutoResetEvent(false);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            CheckMicrophone(waveInOpen(out var openedDevice, waveMapper, in format,
                ready.SafeWaitHandle.DangerousGetHandle(), 0, callbackEvent));
            device = openedDevice;
            buffer = Marshal.AllocHGlobal(checked((int)headerSize + capacity));
            var samples = IntPtr.Add(buffer, (int)headerSize);
            Marshal.StructureToPtr(new WaveHeader { Data = samples, BufferLength = capacity }, buffer, false);
            CheckMicrophone(waveInPrepareHeader(device, buffer, headerSize));
            prepared = true;
            CheckMicrophone(waveInAddBuffer(device, buffer, headerSize));
            cancellationToken.ThrowIfCancellationRequested();
            CheckMicrophone(waveInStart(device));
            onStarted();

            WaitHandle[] signals = [cancellationToken.WaitHandle, stopToken.WaitHandle, ready];
            var elapsed = Stopwatch.StartNew();
            var timeout = TimeSpan.FromSeconds(MaxReferenceRecordingSeconds + 1);
            while ((Marshal.PtrToStructure<WaveHeader>(buffer).Flags & headerDone) == 0 && elapsed.Elapsed < timeout)
            {
                var remaining = timeout - elapsed.Elapsed;
                if (remaining <= TimeSpan.Zero || WaitHandle.WaitAny(signals, remaining) != 2)
                {
                    break;
                }
            }

            CheckMicrophone(waveInReset(device));
            cancellationToken.ThrowIfCancellationRequested();
            var recorded = (int)Math.Min((uint)capacity, Marshal.PtrToStructure<WaveHeader>(buffer).BytesRecorded);
            var audio = new byte[recorded - recorded % ReferenceBlockAlign];
            Marshal.Copy(samples, audio, 0, audio.Length);
            return audio;
        }
        finally
        {
            if (device != IntPtr.Zero)
            {
                _ = waveInReset(device);
                if (prepared && waveInUnprepareHeader(device, buffer, headerSize) == 0)
                {
                    prepared = false;
                }

                if (waveInClose(device) == 0)
                {
                    prepared = false;
                }
                else
                {
                    // Nếu driver vẫn giữ thiết bị, không đóng event mà driver có thể còn dùng.
                    ready.SafeWaitHandle.SetHandleAsInvalid();
                }
            }

            // Chỉ giải phóng vùng nhớ sau khi driver trả lại buffer.
            if (buffer != IntPtr.Zero && !prepared)
            {
                Marshal.FreeHGlobal(buffer);
            }
        }
    }

    private static void CheckMicrophone(uint result)
    {
        if (result != 0)
        {
            throw new InvalidOperationException($"Không thu được từ micro mặc định (mã Windows {result}). Kiểm tra micro và quyền truy cập micro của ứng dụng máy tính trong Cài đặt Windows.");
        }
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct WaveFormat
    {
        public ushort FormatTag;
        public ushort Channels;
        public uint SamplesPerSecond;
        public uint BytesPerSecond;
        public ushort BlockAlign;
        public ushort BitsPerSample;
        public ushort ExtraSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveHeader
    {
        public IntPtr Data;
        public uint BufferLength;
        public uint BytesRecorded;
        public nuint User;
        public uint Flags;
        public uint Loops;
        public IntPtr Next;
        public nuint Reserved;
    }

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInOpen(out IntPtr device, uint deviceId, in WaveFormat format, IntPtr callback, nuint instance, uint flags);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInPrepareHeader(IntPtr device, IntPtr header, uint size);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInAddBuffer(IntPtr device, IntPtr header, uint size);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInStart(IntPtr device);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInReset(IntPtr device);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInUnprepareHeader(IntPtr device, IntPtr header, uint size);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint waveInClose(IntPtr device);

    public async Task<VoiceEnvironmentInfo> CheckEnvironmentAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return VoiceEnvironmentInfo.CreateFailure("Không tìm thấy tệp điều khiển voice_cli.py.");
        }

        try
        {
            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--check_env");
            psi.ArgumentList.Add("--json");

            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(25), cancellationToken)
                .ConfigureAwait(false);

            if (result.TimedOut)
            {
                return VoiceEnvironmentInfo.CreateFailure("Kiểm tra môi trường Voice Studio quá thời gian chờ.");
            }

            if (string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                var detail = TrimDetail(result.StandardError);
                return VoiceEnvironmentInfo.CreateFailure(string.IsNullOrWhiteSpace(detail)
                    ? $"Không kiểm tra được môi trường Python (mã thoát {result.ExitCode})."
                    : $"Lỗi kiểm tra môi trường: {detail}");
            }

            return ParseEnvironmentJson(result.StandardOutput);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return VoiceEnvironmentInfo.CreateFailure($"Không thể chạy Python cho Voice Studio: {ex.Message}");
        }
    }

    public async Task<IReadOnlyList<VoiceProfileInfo>> ListProfilesAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return Array.Empty<VoiceProfileInfo>();
        }

        try
        {
            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--list_profiles");
            psi.ArgumentList.Add("--json");

            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(15), cancellationToken)
                .ConfigureAwait(false);

            if (result.TimedOut || result.ExitCode != 0 || string.IsNullOrWhiteSpace(result.StandardOutput))
            {
                return Array.Empty<VoiceProfileInfo>();
            }

            if (!TryParseJsonObject(result.StandardOutput, out var doc, out var root) || doc is null)
            {
                return Array.Empty<VoiceProfileInfo>();
            }

            using var _ = doc;
            var list = new List<VoiceProfileInfo>();
            if (root.TryGetProperty("profiles", out var profilesEl) && profilesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in profilesEl.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }

                    var profile = ParseProfileObject(item);
                    if (!string.IsNullOrWhiteSpace(profile.Id))
                    {
                        list.Add(profile);
                    }
                }
            }

            return list;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return Array.Empty<VoiceProfileInfo>();
        }
    }

    public async Task<(bool Ok, VoiceProfileInfo? Profile, string Message)> SaveProfileAsync(
        string name,
        string refAudioPath,
        string? refText,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(name))
        {
            return (false, null, "Vui lòng nhập tên hồ sơ giọng.");
        }

        if (string.IsNullOrWhiteSpace(refAudioPath) || !File.Exists(refAudioPath))
        {
            return (false, null, "Không tìm thấy tệp âm thanh mẫu.");
        }

        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return (false, null, "Không tìm thấy tệp điều khiển voice_cli.py.");
        }

        try
        {
            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--save_profile");
            psi.ArgumentList.Add("--profile_name");
            psi.ArgumentList.Add(name.Trim());
            psi.ArgumentList.Add("--ref_audio");
            psi.ArgumentList.Add(refAudioPath);
            if (!string.IsNullOrWhiteSpace(refText))
            {
                psi.ArgumentList.Add("--ref_text");
                psi.ArgumentList.Add(refText.Trim());
            }
            psi.ArgumentList.Add("--json");

            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(30), cancellationToken)
                .ConfigureAwait(false);

            if (result.TimedOut)
            {
                return (false, null, "Lưu hồ sơ giọng quá thời gian chờ.");
            }

            if (TryParseJsonObject(result.StandardOutput, out var doc, out var root) && doc is not null)
            {
                using var _ = doc;
                var ok = ReadJsonBool(root, "ok", result.ExitCode == 0);
                var message = ReadJsonString(root, "error");
                if (string.IsNullOrWhiteSpace(message))
                {
                    message = ReadJsonString(root, "message", ok ? "Đã lưu hồ sơ giọng mẫu." : "Không thể lưu hồ sơ giọng mẫu.");
                }

                VoiceProfileInfo? profile = null;
                if (root.TryGetProperty("profile", out var profEl) && profEl.ValueKind == JsonValueKind.Object)
                {
                    profile = ParseProfileObject(profEl);
                }

                return (ok, profile, message);
            }

            var detail = TrimDetail(string.IsNullOrWhiteSpace(result.StandardError) ? result.StandardOutput : result.StandardError);
            return (false, null, string.IsNullOrWhiteSpace(detail) ? "Không thể lưu hồ sơ giọng." : detail);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return (false, null, $"Lỗi khi lưu hồ sơ giọng: {ex.Message}");
        }
    }

    public async Task<(bool Ok, string Message)> DeleteProfileAsync(
        string profileId,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(profileId))
        {
            return (false, "Chưa chọn hồ sơ cần xóa.");
        }

        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return (false, "Không tìm thấy tệp điều khiển voice_cli.py.");
        }

        try
        {
            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--delete_profile");
            psi.ArgumentList.Add("--profile_id");
            psi.ArgumentList.Add(profileId);
            psi.ArgumentList.Add("--json");

            var result = await RunCapturedProcessAsync(psi, TimeSpan.FromSeconds(15), cancellationToken)
                .ConfigureAwait(false);

            if (TryParseJsonObject(result.StandardOutput, out var doc, out var root) && doc is not null)
            {
                using var _ = doc;
                var ok = ReadJsonBool(root, "ok", result.ExitCode == 0);
                var msg = ReadJsonString(root, "error");
                if (string.IsNullOrWhiteSpace(msg))
                {
                    msg = ReadJsonString(root, "message", ok ? "Đã xóa hồ sơ giọng." : "Không xóa được hồ sơ giọng.");
                }
                return (ok, msg);
            }

            return (result.ExitCode == 0, result.ExitCode == 0 ? "Đã xóa hồ sơ giọng." : "Không xóa được hồ sơ giọng.");
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return (false, $"Lỗi khi xóa hồ sơ giọng: {ex.Message}");
        }
    }

    public async Task<(bool Ok, string Message)> InstallEngineAsync(
        string engineId,
        IProgress<(int Percent, string Status)>? progress = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var normalizedEngine = NormalizeEngineId(engineId);
        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return (false, "Không tìm thấy tệp điều khiển voice_cli.py.");
        }

        Process? runningProcess = null;
        try
        {
            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--install_engine");
            psi.ArgumentList.Add(normalizedEngine);
            psi.ArgumentList.Add("--json");

            var (exitCode, stdOut, stdErr) = await RunStreamingProcessAsync(
                psi,
                progress,
                onProcessStarted: p => runningProcess = p,
                cancellationToken).ConfigureAwait(false);

            if (TryParseJsonObject(stdOut, out var doc, out var root) && doc is not null)
            {
                using var _ = doc;
                var ok = ReadJsonBool(root, "ok", exitCode == 0);
                var msg = ReadJsonString(root, "message");
                if (string.IsNullOrWhiteSpace(msg))
                {
                    msg = ReadJsonString(root, "error", ok ? $"Đã cài đặt {normalizedEngine}." : $"Cài đặt {normalizedEngine} thất bại.");
                }
                return (ok, msg);
            }

            var detail = TrimDetail(string.IsNullOrWhiteSpace(stdErr) ? stdOut : stdErr);
            return (exitCode == 0, string.IsNullOrWhiteSpace(detail)
                ? (exitCode == 0 ? $"Đã cài đặt {normalizedEngine}." : $"Cài đặt thất bại (mã thoát {exitCode}).")
                : detail);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch (Exception ex)
        {
            return (false, $"Lỗi khi cài đặt động cơ {normalizedEngine}: {ex.Message}");
        }
    }

    public async Task<VoiceGenerationResult> GenerateVoiceAsync(
        VoiceGenerationRequest request,
        IProgress<(int Percent, string Status)>? progress = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (request is null)
        {
            return VoiceGenerationResult.CreateFailure("Yêu cầu tạo giọng không hợp lệ.");
        }

        if (string.IsNullOrWhiteSpace(request.OutputPath))
        {
            return VoiceGenerationResult.CreateFailure("Chưa chỉ định đường dẫn tệp đầu ra.");
        }

        var cliPath = FindToolScriptPath("voice_cli.py");
        if (string.IsNullOrEmpty(cliPath) || !File.Exists(cliPath))
        {
            return VoiceGenerationResult.CreateFailure("Không tìm thấy tệp điều khiển voice_cli.py.");
        }

        var hasSrt = !string.IsNullOrWhiteSpace(request.SrtFile) && File.Exists(request.SrtFile);
        var hasTextFile = !string.IsNullOrWhiteSpace(request.TextFile) && File.Exists(request.TextFile);
        var hasInlineText = !string.IsNullOrWhiteSpace(request.Text);

        if (!hasSrt && !hasTextFile && !hasInlineText)
        {
            return VoiceGenerationResult.CreateFailure("Vui lòng nhập nội dung văn bản hoặc nạp tệp .txt / .srt.");
        }

        string? tempTextFile = null;
        Process? runningProcess = null;

        try
        {
            var outputDir = Path.GetDirectoryName(request.OutputPath);
            if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }

            var psi = CreatePythonStartInfo(cliPath);
            psi.ArgumentList.Add(cliPath);
            psi.ArgumentList.Add("--generate");
            psi.ArgumentList.Add("--engine");
            psi.ArgumentList.Add(NormalizeEngineId(request.Engine));

            if (hasSrt)
            {
                psi.ArgumentList.Add("--srt_file");
                psi.ArgumentList.Add(request.SrtFile!);
            }
            else if (hasTextFile)
            {
                psi.ArgumentList.Add("--text_file");
                psi.ArgumentList.Add(request.TextFile!);
            }
            else
            {
                var rawText = request.Text!;
                if (rawText.Length > 400 || rawText.Contains('\n') || rawText.Contains('\r'))
                {
                    tempTextFile = Path.Combine(Path.GetTempPath(), $"luna_voice_{Guid.NewGuid():N}.txt");
                    await File.WriteAllTextAsync(tempTextFile, rawText, new UTF8Encoding(false), cancellationToken)
                        .ConfigureAwait(false);
                    psi.ArgumentList.Add("--text_file");
                    psi.ArgumentList.Add(tempTextFile);
                }
                else
                {
                    psi.ArgumentList.Add("--text");
                    psi.ArgumentList.Add(rawText);
                }
            }

            if (!string.IsNullOrWhiteSpace(request.Voice))
            {
                psi.ArgumentList.Add("--voice");
                psi.ArgumentList.Add(request.Voice.Trim());
            }

            var safeSpeed = double.IsFinite(request.Speed) ? Math.Clamp(request.Speed, 0.5, 2.0) : 1.0;
            psi.ArgumentList.Add("--speed");
            psi.ArgumentList.Add(safeSpeed.ToString("0.00", CultureInfo.InvariantCulture));

            var safePitch = Math.Clamp(request.PitchHz, -20, 20);
            psi.ArgumentList.Add("--pitch");
            psi.ArgumentList.Add(safePitch.ToString(CultureInfo.InvariantCulture));

            if (!string.IsNullOrWhiteSpace(request.VoiceDesign))
            {
                psi.ArgumentList.Add("--voice_design");
                psi.ArgumentList.Add(request.VoiceDesign.Trim());
            }

            if (!string.IsNullOrWhiteSpace(request.RefAudioPath) && File.Exists(request.RefAudioPath))
            {
                psi.ArgumentList.Add("--ref_audio");
                psi.ArgumentList.Add(request.RefAudioPath);
            }

            if (!string.IsNullOrWhiteSpace(request.RefText))
            {
                psi.ArgumentList.Add("--ref_text");
                psi.ArgumentList.Add(request.RefText.Trim());
            }

            if (!string.IsNullOrWhiteSpace(request.VideoPath) && File.Exists(request.VideoPath))
            {
                psi.ArgumentList.Add("--video");
                psi.ArgumentList.Add(request.VideoPath);
                psi.ArgumentList.Add("--mix_mode");
                psi.ArgumentList.Add(string.Equals(request.MixMode, "duck", StringComparison.OrdinalIgnoreCase) ? "duck" : "replace");
                var safeVol = double.IsFinite(request.OrigVolume) ? Math.Clamp(request.OrigVolume, 0.0, 1.0) : 0.2;
                psi.ArgumentList.Add("--orig_volume");
                psi.ArgumentList.Add(safeVol.ToString("0.00", CultureInfo.InvariantCulture));
            }

            psi.ArgumentList.Add("--output");
            psi.ArgumentList.Add(request.OutputPath);
            psi.ArgumentList.Add("--json");

            var (exitCode, stdOut, stdErr) = await RunStreamingProcessAsync(
                psi,
                progress,
                onProcessStarted: p => runningProcess = p,
                cancellationToken).ConfigureAwait(false);

            if (TryParseJsonObject(stdOut, out var doc, out var root) && doc is not null)
            {
                using var _ = doc;
                var ok = ReadJsonBool(root, "ok", exitCode == 0);
                if (!ok)
                {
                    var err = ReadJsonString(root, "error");
                    if (string.IsNullOrWhiteSpace(err))
                    {
                        err = TrimDetail(stdErr);
                    }
                    return VoiceGenerationResult.CreateFailure(string.IsNullOrWhiteSpace(err)
                        ? "Quá trình tạo giọng nói thất bại."
                        : err);
                }

                var outPath = ReadJsonString(root, "output_path", request.OutputPath);
                if (string.IsNullOrWhiteSpace(outPath) || !File.Exists(outPath))
                {
                    return VoiceGenerationResult.CreateFailure("Tiến trình báo hoàn tất nhưng không tìm thấy tệp đầu ra.");
                }

                return new VoiceGenerationResult
                {
                    Ok = true,
                    OutputPath = outPath,
                    Engine = ReadJsonString(root, "engine", NormalizeEngineId(request.Engine)),
                    DurationSeconds = ReadJsonDouble(root, "duration_seconds", 0.0),
                    IsVideo = ReadJsonBool(root, "is_video", !string.IsNullOrWhiteSpace(request.VideoPath)),
                    SummaryText = ReadJsonString(root, "summary_text", $"Hoàn tất: {Path.GetFileName(outPath)}")
                };
            }

            var detail = TrimDetail(string.IsNullOrWhiteSpace(stdErr) ? stdOut : stdErr);
            return VoiceGenerationResult.CreateFailure(string.IsNullOrWhiteSpace(detail)
                ? $"Tiến trình kết thúc với mã lỗi {exitCode}."
                : detail);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKillProcessTree(runningProcess);
            throw;
        }
        catch (Exception ex)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                TryKillProcessTree(runningProcess);
                throw new OperationCanceledException(cancellationToken);
            }

            return VoiceGenerationResult.CreateFailure($"Không thể chạy Voice Studio: {ex.Message}");
        }
        finally
        {
            TryDeleteFile(tempTextFile);
        }
    }

    private static string NormalizeEngineId(string? engineId)
    {
        return (engineId ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "omnivoice" => "omnivoice",
            "edge" or "edge-tts" or "edgetts" => "edge",
            _ => "piper"
        };
    }

    private static ProcessStartInfo CreatePythonStartInfo(string scriptPath)
    {
        var psi = new ProcessStartInfo
        {
            FileName = "python",
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? string.Empty
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        return psi;
    }

    private static async Task<(int ExitCode, string StandardOutput, string StandardError)> RunStreamingProcessAsync(
        ProcessStartInfo psi,
        IProgress<(int Percent, string Status)>? progress,
        Action<Process> onProcessStarted,
        CancellationToken cancellationToken)
    {
        using var process = new Process { StartInfo = psi };
        onProcessStarted(process);

        var stdoutBuilder = new StringBuilder();
        var stderrLines = new ConcurrentQueue<string>();
        var stdoutClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var stderrClosed = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        process.OutputDataReceived += (_, e) =>
        {
            if (e.Data is null)
            {
                stdoutClosed.TrySetResult(true);
            }
            else if (!cancellationToken.IsCancellationRequested)
            {
                lock (stdoutBuilder)
                {
                    stdoutBuilder.AppendLine(e.Data);
                }
            }
        };

        process.ErrorDataReceived += (s, e) =>
        {
            if (e.Data is null)
            {
                stderrClosed.TrySetResult(true);
                return;
            }

            if (cancellationToken.IsCancellationRequested || string.IsNullOrWhiteSpace(e.Data))
            {
                return;
            }

            var line = e.Data;
            if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
            {
                var parts = line.Split('|', 3);
                if (parts.Length == 3 && int.TryParse(parts[1], out var pct))
                {
                    progress?.Report((Math.Clamp(pct, 0, 99), parts[2].Trim()));
                }
                return;
            }

            stderrLines.Enqueue(line);
            while (stderrLines.Count > 12)
            {
                stderrLines.TryDequeue(out _);
            }
        };

        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();

        using (cancellationToken.Register(() => TryKillProcessTree(process)))
        {
            await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
        }

        cancellationToken.ThrowIfCancellationRequested();
        await Task.WhenAll(stdoutClosed.Task, stderrClosed.Task).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        string capturedStdout;
        lock (stdoutBuilder)
        {
            capturedStdout = stdoutBuilder.ToString();
        }

        return (process.ExitCode, capturedStdout, string.Join(" | ", stderrLines));
    }

    private static async Task<(int ExitCode, string StandardOutput, string StandardError, bool TimedOut)>
        RunCapturedProcessAsync(ProcessStartInfo startInfo, TimeSpan timeout, CancellationToken cancellationToken)
    {
        using var process = new Process { StartInfo = startInfo };
        process.Start();

        var standardOutputTask = process.StandardOutput.ReadToEndAsync();
        var standardErrorTask = process.StandardError.ReadToEndAsync();
        using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutSource.CancelAfter(timeout);

        var timedOut = false;
        try
        {
            await process.WaitForExitAsync(timeoutSource.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (timeoutSource.IsCancellationRequested)
        {
            timedOut = !cancellationToken.IsCancellationRequested;
            TryKillProcessTree(process);
            try
            {
                await process.WaitForExitAsync().ConfigureAwait(false);
            }
            catch
            {
            }

            if (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
        }

        var standardOutput = await standardOutputTask.ConfigureAwait(false);
        var standardError = await standardErrorTask.ConfigureAwait(false);
        return (timedOut ? -1 : process.ExitCode, standardOutput, standardError, timedOut);
    }

    private static VoiceEnvironmentInfo ParseEnvironmentJson(string rawOutput)
    {
        try
        {
            if (!TryParseJsonObject(rawOutput, out var doc, out var root) || doc is null)
            {
                return VoiceEnvironmentInfo.CreateFailure("Không đọc được JSON kiểm tra môi trường.");
            }

            using var _ = doc;

            var engines = new Dictionary<string, VoiceEngineStatus>(StringComparer.OrdinalIgnoreCase);
            if (root.TryGetProperty("engines", out var enginesEl) && enginesEl.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in enginesEl.EnumerateObject())
                {
                    if (prop.Value.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }

                    engines[prop.Name] = new VoiceEngineStatus
                    {
                        EngineId = prop.Name,
                        Available = ReadJsonBool(prop.Value, "available"),
                        Label = ReadJsonString(prop.Value, "label", prop.Name),
                        InstallHint = ReadJsonString(prop.Value, "install_hint")
                    };
                }
            }

            foreach (var required in new[] { "piper", "omnivoice", "edge" })
            {
                if (!engines.ContainsKey(required))
                {
                    engines[required] = new VoiceEngineStatus
                    {
                        EngineId = required,
                        Available = false,
                        Label = "Chưa cài đặt"
                    };
                }
            }

            var rec = ReadJsonString(root, "recommended_engine", "piper").Trim().ToLowerInvariant();
            if (rec is not ("piper" or "omnivoice" or "edge"))
            {
                rec = "piper";
            }

            return new VoiceEnvironmentInfo
            {
                HardwareTier = Math.Clamp(ReadJsonInt(root, "hardware_tier", 0), 0, 4),
                HardwareSummary = ReadJsonString(root, "hardware_summary", "Môi trường cục bộ"),
                UseCuda = ReadJsonBool(root, "use_cuda"),
                VramGb = ReadJsonDouble(root, "vram_gb"),
                FfmpegAvailable = ReadJsonBool(root, "ffmpeg_available"),
                Engines = engines,
                RecommendedEngine = rec,
                ProfilesDir = ReadJsonString(root, "profiles_dir"),
                ModelsDir = ReadJsonString(root, "models_dir"),
                Success = true
            };
        }
        catch (Exception ex)
        {
            return VoiceEnvironmentInfo.CreateFailure($"Lỗi đọc thông tin môi trường: {ex.Message}");
        }
    }

    private static VoiceProfileInfo ParseProfileObject(JsonElement obj) => new()
    {
        Id = ReadJsonString(obj, "id"),
        Name = ReadJsonString(obj, "name"),
        AudioPath = ReadJsonString(obj, "audio_path"),
        RefText = ReadJsonString(obj, "ref_text"),
        Language = ReadJsonString(obj, "language", "vi"),
        CreatedAt = ReadJsonString(obj, "created_at")
    };

    private static bool TryParseJsonObject(string rawOutput, out JsonDocument? document, out JsonElement root)
    {
        document = null;
        root = default;

        if (string.IsNullOrWhiteSpace(rawOutput))
        {
            return false;
        }

        var trimmed = rawOutput.Trim();
        var startIdx = trimmed.IndexOf('{');
        var endIdx = trimmed.LastIndexOf('}');
        if (startIdx < 0 || endIdx <= startIdx)
        {
            return false;
        }

        var jsonSlice = trimmed.Substring(startIdx, endIdx - startIdx + 1);
        var parsed = JsonDocument.Parse(jsonSlice);
        if (parsed.RootElement.ValueKind != JsonValueKind.Object)
        {
            parsed.Dispose();
            return false;
        }

        document = parsed;
        root = parsed.RootElement;
        return true;
    }

    private static int ReadJsonInt(JsonElement obj, string prop, int fallback = 0)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out var v)) return v;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var d) && double.IsFinite(d)) return (int)Math.Round(d);
        return fallback;
    }

    private static double ReadJsonDouble(JsonElement obj, string prop, double fallback = 0.0)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var d) && double.IsFinite(d)
            ? d
            : fallback;
    }

    private static string ReadJsonString(JsonElement obj, string prop, string fallback = "")
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind == JsonValueKind.String ? (el.GetString() ?? fallback) : fallback;
    }

    private static bool ReadJsonBool(JsonElement obj, string prop, bool fallback = false)
    {
        if (!obj.TryGetProperty(prop, out var el)) return fallback;
        return el.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => fallback
        };
    }

    private static string TrimDetail(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return string.Empty;
        }

        var trimmed = text.Trim();
        return trimmed.Length > 360 ? trimmed[^360..] : trimmed;
    }

    private static string FindToolScriptPath(string scriptFileName)
    {
        var baseDir = AppDomain.CurrentDomain.BaseDirectory;
        var candidates = new List<string>
        {
            Path.Combine(baseDir, "tools", "voice_studio", scriptFileName),
            Path.Combine(baseDir, "..", "..", "..", "..", "tools", "voice_studio", scriptFileName),
            Path.Combine(Directory.GetCurrentDirectory(), "tools", "voice_studio", scriptFileName)
        };

        try
        {
            var current = new DirectoryInfo(baseDir);
            for (int depth = 0; depth < 6 && current.Parent != null; depth++)
            {
                current = current.Parent;
                candidates.Add(Path.Combine(current.FullName, "tools", "voice_studio", scriptFileName));
            }
        }
        catch
        {
        }

        foreach (var candidate in candidates)
        {
            try
            {
                if (File.Exists(candidate))
                {
                    return Path.GetFullPath(candidate);
                }
            }
            catch
            {
            }
        }

        return candidates[0];
    }

    private static void TryKillProcessTree(Process? process)
    {
        if (process is null)
        {
            return;
        }

        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch
        {
        }
    }

    private static void TryDeleteFile(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }

        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch
        {
        }
    }
}
