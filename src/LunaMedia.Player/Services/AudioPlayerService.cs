using System.IO;
using System.Windows;
using System.Windows.Threading;
using LibVLCSharp.Shared;
using LunaMedia.Player.Models;

namespace LunaMedia.Player.Services;

/// <summary>
/// Các cấu hình Preset cài sẵn cho Equalizer 10 dải tần.
/// </summary>
public enum EqualizerPreset
{
    Flat,
    BassBoost,
    Vocal,
    Acoustic,
    Anime,
    Rock,
    Classical,
    Custom
}

/// <summary>
/// Sự kiện thay đổi trạng thái phát nhạc (Playing, Paused, Stopped, Error, v.v.).
/// </summary>
public sealed class PlaybackStateChangedEventArgs : EventArgs
{
    public PlaybackStateChangedEventArgs(VLCState state, bool isPlaying, bool isPaused)
    {
        State = state;
        IsPlaying = isPlaying;
        IsPaused = isPaused;
    }

    public VLCState State { get; }
    public bool IsPlaying { get; }
    public bool IsPaused { get; }
}

/// <summary>
/// Dữ liệu chi tiết về vị trí phát nhạc (thời gian hiện tại, tổng thời lượng, tỉ lệ phần trăm).
/// </summary>
public sealed class PositionChangedEventArgs : EventArgs
{
    public PositionChangedEventArgs(TimeSpan position, TimeSpan duration, double percent)
    {
        Position = position;
        Duration = duration;
        Percent = percent;
    }

    public TimeSpan Position { get; }
    public TimeSpan Duration { get; }
    public double Percent { get; }
}

/// <summary>
/// Dịch vụ phát âm thanh chuyên nghiệp bao bọc LibVLCSharp (VLC Media Player engine).
/// Hỗ trợ đầy đủ tất cả định dạng âm thanh hiện đại: MP3, WAV, WMA, M4A, AAC, FLAC, OGG, OPUS, ALAC, AIFF, APE, WV, DSF, DFF, MID, MIDI,...
/// Tích hợp Bộ cân bằng âm thanh 10 dải tần (LibVLC Equalizer) cùng nhiều preset chuyên nghiệp.
/// Đảm bảo điều phối an toàn đa luồng về UI Dispatcher và xử lý giải phóng tài nguyên unmanaged an toàn.
/// </summary>
public sealed class AudioPlayerService : IDisposable
{
    private static bool _coreInitialized;
    private static readonly object _initLock = new();
    private static readonly Lazy<AudioPlayerService> _lazyInstance = new(() => new AudioPlayerService());

    public static AudioPlayerService Instance => _lazyInstance.Value;

    public static readonly IReadOnlyList<string> SupportedExtensions = new[]
    {
        // Phổ biến & nén có tổn hao
        ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".mpc", ".spx", ".mp4",
        // Lossless chuẩn studio
        ".flac", ".alac", ".wav", ".aiff", ".aif", ".ape", ".wv", ".tta",
        // Audiophile cao cấp & DSD
        ".dsf", ".dff",
        // Nhạc cụ kỹ thuật số MIDI
        ".mid", ".midi", ".kar",
        // Container & âm thanh vòm
        ".mka", ".ac3", ".dts", ".weba"
    };

    public static readonly HashSet<string> SupportedExtensionsSet =
        new(SupportedExtensions, StringComparer.OrdinalIgnoreCase);

    public static string SupportedDialogFilter =>
        "Tất cả định dạng âm thanh (*.mp3;*.flac;*.wav;*.m4a;*.mp4;...)|*.mp3;*.wav;*.flac;*.m4a;*.mp4;*.aac;*.ogg;*.opus;*.ape;*.wv;*.dsf;*.dff;*.mid;*.midi;*.wma;*.alac;*.aiff;*.aif;*.mka;*.ac3;*.dts;*.mpc;*.spx;*.tta;*.weba|" +
        "Âm thanh chất lượng cao Lossless (*.flac;*.wav;*.ape;*.wv;*.dsf;*.dff)|*.flac;*.wav;*.alac;*.ape;*.wv;*.dsf;*.dff;*.aiff;*.aif|" +
        "Tệp nhạc cụ MIDI (*.mid;*.midi)|*.mid;*.midi;*.kar|" +
        "Tất cả tệp (*.*)|*.*";

    /// <summary>
    /// Danh sách 10 tần số trung tâm chuẩn của Equalizer LibVLC (Hz).
    /// </summary>
    public static readonly float[] BandFrequencies =
    {
        60.0f, 170.0f, 310.0f, 600.0f, 1000.0f, 3000.0f, 6000.0f, 12000.0f, 14000.0f, 16000.0f
    };

    private readonly Dispatcher? _dispatcher;
    private readonly LibVLC _libVLC;
    private readonly MediaPlayer _mediaPlayer;

    private Media? _currentMedia;
    private Track? _currentTrack;
    private string? _currentStreamPrimaryUrl;
    private string? _currentStreamAudioSlaveUrl;
    private TimeSpan _currentDuration = TimeSpan.Zero;
    private TimeSpan _currentPosition = TimeSpan.Zero;
    private bool _isDisposed;

    // Quản lý Equalizer
    private Equalizer? _equalizer;
    private bool _isEqualizerEnabled;
    private EqualizerPreset _currentPreset = EqualizerPreset.Flat;
    private float _preamp;
    private readonly float[] _bandAmps = new float[10];

    public AudioPlayerService()
    {
        EnsureCoreInitialized();

        _dispatcher = Application.Current?.Dispatcher ?? Dispatcher.CurrentDispatcher;

        // Cho phép LibVLC giải mã cả video trong MP4; VideoView sẽ hiển thị hình ảnh.
        _libVLC = new LibVLC("--network-caching=1000");
        _mediaPlayer = new MediaPlayer(_libVLC);

        // Khởi tạo Equalizer mặc định
        InitializeEqualizer();

        RegisterPlayerEvents();
    }

    public LibVLC LibVLC => _libVLC;
    public MediaPlayer MediaPlayer => _mediaPlayer;

    public Track? CurrentTrack => _currentTrack;
    public VLCState State => _mediaPlayer.State;
    public bool IsPlaying => _mediaPlayer.IsPlaying;
    public bool IsPaused => _mediaPlayer.State == VLCState.Paused;
    public bool IsStopped => _mediaPlayer.State == VLCState.Stopped || _mediaPlayer.State == VLCState.Ended || _mediaPlayer.State == VLCState.NothingSpecial;

    public TimeSpan Duration => _currentDuration;
    public TimeSpan Position => _currentPosition;

    public double PositionPercent
    {
        get => _mediaPlayer.Position >= 0.0f ? _mediaPlayer.Position : 0.0;
        set => SeekPercent(value);
    }

    public int Volume
    {
        get => _mediaPlayer.Volume;
        set => SetVolume(value);
    }

    public bool IsMuted
    {
        get => _mediaPlayer.Mute;
        set => _mediaPlayer.Mute = value;
    }

    // Thuộc tính Equalizer
    public bool IsEqualizerEnabled
    {
        get => _isEqualizerEnabled;
        set => SetEqualizerEnabled(value);
    }

    public EqualizerPreset CurrentPreset => _currentPreset;

    public float Preamp
    {
        get => _preamp;
        set => SetPreamp(value);
    }

    public IReadOnlyList<float> BandAmps => _bandAmps;

    public event EventHandler<PlaybackStateChangedEventArgs>? StateChanged;
    public event EventHandler<PositionChangedEventArgs>? PositionChanged;
    public event EventHandler<TimeSpan>? DurationChanged;
    public event EventHandler<Track?>? CurrentTrackChanged;
    public event EventHandler? MediaEnded;
    public event EventHandler<string>? ErrorOccurred;
    public event EventHandler<int>? VolumeChanged;
    public event EventHandler? EqualizerChanged;

    /// <summary>
    /// Kiểm tra định dạng đuôi tệp có được hỗ trợ hay không.
    /// </summary>
    public static bool IsSupported(string pathOrExtension)
    {
        if (string.IsNullOrWhiteSpace(pathOrExtension))
        {
            return false;
        }

        var ext = Path.GetExtension(pathOrExtension);
        if (string.IsNullOrEmpty(ext))
        {
            ext = pathOrExtension.StartsWith('.') ? pathOrExtension : "." + pathOrExtension;
        }

        return SupportedExtensionsSet.Contains(ext);
    }

    /// <summary>
    /// Đảm bảo LibVLC native libraries được khởi tạo an toàn.
    /// </summary>
    public static void EnsureCoreInitialized()
    {
        if (_coreInitialized)
        {
            return;
        }

        lock (_initLock)
        {
            if (_coreInitialized)
            {
                return;
            }

            try
            {
                var baseDir = AppDomain.CurrentDomain.BaseDirectory;
                var arch = Environment.Is64BitProcess ? "win-x64" : "win-x86";
                var vlcPath = Path.Combine(baseDir, "libvlc", arch);
                if (Directory.Exists(vlcPath))
                {
                    Core.Initialize(vlcPath);
                }
                else
                {
                    Core.Initialize();
                }
            }
            catch
            {
                Core.Initialize();
            }

            _coreInitialized = true;
        }
    }

    #region Equalizer Management

    private void InitializeEqualizer()
    {
        try
        {
            _equalizer = new Equalizer();
            _preamp = 0.0f;
            for (uint i = 0; i < 10; i++)
            {
                _bandAmps[i] = 0.0f;
            }
        }
        catch
        {
        }
    }

    /// <summary>
    /// Bật hoặc tắt hiệu ứng Bộ cân bằng âm thanh.
    /// </summary>
    public void SetEqualizerEnabled(bool enabled)
    {
        _isEqualizerEnabled = enabled;

        try
        {
            if (enabled)
            {
                if (_equalizer == null)
                {
                    InitializeEqualizer();
                }

                ApplyStateToEqualizer();
                if (_equalizer != null)
                {
                    _mediaPlayer.SetEqualizer(_equalizer);
                }
            }
            else
            {
                _mediaPlayer.SetEqualizer(null!);
            }

            RaiseOnUi(() => EqualizerChanged?.Invoke(this, EventArgs.Empty));
        }
        catch
        {
        }
    }

    /// <summary>
    /// Điều chỉnh tiền khuếch đại (Preamp) từ -20.0 dB đến +20.0 dB.
    /// </summary>
    public void SetPreamp(float preampDb)
    {
        _preamp = Math.Clamp(preampDb, -20.0f, 20.0f);

        if (_equalizer != null)
        {
            _equalizer.SetPreamp(_preamp);
            if (_isEqualizerEnabled)
            {
                _mediaPlayer.SetEqualizer(_equalizer);
            }
        }

        RaiseOnUi(() => EqualizerChanged?.Invoke(this, EventArgs.Empty));
    }

    /// <summary>
    /// Điều chỉnh độ khuếch đại (dB) cho một dải tần từ 0 đến 9.
    /// </summary>
    public void SetBandAmp(uint bandIndex, float ampDb)
    {
        if (bandIndex >= 10)
        {
            return;
        }

        _bandAmps[bandIndex] = Math.Clamp(ampDb, -20.0f, 20.0f);
        _currentPreset = EqualizerPreset.Custom;

        if (_equalizer != null)
        {
            _equalizer.SetAmp(_bandAmps[bandIndex], bandIndex);
            if (_isEqualizerEnabled)
            {
                _mediaPlayer.SetEqualizer(_equalizer);
            }
        }

        RaiseOnUi(() => EqualizerChanged?.Invoke(this, EventArgs.Empty));
    }

    /// <summary>
    /// Áp dụng cấu hình EQ Preset cài sẵn (Flat, BassBoost, Vocal, Acoustic, Anime, Rock, Classical).
    /// </summary>
    public void ApplyPreset(EqualizerPreset preset)
    {
        _currentPreset = preset;

        float[] gains = preset switch
        {
            EqualizerPreset.BassBoost => new[] { 7.5f, 6.0f, 4.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
            EqualizerPreset.Vocal => new[] { -2.0f, -1.0f, 1.0f, 3.5f, 4.5f, 3.5f, 1.5f, 0.0f, -1.0f, -2.0f },
            EqualizerPreset.Acoustic => new[] { 3.5f, 2.5f, 1.5f, 0.5f, 1.0f, 2.0f, 3.0f, 3.5f, 3.0f, 2.0f },
            EqualizerPreset.Anime => new[] { 2.5f, 1.5f, 0.0f, 1.0f, 2.5f, 3.0f, 3.5f, 4.5f, 4.0f, 3.5f },
            EqualizerPreset.Rock => new[] { 5.0f, 3.5f, 2.0f, 0.0f, -1.0f, 1.5f, 3.5f, 4.5f, 5.0f, 4.5f },
            EqualizerPreset.Classical => new[] { 4.5f, 3.5f, 2.5f, 1.0f, -0.5f, -0.5f, 1.0f, 2.5f, 3.5f, 4.0f },
            _ => new float[10] // Flat
        };

        for (uint i = 0; i < 10 && i < gains.Length; i++)
        {
            _bandAmps[i] = gains[i];
        }

        if (_equalizer != null)
        {
            ApplyStateToEqualizer();
            if (_isEqualizerEnabled)
            {
                _mediaPlayer.SetEqualizer(_equalizer);
            }
        }

        RaiseOnUi(() => EqualizerChanged?.Invoke(this, EventArgs.Empty));
    }

    private void ApplyStateToEqualizer()
    {
        if (_equalizer == null)
        {
            return;
        }

        _equalizer.SetPreamp(_preamp);
        for (uint i = 0; i < 10; i++)
        {
            _equalizer.SetAmp(_bandAmps[i], i);
        }
    }

    #endregion

    /// <summary>
    /// Phát bài hát Track chỉ định (hỗ trợ cả tệp cục bộ và luồng trực tuyến).
    /// </summary>
    public bool Play(Track track)
    {
        if (track == null)
        {
            return false;
        }

        if (track.IsStream)
        {
            var primaryUrl = ReferenceEquals(_currentTrack, track) && !string.IsNullOrWhiteSpace(_currentStreamPrimaryUrl)
                ? _currentStreamPrimaryUrl
                : track.FilePath;
            var slaveUrl = !string.IsNullOrWhiteSpace(track.StreamAudioUrl)
                ? track.StreamAudioUrl
                : (ReferenceEquals(_currentTrack, track) ? _currentStreamAudioSlaveUrl : null);

            return PlayStream(track, primaryUrl, slaveUrl);
        }

        if (!File.Exists(track.FilePath))
        {
            RaiseOnUi(() => ErrorOccurred?.Invoke(this, $"Tệp không còn tồn tại: {track.FilePath}"));
            return false;
        }

        _currentTrack = track;
        _currentStreamPrimaryUrl = null;
        _currentStreamAudioSlaveUrl = null;
        _currentDuration = track.Duration;
        _currentPosition = TimeSpan.Zero;

        RaiseOnUi(() =>
        {
            CurrentTrackChanged?.Invoke(this, _currentTrack);
            DurationChanged?.Invoke(this, _currentDuration);
        });

        return PlayFile(track.FilePath);
    }

    /// <summary>
    /// Phát luồng trực tuyến HTTPS qua LibVLC, hỗ trợ ghép luồng âm thanh phụ (:input-slave) cho video DASH 1080p/4K.
    /// </summary>
    public bool PlayStream(Track track, string primaryUrl, string? audioSlaveUrl = null)
    {
        if (track == null)
        {
            return false;
        }

        if (!TryValidateHttpsStreamUri(primaryUrl, out var primaryUri))
        {
            RaiseOnUi(() => ErrorOccurred?.Invoke(this, "Địa chỉ luồng phát không hợp lệ (chỉ hỗ trợ liên kết HTTPS an toàn)."));
            return false;
        }

        Uri? audioSlaveUri = null;
        if (!string.IsNullOrWhiteSpace(audioSlaveUrl))
        {
            if (!TryValidateHttpsStreamUri(audioSlaveUrl, out audioSlaveUri))
            {
                RaiseOnUi(() => ErrorOccurred?.Invoke(this, "Địa chỉ luồng âm thanh phụ không hợp lệ (chỉ hỗ trợ liên kết HTTPS an toàn)."));
                return false;
            }
        }

        _currentTrack = track;
        _currentStreamPrimaryUrl = primaryUri!.AbsoluteUri;
        _currentStreamAudioSlaveUrl = audioSlaveUri?.AbsoluteUri;
        _currentDuration = track.Duration;
        _currentPosition = TimeSpan.Zero;

        RaiseOnUi(() =>
        {
            CurrentTrackChanged?.Invoke(this, _currentTrack);
            DurationChanged?.Invoke(this, _currentDuration);
        });

        try
        {
            _currentMedia?.Dispose();
            _currentMedia = new Media(_libVLC, primaryUri);
            _currentMedia.AddOption(":network-caching=1500");

            if (audioSlaveUri != null)
            {
                _currentMedia.AddOption($":input-slave={audioSlaveUri.AbsoluteUri}");
            }

            return _mediaPlayer.Play(_currentMedia);
        }
        catch (Exception ex)
        {
            RaiseOnUi(() => ErrorOccurred?.Invoke(this, $"Không thể phát luồng trực tuyến: {ex.Message}"));
            return false;
        }
    }

    /// <summary>
    /// Mở và phát tệp âm thanh từ đường dẫn đĩa cứng.
    /// </summary>
    public bool PlayFile(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
        {
            RaiseOnUi(() => ErrorOccurred?.Invoke(this, $"Tệp không tìm thấy: {filePath}"));
            return false;
        }

        try
        {
            _currentStreamPrimaryUrl = null;
            _currentStreamAudioSlaveUrl = null;
            _currentMedia?.Dispose();
            _currentMedia = new Media(_libVLC, filePath, FromType.FromPath);
            return _mediaPlayer.Play(_currentMedia);
        }
        catch (Exception ex)
        {
            RaiseOnUi(() => ErrorOccurred?.Invoke(this, $"Không thể phát tệp âm thanh: {ex.Message}"));
            return false;
        }
    }

    /// <summary>
    /// Tiếp tục phát lại nếu đang tạm dừng, hoặc phát bài hát/luồng hiện tại.
    /// </summary>
    public bool Play()
    {
        if (_mediaPlayer.State == VLCState.Paused)
        {
            return _mediaPlayer.Play();
        }

        if (_currentTrack != null)
        {
            if (_currentTrack.IsStream && !string.IsNullOrWhiteSpace(_currentStreamPrimaryUrl))
            {
                return PlayStream(_currentTrack, _currentStreamPrimaryUrl, _currentStreamAudioSlaveUrl);
            }

            return Play(_currentTrack);
        }

        return false;
    }

    private static bool TryValidateHttpsStreamUri(string? url, out Uri? uri)
    {
        uri = null;
        if (string.IsNullOrWhiteSpace(url))
        {
            return false;
        }

        foreach (var ch in url)
        {
            if (char.IsControl(ch))
            {
                return false;
            }
        }

        if (!Uri.TryCreate(url.Trim(), UriKind.Absolute, out var parsed))
        {
            return false;
        }

        if (!string.Equals(parsed.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        if (string.IsNullOrWhiteSpace(parsed.Host))
        {
            return false;
        }

        uri = parsed;
        return true;
    }

    /// <summary>
    /// Tạm dừng phát nhạc.
    /// </summary>
    public void Pause()
    {
        if (_mediaPlayer.IsPlaying)
        {
            _mediaPlayer.Pause();
        }
    }

    /// <summary>
    /// Chuyển đổi giữa Phát và Tạm dừng (Toggle).
    /// </summary>
    public void TogglePlayPause()
    {
        if (_mediaPlayer.IsPlaying)
        {
            Pause();
        }
        else
        {
            Play();
        }
    }

    /// <summary>
    /// Dừng hẳn phát nhạc và đưa vị trí về 0.
    /// </summary>
    public void Stop()
    {
        try
        {
            _mediaPlayer.Stop();
            _currentPosition = TimeSpan.Zero;
            RaiseOnUi(() =>
            {
                PositionChanged?.Invoke(this, new PositionChangedEventArgs(TimeSpan.Zero, _currentDuration, 0.0));
                StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Stopped, false, false));
            });
        }
        catch
        {
        }
    }

    /// <summary>
    /// Tua đến vị trí thời gian TimeSpan chỉ định.
    /// </summary>
    public void Seek(TimeSpan position)
    {
        if (_isDisposed)
        {
            return;
        }

        var ms = (long)position.TotalMilliseconds;
        if (ms < 0)
        {
            ms = 0;
        }

        _mediaPlayer.Time = ms;
    }

    /// <summary>
    /// Tua theo tỉ lệ phần trăm từ 0.0 đến 1.0.
    /// </summary>
    public void SeekPercent(double percent)
    {
        if (_isDisposed)
        {
            return;
        }

        var clamped = (float)Math.Clamp(percent, 0.0, 1.0);
        _mediaPlayer.Position = clamped;
    }

    /// <summary>
    /// Đặt âm lượng từ 0 đến 100.
    /// </summary>
    public void SetVolume(int volume)
    {
        var clamped = Math.Clamp(volume, 0, 100);
        _mediaPlayer.Volume = clamped;
        RaiseOnUi(() => VolumeChanged?.Invoke(this, clamped));
    }

    private void RegisterPlayerEvents()
    {
        _mediaPlayer.Playing += (s, e) =>
        {
            RaiseOnUi(() => StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Playing, true, false)));
        };

        _mediaPlayer.Paused += (s, e) =>
        {
            RaiseOnUi(() => StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Paused, false, true)));
        };

        _mediaPlayer.Stopped += (s, e) =>
        {
            RaiseOnUi(() => StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Stopped, false, false)));
        };

        _mediaPlayer.EndReached += (s, e) =>
        {
            // LibVLC khuyến cáo không gọi hàm điều khiển trực tiếp trên thread callback của LibVLC
            RaiseOnUi(() =>
            {
                StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Ended, false, false));
                MediaEnded?.Invoke(this, EventArgs.Empty);
            });
        };

        _mediaPlayer.EncounteredError += (s, e) =>
        {
            var errorMessage = _currentTrack?.IsStream == true
                ? "Không thể phát luồng trực tuyến (liên kết có thể đã hết hạn hoặc mất kết nối mạng). Hãy thử nạp lại video."
                : "LibVLC gặp sự cố khi giải mã tệp âm thanh này.";
            RaiseOnUi(() =>
            {
                StateChanged?.Invoke(this, new PlaybackStateChangedEventArgs(VLCState.Error, false, false));
                ErrorOccurred?.Invoke(this, errorMessage);
            });
        };

        _mediaPlayer.LengthChanged += (s, e) =>
        {
            if (e.Length > 0)
            {
                _currentDuration = TimeSpan.FromMilliseconds(e.Length);
                if (_currentTrack != null && _currentTrack.Duration == TimeSpan.Zero)
                {
                    _currentTrack.Duration = _currentDuration;
                }

                RaiseOnUi(() => DurationChanged?.Invoke(this, _currentDuration));
            }
        };

        _mediaPlayer.TimeChanged += (s, e) =>
        {
            if (e.Time >= 0)
            {
                _currentPosition = TimeSpan.FromMilliseconds(e.Time);
                var percent = _currentDuration > TimeSpan.Zero
                    ? Math.Clamp(_currentPosition.TotalSeconds / _currentDuration.TotalSeconds, 0.0, 1.0)
                    : 0.0;

                RaiseOnUi(() => PositionChanged?.Invoke(this, new PositionChangedEventArgs(_currentPosition, _currentDuration, percent)));
            }
        };

        _mediaPlayer.VolumeChanged += (s, e) =>
        {
            RaiseOnUi(() => VolumeChanged?.Invoke(this, (int)Math.Round(e.Volume * 100)));
        };
    }

    private void RaiseOnUi(Action action)
    {
        if (_isDisposed)
        {
            return;
        }

        if (_dispatcher != null && !_dispatcher.CheckAccess())
        {
            try
            {
                _dispatcher.BeginInvoke(action);
            }
            catch (TaskCanceledException)
            {
            }
            catch (Exception)
            {
            }
        }
        else
        {
            try
            {
                action();
            }
            catch
            {
            }
        }
    }

    public void Dispose()
    {
        if (_isDisposed)
        {
            return;
        }

        _isDisposed = true;

        try
        {
            _mediaPlayer.Stop();
            _mediaPlayer.Dispose();
            _currentMedia?.Dispose();
            _equalizer?.Dispose();
            _libVLC.Dispose();
        }
        catch
        {
        }
    }
}
