using System.Windows;
using System.Windows.Threading;

namespace LunaMedia.Player.Services;

/// <summary>
/// Chế độ hẹn giờ ngủ.
/// </summary>
public enum SleepTimerMode
{
    Off,
    Countdown,
    EndOfTrack
}

/// <summary>
/// Dịch vụ hẹn giờ tắt nhạc thông minh (Sleep Timer).
/// Hỗ trợ đếm ngược theo thời gian (15, 30, 45, 60 phút hoặc tùy chỉnh), hẹn giờ khi phát hết bài hát hiện tại,
/// kèm tính năng giảm dần âm lượng êm ái (Smooth Audio Fade-out) trước khi dừng hẳn.
/// </summary>
public sealed class SleepTimerService : IDisposable
{
    private static readonly Lazy<SleepTimerService> _lazyInstance = new(() => new SleepTimerService());
    public static SleepTimerService Instance => _lazyInstance.Value;

    private readonly Dispatcher? _dispatcher;
    private readonly DispatcherTimer _timer;

    private SleepTimerMode _mode = SleepTimerMode.Off;
    private TimeSpan _remainingTime = TimeSpan.Zero;
    private TimeSpan _totalDuration = TimeSpan.Zero;
    private bool _enableFadeOut = true;
    private int _originalVolume = 100;
    private bool _isFadingOut;
    private bool _isDisposed;

    public SleepTimerService()
    {
        _dispatcher = Application.Current?.Dispatcher ?? Dispatcher.CurrentDispatcher;

        _timer = new DispatcherTimer(DispatcherPriority.Background, _dispatcher ?? Dispatcher.CurrentDispatcher)
        {
            Interval = TimeSpan.FromSeconds(1)
        };
        _timer.Tick += Timer_Tick;
    }

    public bool IsActive => _mode != SleepTimerMode.Off;
    public SleepTimerMode Mode => _mode;
    public TimeSpan RemainingTime => _remainingTime;
    public TimeSpan TotalDuration => _totalDuration;

    public string FormattedRemainingTime => _remainingTime.TotalHours >= 1
        ? _remainingTime.ToString(@"h\:mm\:ss")
        : _remainingTime.ToString(@"m\:ss");

    public event EventHandler<TimeSpan>? Tick;
    public event EventHandler? TimerStarted;
    public event EventHandler? TimerCancelled;
    public event EventHandler? TimerExpired;

    /// <summary>
    /// Bắt đầu đếm ngược thời gian hẹn giờ ngủ theo số phút.
    /// </summary>
    public void StartCountdownMinutes(int minutes, bool enableFadeOut = true)
    {
        StartCountdown(TimeSpan.FromMinutes(minutes), enableFadeOut);
    }

    /// <summary>
    /// Bắt đầu đếm ngược thời gian hẹn giờ ngủ.
    /// </summary>
    public void StartCountdown(TimeSpan duration, bool enableFadeOut = true)
    {
        if (duration <= TimeSpan.Zero)
        {
            Cancel();
            return;
        }

        Cancel(); // Hủy chế độ cũ nếu có

        _mode = SleepTimerMode.Countdown;
        _totalDuration = duration;
        _remainingTime = duration;
        _enableFadeOut = enableFadeOut;
        _originalVolume = AudioPlayerService.Instance.Volume;
        _isFadingOut = false;

        _timer.Start();

        RaiseOnUi(() => TimerStarted?.Invoke(this, EventArgs.Empty));
        RaiseOnUi(() => Tick?.Invoke(this, _remainingTime));
    }

    /// <summary>
    /// Bắt đầu chế độ hẹn giờ dừng phát sau khi hết bài hát hiện tại.
    /// </summary>
    public void StartEndOfTrack(bool enableFadeOut = true)
    {
        Cancel();

        _mode = SleepTimerMode.EndOfTrack;
        _enableFadeOut = enableFadeOut;
        _originalVolume = AudioPlayerService.Instance.Volume;
        _isFadingOut = false;

        var player = AudioPlayerService.Instance;
        var remaining = player.Duration > player.Position ? player.Duration - player.Position : TimeSpan.FromMinutes(3);
        _totalDuration = remaining;
        _remainingTime = remaining;

        player.MediaEnded += Player_MediaEnded;
        _timer.Start();

        RaiseOnUi(() => TimerStarted?.Invoke(this, EventArgs.Empty));
        RaiseOnUi(() => Tick?.Invoke(this, _remainingTime));
    }

    /// <summary>
    /// Hủy hẹn giờ ngủ hiện tại và khôi phục âm lượng ban đầu nếu đang fade-out dở dang.
    /// </summary>
    public void Cancel()
    {
        if (!IsActive)
        {
            return;
        }

        _timer.Stop();
        AudioPlayerService.Instance.MediaEnded -= Player_MediaEnded;

        if (_isFadingOut)
        {
            AudioPlayerService.Instance.Volume = _originalVolume;
            _isFadingOut = false;
        }

        _mode = SleepTimerMode.Off;
        _remainingTime = TimeSpan.Zero;
        _totalDuration = TimeSpan.Zero;

        RaiseOnUi(() => TimerCancelled?.Invoke(this, EventArgs.Empty));
    }

    private void Timer_Tick(object? sender, EventArgs e)
    {
        if (!IsActive)
        {
            return;
        }

        if (_mode == SleepTimerMode.EndOfTrack)
        {
            var player = AudioPlayerService.Instance;
            if (player.Duration > TimeSpan.Zero)
            {
                var remaining = player.Duration - player.Position;
                _remainingTime = remaining > TimeSpan.Zero ? remaining : TimeSpan.Zero;
            }
        }
        else
        {
            _remainingTime = _remainingTime > TimeSpan.FromSeconds(1)
                ? _remainingTime - TimeSpan.FromSeconds(1)
                : TimeSpan.Zero;
        }

        RaiseOnUi(() => Tick?.Invoke(this, _remainingTime));

        // Xử lý giảm âm lượng êm dịu (Fade-out) trong 15 giây cuối
        const double fadeDurationSeconds = 15.0;
        if (_enableFadeOut && _remainingTime.TotalSeconds <= fadeDurationSeconds && _remainingTime.TotalSeconds > 0)
        {
            _isFadingOut = true;
            var ratio = _remainingTime.TotalSeconds / fadeDurationSeconds;
            var targetVolume = (int)Math.Round(_originalVolume * ratio);
            AudioPlayerService.Instance.Volume = Math.Clamp(targetVolume, 0, 100);
        }

        if (_remainingTime <= TimeSpan.Zero)
        {
            OnTimerExpired();
        }
    }

    private void Player_MediaEnded(object? sender, EventArgs e)
    {
        if (_mode == SleepTimerMode.EndOfTrack)
        {
            OnTimerExpired();
        }
    }

    private void OnTimerExpired()
    {
        _timer.Stop();
        AudioPlayerService.Instance.MediaEnded -= Player_MediaEnded;

        // Dừng phát nhạc
        try
        {
            AudioPlayerService.Instance.Pause();
        }
        catch
        {
        }

        // Khôi phục mức âm lượng ban đầu để lần phát tới không bị tắt tiếng
        if (_isFadingOut)
        {
            AudioPlayerService.Instance.Volume = _originalVolume;
            _isFadingOut = false;
        }

        _mode = SleepTimerMode.Off;
        _remainingTime = TimeSpan.Zero;

        RaiseOnUi(() => TimerExpired?.Invoke(this, EventArgs.Empty));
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
            catch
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
        Cancel();
    }
}
