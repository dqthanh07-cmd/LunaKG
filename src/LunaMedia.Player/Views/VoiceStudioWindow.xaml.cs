using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using LunaMedia.Player.Services;
using Microsoft.Win32;
using Path = System.IO.Path;

namespace LunaMedia.Player.Views;

/// <summary>
/// Interaction logic for VoiceStudioWindow.xaml
/// Giao diện Voice Studio tích hợp:
/// - 3 động cơ: Piper ONNX (Offline CPU), OmniVoice AI (Offline GPU Clone 3–10s &amp; Voice Design), Edge-TTS (Trực tuyến)
/// - Nhập văn bản / nạp .txt / nạp phụ đề .srt khớp mốc thời gian
/// - Quản lý hồ sơ giọng mẫu &amp; lồng tiếng video (thay tiếng gốc / trộn đè âm nền)
/// </summary>
public partial class VoiceStudioWindow : Window
{
    private sealed class InlineProgress<T>(Action<T> report) : IProgress<T>
    {
        public void Report(T value) => report(value);
    }

    private sealed class ProfileComboEntry
    {
        public VoiceProfileInfo? Profile { get; init; }
        public string DisplayText { get; init; } = string.Empty;
        public override string ToString() => DisplayText;
    }

    private static readonly Brush BadgeReadyBrush = new SolidColorBrush(Color.FromRgb(0x34, 0xD3, 0x99));
    private static readonly Brush BadgeMissingBrush = new SolidColorBrush(Color.FromRgb(0xFB, 0xBF, 0x24));

    private readonly VoiceStudioService _voiceService;
    private readonly Action<string>? _onAddAudioToPlaylist;
    private readonly Action<string>? _onPlayAudio;
    private readonly CancellationTokenSource _windowCts = new();

    private CancellationTokenSource? _envProbeCts;
    private CancellationTokenSource? _runCts;
    private CancellationTokenSource? _recordingStopCts;

    private VoiceEnvironmentInfo? _envInfo;
    private string _videoPath = string.Empty;
    private string _refAudioPath = string.Empty;
    private string? _recordedSamplePath;
    private string? _loadedSrtFilePath;
    private string? _lastOutputPath;

    private bool _isBusy;
    private bool _isSettingScriptText;
    private bool _isUpdatingProfileSelection;
    private bool _userSelectedEngineManually;

    public VoiceStudioWindow(
        Action<string>? onAddAudioToPlaylist = null,
        Action<string>? onPlayAudio = null)
    {
        InitializeComponent();
        _voiceService = VoiceStudioService.Instance;
        _onAddAudioToPlaylist = onAddAudioToPlaylist;
        _onPlayAudio = onPlayAudio;

        Loaded += VoiceStudioWindow_Loaded;
        Closing += VoiceStudioWindow_Closing;
    }

    private void VoiceStudioWindow_Loaded(object sender, RoutedEventArgs e)
    {
        UpdateEnginePanelsState();
        UpdateVideoControlsState();
        UpdateScriptStats();
        _ = RefreshEnvironmentAndProfilesAsync(applyRecommendedEngine: true);
    }

    private void VoiceStudioWindow_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        if (_isBusy)
        {
            var result = MessageBox.Show(
                this,
                "Voice Studio đang thực hiện tác vụ. Bạn có chắc chắn muốn hủy và đóng cửa sổ không?",
                "Xác nhận hủy",
                MessageBoxButton.YesNo,
                MessageBoxImage.Question);

            if (result != MessageBoxResult.Yes)
            {
                e.Cancel = true;
                return;
            }
        }

        try { _envProbeCts?.Cancel(); } catch { }
        try { _runCts?.Cancel(); } catch { }
        _windowCts.Cancel();
        DeleteTemporaryRecording(_recordedSamplePath);
    }

    #region Window Shell & DragMove

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (IsInteractiveControl(e.OriginalSource as DependencyObject))
        {
            return;
        }

        if (e.LeftButton == MouseButtonState.Pressed)
        {
            try
            {
                DragMove();
            }
            catch (InvalidOperationException)
            {
            }
        }
    }

    private static bool IsInteractiveControl(DependencyObject? source)
    {
        var current = source;
        while (current != null)
        {
            if (current is ButtonBase or TextBoxBase or Slider or ComboBox or ScrollBar or Selector)
            {
                return true;
            }

            current = VisualTreeHelper.GetParent(current);
        }

        return false;
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    #endregion

    #region Environment Probe & Engine Installation

    private void RefreshEnvButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        _ = RefreshEnvironmentAndProfilesAsync(applyRecommendedEngine: false);
    }

    private async Task RefreshEnvironmentAndProfilesAsync(bool applyRecommendedEngine)
    {
        var prevCts = _envProbeCts;
        if (prevCts != null)
        {
            try { prevCts.Cancel(); } catch { }
            prevCts.Dispose();
        }

        var probeCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _envProbeCts = probeCts;

        if (HardwareSummaryText != null)
        {
            HardwareSummaryText.Text = "⚡ Đang kiểm tra phần cứng & các động cơ giọng nói...";
        }

        try
        {
            var envTask = _voiceService.CheckEnvironmentAsync(probeCts.Token);
            var profilesTask = _voiceService.ListProfilesAsync(probeCts.Token);
            await Task.WhenAll(envTask, profilesTask);

            if (probeCts.IsCancellationRequested)
            {
                return;
            }

            ApplyEnvironmentToUi(envTask.Result, applyRecommendedEngine);
            PopulateProfilesComboBox(profilesTask.Result, selectProfileId: null);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            if (!probeCts.IsCancellationRequested && HardwareSummaryText != null)
            {
                HardwareSummaryText.Text = $"⚡ Không kiểm tra được môi trường: {ex.Message}";
            }
        }
        finally
        {
            if (ReferenceEquals(_envProbeCts, probeCts))
            {
                _envProbeCts = null;
            }
            probeCts.Dispose();
        }
    }

    private void ApplyEnvironmentToUi(VoiceEnvironmentInfo env, bool applyRecommendedEngine)
    {
        _envInfo = env;

        if (HardwareSummaryText != null)
        {
            var summary = env.HardwareSummary.Trim();
            HardwareSummaryText.Text = summary.StartsWith("⚡", StringComparison.Ordinal)
                ? summary
                : $"⚡ {summary}";
        }

        if (EnvironmentDetailText != null)
        {
            var gpuInfo = env.UseCuda
                ? $"CUDA sẵn sàng ({env.VramGb:0.0} GB VRAM)"
                : "Chế độ CPU (không có CUDA)";
            var ffmpegInfo = env.FfmpegAvailable ? "FFmpeg sẵn sàng" : "Thiếu FFmpeg (cần cho trộn âm / lồng tiếng)";
            EnvironmentDetailText.Text = $"{gpuInfo} · {ffmpegInfo}";
        }

        ApplyEngineBadge("piper", PiperStatusBadgeText, InstallPiperButton, env);
        ApplyEngineBadge("omnivoice", OmniVoiceStatusBadgeText, InstallOmniVoiceButton, env);
        ApplyEngineBadge("edge", EdgeStatusBadgeText, InstallEdgeButton, env);

        if (applyRecommendedEngine && !_userSelectedEngineManually && !_isBusy && env.Success)
        {
            _isSettingScriptText = true;
            try
            {
                switch (env.RecommendedEngine)
                {
                    case "omnivoice":
                        OmniVoiceEngineRadio.IsChecked = true;
                        break;
                    case "edge":
                        EdgeEngineRadio.IsChecked = true;
                        break;
                    default:
                        PiperEngineRadio.IsChecked = true;
                        break;
                }
            }
            finally
            {
                _isSettingScriptText = false;
            }

            UpdateEnginePanelsState();
        }
    }

    private static void ApplyEngineBadge(
        string engineId,
        TextBlock? badgeText,
        Button? installButton,
        VoiceEnvironmentInfo env)
    {
        env.Engines.TryGetValue(engineId, out var status);
        var available = status?.Available == true;

        if (badgeText != null)
        {
            badgeText.Text = available ? "Sẵn sàng" : "Chưa cài";
            badgeText.Foreground = available ? BadgeReadyBrush : BadgeMissingBrush;
            badgeText.ToolTip = status?.InstallHint;
        }

        if (installButton != null)
        {
            installButton.Visibility = available ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    private async void InstallEngineButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy || sender is not Button btn || btn.Tag is not string engineId)
        {
            return;
        }

        var friendlyName = engineId switch
        {
            "omnivoice" => "OmniVoice AI (GPU CUDA + soundfile)",
            "edge" => "Edge-TTS (Microsoft Neural Online)",
            _ => "Piper ONNX (Offline Tiếng Việt)"
        };

        var confirm = MessageBox.Show(
            this,
            $"Hệ thống sẽ chạy pip install để cài đặt động cơ {friendlyName}.\nQuá trình này cần kết nối Internet và có thể mất vài phút (đặc biệt với OmniVoice).\n\nBạn có muốn tiếp tục cài đặt không?",
            "Xác nhận cài đặt động cơ giọng nói",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question);

        if (confirm != MessageBoxResult.Yes)
        {
            return;
        }

        var runCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _runCts = runCts;

        SetBusyState(true);
        ProgressBar.Value = 0;
        ProgressBar.IsIndeterminate = true;
        SetStatus($"Đang cài đặt {friendlyName}...");

        try
        {
            var progress = new InlineProgress<(int Percent, string Status)>(update =>
            {
                if (runCts.IsCancellationRequested)
                {
                    return;
                }

                Dispatcher.InvokeAsync(() =>
                {
                    if (runCts.IsCancellationRequested)
                    {
                        return;
                    }

                    ProgressBar.IsIndeterminate = false;
                    ProgressBar.Value = Math.Clamp(update.Percent, 0, 99);
                    if (!string.IsNullOrWhiteSpace(update.Status))
                    {
                        SetStatus(update.Status);
                    }
                });
            });

            var (ok, message) = await _voiceService.InstallEngineAsync(engineId, progress, runCts.Token);
            runCts.Token.ThrowIfCancellationRequested();

            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = ok ? 100 : 0;
            SetStatus(message);

            if (!ok)
            {
                MessageBox.Show(
                    this,
                    message,
                    "Cài đặt chưa thành công",
                    MessageBoxButton.OK,
                    MessageBoxImage.Warning);
            }
            else
            {
                await RefreshEnvironmentAndProfilesAsync(applyRecommendedEngine: false);
            }
        }
        catch (OperationCanceledException)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus("Đã hủy quá trình cài đặt động cơ.");
        }
        catch (Exception ex)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus($"Lỗi cài đặt: {ex.Message}");
        }
        finally
        {
            if (ReferenceEquals(_runCts, runCts))
            {
                _runCts = null;
            }
            runCts.Dispose();
            SetBusyState(false);
        }
    }

    #endregion

    #region Script / SRT & Video Dubbing Inputs

    private async void LoadScriptButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        var dialog = new OpenFileDialog
        {
            Title = "Chọn tệp văn bản hoặc phụ đề",
            Filter = "Văn bản & Phụ đề (*.txt;*.srt)|*.txt;*.srt|Tệp phụ đề (*.srt)|*.srt|Tệp văn bản (*.txt)|*.txt|Tất cả tệp (*.*)|*.*",
            CheckFileExists = true
        };

        if (dialog.ShowDialog(this) != true)
        {
            return;
        }

        try
        {
            var info = new FileInfo(dialog.FileName);
            if (info.Length > 5 * 1024 * 1024)
            {
                MessageBox.Show(
                    this,
                    "Tệp văn bản vượt quá giới hạn 5 MB.",
                    "Tệp quá lớn",
                    MessageBoxButton.OK,
                    MessageBoxImage.Warning);
                return;
            }

            var content = await File.ReadAllTextAsync(dialog.FileName, Encoding.UTF8, _windowCts.Token);
            var isSrt = string.Equals(Path.GetExtension(dialog.FileName), ".srt", StringComparison.OrdinalIgnoreCase);

            _isSettingScriptText = true;
            try
            {
                ScriptTextBox.Text = content;
            }
            finally
            {
                _isSettingScriptText = false;
            }

            _loadedSrtFilePath = isSrt ? dialog.FileName : null;
            UpdateSrtBanner();
            UpdateScriptStats();
            SetStatus(isSrt
                ? $"Đã nạp phụ đề khớp thời gian: {Path.GetFileName(dialog.FileName)}"
                : $"Đã nạp văn bản: {Path.GetFileName(dialog.FileName)}");
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            SetStatus($"Không đọc được tệp: {ex.Message}");
        }
    }

    private void ClearTextButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        _isSettingScriptText = true;
        try
        {
            ScriptTextBox.Text = string.Empty;
        }
        finally
        {
            _isSettingScriptText = false;
        }

        _loadedSrtFilePath = null;
        UpdateSrtBanner();
        UpdateScriptStats();
        SetStatus("Đã xóa nội dung văn bản.");
    }

    private void ClearSrtButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        _loadedSrtFilePath = null;
        UpdateSrtBanner();
        UpdateScriptStats();
        SetStatus("Đã chuyển sang chế độ đọc văn bản thông thường.");
    }

    private void ScriptTextBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (ScriptPlaceholderText != null)
        {
            ScriptPlaceholderText.Visibility = string.IsNullOrEmpty(ScriptTextBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }

        if (!_isSettingScriptText && !string.IsNullOrEmpty(_loadedSrtFilePath))
        {
            _loadedSrtFilePath = null;
            UpdateSrtBanner();
        }

        UpdateScriptStats();
    }

    private void UpdateSrtBanner()
    {
        if (SrtFileBanner == null || SrtFileBannerText == null)
        {
            return;
        }

        if (!string.IsNullOrWhiteSpace(_loadedSrtFilePath))
        {
            SrtFileBannerText.Text = $"Đang bật chế độ phụ đề khớp mốc thời gian (.srt): {Path.GetFileName(_loadedSrtFilePath)}";
            SrtFileBanner.Visibility = Visibility.Visible;
        }
        else
        {
            SrtFileBanner.Visibility = Visibility.Collapsed;
        }
    }

    private void UpdateScriptStats()
    {
        if (ScriptStatsText == null)
        {
            return;
        }

        var len = ScriptTextBox?.Text?.Length ?? 0;
        var targetMode = !string.IsNullOrWhiteSpace(_videoPath)
            ? "Lồng tiếng trực tiếp vào video"
            : "Xuất tệp âm thanh (.wav / .mp3)";
        var srtNote = !string.IsNullOrWhiteSpace(_loadedSrtFilePath) ? " · Khớp thời gian .srt" : string.Empty;
        ScriptStatsText.Text = $"{len:N0} ký tự{srtNote} · {targetMode}";
    }

    private void BrowseVideoButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        var dialog = new OpenFileDialog
        {
            Title = "Chọn tệp video để lồng tiếng",
            Filter = "Tệp Video (*.mp4;*.mkv;*.mov;*.avi;*.webm)|*.mp4;*.mkv;*.mov;*.avi;*.webm|Tất cả tệp (*.*)|*.*",
            CheckFileExists = true
        };

        if (dialog.ShowDialog(this) == true)
        {
            _videoPath = dialog.FileName;
            VideoPathText.Text = _videoPath;
            VideoPathText.ToolTip = _videoPath;
            UpdateVideoControlsState();
            UpdateScriptStats();
            SetStatus($"Đã chọn video lồng tiếng: {Path.GetFileName(_videoPath)}");
        }
    }

    private void ClearVideoButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        _videoPath = string.Empty;
        VideoPathText.Text = "Chưa chọn video (để trống để xuất tệp âm thanh .wav / .mp3).";
        VideoPathText.ToolTip = null;
        UpdateVideoControlsState();
        UpdateScriptStats();
        SetStatus("Đã bỏ chọn video — sẽ xuất tệp âm thanh độc lập.");
    }

    private void MixModeRadio_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded)
        {
            return;
        }

        UpdateVideoControlsState();
    }

    private void OrigVolumeSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (OrigVolumeText != null)
        {
            OrigVolumeText.Text = $"{Math.Round(OrigVolumeSlider.Value):0}%";
        }
    }

    private void UpdateVideoControlsState()
    {
        var hasVideo = !string.IsNullOrWhiteSpace(_videoPath);
        var enabled = !_isBusy && hasVideo;

        if (ClearVideoButton != null) ClearVideoButton.IsEnabled = enabled;
        if (ReplaceAudioRadio != null) ReplaceAudioRadio.IsEnabled = enabled;
        if (DuckAudioRadio != null) DuckAudioRadio.IsEnabled = enabled;
        if (OrigVolumeSlider != null) OrigVolumeSlider.IsEnabled = enabled && DuckAudioRadio?.IsChecked == true;
        if (StartButton != null)
        {
            StartButton.Content = hasVideo
                ? "✦ BẮT ĐẦU LỒNG TIẾNG VIDEO"
                : "✦ BẮT ĐẦU TẠO GIỌNG";
        }
    }

    #endregion

    #region Engine Options, Voice Parameters & Profiles

    private void EngineRadio_Checked(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded)
        {
            return;
        }

        if (!_isSettingScriptText)
        {
            _userSelectedEngineManually = true;
        }

        UpdateEnginePanelsState();
    }

    private void UpdateEnginePanelsState()
    {
        var isPiper = PiperEngineRadio?.IsChecked == true;
        var isOmni = OmniVoiceEngineRadio?.IsChecked == true;
        var isEdge = EdgeEngineRadio?.IsChecked == true;
        var notBusy = !_isBusy;

        if (PiperOptionsPanel != null) PiperOptionsPanel.IsEnabled = notBusy && isPiper;
        if (OmniVoiceOptionsPanel != null) OmniVoiceOptionsPanel.IsEnabled = isOmni && (notBusy || _recordingStopCts != null);
        if (EdgeOptionsPanel != null) EdgeOptionsPanel.IsEnabled = notBusy && isEdge;
        if (PitchSlider != null) PitchSlider.IsEnabled = notBusy && isEdge;
    }

    private void SpeedSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (SpeedValueText != null)
        {
            SpeedValueText.Text = $"{SpeedSlider.Value.ToString("0.00", CultureInfo.InvariantCulture)}x";
        }
    }

    private void PitchSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (PitchValueText != null)
        {
            var hz = (int)Math.Round(PitchSlider.Value);
            PitchValueText.Text = hz >= 0 ? $"+{hz} Hz" : $"{hz} Hz";
        }
    }

    private void VoiceDesignBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (VoiceDesignPlaceholder != null)
        {
            VoiceDesignPlaceholder.Visibility = string.IsNullOrEmpty(VoiceDesignBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }
    }

    private void RefTextBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (RefTextPlaceholder != null)
        {
            RefTextPlaceholder.Visibility = string.IsNullOrEmpty(RefTextBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }
    }

    private void ProfileNameBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (ProfileNamePlaceholder != null)
        {
            ProfileNamePlaceholder.Visibility = string.IsNullOrEmpty(ProfileNameBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }
    }

    private void PopulateProfilesComboBox(IReadOnlyList<VoiceProfileInfo> profiles, string? selectProfileId)
    {
        if (ProfileComboBox == null)
        {
            return;
        }

        _isUpdatingProfileSelection = true;
        try
        {
            ProfileComboBox.Items.Clear();
            ProfileComboBox.Items.Add(new ProfileComboEntry
            {
                Profile = null,
                DisplayText = "(Không dùng hồ sơ mẫu)"
            });

            var selectedIndex = 0;
            for (int i = 0; i < profiles.Count; i++)
            {
                var prof = profiles[i];
                ProfileComboBox.Items.Add(new ProfileComboEntry
                {
                    Profile = prof,
                    DisplayText = prof.DisplayName
                });

                if (!string.IsNullOrEmpty(selectProfileId) &&
                    string.Equals(prof.Id, selectProfileId, StringComparison.OrdinalIgnoreCase))
                {
                    selectedIndex = i + 1;
                }
            }

            ProfileComboBox.SelectedIndex = selectedIndex;
        }
        finally
        {
            _isUpdatingProfileSelection = false;
        }

        ApplySelectedProfileToFields();
    }

    private void ProfileComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_isUpdatingProfileSelection || !IsLoaded)
        {
            return;
        }

        ApplySelectedProfileToFields();
    }

    private void ApplySelectedProfileToFields()
    {
        var entry = ProfileComboBox?.SelectedItem as ProfileComboEntry;
        var profile = entry?.Profile;

        if (DeleteProfileButton != null)
        {
            DeleteProfileButton.IsEnabled = !_isBusy && profile != null;
        }

        if (profile != null)
        {
            SetReferenceAudio(profile.AudioPath, string.IsNullOrWhiteSpace(profile.AudioPath) ? "Tệp mẫu bị thiếu" : null);
            RefTextBox.Text = profile.RefText;
        }
    }

    private void BrowseRefAudioButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        var dialog = new OpenFileDialog
        {
            Title = "Chọn tệp âm thanh giọng mẫu (3–15 giây)",
            Filter = "Âm thanh (*.wav;*.mp3;*.m4a;*.flac;*.ogg)|*.wav;*.mp3;*.m4a;*.flac;*.ogg|Tất cả tệp (*.*)|*.*",
            CheckFileExists = true
        };

        if (dialog.ShowDialog(this) == true)
        {
            SetReferenceAudio(dialog.FileName);

            if (string.IsNullOrWhiteSpace(ProfileNameBox.Text))
            {
                ProfileNameBox.Text = Path.GetFileNameWithoutExtension(_refAudioPath);
            }
        }
    }

    private async void RecordRefAudioButton_Click(object sender, RoutedEventArgs e)
    {
        if (_recordingStopCts is { } currentRecording)
        {
            RecordRefAudioButton.IsEnabled = false;
            SetStatus("Đang hoàn tất bản thu…");
            currentRecording.Cancel();
            return;
        }

        if (_isBusy || OmniVoiceEngineRadio.IsChecked != true)
        {
            return;
        }

        using var stop = new CancellationTokenSource();
        var windowToken = _windowCts.Token;
        var path = Path.Combine(Path.GetTempPath(), $"LunaKG-voice-{Guid.NewGuid():N}.wav");
        _recordingStopCts = stop;
        _userSelectedEngineManually = true;
        SetBusyState(true);
        RecordRefAudioButton.Content = "Dừng ghi";
        AutomationProperties.SetName(RecordRefAudioButton, "Dừng ghi âm giọng mẫu");
        ProgressBar.Value = 0;
        ProgressBar.IsIndeterminate = true;
        SetStatus("Đang mở micro mặc định…");

        try
        {
            var duration = await _voiceService.RecordReferenceAsync(path, () =>
            {
                _ = Dispatcher.InvokeAsync(() =>
                {
                    if (ReferenceEquals(_recordingStopCts, stop) && !windowToken.IsCancellationRequested && !stop.IsCancellationRequested)
                    {
                        SetStatus($"Đang ghi âm. Bấm Dừng ghi khi xong hoặc chờ tự dừng sau {VoiceStudioService.MaxReferenceRecordingSeconds} giây.");
                    }
                });
            }, stop.Token, windowToken);

            windowToken.ThrowIfCancellationRequested();
            ProfileComboBox.SelectedIndex = 0;
            RefTextBox.Clear();
            SetReferenceAudio(path, "Bản thu từ micro.wav");
            _recordedSamplePath = path;
            if (string.IsNullOrWhiteSpace(ProfileNameBox.Text))
            {
                ProfileNameBox.Text = "Giọng của tôi";
            }

            ProgressBar.Value = 100;
            SetStatus($"Đã chọn bản thu {duration.TotalSeconds:0.0} giây làm giọng mẫu.");
        }
        catch (OperationCanceledException) when (windowToken.IsCancellationRequested)
        {
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            if (!windowToken.IsCancellationRequested)
            {
                SetStatus(ex is InvalidOperationException ? ex.Message : "Không lưu được bản thu. Hãy kiểm tra dung lượng đĩa và thử lại.");
            }
        }
        finally
        {
            if (_recordedSamplePath != path)
            {
                DeleteTemporaryRecording(path);
            }

            _recordingStopCts = null;
            if (!windowToken.IsCancellationRequested)
            {
                RecordRefAudioButton.Content = "Ghi âm";
                AutomationProperties.SetName(RecordRefAudioButton, "Ghi âm giọng mẫu từ micro");
                ProgressBar.IsIndeterminate = false;
                SetBusyState(false);
            }
        }
    }

    private void SetReferenceAudio(string path, string? displayName = null)
    {
        if (_recordedSamplePath != path)
        {
            DeleteTemporaryRecording(_recordedSamplePath);
            _recordedSamplePath = null;
        }

        _refAudioPath = path;
        RefAudioPathText.Text = displayName ?? (path.Length == 0 ? "Chưa chọn file mẫu (.wav/.mp3)" : Path.GetFileName(path));
        RefAudioPathText.ToolTip = path.Length == 0 ? null : path;
        ClearRefAudioButton.IsEnabled = !_isBusy && path.Length > 0;
    }

    private static void DeleteTemporaryRecording(string? path)
    {
        if (path is null)
        {
            return;
        }

        try { File.Delete(path); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private void ClearRefAudioButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        SetReferenceAudio(string.Empty);
    }

    private async void SaveProfileButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        var name = ProfileNameBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(name))
        {
            MessageBox.Show(
                this,
                "Vui lòng nhập tên hồ sơ giọng mới trước khi lưu.",
                "Thiếu tên hồ sơ",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        if (string.IsNullOrWhiteSpace(_refAudioPath) || !File.Exists(_refAudioPath))
        {
            MessageBox.Show(
                this,
                "Vui lòng chọn một tệp âm thanh giọng mẫu (.wav / .mp3 dài khoảng 3–15 giây).",
                "Chưa chọn tệp giọng mẫu",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        SetBusyState(true);
        SetStatus($"Đang lưu hồ sơ giọng '{name}'...");

        try
        {
            var (ok, savedProfile, message) = await _voiceService.SaveProfileAsync(
                name,
                _refAudioPath,
                RefTextBox.Text,
                _windowCts.Token);

            SetStatus(message);
            if (ok)
            {
                ProfileNameBox.Text = string.Empty;
                var list = await _voiceService.ListProfilesAsync(_windowCts.Token);
                PopulateProfilesComboBox(list, savedProfile?.Id);
            }
            else
            {
                MessageBox.Show(this, message, "Không lưu được hồ sơ", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            SetStatus($"Lỗi lưu hồ sơ: {ex.Message}");
        }
        finally
        {
            SetBusyState(false);
        }
    }

    private async void DeleteProfileButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy || ProfileComboBox?.SelectedItem is not ProfileComboEntry { Profile: { } profile })
        {
            return;
        }

        var confirm = MessageBox.Show(
            this,
            $"Bạn có chắc muốn xóa hồ sơ giọng '{profile.DisplayName}' không?",
            "Xác nhận xóa hồ sơ",
            MessageBoxButton.YesNo,
            MessageBoxImage.Question);

        if (confirm != MessageBoxResult.Yes)
        {
            return;
        }

        SetBusyState(true);
        SetStatus($"Đang xóa hồ sơ '{profile.DisplayName}'...");

        try
        {
            var (ok, message) = await _voiceService.DeleteProfileAsync(profile.Id, _windowCts.Token);
            SetStatus(message);

            if (ok)
            {
                _refAudioPath = string.Empty;
                RefAudioPathText.Text = "Chưa chọn file mẫu (.wav/.mp3)";
                RefAudioPathText.ToolTip = null;
                RefTextBox.Text = string.Empty;
                ClearRefAudioButton.IsEnabled = false;

                var list = await _voiceService.ListProfilesAsync(_windowCts.Token);
                PopulateProfilesComboBox(list, selectProfileId: null);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            SetStatus($"Lỗi xóa hồ sơ: {ex.Message}");
        }
        finally
        {
            SetBusyState(false);
        }
    }

    #endregion

    #region Voice Generation & Video Dubbing Execution

    private string GetSelectedEngineId()
    {
        if (OmniVoiceEngineRadio?.IsChecked == true) return "omnivoice";
        if (EdgeEngineRadio?.IsChecked == true) return "edge";
        return "piper";
    }

    private static string GetSelectedComboTag(ComboBox combo, string fallback)
    {
        if (combo.SelectedItem is ComboBoxItem item && item.Tag is string tag && !string.IsNullOrWhiteSpace(tag))
        {
            return tag;
        }

        return fallback;
    }

    private async void StartButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        var hasSrt = !string.IsNullOrWhiteSpace(_loadedSrtFilePath) && File.Exists(_loadedSrtFilePath);
        var scriptText = ScriptTextBox.Text;

        if (!hasSrt && string.IsNullOrWhiteSpace(scriptText))
        {
            MessageBox.Show(
                this,
                "Vui lòng nhập nội dung văn bản hoặc nạp một tệp .txt / .srt trước khi bắt đầu.",
                "Thiếu nội dung",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        var engineId = GetSelectedEngineId();

        if (_envInfo is { Success: true } &&
            _envInfo.Engines.TryGetValue(engineId, out var engineStatus) &&
            !engineStatus.Available)
        {
            var installChoice = MessageBox.Show(
                this,
                $"Động cơ '{engineId}' hiện chưa được cài đặt ({engineStatus.InstallHint}).\nBạn có muốn nhấn 'Cài đặt' trên thanh trên cùng hoặc cài đặt ngay bây giờ không?",
                "Động cơ chưa cài đặt",
                MessageBoxButton.YesNo,
                MessageBoxImage.Information);

            if (installChoice == MessageBoxResult.Yes)
            {
                var targetButton = engineId switch
                {
                    "omnivoice" => InstallOmniVoiceButton,
                    "edge" => InstallEdgeButton,
                    _ => InstallPiperButton
                };
                if (targetButton != null)
                {
                    InstallEngineButton_Click(targetButton, new RoutedEventArgs());
                }
            }
            return;
        }

        var hasVideo = !string.IsNullOrWhiteSpace(_videoPath) && File.Exists(_videoPath);
        if (!string.IsNullOrWhiteSpace(_videoPath) && !hasVideo)
        {
            MessageBox.Show(
                this,
                "Tệp video đã chọn không còn tồn tại trên đĩa.",
                "Không tìm thấy video",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        var outputPath = PromptOutputPath(hasVideo, engineId);
        if (string.IsNullOrWhiteSpace(outputPath))
        {
            return;
        }

        var voiceId = engineId switch
        {
            "piper" => GetSelectedComboTag(PiperVoiceComboBox, "vi_VN-vais1000-medium"),
            "edge" => GetSelectedComboTag(EdgeVoiceComboBox, "vi-VN-HoaiMyNeural"),
            _ => null
        };

        var request = new VoiceGenerationRequest
        {
            Engine = engineId,
            Text = hasSrt ? null : scriptText,
            SrtFile = hasSrt ? _loadedSrtFilePath : null,
            Voice = voiceId,
            Speed = Math.Round(SpeedSlider.Value, 2),
            PitchHz = (int)Math.Round(PitchSlider.Value),
            VoiceDesign = engineId == "omnivoice" ? VoiceDesignBox.Text.Trim() : null,
            RefAudioPath = engineId == "omnivoice" && !string.IsNullOrWhiteSpace(_refAudioPath) ? _refAudioPath : null,
            RefText = engineId == "omnivoice" && !string.IsNullOrWhiteSpace(RefTextBox.Text) ? RefTextBox.Text.Trim() : null,
            VideoPath = hasVideo ? _videoPath : null,
            MixMode = DuckAudioRadio?.IsChecked == true ? "duck" : "replace",
            OrigVolume = Math.Clamp(OrigVolumeSlider.Value / 100.0, 0.0, 1.0),
            OutputPath = outputPath
        };

        var runCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _runCts = runCts;

        SetBusyState(true);
        _lastOutputPath = null;
        UpdateOutputActionButtons();
        ProgressBar.Value = 0;
        ProgressBar.IsIndeterminate = true;
        SetStatus(hasVideo
            ? "Đang tạo giọng nói và lồng tiếng vào video..."
            : "Đang tổng hợp giọng nói AI...");

        var stopwatch = Stopwatch.StartNew();

        try
        {
            var progress = new InlineProgress<(int Percent, string Status)>(update =>
            {
                if (runCts.IsCancellationRequested)
                {
                    return;
                }

                Dispatcher.InvokeAsync(() =>
                {
                    if (runCts.IsCancellationRequested)
                    {
                        return;
                    }

                    ProgressBar.IsIndeterminate = false;
                    ProgressBar.Value = Math.Clamp(update.Percent, 0, 99);
                    if (!string.IsNullOrWhiteSpace(update.Status))
                    {
                        SetStatus($"{update.Percent}% — {update.Status}");
                    }
                });
            });

            var result = await _voiceService.GenerateVoiceAsync(request, progress, runCts.Token);
            runCts.Token.ThrowIfCancellationRequested();
            stopwatch.Stop();

            ProgressBar.IsIndeterminate = false;
            if (result.Ok && File.Exists(result.OutputPath))
            {
                _lastOutputPath = result.OutputPath;
                ProgressBar.Value = 100;
                SetStatus($"Hoàn tất trong {stopwatch.Elapsed.TotalSeconds:F1}s — {result.SummaryText}");
                UpdateOutputActionButtons();
            }
            else
            {
                var err = result.ErrorMessage ?? "Quá trình tạo giọng nói không thành công.";
                ProgressBar.Value = 0;
                SetStatus(err);
                MessageBox.Show(this, err, "Lỗi Voice Studio", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }
        catch (OperationCanceledException)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus("Đã hủy tiến trình Voice Studio.");
        }
        catch (Exception ex)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus($"Lỗi: {ex.Message}");
        }
        finally
        {
            if (ReferenceEquals(_runCts, runCts))
            {
                _runCts = null;
            }
            runCts.Dispose();
            SetBusyState(false);
        }
    }

    private string? PromptOutputPath(bool hasVideo, string engineId)
    {
        if (hasVideo)
        {
            var dir = Path.GetDirectoryName(_videoPath) ?? Environment.GetFolderPath(Environment.SpecialFolder.MyVideos);
            var name = Path.GetFileNameWithoutExtension(_videoPath);
            var ext = Path.GetExtension(_videoPath);
            if (string.IsNullOrWhiteSpace(ext))
            {
                ext = ".mp4";
            }

            var dialog = new SaveFileDialog
            {
                Title = "Lưu video đã lồng tiếng",
                InitialDirectory = dir,
                FileName = $"{name}_dubbed{ext}",
                DefaultExt = ext,
                Filter = $"Video (*{ext})|*{ext}|Video MP4 (*.mp4)|*.mp4|Video MKV (*.mkv)|*.mkv"
            };
            return dialog.ShowDialog(this) == true ? dialog.FileName : null;
        }

        var defaultDir = Environment.GetFolderPath(Environment.SpecialFolder.MyMusic);
        if (string.IsNullOrWhiteSpace(defaultDir) || !Directory.Exists(defaultDir))
        {
            defaultDir = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments);
        }

        var defaultExt = engineId == "edge" ? ".mp3" : ".wav";
        var stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        var audioDialog = new SaveFileDialog
        {
            Title = "Lưu tệp giọng nói đã tạo",
            InitialDirectory = defaultDir,
            FileName = $"LunaVoice_{stamp}{defaultExt}",
            DefaultExt = defaultExt,
            Filter = engineId == "edge"
                ? "Âm thanh MP3 (*.mp3)|*.mp3|Âm thanh WAV (*.wav)|*.wav"
                : "Âm thanh WAV (*.wav)|*.wav|Âm thanh MP3 (*.mp3)|*.mp3"
        };
        return audioDialog.ShowDialog(this) == true ? audioDialog.FileName : null;
    }

    private void CancelButton_Click(object sender, RoutedEventArgs e)
    {
        var cts = _runCts;
        if (cts is null || cts.IsCancellationRequested)
        {
            return;
        }

        CancelButton.IsEnabled = false;
        SetStatus("Đang hủy tiến trình...");

        try
        {
            cts.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void PreviewOutputButton_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastOutputPath) || !File.Exists(_lastOutputPath))
        {
            SetStatus("Tệp đầu ra không còn tồn tại trên đĩa.");
            UpdateOutputActionButtons();
            return;
        }

        if (_onPlayAudio != null)
        {
            _onPlayAudio(_lastOutputPath);
            SetStatus($"Đang phát thử: {Path.GetFileName(_lastOutputPath)}");
            return;
        }

        try
        {
            Process.Start(new ProcessStartInfo(_lastOutputPath) { UseShellExecute = true });
        }
        catch (Exception ex)
        {
            SetStatus($"Không mở được tệp để nghe thử: {ex.Message}");
        }
    }

    private void AddToPlaylistButton_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastOutputPath) || !File.Exists(_lastOutputPath))
        {
            SetStatus("Tệp đầu ra không còn tồn tại trên đĩa.");
            UpdateOutputActionButtons();
            return;
        }

        _onAddAudioToPlaylist?.Invoke(_lastOutputPath);
        SetStatus($"Đã thêm vào danh sách phát: {Path.GetFileName(_lastOutputPath)}");
    }

    private void UpdateOutputActionButtons()
    {
        var hasOutput = !_isBusy && !string.IsNullOrWhiteSpace(_lastOutputPath) && File.Exists(_lastOutputPath);
        if (PreviewOutputButton != null) PreviewOutputButton.IsEnabled = hasOutput;
        if (AddToPlaylistButton != null) AddToPlaylistButton.IsEnabled = hasOutput && _onAddAudioToPlaylist != null;
    }

    private void SetBusyState(bool isBusy)
    {
        _isBusy = isBusy;

        StartButton.IsEnabled = !isBusy;
        CancelButton.Visibility = isBusy && _recordingStopCts == null ? Visibility.Visible : Visibility.Collapsed;
        CancelButton.IsEnabled = isBusy;

        RefreshEnvButton.IsEnabled = !isBusy;
        InstallPiperButton.IsEnabled = !isBusy;
        InstallOmniVoiceButton.IsEnabled = !isBusy;
        InstallEdgeButton.IsEnabled = !isBusy;

        LoadScriptButton.IsEnabled = !isBusy;
        ClearTextButton.IsEnabled = !isBusy;
        ClearSrtButton.IsEnabled = !isBusy;
        ScriptTextBox.IsReadOnly = isBusy;

        BrowseVideoButton.IsEnabled = !isBusy;
        PiperEngineRadio.IsEnabled = !isBusy;
        OmniVoiceEngineRadio.IsEnabled = !isBusy;
        EdgeEngineRadio.IsEnabled = !isBusy;
        SpeedSlider.IsEnabled = !isBusy;

        RecordRefAudioButton.IsEnabled = !isBusy || _recordingStopCts != null;
        BrowseRefAudioButton.IsEnabled = !isBusy;
        SaveProfileButton.IsEnabled = !isBusy;
        ProfileComboBox.IsEnabled = !isBusy;
        RefTextBox.IsReadOnly = isBusy;
        ProfileNameBox.IsReadOnly = isBusy;

        if (ProfileComboBox != null)
        {
            var hasSelectedProfile = (ProfileComboBox.SelectedItem as ProfileComboEntry)?.Profile != null;
            DeleteProfileButton.IsEnabled = !isBusy && hasSelectedProfile;
        }

        if (ClearRefAudioButton != null)
        {
            ClearRefAudioButton.IsEnabled = !isBusy && !string.IsNullOrWhiteSpace(_refAudioPath);
        }

        UpdateEnginePanelsState();
        UpdateVideoControlsState();
        UpdateOutputActionButtons();
    }

    private void SetStatus(string text)
    {
        StatusText.Text = text;
        StatusText.ToolTip = text;
    }

    #endregion
}
