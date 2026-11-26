using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using LunaMedia.Player.Services;
using Microsoft.Win32;
using Path = System.IO.Path;

namespace LunaMedia.Player.Views;

/// <summary>
/// Interaction logic for WatermarkRemoverWindow.xaml
/// Giao diện xóa watermark video 3.0 tích hợp:
/// - Thanh tua khung hình mẫu (Preview Timeline Scrubber) với debounce ~180ms
/// - Hỗ trợ đa logo đồng thời (Multi-Box, tối đa 6 vùng)
/// - Hỗ trợ Watermark Cố định &amp; Chuyển động (Nhảy góc / Trôi / Ẩn-Hiện)
/// - 2 chế độ: Siêu Tốc 2.0 (Smart Contour &amp; Khử Alpha + FFmpeg Delogo dự phòng) và AI 2.0 (ProPainter GPU CUDA)
/// </summary>
public partial class WatermarkRemoverWindow : Window
{
    private const int MaxSavedBoxes = 6;

    private static readonly Brush SavedBoxStrokeBrush = new SolidColorBrush(Color.FromRgb(0xF6, 0xC8, 0x6E));
    private static readonly Brush SavedBoxFillBrush = new SolidColorBrush(Color.FromArgb(0x2E, 0xF6, 0xC8, 0x6E));
    private static readonly Brush SavedBadgeBgBrush = new SolidColorBrush(Color.FromRgb(0xF6, 0xC8, 0x6E));
    private static readonly Brush SavedBadgeFgBrush = new SolidColorBrush(Color.FromRgb(0x08, 0x0B, 0x16));
    private static readonly Brush SavedChipBgBrush = new SolidColorBrush(Color.FromRgb(0x24, 0x1D, 0x12));
    private static readonly Brush SavedChipBorderBrush = new SolidColorBrush(Color.FromArgb(0x88, 0xF6, 0xC8, 0x6E));
    private static readonly Brush SavedChipTextBrush = new SolidColorBrush(Color.FromRgb(0xFD, 0xE6, 0x8A));

    private sealed class InlineProgress<T>(Action<T> report) : IProgress<T>
    {
        public void Report(T value) => report(value);
    }

    private enum CornerPreset
    {
        TopLeft,
        TopRight,
        BottomLeft,
        BottomRight
    }

    private readonly WatermarkRemoverService _removerService;
    private readonly CancellationTokenSource _windowCts = new();
    private readonly DispatcherTimer _previewDebounceTimer;
    private readonly List<WatermarkBox> _savedBoxes = new();
    private readonly Dictionary<WatermarkBox, string> _detectedBoxNotes = new();

    private CancellationTokenSource? _processingCts;
    private CancellationTokenSource? _previewExtractCts;
    private CancellationTokenSource? _hardwareProbeCts;
    private CancellationTokenSource? _autoDetectCts;

    private string _videoPath = string.Empty;
    private string? _currentPreviewTempFile;
    private WatermarkTrackCacheData? _activeTrackCache;
    private int _originalWidth = 1280;
    private int _originalHeight = 720;
    private double _videoDurationSeconds;
    private double _refTimeSeconds = 1.0;

    private int _targetX;
    private int _targetY;
    private int _targetW;
    private int _targetH;
    private double? _activeStartSeconds;
    private double? _activeEndSeconds;

    private bool _isDrawing;
    private Point _startPoint;
    private bool _isProcessing;
    private bool _isAutoDetecting;
    private bool _isUpdatingPreviewSlider;
    private bool _isUpdatingTimeRangeInputs;
    private bool _userSelectedModeManually;

    public WatermarkRemoverWindow()
    {
        InitializeComponent();
        _removerService = WatermarkRemoverService.Instance;

        _previewDebounceTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(180) };
        _previewDebounceTimer.Tick += PreviewDebounceTimer_Tick;

        Closing += Window_Closing;
        Loaded += WatermarkRemoverWindow_Loaded;
    }

    private void WatermarkRemoverWindow_Loaded(object sender, RoutedEventArgs e)
    {
        StartSystemUsageMonitor();
        _ = RefreshHardwareProfileAsync(applyInitialRecommendation: true);
    }

    private WatermarkPerfProfile GetSelectedPerfProfile()
    {
        if (PerfProfileComboBox?.SelectedItem is ComboBoxItem item &&
            item.Tag is string tag &&
            Enum.TryParse<WatermarkPerfProfile>(tag, ignoreCase: true, out var parsed))
        {
            return parsed;
        }

        return WatermarkPerfProfile.Auto;
    }

    private void PerfProfileComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded || _isProcessing || _isAutoDetecting)
        {
            return;
        }

        _ = RefreshHardwareProfileAsync(applyInitialRecommendation: false);
    }

    private void ModeRadio_Click(object sender, RoutedEventArgs e)
    {
        _userSelectedModeManually = true;
    }

    private async Task RefreshHardwareProfileAsync(bool applyInitialRecommendation)
    {
        var previousCts = _hardwareProbeCts;
        if (previousCts != null)
        {
            try
            {
                previousCts.Cancel();
            }
            catch
            {
            }
            previousCts.Dispose();
        }

        var probeCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _hardwareProbeCts = probeCts;

        var selectedPerf = GetSelectedPerfProfile();
        if (HardwareSummaryText != null)
        {
            HardwareSummaryText.Text = "⚡ Đang nhận diện phần cứng (CPU · RAM · GPU)...";
        }

        try
        {
            var profile = await _removerService.DetectHardwareProfileAsync(selectedPerf, probeCts.Token);
            if (probeCts.IsCancellationRequested)
            {
                return;
            }

            ApplyHardwareProfileToUi(profile, applyInitialRecommendation);
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
            if (!probeCts.IsCancellationRequested)
            {
                var fallback = HardwareProfileInfo.CreateFallback();
                ApplyHardwareProfileToUi(fallback, applyInitialRecommendation);
            }
        }
        finally
        {
            if (ReferenceEquals(_hardwareProbeCts, probeCts))
            {
                _hardwareProbeCts = null;
            }
            probeCts.Dispose();
        }
    }

    private void ApplyHardwareProfileToUi(HardwareProfileInfo profile, bool applyInitialRecommendation)
    {
        if (HardwareSummaryText != null)
        {
            var summary = profile.SummaryText.Trim();
            HardwareSummaryText.Text = summary.StartsWith("⚡", StringComparison.Ordinal)
                ? summary
                : $"⚡ {summary}";
        }

        if (HardwareRecommendationText != null)
        {
            var modeHint = profile.RecommendedMode switch
            {
                "fast" => "Gợi ý: Chế độ Siêu Tốc 2.0 (tối ưu cho máy cấu hình nhẹ).",
                "balanced" => "Gợi ý: Chế độ Cân Bằng 3.5 (Lai CPU + GPU nhanh & nét).",
                _ => profile.HybridCpuGpuEnabled
                    ? "Gợi ý: AI 3.0 hoặc Cân Bằng 3.5 (đã bật phân tải lai CPU + GPU)."
                    : "Gợi ý: Chế độ AI 3.0 (ProPainter GPU CUDA) hoặc Cân Bằng 3.5."
            };

            if (profile.Warnings.Count > 0)
            {
                modeHint = $"{modeHint} Lưu ý: {profile.Warnings[0]}";
            }

            HardwareRecommendationText.Text = modeHint;
            HardwareRecommendationText.ToolTip = modeHint;
        }

        if (applyInitialRecommendation && !_userSelectedModeManually && !_isProcessing)
        {
            switch (profile.RecommendedMode)
            {
                case "fast":
                    if (FastModeRadio != null) FastModeRadio.IsChecked = true;
                    break;
                case "balanced":
                    if (BalancedModeRadio != null) BalancedModeRadio.IsChecked = true;
                    break;
                default:
                    if (AiModeRadio != null) AiModeRadio.IsChecked = true;
                    break;
            }
        }
    }

    #region System Usage Monitor (CPU / RAM / GPU)

    private static readonly Brush UsageNormalBrush = new SolidColorBrush(Color.FromRgb(0xF8, 0xFA, 0xFC));
    private static readonly Brush UsageHighBrush = new SolidColorBrush(Color.FromRgb(0xFB, 0xBF, 0x24));
    private static readonly Brush UsageCriticalBrush = new SolidColorBrush(Color.FromRgb(0xF8, 0x71, 0x71));

    private void StartSystemUsageMonitor()
    {
        var token = _windowCts.Token;
        // Khởi tạo bộ đếm PDH và lấy mẫu hoàn toàn trên luồng nền; dừng khi cửa sổ đóng (_windowCts).
        _ = Task.Run(() => new SystemUsageMonitor().RunAsync(
            snapshot =>
            {
                if (token.IsCancellationRequested)
                {
                    return;
                }

                Dispatcher.InvokeAsync(() =>
                {
                    if (!token.IsCancellationRequested)
                    {
                        ApplySystemUsage(snapshot);
                    }
                }, DispatcherPriority.Background);
            },
            TimeSpan.FromSeconds(1),
            token));
    }

    private void ApplySystemUsage(SystemUsageSnapshot snapshot)
    {
        SetUsageText(CpuUsageText, snapshot.CpuPercent);
        var ramUsage = snapshot.RamTotalGb > 0
            ? $"{snapshot.RamUsedGb.ToString("0.0", CultureInfo.InvariantCulture)}/{snapshot.RamTotalGb.ToString("0.0", CultureInfo.InvariantCulture)} GB · {FormatPercent(snapshot.RamPercent)}"
            : FormatPercent(snapshot.RamPercent);
        SetUsageText(RamUsageText, snapshot.RamPercent, ramUsage);
        SetUsageText(GpuUsageText, snapshot.GpuPercent);

        var ramDetail = snapshot.RamTotalGb > 0
            ? $"{snapshot.RamUsedGb.ToString("0.0", CultureInfo.InvariantCulture)}/{snapshot.RamTotalGb.ToString("0.0", CultureInfo.InvariantCulture)} GB"
            : "không đọc được";
        var gpuDetail = snapshot.GpuPercent.HasValue
            ? FormatPercent(snapshot.GpuPercent)
            : "không đọc được bộ đếm GPU của Windows";
        SystemUsageChip.ToolTip =
            $"CPU: {FormatPercent(snapshot.CpuPercent)}\nRAM: {FormatPercent(snapshot.RamPercent)} ({ramDetail})\nGPU: {gpuDetail}\nCập nhật mỗi giây — mức sử dụng toàn hệ thống.";
    }

    private static void SetUsageText(TextBlock target, double? percent, string? displayText = null)
    {
        target.Text = displayText ?? FormatPercent(percent);
        target.Foreground = percent switch
        {
            >= 90 => UsageCriticalBrush,
            >= 70 => UsageHighBrush,
            _ => UsageNormalBrush
        };
    }

    private static string FormatPercent(double? percent)
        => percent.HasValue
            ? Math.Round(percent.Value).ToString("0", CultureInfo.InvariantCulture) + "%"
            : "—";

    #endregion

    #region Window Dragging & Shell Controls

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        // Giữ nguyên thao tác kéo vẽ trên vùng xem trước, thanh tua thời gian, ô nhập khoảng giây và combobox phân tải.
        if (ReferenceEquals(e.OriginalSource, PreviewCanvas) ||
            ReferenceEquals(e.OriginalSource, SelectionRectangle) ||
            IsDescendantOf(e.OriginalSource as DependencyObject, PreviewTimeSlider) ||
            IsDescendantOf(e.OriginalSource as DependencyObject, StartTimeBox) ||
            IsDescendantOf(e.OriginalSource as DependencyObject, EndTimeBox) ||
            IsDescendantOf(e.OriginalSource as DependencyObject, PerfProfileComboBox))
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

    private static bool IsDescendantOf(DependencyObject? source, DependencyObject ancestor)
    {
        var current = source;
        while (current != null)
        {
            if (ReferenceEquals(current, ancestor))
            {
                return true;
            }

            current = VisualTreeHelper.GetParent(current);
        }

        return false;
    }

    private void Minimize_Click(object sender, RoutedEventArgs e)
    {
        WindowState = WindowState.Minimized;
    }

    private void Close_Click(object sender, RoutedEventArgs e)
    {
        Close();
    }

    private void Window_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        if (_isProcessing)
        {
            var result = MessageBox.Show(
                "Tiến trình xóa watermark đang chạy. Bạn có chắc chắn muốn hủy và đóng không?",
                "Xác nhận hủy",
                MessageBoxButton.YesNo,
                MessageBoxImage.Question);

            if (result != MessageBoxResult.Yes)
            {
                e.Cancel = true;
                return;
            }
        }

        _previewDebounceTimer.Stop();

        CancelAutoDetect();
        try { _hardwareProbeCts?.Cancel(); } catch { }
        try { _previewExtractCts?.Cancel(); } catch { }
        try { _processingCts?.Cancel(); } catch { }
        _windowCts.Cancel();

        TryDeletePreviewTempFile(_currentPreviewTempFile);
        _currentPreviewTempFile = null;
        ClearActiveTrackCache();
    }

    private void ClearActiveTrackCache()
    {
        var oldPath = _activeTrackCache?.TrackJsonPath;
        _activeTrackCache = null;
        WatermarkRemoverService.TryDeleteTrackCacheFiles(oldPath);
    }

    private void CancelAutoDetect()
    {
        var cts = _autoDetectCts;
        _autoDetectCts = null;
        if (cts != null)
        {
            try
            {
                cts.Cancel();
            }
            catch
            {
            }
        }
    }

    #endregion

    #region Video Import & Preview Timeline Scrubber

    private async void BrowseButton_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "Chọn video để xóa watermark",
            Filter = "Tệp Video (*.mp4;*.mkv;*.avi;*.mov;*.flv;*.webm;*.wmv)|*.mp4;*.mkv;*.avi;*.mov;*.flv;*.webm;*.wmv|Tất cả tệp (*.*)|*.*",
            CheckFileExists = true
        };

        if (dialog.ShowDialog(this) == true)
        {
            await LoadVideoAsync(dialog.FileName);
        }
    }

    private async Task LoadVideoAsync(string videoPath)
    {
        CancelAutoDetect();
        _previewDebounceTimer.Stop();
        _videoPath = videoPath;
        VideoPathText.Text = videoPath;
        SetStatus("Đang đọc thông tin và trích xuất khung hình video...");
        ProgressBar.IsIndeterminate = false;
        ProgressBar.Value = 0;

        _savedBoxes.Clear();
        _detectedBoxNotes.Clear();
        ClearActiveTrackCache();
        _activeStartSeconds = null;
        _activeEndSeconds = null;
        SyncTimeRangeInputsFromState();
        RefreshSavedBoxesUi();

        try
        {
            var dimensionsTask = _removerService.GetVideoDimensionsAsync(videoPath, _windowCts.Token);
            var durationTask = _removerService.GetVideoDurationSecondsAsync(videoPath, _windowCts.Token);
            await Task.WhenAll(dimensionsTask, durationTask);

            _originalWidth = dimensionsTask.Result.Width;
            _originalHeight = dimensionsTask.Result.Height;
            _videoDurationSeconds = Math.Max(0.0, durationTask.Result);

            _refTimeSeconds = _videoDurationSeconds > 1.2 ? 1.0 : 0.0;

            _isUpdatingPreviewSlider = true;
            try
            {
                PreviewTimeSlider.Minimum = 0;
                PreviewTimeSlider.Maximum = Math.Max(_videoDurationSeconds, 0.1);
                PreviewTimeSlider.Value = Math.Clamp(_refTimeSeconds, 0, PreviewTimeSlider.Maximum);
                PreviewTimeSlider.IsEnabled = _videoDurationSeconds > 0.2;
            }
            finally
            {
                _isUpdatingPreviewSlider = false;
            }

            UpdateTimeRangeControlsEnabled();
            UpdatePreviewTimeText();
            UpdateTimelineRangeHighlight();

            var loaded = await LoadPreviewFrameAtAsync(_refTimeSeconds, isInitialLoad: true);
            if (loaded)
            {
                // Tự động gợi ý vùng góc trên-phải mặc định
                SetCornerPreset(CornerPreset.TopRight);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            SetStatus($"Lỗi khi đọc video: {ex.Message}");
        }
    }

    private void PreviewTimeSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_isUpdatingPreviewSlider || string.IsNullOrWhiteSpace(_videoPath))
        {
            return;
        }

        _refTimeSeconds = Math.Clamp(PreviewTimeSlider.Value, 0.0, Math.Max(_videoDurationSeconds, 0.0));
        UpdatePreviewTimeText();
        RenderSavedBoxesOnCanvas();

        // Debounce ~180ms để không gọi FFmpeg liên tục khi người dùng kéo thanh tua
        _previewDebounceTimer.Stop();
        _previewDebounceTimer.Start();
    }

    private void PreviewDebounceTimer_Tick(object? sender, EventArgs e)
    {
        _previewDebounceTimer.Stop();
        if (!string.IsNullOrWhiteSpace(_videoPath) && !_isProcessing && !_isAutoDetecting)
        {
            _ = LoadPreviewFrameAtAsync(_refTimeSeconds, isInitialLoad: false);
        }
    }

    private async Task<bool> LoadPreviewFrameAtAsync(double seconds, bool isInitialLoad)
    {
        var previousCts = _previewExtractCts;
        if (previousCts != null)
        {
            try
            {
                previousCts.Cancel();
            }
            catch
            {
            }
            previousCts.Dispose();
        }

        var extractCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _previewExtractCts = extractCts;

        try
        {
            var framePath = await _removerService.ExtractPreviewFrameAtAsync(_videoPath, seconds, extractCts.Token);
            if (extractCts.IsCancellationRequested)
            {
                TryDeletePreviewTempFile(framePath);
                return false;
            }

            if (!string.IsNullOrEmpty(framePath) && File.Exists(framePath))
            {
                var bitmap = new BitmapImage();
                bitmap.BeginInit();
                bitmap.CacheOption = BitmapCacheOption.OnLoad;
                bitmap.UriSource = new Uri(framePath, UriKind.Absolute);
                bitmap.EndInit();
                bitmap.Freeze();

                var oldTempFile = _currentPreviewTempFile;
                _currentPreviewTempFile = framePath;
                TryDeletePreviewTempFile(oldTempFile);

                PreviewContainer.Width = _originalWidth;
                PreviewContainer.Height = _originalHeight;
                SavedBoxesCanvas.Width = _originalWidth;
                SavedBoxesCanvas.Height = _originalHeight;
                PreviewCanvas.Width = _originalWidth;
                PreviewCanvas.Height = _originalHeight;
                PreviewImage.Source = bitmap;
                PlaceholderPanel.Visibility = Visibility.Collapsed;

                UpdateSelectionVisualFromTarget();
                RenderSavedBoxesOnCanvas();

                SetStatus(isInitialLoad
                    ? $"Đã nạp khung hình ({_originalWidth}x{_originalHeight}px). Hãy khoanh vùng watermark."
                    : $"Khung hình mẫu tại {FormatTimestamp(seconds)} ({_originalWidth}x{_originalHeight}px).");
                return true;
            }

            if (isInitialLoad)
            {
                SetStatus("Không thể trích xuất khung hình từ video này.");
            }
            return false;
        }
        catch (OperationCanceledException)
        {
            return false;
        }
        catch (Exception ex)
        {
            if (isInitialLoad)
            {
                SetStatus($"Lỗi khi trích xuất khung hình: {ex.Message}");
            }
            return false;
        }
        finally
        {
            if (ReferenceEquals(_previewExtractCts, extractCts))
            {
                _previewExtractCts = null;
            }
            extractCts.Dispose();
        }
    }

    private void UpdatePreviewTimeText()
    {
        if (PreviewTimeText != null)
        {
            PreviewTimeText.Text = $"{FormatTimestamp(_refTimeSeconds)} / {FormatTimestamp(_videoDurationSeconds)}";
        }
    }

    private static string FormatTimestamp(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < 0)
        {
            seconds = 0;
        }

        var ts = TimeSpan.FromSeconds(seconds);
        return ts.TotalHours >= 1
            ? ts.ToString(@"hh\:mm\:ss")
            : ts.ToString(@"mm\:ss");
    }

    private static void TryDeletePreviewTempFile(string? path)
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

    private void PreviewCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        UpdateSelectionVisualFromTarget();
        RenderSavedBoxesOnCanvas();
    }

    private void TimelineRangeHighlightCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        UpdateTimelineRangeHighlight();
    }

    private void SetStartTimeButton_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_videoPath) || _isProcessing || _isAutoDetecting)
        {
            return;
        }

        var candidateStart = Math.Round(Math.Clamp(_refTimeSeconds, 0.0, Math.Max(_videoDurationSeconds, 0.0)), 1);
        if (_videoDurationSeconds > 0.0 && candidateStart >= _videoDurationSeconds)
        {
            SetStatus("Mốc bắt đầu phải nhỏ hơn tổng thời lượng video.");
            return;
        }

        _activeStartSeconds = candidateStart;
        if (_activeEndSeconds.HasValue && _activeEndSeconds.Value <= _activeStartSeconds.Value)
        {
            _activeEndSeconds = null;
        }

        SyncTimeRangeInputsFromState();
        UpdateTimelineRangeHighlight();
        SetStatus($"Đã đặt mốc bắt đầu: {FormatTimestamp(_activeStartSeconds.Value)}.");
    }

    private void SetEndTimeButton_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_videoPath) || _isProcessing || _isAutoDetecting)
        {
            return;
        }

        var candidateEnd = Math.Round(Math.Clamp(_refTimeSeconds, 0.0, Math.Max(_videoDurationSeconds, 0.0)), 1);
        if (candidateEnd <= 0.0)
        {
            SetStatus("Mốc kết thúc phải lớn hơn 0 giây.");
            return;
        }

        if (_activeStartSeconds.HasValue && candidateEnd <= _activeStartSeconds.Value)
        {
            SetStatus($"Mốc kết thúc ({FormatTimestamp(candidateEnd)}) phải lớn hơn mốc bắt đầu ({FormatTimestamp(_activeStartSeconds.Value)}).");
            return;
        }

        _activeEndSeconds = candidateEnd;
        SyncTimeRangeInputsFromState();
        UpdateTimelineRangeHighlight();
        SetStatus($"Đã đặt mốc kết thúc: {FormatTimestamp(_activeEndSeconds.Value)}.");
    }

    private void ClearTimeRangeButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        _activeStartSeconds = null;
        _activeEndSeconds = null;
        SyncTimeRangeInputsFromState();
        UpdateTimelineRangeHighlight();
        SetStatus("Đã đặt khoảng thời gian vùng chọn về Toàn video.");
    }

    private void TimeRangeBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (StartTimePlaceholder != null)
        {
            StartTimePlaceholder.Visibility = string.IsNullOrEmpty(StartTimeBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }

        if (EndTimePlaceholder != null)
        {
            EndTimePlaceholder.Visibility = string.IsNullOrEmpty(EndTimeBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }

        if (_isUpdatingTimeRangeInputs)
        {
            return;
        }

        if (TryValidateCurrentTimeRange(out var startSec, out var endSec, out _))
        {
            _activeStartSeconds = startSec;
            _activeEndSeconds = endSec;
            UpdateTimelineRangeHighlight();
        }
    }

    private void TimeRangeBox_LostFocus(object sender, RoutedEventArgs e)
    {
        if (_isUpdatingTimeRangeInputs || string.IsNullOrWhiteSpace(_videoPath))
        {
            return;
        }

        CommitTimeRangeInputs(showErrorStatus: true);
    }

    private void TimeRangeBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter)
        {
            CommitTimeRangeInputs(showErrorStatus: true);
            Keyboard.ClearFocus();
            e.Handled = true;
        }
    }

    private bool CommitTimeRangeInputs(bool showErrorStatus)
    {
        if (!TryValidateCurrentTimeRange(out var startSec, out var endSec, out var errorMessage))
        {
            if (showErrorStatus && !string.IsNullOrWhiteSpace(errorMessage))
            {
                SetStatus(errorMessage);
            }
            return false;
        }

        _activeStartSeconds = startSec;
        _activeEndSeconds = endSec;
        SyncTimeRangeInputsFromState();
        UpdateTimelineRangeHighlight();
        return true;
    }

    private void SyncTimeRangeInputsFromState()
    {
        _isUpdatingTimeRangeInputs = true;
        try
        {
            if (StartTimeBox != null)
            {
                StartTimeBox.Text = _activeStartSeconds.HasValue
                    ? FormatEditableTimestamp(_activeStartSeconds.Value)
                    : string.Empty;
            }

            if (EndTimeBox != null)
            {
                EndTimeBox.Text = _activeEndSeconds.HasValue
                    ? FormatEditableTimestamp(_activeEndSeconds.Value)
                    : string.Empty;
            }
        }
        finally
        {
            _isUpdatingTimeRangeInputs = false;
        }

        if (StartTimePlaceholder != null)
        {
            StartTimePlaceholder.Visibility = string.IsNullOrEmpty(StartTimeBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }

        if (EndTimePlaceholder != null)
        {
            EndTimePlaceholder.Visibility = string.IsNullOrEmpty(EndTimeBox?.Text)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }
    }

    private void UpdateTimeRangeControlsEnabled()
    {
        var hasVideo = !string.IsNullOrWhiteSpace(_videoPath) && _videoDurationSeconds > 0.0;
        var enabled = !_isProcessing && !_isAutoDetecting && hasVideo;

        if (SetStartTimeButton != null) SetStartTimeButton.IsEnabled = enabled;
        if (SetEndTimeButton != null) SetEndTimeButton.IsEnabled = enabled;
        if (ClearTimeRangeButton != null) ClearTimeRangeButton.IsEnabled = enabled;
        if (StartTimeBox != null) StartTimeBox.IsEnabled = enabled;
        if (EndTimeBox != null) EndTimeBox.IsEnabled = enabled;
    }

    private void UpdateTimelineRangeHighlight()
    {
        if (TimelineRangeHighlightCanvas != null)
        {
            for (var i = TimelineRangeHighlightCanvas.Children.Count - 1; i >= 0; i--)
            {
                if (!ReferenceEquals(TimelineRangeHighlightCanvas.Children[i], TimelineRangeHighlightBar))
                {
                    TimelineRangeHighlightCanvas.Children.RemoveAt(i);
                }
            }
        }

        var cachedSegments = _activeTrackCache?.Regions
            .SelectMany(r => r.Segments)
            .Where(s => s.EndSeconds > s.StartSeconds)
            .OrderBy(s => s.StartSeconds)
            .ToList();

        if (ActiveRangeSummaryText != null)
        {
            if (cachedSegments is { Count: > 1 })
            {
                ActiveRangeSummaryText.Text = $"Đã quét: {cachedSegments.Count} đoạn ({FormatTimeRangeLabel(cachedSegments[0].StartSeconds, cachedSegments[^1].EndSeconds)})";
                ActiveRangeSummaryText.Foreground = SavedChipTextBrush;
            }
            else
            {
                var hasRange = _activeStartSeconds.HasValue || _activeEndSeconds.HasValue;
                ActiveRangeSummaryText.Text = $"Khoảng chọn: {FormatTimeRangeLabel(_activeStartSeconds, _activeEndSeconds)}";
                ActiveRangeSummaryText.Foreground = hasRange ? SavedChipTextBrush : (Brush)FindResource("MutedBrush");
            }
        }

        if (TimelineRangeHighlightCanvas == null || TimelineRangeHighlightBar == null)
        {
            return;
        }

        var trackWidth = TimelineRangeHighlightCanvas.ActualWidth;
        if (_videoDurationSeconds <= 0.01 || trackWidth <= 1.0)
        {
            TimelineRangeHighlightBar.Visibility = Visibility.Collapsed;
            return;
        }

        if (cachedSegments is { Count: > 0 } && !_activeStartSeconds.HasValue && !_activeEndSeconds.HasValue)
        {
            TimelineRangeHighlightBar.Visibility = Visibility.Collapsed;
            foreach (var seg in cachedSegments)
            {
                var sSec = Math.Clamp(seg.StartSeconds, 0.0, _videoDurationSeconds);
                var eSec = Math.Clamp(seg.EndSeconds, sSec, _videoDurationSeconds);
                var left = (sSec / _videoDurationSeconds) * trackWidth;
                var width = Math.Max(4.0, ((eSec - sSec) / _videoDurationSeconds) * trackWidth);
                if (left + width > trackWidth)
                {
                    width = Math.Max(4.0, trackWidth - left);
                }

                var segBar = new Border
                {
                    Height = 4,
                    Width = width,
                    CornerRadius = new CornerRadius(2),
                    Background = SavedBoxStrokeBrush
                };
                Canvas.SetLeft(segBar, left);
                Canvas.SetTop(segBar, 0);
                TimelineRangeHighlightCanvas.Children.Add(segBar);
            }
            return;
        }

        if (!_activeStartSeconds.HasValue && !_activeEndSeconds.HasValue)
        {
            TimelineRangeHighlightBar.Visibility = Visibility.Collapsed;
            return;
        }

        var startSec = Math.Clamp(_activeStartSeconds ?? 0.0, 0.0, _videoDurationSeconds);
        var endSec = Math.Clamp(_activeEndSeconds ?? _videoDurationSeconds, startSec, _videoDurationSeconds);

        var barLeft = (startSec / _videoDurationSeconds) * trackWidth;
        var barWidth = Math.Max(4.0, ((endSec - startSec) / _videoDurationSeconds) * trackWidth);
        if (barLeft + barWidth > trackWidth)
        {
            barWidth = Math.Max(4.0, trackWidth - barLeft);
        }

        Canvas.SetLeft(TimelineRangeHighlightBar, barLeft);
        Canvas.SetTop(TimelineRangeHighlightBar, 0);
        TimelineRangeHighlightBar.Width = barWidth;
        TimelineRangeHighlightBar.Visibility = Visibility.Visible;
    }

    private bool TryValidateCurrentTimeRange(out double? startSec, out double? endSec, out string? errorMessage)
    {
        startSec = null;
        endSec = null;
        errorMessage = null;

        if (!TryParseFlexibleTimestamp(StartTimeBox?.Text, out startSec, out var startErr))
        {
            errorMessage = $"Ô 'Từ' không hợp lệ: {startErr}";
            return false;
        }

        if (!TryParseFlexibleTimestamp(EndTimeBox?.Text, out endSec, out var endErr))
        {
            errorMessage = $"Ô 'Đến' không hợp lệ: {endErr}";
            return false;
        }

        if (startSec.HasValue && startSec.Value < 0.0)
        {
            errorMessage = "Thời điểm bắt đầu phải lớn hơn hoặc bằng 0 giây.";
            return false;
        }

        if (endSec.HasValue && endSec.Value <= 0.0)
        {
            errorMessage = "Thời điểm kết thúc phải lớn hơn 0 giây.";
            return false;
        }

        if (_videoDurationSeconds > 0.0)
        {
            if (startSec.HasValue && startSec.Value >= _videoDurationSeconds)
            {
                errorMessage = $"Thời điểm bắt đầu ({FormatEditableTimestamp(startSec.Value)}) phải nhỏ hơn thời lượng video ({FormatTimestamp(_videoDurationSeconds)}).";
                return false;
            }

            if (endSec.HasValue && endSec.Value > _videoDurationSeconds + 0.05)
            {
                errorMessage = $"Thời điểm kết thúc ({FormatEditableTimestamp(endSec.Value)}) vượt quá thời lượng video ({FormatTimestamp(_videoDurationSeconds)}).";
                return false;
            }

            if (endSec.HasValue && endSec.Value > _videoDurationSeconds)
            {
                endSec = Math.Round(_videoDurationSeconds, 3);
            }
        }

        if (startSec.HasValue && endSec.HasValue && startSec.Value >= endSec.Value)
        {
            errorMessage = $"Khoảng thời gian chưa hợp lệ: 'Từ' ({FormatEditableTimestamp(startSec.Value)}) phải nhỏ hơn 'Đến' ({FormatEditableTimestamp(endSec.Value)}).";
            return false;
        }

        if (startSec.HasValue) startSec = Math.Round(startSec.Value, 3);
        if (endSec.HasValue) endSec = Math.Round(endSec.Value, 3);
        return true;
    }

    private static bool TryParseFlexibleTimestamp(string? raw, out double? seconds, out string? errorMessage)
    {
        seconds = null;
        errorMessage = null;

        if (string.IsNullOrWhiteSpace(raw))
        {
            return true;
        }

        var text = raw.Trim().Replace(',', '.');
        if (!text.Contains(':'))
        {
            if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed) &&
                double.IsFinite(parsed) && parsed >= 0.0)
            {
                seconds = parsed;
                return true;
            }

            errorMessage = "nhập số giây (vd: 12.5) hoặc mm:ss (vd: 00:12).";
            return false;
        }

        var parts = text.Split(':');
        if (parts.Length == 2)
        {
            if (int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out var mins) &&
                double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var secs) &&
                mins >= 0 && double.IsFinite(secs) && secs >= 0.0 && secs < 60.0)
            {
                seconds = (mins * 60.0) + secs;
                return true;
            }

            errorMessage = "định dạng mm:ss chưa đúng (phút >= 0, giây từ 0 đến 59.9).";
            return false;
        }

        if (parts.Length == 3)
        {
            if (int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out var hours) &&
                int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out var mins) &&
                double.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out var secs) &&
                hours >= 0 && mins >= 0 && mins < 60 && double.IsFinite(secs) && secs >= 0.0 && secs < 60.0)
            {
                seconds = (hours * 3600.0) + (mins * 60.0) + secs;
                return true;
            }

            errorMessage = "định dạng hh:mm:ss chưa đúng.";
            return false;
        }

        errorMessage = "nhập dạng ss, mm:ss hoặc hh:mm:ss.";
        return false;
    }

    private static string FormatEditableTimestamp(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < 0)
        {
            seconds = 0;
        }

        var hasFraction = Math.Abs(seconds - Math.Round(seconds)) >= 0.05;
        var ts = TimeSpan.FromSeconds(seconds);
        if (ts.TotalHours >= 1)
        {
            return hasFraction ? ts.ToString(@"hh\:mm\:ss\.f") : ts.ToString(@"hh\:mm\:ss");
        }

        return hasFraction ? ts.ToString(@"mm\:ss\.f") : ts.ToString(@"mm\:ss");
    }

    private string FormatTimeRangeLabel(double? startSec, double? endSec)
    {
        if (!startSec.HasValue && !endSec.HasValue)
        {
            return "Toàn video";
        }

        var startLabel = FormatEditableTimestamp(startSec ?? 0.0);
        var endLabel = endSec.HasValue
            ? FormatEditableTimestamp(endSec.Value)
            : (_videoDurationSeconds > 0.0 ? FormatTimestamp(_videoDurationSeconds) : "Hết");
        return $"{startLabel}–{endLabel}";
    }

    private static bool IsBoxActiveAtTime(WatermarkBox box, double currentSeconds)
    {
        var afterStart = !box.StartSeconds.HasValue || currentSeconds >= box.StartSeconds.Value - 0.05;
        var beforeEnd = !box.EndSeconds.HasValue || currentSeconds <= box.EndSeconds.Value + 0.05;
        return afterStart && beforeEnd;
    }

    #endregion

    #region Interactive Mouse Bounding Box Drawing & Multi-Box Management

    private void PreviewCanvas_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting || PreviewImage.Source == null || PreviewCanvas.ActualWidth <= 0 || PreviewCanvas.ActualHeight <= 0)
        {
            return;
        }

        if (e.LeftButton == MouseButtonState.Pressed)
        {
            _isDrawing = true;
            _startPoint = e.GetPosition(PreviewCanvas);

            Canvas.SetLeft(SelectionRectangle, _startPoint.X);
            Canvas.SetTop(SelectionRectangle, _startPoint.Y);
            SelectionRectangle.Width = 0;
            SelectionRectangle.Height = 0;
            SelectionRectangle.Visibility = Visibility.Visible;

            PreviewCanvas.CaptureMouse();
            e.Handled = true;
        }
    }

    private void PreviewCanvas_MouseMove(object sender, MouseEventArgs e)
    {
        if (_isDrawing)
        {
            UpdateSelectionFromPoint(e.GetPosition(PreviewCanvas));
            e.Handled = true;
        }
    }

    private void PreviewCanvas_MouseUp(object sender, MouseButtonEventArgs e)
    {
        if (_isDrawing)
        {
            UpdateSelectionFromPoint(e.GetPosition(PreviewCanvas));
            _isDrawing = false;
            PreviewCanvas.ReleaseMouseCapture();
            e.Handled = true;
            ClearActiveTrackCache();

            if (SelectionRectangle.Width < 6 || SelectionRectangle.Height < 6)
            {
                // A click still creates a small usable selection, clamped inside the frame.
                var left = Math.Clamp(Canvas.GetLeft(SelectionRectangle), 0, PreviewCanvas.ActualWidth);
                var top = Math.Clamp(Canvas.GetTop(SelectionRectangle), 0, PreviewCanvas.ActualHeight);
                SelectionRectangle.Width = Math.Min(Math.Max(SelectionRectangle.Width, 20), PreviewCanvas.ActualWidth - left);
                SelectionRectangle.Height = Math.Min(Math.Max(SelectionRectangle.Height, 20), PreviewCanvas.ActualHeight - top);
                ConvertCanvasToTargetCoordinates(
                    left,
                    top,
                    SelectionRectangle.Width,
                    SelectionRectangle.Height);
            }
        }
    }

    private void UpdateSelectionFromPoint(Point point)
    {
        var clampedX = Math.Clamp(point.X, 0, PreviewCanvas.ActualWidth);
        var clampedY = Math.Clamp(point.Y, 0, PreviewCanvas.ActualHeight);
        var x = Math.Min(_startPoint.X, clampedX);
        var y = Math.Min(_startPoint.Y, clampedY);
        var w = Math.Abs(clampedX - _startPoint.X);
        var h = Math.Abs(clampedY - _startPoint.Y);

        Canvas.SetLeft(SelectionRectangle, x);
        Canvas.SetTop(SelectionRectangle, y);
        SelectionRectangle.Width = w;
        SelectionRectangle.Height = h;
        ConvertCanvasToTargetCoordinates(x, y, w, h);
    }

    private void ConvertCanvasToTargetCoordinates(double cx, double cy, double cw, double ch)
    {
        if (PreviewCanvas.ActualWidth <= 0 || PreviewCanvas.ActualHeight <= 0)
        {
            return;
        }

        var scaleX = (double)_originalWidth / PreviewCanvas.ActualWidth;
        var scaleY = (double)_originalHeight / PreviewCanvas.ActualHeight;

        _targetX = (int)Math.Round(cx * scaleX);
        _targetY = (int)Math.Round(cy * scaleY);
        _targetW = (int)Math.Round(cw * scaleX);
        _targetH = (int)Math.Round(ch * scaleY);

        _targetX = Math.Clamp(_targetX, 0, _originalWidth - 1);
        _targetY = Math.Clamp(_targetY, 0, _originalHeight - 1);
        _targetW = Math.Clamp(_targetW, 1, _originalWidth - _targetX);
        _targetH = Math.Clamp(_targetH, 1, _originalHeight - _targetY);

        UpdateCoordinatesLabel();
    }

    private void UpdateSelectionVisualFromTarget()
    {
        if (PreviewCanvas.ActualWidth <= 0 || PreviewCanvas.ActualHeight <= 0 || _originalWidth <= 0 || _originalHeight <= 0)
        {
            return;
        }

        var scaleX = PreviewCanvas.ActualWidth / _originalWidth;
        var scaleY = PreviewCanvas.ActualHeight / _originalHeight;

        var cx = _targetX * scaleX;
        var cy = _targetY * scaleY;
        var cw = _targetW * scaleX;
        var ch = _targetH * scaleY;

        Canvas.SetLeft(SelectionRectangle, cx);
        Canvas.SetTop(SelectionRectangle, cy);
        SelectionRectangle.Width = Math.Max(cw, 0);
        SelectionRectangle.Height = Math.Max(ch, 0);
        SelectionRectangle.Visibility = cw > 0 && ch > 0 ? Visibility.Visible : Visibility.Collapsed;

        UpdateCoordinatesLabel();
    }

    private void UpdateCoordinatesLabel()
    {
        if (CoordinatesText == null)
        {
            return;
        }

        var extra = _savedBoxes.Count > 0 ? $" (+{_savedBoxes.Count} vùng đã lưu)" : string.Empty;
        CoordinatesText.Text = $"Vùng chọn: x={_targetX}, y={_targetY}, w={_targetW}, h={_targetH}{extra}";

        if (AutoDetectRoiButton != null)
        {
            AutoDetectRoiButton.IsEnabled = !_isProcessing
                && !_isAutoDetecting
                && !string.IsNullOrWhiteSpace(_videoPath)
                && _targetW > 4
                && _targetH > 4;
        }
    }

    private void AddBoxButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        if (string.IsNullOrWhiteSpace(_videoPath) || _targetW <= 4 || _targetH <= 4)
        {
            SetStatus("Hãy nạp video và khoanh một vùng logo trước khi lưu vùng phụ.");
            return;
        }

        if (_savedBoxes.Count >= MaxSavedBoxes)
        {
            SetStatus($"Đã đạt tối đa {MaxSavedBoxes} vùng lưu đồng thời.");
            return;
        }

        if (!TryValidateCurrentTimeRange(out var startSec, out var endSec, out var rangeError))
        {
            SetStatus(rangeError ?? "Khoảng thời gian chưa hợp lệ.");
            MessageBox.Show(
                this,
                rangeError ?? "Khoảng thời gian chưa hợp lệ.",
                "Khoảng giây chưa hợp lệ",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        var box = ClampToVideo(new WatermarkBox(_targetX, _targetY, _targetW, _targetH, startSec, endSec));
        if (_savedBoxes.Contains(box))
        {
            SetStatus("Vùng chọn cùng khoảng thời gian này đã có trong danh sách vùng lưu.");
            return;
        }

        _savedBoxes.Add(box);
        RefreshSavedBoxesUi();
        var rangeText = FormatTimeRangeLabel(box.StartSeconds, box.EndSeconds);
        SetStatus($"Đã lưu Vùng {_savedBoxes.Count} ({box.X}, {box.Y}, {box.W}x{box.H} · {rangeText}). Bạn có thể khoanh thêm vùng tiếp theo.");
    }

    private void ClearBoxesButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        _savedBoxes.Clear();
        _detectedBoxNotes.Clear();
        ClearActiveTrackCache();
        RefreshSavedBoxesUi();
        UpdateTimelineRangeHighlight();
        SetStatus("Đã xóa tất cả vùng phụ đã lưu.");
    }

    private void RemoveSavedBox_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        if (sender is Button btn && btn.Tag is int index && index >= 0 && index < _savedBoxes.Count)
        {
            var removed = _savedBoxes[index];
            _savedBoxes.RemoveAt(index);
            _detectedBoxNotes.Remove(removed);
            if (_activeTrackCache != null && index < _activeTrackCache.Regions.Count)
            {
                _activeTrackCache = WatermarkRemoverService.RemoveRegionFromTrackCache(_activeTrackCache, index);
            }
            else
            {
                ClearActiveTrackCache();
            }

            var removedWasActive =
                _targetX == removed.X &&
                _targetY == removed.Y &&
                _targetW == removed.W &&
                _targetH == removed.H &&
                Nullable.Equals(_activeStartSeconds, removed.StartSeconds) &&
                Nullable.Equals(_activeEndSeconds, removed.EndSeconds);

            if (removedWasActive)
            {
                if (_savedBoxes.Count > 0)
                {
                    var next = _savedBoxes[0];
                    _targetX = next.X;
                    _targetY = next.Y;
                    _targetW = next.W;
                    _targetH = next.H;
                    _activeStartSeconds = next.StartSeconds;
                    _activeEndSeconds = next.EndSeconds;
                }
                else
                {
                    _targetX = 0;
                    _targetY = 0;
                    _targetW = 0;
                    _targetH = 0;
                    _activeStartSeconds = null;
                    _activeEndSeconds = null;
                }

                SyncTimeRangeInputsFromState();
                UpdateSelectionVisualFromTarget();
                UpdateTimelineRangeHighlight();
            }

            RefreshSavedBoxesUi();
            UpdateTimelineRangeHighlight();
            SetStatus($"Đã gỡ Vùng {index + 1}. Còn {_savedBoxes.Count} vùng phụ.");
        }
    }

    private void SelectSavedBox_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting || string.IsNullOrWhiteSpace(_videoPath))
        {
            return;
        }

        if (sender is not Button btn || btn.Tag is not int index || index < 0 || index >= _savedBoxes.Count)
        {
            return;
        }

        var box = _savedBoxes[index];
        var maxDur = Math.Max(_videoDurationSeconds, 0.0);
        double targetSec = _refTimeSeconds;

        int drawX = box.X;
        int drawY = box.Y;
        int drawW = box.W;
        int drawH = box.H;

        TrackRegionTimeline? trackedRegion = (_activeTrackCache != null && index < _activeTrackCache.Regions.Count)
            ? _activeTrackCache.Regions[index]
            : null;

        if (trackedRegion != null && trackedRegion.Segments.Count > 0)
        {
            // Nếu vùng có nhiều đoạn và đang đứng trong 1 đoạn, bấm tiếp để nhảy sang đoạn kế tiếp kiểm tra.
            var segs = trackedRegion.Segments;
            var pickedSeg = segs[0];
            if (segs.Count > 1)
            {
                var curSegIdx = -1;
                for (int s = 0; s < segs.Count; s++)
                {
                    if (_refTimeSeconds >= segs[s].StartSeconds - 0.15 && _refTimeSeconds <= segs[s].EndSeconds + 0.15)
                    {
                        curSegIdx = s;
                        break;
                    }
                }
                pickedSeg = curSegIdx >= 0 ? segs[(curSegIdx + 1) % segs.Count] : segs[0];
            }

            var segDur = Math.Max(0.0, pickedSeg.EndSeconds - pickedSeg.StartSeconds);
            targetSec = Math.Clamp(pickedSeg.StartSeconds + Math.Min(0.4, segDur * 0.35), 0.0, maxDur);

            if (trackedRegion.FrameCount > 0)
            {
                var frameIdx = (int)Math.Round(targetSec * _activeTrackCache!.Fps);
                if (trackedRegion.TryGetFrame(frameIdx, out var tx, out var ty, out var tw, out var th) && tw > 4 && th > 4)
                {
                    drawX = tx;
                    drawY = ty;
                    drawW = tw;
                    drawH = th;
                }
            }
        }
        else if (box.StartSeconds.HasValue)
        {
            var endSec = box.EndSeconds ?? maxDur;
            var span = Math.Max(0.0, endSec - box.StartSeconds.Value);
            targetSec = Math.Clamp(box.StartSeconds.Value + (span >= 0.4 ? 0.1 : 0.0), 0.0, maxDur);
        }
        else if (box.EndSeconds.HasValue)
        {
            targetSec = Math.Clamp(box.EndSeconds.Value * 0.5, 0.0, maxDur);
        }

        _targetX = drawX;
        _targetY = drawY;
        _targetW = drawW;
        _targetH = drawH;
        _activeStartSeconds = box.StartSeconds;
        _activeEndSeconds = box.EndSeconds;

        SyncTimeRangeInputsFromState();
        UpdateSelectionVisualFromTarget();
        UpdateTimelineRangeHighlight();

        _refTimeSeconds = Math.Clamp(targetSec, 0.0, maxDur);
        _previewDebounceTimer.Stop();
        if (PreviewTimeSlider != null)
        {
            _isUpdatingPreviewSlider = true;
            try
            {
                PreviewTimeSlider.Value = Math.Clamp(_refTimeSeconds, PreviewTimeSlider.Minimum, PreviewTimeSlider.Maximum);
            }
            finally
            {
                _isUpdatingPreviewSlider = false;
            }
        }

        UpdatePreviewTimeText();
        RenderSavedBoxesOnCanvas();
        SetStatus($"Đang xem Vùng {index + 1} tại {FormatTimestamp(_refTimeSeconds)} (x={_targetX}, y={_targetY}, w={_targetW}, h={_targetH}).");
        _ = LoadPreviewFrameAtAsync(_refTimeSeconds, isInitialLoad: false);
    }

    private void RefreshSavedBoxesUi()
    {
        UpdateCoordinatesLabel();

        var isBusy = _isProcessing || _isAutoDetecting;
        if (ClearBoxesButton != null)
        {
            ClearBoxesButton.IsEnabled = !isBusy && _savedBoxes.Count > 0;
        }

        if (SavedBoxesWrapPanel != null)
        {
            SavedBoxesWrapPanel.Children.Clear();
            SavedBoxesWrapPanel.Visibility = _savedBoxes.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

            for (int i = 0; i < _savedBoxes.Count; i++)
            {
                var box = _savedBoxes[i];
                var rangeLabel = FormatTimeRangeLabel(box.StartSeconds, box.EndSeconds);
                var noteSuffix = _detectedBoxNotes.TryGetValue(box, out var note) && !string.IsNullOrWhiteSpace(note)
                    ? $" · {note}"
                    : string.Empty;
                var chipBorder = new Border
                {
                    Background = SavedChipBgBrush,
                    BorderBrush = SavedChipBorderBrush,
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(7),
                    Padding = new Thickness(6, 2, 4, 2),
                    Margin = new Thickness(0, 0, 5, 5),
                    ToolTip = $"Bấm để tua video tới Vùng {i + 1}: x={box.X}, y={box.Y}, w={box.W}, h={box.H} · {rangeLabel}{noteSuffix}"
                };

                var row = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
                var selectBtn = new Button
                {
                    Content = $"Vùng {i + 1} ({rangeLabel})",
                    Tag = i,
                    FontSize = 10.5,
                    FontWeight = FontWeights.SemiBold,
                    Foreground = SavedChipTextBrush,
                    Background = Brushes.Transparent,
                    BorderThickness = new Thickness(0),
                    Padding = new Thickness(1, 0, 5, 0),
                    VerticalAlignment = VerticalAlignment.Center,
                    Cursor = Cursors.Hand,
                    IsEnabled = !isBusy,
                    ToolTip = $"Bấm để nhảy tới mốc giây của Vùng {i + 1} và kiểm tra vị trí trên khung hình"
                };
                System.Windows.Automation.AutomationProperties.SetName(selectBtn, $"Xem Vùng {i + 1} ({rangeLabel})");
                selectBtn.Click += SelectSavedBox_Click;
                row.Children.Add(selectBtn);

                var removeBtn = new Button
                {
                    Content = "✕",
                    Tag = i,
                    FontSize = 9.5,
                    Padding = new Thickness(3, 0, 3, 0),
                    MinWidth = 16,
                    MinHeight = 16,
                    Background = Brushes.Transparent,
                    BorderThickness = new Thickness(0),
                    Foreground = SavedChipTextBrush,
                    Cursor = Cursors.Hand,
                    IsEnabled = !isBusy,
                    ToolTip = $"Xóa Vùng {i + 1}"
                };
                removeBtn.Click += RemoveSavedBox_Click;
                row.Children.Add(removeBtn);

                chipBorder.Child = row;
                SavedBoxesWrapPanel.Children.Add(chipBorder);
            }
        }

        RenderSavedBoxesOnCanvas();
    }

    private void RenderSavedBoxesOnCanvas()
    {
        if (SavedBoxesCanvas == null)
        {
            return;
        }

        SavedBoxesCanvas.Children.Clear();

        if (_savedBoxes.Count == 0 || _originalWidth <= 0 || _originalHeight <= 0)
        {
            return;
        }

        var canvasW = SavedBoxesCanvas.ActualWidth > 0 ? SavedBoxesCanvas.ActualWidth : SavedBoxesCanvas.Width;
        var canvasH = SavedBoxesCanvas.ActualHeight > 0 ? SavedBoxesCanvas.ActualHeight : SavedBoxesCanvas.Height;
        if (canvasW <= 0 || canvasH <= 0)
        {
            return;
        }

        var scaleX = canvasW / _originalWidth;
        var scaleY = canvasH / _originalHeight;

        for (int i = 0; i < _savedBoxes.Count; i++)
        {
            var box = _savedBoxes[i];
            int drawX = box.X;
            int drawY = box.Y;
            int drawW = box.W;
            int drawH = box.H;
            bool isActiveAtCurrentTime = IsBoxActiveAtTime(box, _refTimeSeconds);

            if (_activeTrackCache != null && i < _activeTrackCache.Regions.Count && _activeTrackCache.Regions[i].FrameCount > 0)
            {
                var frameIdx = (int)Math.Round(Math.Max(0.0, _refTimeSeconds) * _activeTrackCache.Fps);
                isActiveAtCurrentTime = _activeTrackCache.Regions[i].TryGetFrame(frameIdx, out var tx, out var ty, out var tw, out var th);
                if (isActiveAtCurrentTime && tw > 4 && th > 4)
                {
                    drawX = tx;
                    drawY = ty;
                    drawW = tw;
                    drawH = th;
                }
            }

            var boxOpacity = isActiveAtCurrentTime ? 1.0 : 0.22;

            var rx = drawX * scaleX;
            var ry = drawY * scaleY;
            var rw = Math.Max(drawW * scaleX, 2);
            var rh = Math.Max(drawH * scaleY, 2);

            var rect = new Rectangle
            {
                Width = rw,
                Height = rh,
                Stroke = SavedBoxStrokeBrush,
                StrokeThickness = 2.2,
                Fill = SavedBoxFillBrush,
                Opacity = boxOpacity
            };
            Canvas.SetLeft(rect, rx);
            Canvas.SetTop(rect, ry);
            SavedBoxesCanvas.Children.Add(rect);

            var tagBorder = new Border
            {
                Background = SavedBadgeBgBrush,
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(5, 1, 5, 1),
                Opacity = boxOpacity,
                Child = new TextBlock
                {
                    Text = (i + 1).ToString(),
                    FontSize = 13,
                    FontWeight = FontWeights.Bold,
                    Foreground = SavedBadgeFgBrush
                }
            };
            Canvas.SetLeft(tagBorder, rx + 2);
            Canvas.SetTop(tagBorder, Math.Max(0, ry - 22));
            SavedBoxesCanvas.Children.Add(tagBorder);
        }
    }

    private WatermarkBox ClampToVideo(WatermarkBox box)
    {
        var safeX = Math.Clamp(box.X, 0, Math.Max(0, _originalWidth - 2));
        var safeY = Math.Clamp(box.Y, 0, Math.Max(0, _originalHeight - 2));
        var safeW = Math.Clamp(box.W, 2, Math.Max(2, _originalWidth - safeX));
        var safeH = Math.Clamp(box.H, 2, Math.Max(2, _originalHeight - safeY));
        return new WatermarkBox(safeX, safeY, safeW, safeH, box.StartSeconds, box.EndSeconds);
    }

    private List<WatermarkBox> BuildBoxesForRun(double? activeStartSeconds, double? activeEndSeconds)
    {
        var boxes = new List<WatermarkBox>();
        var seen = new HashSet<WatermarkBox>();

        foreach (var saved in _savedBoxes)
        {
            if (saved.W > 4 && saved.H > 4)
            {
                var clamped = ClampToVideo(saved);
                if (seen.Add(clamped))
                {
                    boxes.Add(clamped);
                }
            }
        }

        if (_targetW > 4 && _targetH > 4)
        {
            var active = ClampToVideo(new WatermarkBox(
                _targetX,
                _targetY,
                _targetW,
                _targetH,
                activeStartSeconds,
                activeEndSeconds));
            if (seen.Add(active))
            {
                boxes.Add(active);
            }
        }

        return boxes;
    }

    #endregion

    #region Corner Preset Quick Selectors & Motion Radio Handler

    private void TopLeftButton_Click(object sender, RoutedEventArgs e) => SetCornerPreset(CornerPreset.TopLeft);

    private void TopRightButton_Click(object sender, RoutedEventArgs e) => SetCornerPreset(CornerPreset.TopRight);

    private void BottomLeftButton_Click(object sender, RoutedEventArgs e) => SetCornerPreset(CornerPreset.BottomLeft);

    private void BottomRightButton_Click(object sender, RoutedEventArgs e) => SetCornerPreset(CornerPreset.BottomRight);

    private void WatermarkMotionRadio_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded || _isProcessing || _isAutoDetecting)
        {
            return;
        }

        if (DynamicWatermarkRadio?.IsChecked == true)
        {
            SetStatus($"Chế độ Chuyển động: khung mẫu đang đặt tại {FormatTimestamp(_refTimeSeconds)}. Tua thanh dưới ảnh nếu cần chọn khung thấy rõ logo nhất.");
        }
    }

    private async void AutoDetectButton_Click(object sender, RoutedEventArgs e)
    {
        await RunAutoDetectAsync(roiFilterBox: null);
    }

    private async void AutoDetectRoiButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        if (string.IsNullOrWhiteSpace(_videoPath) || !File.Exists(_videoPath))
        {
            MessageBox.Show(
                this,
                "Vui lòng chọn một tệp video trước khi nhận diện trong vùng khoanh.",
                "Chưa chọn video",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        if (_targetW <= 4 || _targetH <= 4)
        {
            SetStatus("Hãy dùng chuột khoanh vùng trên khung hình trước khi quét trong vùng khoanh.");
            return;
        }

        var roiBox = ClampToVideo(new WatermarkBox(_targetX, _targetY, _targetW, _targetH));
        if (roiBox.W <= 4 || roiBox.H <= 4)
        {
            SetStatus("Vùng khoanh quá nhỏ để tự nhận diện.");
            return;
        }

        await RunAutoDetectAsync(roiFilterBox: roiBox);
    }

    private static bool BoxesOverlapSignificantly(WatermarkBox existingBox, WatermarkBox roiBox)
    {
        var ix0 = Math.Max(existingBox.X, roiBox.X);
        var iy0 = Math.Max(existingBox.Y, roiBox.Y);
        var ix1 = Math.Min(existingBox.X + existingBox.W, roiBox.X + roiBox.W);
        var iy1 = Math.Min(existingBox.Y + existingBox.H, roiBox.Y + roiBox.H);
        var iw = Math.Max(0, ix1 - ix0);
        var ih = Math.Max(0, iy1 - iy0);
        var inter = (double)iw * ih;
        if (inter <= 0)
        {
            return false;
        }

        var existingArea = Math.Max(1.0, (double)existingBox.W * existingBox.H);
        return (inter / existingArea) >= 0.35;
    }

    private async Task RunAutoDetectAsync(WatermarkBox? roiFilterBox)
    {
        if (_isProcessing || _isAutoDetecting)
        {
            return;
        }

        if (string.IsNullOrWhiteSpace(_videoPath) || !File.Exists(_videoPath))
        {
            MessageBox.Show(
                this,
                "Vui lòng chọn một tệp video trước khi tự nhận diện.",
                "Chưa chọn video",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        CancelAutoDetect();

        var detectCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _autoDetectCts = detectCts;
        var detectToken = detectCts.Token;

        var scope = roiFilterBox.HasValue
            ? AutoDetectScope.FullVideo
            : (AutoDetectCurrentFrameCheckBox?.IsChecked == true
                ? AutoDetectScope.CurrentFrame
                : AutoDetectScope.FullVideo);
        var perfProfile = GetSelectedPerfProfile();
        var refTimeSeconds = _refTimeSeconds;

        SetAutoDetectingState(true);
        ProgressBar.Value = 0;
        ProgressBar.IsIndeterminate = true;
        SetStatus(roiFilterBox is WatermarkBox activeRoi
            ? $"Đang quét toàn bộ video trong vùng đã khoanh ({activeRoi.W}×{activeRoi.H}) để lấy tọa độ watermark..."
            : "Đang tự nhận diện vùng watermark trên video...");

        try
        {
            // Vùng đã khoanh luôn quét hết toàn bộ thời lượng video (timeRange = null) để lấy đủ tọa độ theo thời gian.
            (double? StartSeconds, double? EndSeconds)? scanTimeRange = null;
            if (!roiFilterBox.HasValue
                && TryValidateCurrentTimeRange(out var scanStart, out var scanEnd, out _)
                && (scanStart.HasValue || scanEnd.HasValue))
            {
                scanTimeRange = (scanStart, scanEnd);
            }

            var detectProgress = new InlineProgress<(int Percent, string Status)>(update =>
            {
                if (detectToken.IsCancellationRequested)
                {
                    return;
                }

                Dispatcher.InvokeAsync(() =>
                {
                    if (detectToken.IsCancellationRequested)
                    {
                        return;
                    }

                    ProgressBar.IsIndeterminate = false;
                    ProgressBar.Value = update.Percent;
                    SetStatus($"{update.Percent}% — {update.Status}");
                });
            });

            var result = await _removerService.AutoDetectRegionsAsync(
                _videoPath,
                refTimeSeconds,
                scope,
                perfProfile,
                roiFilterBox,
                saveTrackCache: scope == AutoDetectScope.FullVideo,
                timeRange: scanTimeRange,
                progress: detectProgress,
                detectToken);

            detectToken.ThrowIfCancellationRequested();

            if (!result.Success)
            {
                ProgressBar.IsIndeterminate = false;
                ProgressBar.Value = 0;
                SetStatus(result.ErrorMessage ?? "Không thể tự nhận diện vùng watermark trên video này.");
                return;
            }

            if (result.Regions.Count == 0)
            {
                ProgressBar.IsIndeterminate = false;
                ProgressBar.Value = 0;
                SetStatus(roiFilterBox.HasValue && !string.IsNullOrWhiteSpace(result.SummaryText)
                    ? result.SummaryText
                    : "Không phát hiện watermark nổi bật — bạn có thể thử bật 'Chỉ quét tại khung hình đang xem' hoặc tự khoanh thủ công.");
                return;
            }

            var detectedBoxes = new List<WatermarkBox>(MaxSavedBoxes);
            var detectedNotes = new Dictionary<WatermarkBox, string>();
            var seen = new HashSet<WatermarkBox>();

            foreach (var region in result.Regions)
            {
                double? startSec = region.StartSeconds;
                double? endSec = region.EndSeconds;

                if (_videoDurationSeconds > 0.0)
                {
                    if (startSec.HasValue)
                    {
                        startSec = Math.Round(Math.Clamp(startSec.Value, 0.0, _videoDurationSeconds), 3);
                    }
                    if (endSec.HasValue)
                    {
                        endSec = Math.Round(Math.Clamp(endSec.Value, 0.0, _videoDurationSeconds), 3);
                    }
                    if (startSec.HasValue && endSec.HasValue && endSec.Value <= startSec.Value)
                    {
                        startSec = null;
                        endSec = null;
                    }
                }

                var clamped = ClampToVideo(new WatermarkBox(region.X, region.Y, region.W, region.H, startSec, endSec));
                if (clamped.W <= 4 || clamped.H <= 4 || !seen.Add(clamped))
                {
                    continue;
                }

                detectedBoxes.Add(clamped);

                var pct = (int)Math.Round(Math.Clamp(region.Confidence, 0.0, 1.0) * 100);
                detectedNotes[clamped] = string.IsNullOrWhiteSpace(region.Label)
                    ? $"Độ tin cậy {pct}%"
                    : $"{region.Label} · {pct}%";

                if (detectedBoxes.Count >= MaxSavedBoxes)
                {
                    break;
                }
            }

            if (detectedBoxes.Count == 0)
            {
                ProgressBar.IsIndeterminate = false;
                ProgressBar.Value = 0;
                SetStatus(roiFilterBox.HasValue
                    ? "Không phát hiện watermark nổi bật bên trong vùng bạn đã khoanh."
                    : "Không phát hiện watermark nổi bật — bạn có thể thử bật 'Chỉ quét tại khung hình đang xem' hoặc tự khoanh thủ công.");
                return;
            }

            if (roiFilterBox is WatermarkBox filterRoi)
            {
                // Giữ lại các vùng đã lưu nằm ngoài vùng vừa khoanh; thay các vùng cũ trùng vùng vừa khoanh.
                var preservedBoxes = _savedBoxes
                    .Where(b => !BoxesOverlapSignificantly(b, filterRoi) && !seen.Contains(b))
                    .ToList();
                var preservedNotes = new Dictionary<WatermarkBox, string>(_detectedBoxNotes);

                _savedBoxes.Clear();
                _detectedBoxNotes.Clear();

                foreach (var kept in preservedBoxes)
                {
                    if (_savedBoxes.Count + detectedBoxes.Count >= MaxSavedBoxes && detectedBoxes.Count < MaxSavedBoxes)
                    {
                        continue;
                    }
                    if (_savedBoxes.Count >= MaxSavedBoxes)
                    {
                        break;
                    }
                    _savedBoxes.Add(kept);
                    if (preservedNotes.TryGetValue(kept, out var keptNote))
                    {
                        _detectedBoxNotes[kept] = keptNote;
                    }
                }

                foreach (var box in detectedBoxes)
                {
                    if (_savedBoxes.Count >= MaxSavedBoxes)
                    {
                        break;
                    }
                    _savedBoxes.Add(box);
                    if (detectedNotes.TryGetValue(box, out var note))
                    {
                        _detectedBoxNotes[box] = note;
                    }
                }

                if (preservedBoxes.Count == 0 && !string.IsNullOrWhiteSpace(result.TrackFilePath))
                {
                    ClearActiveTrackCache();
                    _activeTrackCache = WatermarkRemoverService.LoadTrackCache(result.TrackFilePath);
                }
                else
                {
                    ClearActiveTrackCache();
                    WatermarkRemoverService.TryDeleteTrackCacheFiles(result.TrackFilePath);
                }
            }
            else
            {
                _savedBoxes.Clear();
                _detectedBoxNotes.Clear();
                foreach (var box in detectedBoxes)
                {
                    _savedBoxes.Add(box);
                    if (detectedNotes.TryGetValue(box, out var note))
                    {
                        _detectedBoxNotes[box] = note;
                    }
                }

                ClearActiveTrackCache();
                if (!string.IsNullOrWhiteSpace(result.TrackFilePath))
                {
                    _activeTrackCache = WatermarkRemoverService.LoadTrackCache(result.TrackFilePath);
                }
            }

            var primary = detectedBoxes[0];
            _targetX = primary.X;
            _targetY = primary.Y;
            _targetW = primary.W;
            _targetH = primary.H;
            _activeStartSeconds = primary.StartSeconds;
            _activeEndSeconds = primary.EndSeconds;

            if (result.SuggestDynamic)
            {
                if (DynamicWatermarkRadio != null) DynamicWatermarkRadio.IsChecked = true;
            }
            else if (!roiFilterBox.HasValue || _savedBoxes.Count == detectedBoxes.Count)
            {
                if (StaticWatermarkRadio != null) StaticWatermarkRadio.IsChecked = true;
            }

            SyncTimeRangeInputsFromState();
            UpdateSelectionVisualFromTarget();
            RefreshSavedBoxesUi();
            UpdateTimelineRangeHighlight();

            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 100;
            SetStatus(result.SummaryText);
        }
        catch (OperationCanceledException)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            if (!_windowCts.IsCancellationRequested && ReferenceEquals(_autoDetectCts, detectCts))
            {
                SetStatus("Đã hủy tự nhận diện vùng watermark.");
            }
        }
        catch (Exception ex)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus($"Lỗi khi tự nhận diện watermark: {ex.Message}");
        }
        finally
        {
            if (ReferenceEquals(_autoDetectCts, detectCts))
            {
                _autoDetectCts = null;
            }
            detectCts.Dispose();
            SetAutoDetectingState(false);
        }
    }

    private void SetCornerPreset(CornerPreset preset)
    {
        var w = Math.Max((int)(_originalWidth * 0.18), 80);
        var h = Math.Max((int)(_originalHeight * 0.10), 40);
        var padX = Math.Max((int)(_originalWidth * 0.02), 16);
        var padY = Math.Max((int)(_originalHeight * 0.02), 16);

        switch (preset)
        {
            case CornerPreset.TopLeft:
                _targetX = padX;
                _targetY = padY;
                break;

            case CornerPreset.TopRight:
                _targetX = Math.Max(_originalWidth - w - padX, 0);
                _targetY = padY;
                break;

            case CornerPreset.BottomLeft:
                _targetX = padX;
                _targetY = Math.Max(_originalHeight - h - padY, 0);
                break;

            case CornerPreset.BottomRight:
                _targetX = Math.Max(_originalWidth - w - padX, 0);
                _targetY = Math.Max(_originalHeight - h - padY, 0);
                break;
        }

        _targetW = w;
        _targetH = h;

        UpdateSelectionVisualFromTarget();
    }

    #endregion

    #region Watermark Removal Execution

    private async void StartButton_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_videoPath) || !File.Exists(_videoPath))
        {
            MessageBox.Show(
                "Vui lòng chọn một tệp video trước khi bắt đầu.",
                "Chưa chọn video",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        if (!TryValidateCurrentTimeRange(out var activeStartSec, out var activeEndSec, out var rangeError))
        {
            SetStatus(rangeError ?? "Khoảng thời gian chưa hợp lệ.");
            MessageBox.Show(
                this,
                rangeError ?? "Khoảng thời gian chưa hợp lệ.",
                "Khoảng giây chưa hợp lệ",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        _activeStartSeconds = activeStartSec;
        _activeEndSeconds = activeEndSec;
        UpdateTimelineRangeHighlight();

        var boxes = BuildBoxesForRun(activeStartSec, activeEndSec);
        if (boxes.Count == 0)
        {
            MessageBox.Show(
                "Vui lòng khoanh vùng watermark bằng chuột hoặc bấm 4 nút chọn nhanh góc.",
                "Chưa khoanh vùng",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }

        var isFastMode = FastModeRadio.IsChecked == true;
        var isBalancedMode = BalancedModeRadio.IsChecked == true;
        var trackJsonPath = !string.IsNullOrWhiteSpace(_activeTrackCache?.TrackJsonPath)
            && File.Exists(_activeTrackCache.TrackJsonPath)
            ? _activeTrackCache.TrackJsonPath
            : null;
        var isDynamicTracking = DynamicWatermarkRadio.IsChecked == true || trackJsonPath is not null;
        var perfProfile = GetSelectedPerfProfile();
        var refTimeSeconds = _refTimeSeconds;

        var dir = Path.GetDirectoryName(_videoPath) ?? Environment.GetFolderPath(Environment.SpecialFolder.MyVideos);
        var name = Path.GetFileNameWithoutExtension(_videoPath);
        var ext = Path.GetExtension(_videoPath);
        var suffix = isFastMode ? "_clean" : (isBalancedMode ? "_balanced_clean" : "_ai_clean");
        var outputPath = Path.Combine(dir, $"{name}{suffix}{ext}");

        // Kiểm tra tránh trùng file
        var count = 1;
        while (File.Exists(outputPath))
        {
            outputPath = Path.Combine(dir, $"{name}{suffix}_{count}{ext}");
            count++;
        }

        SetProcessingState(true);
        ProgressBar.Value = 0;
        ProgressBar.IsIndeterminate = true;

        var trackingLabel = isDynamicTracking
            ? $"Watermark động (mẫu {FormatTimestamp(refTimeSeconds)})"
            : (boxes.Count > 1 ? $"{boxes.Count} vùng tĩnh đồng thời" : "vùng tĩnh");
        SetStatus(isFastMode
            ? $"Đang khởi chạy Siêu Tốc 2.0 ({trackingLabel})..."
            : (isBalancedMode
                ? $"Đang khởi chạy Cân Bằng 3.5 ({trackingLabel})..."
                : $"Đang khởi chạy AI 3.0 ({trackingLabel})..."));

        var stopwatch = Stopwatch.StartNew();
        string? aiFailureDetails = null;
        var runCts = CancellationTokenSource.CreateLinkedTokenSource(_windowCts.Token);
        _processingCts = runCts;
        var runToken = runCts.Token;

        try
        {
            bool success;

            if (isFastMode)
            {
                string? fastStageDetail = null;
                var fastLogProgress = new InlineProgress<string>(line =>
                {
                    if (runToken.IsCancellationRequested)
                    {
                        return;
                    }

                    if (line.StartsWith("LỖI AI:", StringComparison.Ordinal))
                    {
                        aiFailureDetails ??= line;
                    }

                    int? parsedPercent = null;
                    string? displayStatus = null;
                    if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                    {
                        var parts = line.Split('|', 3);
                        if (parts.Length == 3 && int.TryParse(parts[1], out var percent))
                        {
                            parsedPercent = Math.Clamp(percent, 0, 99);
                            fastStageDetail = parts[2];
                            displayStatus = $"Đang xử lý siêu tốc 2.0: {parsedPercent.Value}% — {parts[2]}";
                        }
                    }
                    else if (line.StartsWith("LUNAMEDIA_WARNING|", StringComparison.Ordinal))
                    {
                        displayStatus = $"Cảnh báo: {line["LUNAMEDIA_WARNING|".Length..]}";
                    }
                    else if (!line.StartsWith("[", StringComparison.Ordinal))
                    {
                        displayStatus = line;
                    }

                    if (displayStatus is not null || parsedPercent.HasValue)
                    {
                        Dispatcher.InvokeAsync(() =>
                        {
                            if (runToken.IsCancellationRequested)
                            {
                                return;
                            }

                            if (parsedPercent.HasValue)
                            {
                                ProgressBar.IsIndeterminate = false;
                                ProgressBar.Value = parsedPercent.Value;
                            }

                            if (displayStatus is not null)
                            {
                                SetStatus(displayStatus);
                            }
                        });
                    }
                });

                var progress = new Progress<double>(p =>
                {
                    if (runToken.IsCancellationRequested)
                    {
                        return;
                    }

                    Dispatcher.InvokeAsync(() =>
                    {
                        if (runToken.IsCancellationRequested)
                        {
                            return;
                        }

                        var pct = (int)Math.Round(Math.Clamp(p * 100, 0, 100));
                        ProgressBar.IsIndeterminate = false;
                        ProgressBar.Value = pct;
                        SetStatus(string.IsNullOrWhiteSpace(fastStageDetail)
                            ? $"Đang xử lý siêu tốc 2.0: {pct}%"
                            : $"Đang xử lý siêu tốc 2.0: {pct}% — {fastStageDetail}");
                    });
                });

                success = await _removerService.RemoveWatermarkFastAsync(
                    _videoPath,
                    outputPath,
                    boxes,
                    isDynamicTracking,
                    refTimeSeconds,
                    progress,
                    fastLogProgress,
                    runToken,
                    perfProfile,
                    trackJsonPath);
            }
            else if (isBalancedMode)
            {
                string? balancedWarning = null;
                var balancedLogProgress = new InlineProgress<string>(line =>
                {
                    if (runToken.IsCancellationRequested)
                    {
                        return;
                    }

                    if (line.StartsWith("LỖI AI:", StringComparison.Ordinal))
                    {
                        aiFailureDetails ??= line;
                    }

                    var statusLine = line;
                    int? parsedPercent = null;
                    if (line.StartsWith("LUNAMEDIA_WARNING|", StringComparison.Ordinal))
                    {
                        balancedWarning = line["LUNAMEDIA_WARNING|".Length..];
                        statusLine = $"Cảnh báo: {balancedWarning}";
                    }
                    else if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                    {
                        var parts = line.Split('|', 3);
                        if (parts.Length == 3 && int.TryParse(parts[1], out var percent))
                        {
                            parsedPercent = Math.Clamp(percent, 0, 99);
                            statusLine = balancedWarning is null
                                ? $"Đang xử lý Cân Bằng 3.5: {parsedPercent.Value}% — {parts[2]}"
                                : $"Đang xử lý Cân Bằng 3.5: {parsedPercent.Value}% — {parts[2]} ({balancedWarning})";
                        }
                    }

                    Dispatcher.InvokeAsync(() =>
                    {
                        if (runToken.IsCancellationRequested)
                        {
                            return;
                        }

                        if (parsedPercent.HasValue)
                        {
                            ProgressBar.IsIndeterminate = false;
                            ProgressBar.Value = parsedPercent.Value;
                        }

                        SetStatus(line.StartsWith("LỖI AI:", StringComparison.Ordinal)
                            ? line
                            : statusLine);
                    });
                });

                success = await _removerService.RemoveWatermarkBalancedAsync(
                    _videoPath,
                    outputPath,
                    boxes,
                    isDynamicTracking,
                    refTimeSeconds,
                    progress: null,
                    balancedLogProgress,
                    runToken,
                    perfProfile,
                    trackJsonPath);
            }
            else
            {
                string? aiWarning = null;
                var logProgress = new InlineProgress<string>(line =>
                {
                    if (runToken.IsCancellationRequested)
                    {
                        return;
                    }

                    // Giữ lỗi đầu tiên: script Python báo nguyên nhân cụ thể trước dòng tổng kết mã thoát.
                    if (line.StartsWith("LỖI AI:", StringComparison.Ordinal))
                    {
                        aiFailureDetails ??= line;
                    }

                    var statusLine = line;
                    int? parsedPercent = null;
                    if (line.StartsWith("LUNAMEDIA_WARNING|", StringComparison.Ordinal))
                    {
                        aiWarning = line["LUNAMEDIA_WARNING|".Length..];
                        statusLine = $"Cảnh báo: {aiWarning}";
                    }
                    else if (line.StartsWith("LUNAMEDIA_PROGRESS|", StringComparison.Ordinal))
                    {
                        var parts = line.Split('|', 3);
                        if (parts.Length == 3 && int.TryParse(parts[1], out var percent))
                        {
                            parsedPercent = Math.Clamp(percent, 0, 99);
                            statusLine = aiWarning is null
                                ? $"Đang xử lý AI 3.0: {parsedPercent.Value}% — {parts[2]}"
                                : $"Đang xử lý AI 3.0: {parsedPercent.Value}% — {parts[2]} ({aiWarning})";
                        }
                    }

                    Dispatcher.InvokeAsync(() =>
                    {
                        if (runToken.IsCancellationRequested)
                        {
                            return;
                        }

                        if (parsedPercent.HasValue)
                        {
                            ProgressBar.IsIndeterminate = false;
                            ProgressBar.Value = parsedPercent.Value;
                        }

                        SetStatus(line.StartsWith("LỖI AI:", StringComparison.Ordinal)
                            ? line
                            : statusLine);
                    });
                });

                success = await _removerService.RemoveWatermarkAiAsync(
                    _videoPath,
                    outputPath,
                    boxes,
                    isDynamicTracking,
                    refTimeSeconds,
                    logProgress,
                    runToken,
                    perfProfile,
                    trackJsonPath);
            }

            runToken.ThrowIfCancellationRequested();
            stopwatch.Stop();

            if (success && File.Exists(outputPath))
            {
                ProgressBar.IsIndeterminate = false;
                ProgressBar.Value = 100;
                SetStatus($"Xong trong {stopwatch.Elapsed.TotalSeconds:F1}s! Đã lưu: {Path.GetFileName(outputPath)}");

                var openResult = MessageBox.Show(
                    $"Xóa watermark thành công trong {stopwatch.Elapsed.TotalSeconds:F1} giây!\n\nĐường dẫn xuất: {outputPath}\n\nBạn có muốn mở thư mục chứa video không?",
                    "Thành công",
                    MessageBoxButton.YesNo,
                    MessageBoxImage.Information);

                if (openResult == MessageBoxResult.Yes)
                {
                    try
                    {
                        Process.Start("explorer.exe", $"/select,\"{outputPath}\"");
                    }
                    catch
                    {
                    }
                }
            }
            else
            {
                if (isFastMode)
                {
                    var fastError = aiFailureDetails ?? "Xử lý thất bại. Hãy kiểm tra vùng chọn, Python/OpenCV hoặc cấu hình FFmpeg.";
                    SetStatus(fastError);
                }
                else
                {
                    var errorDetail = aiFailureDetails ?? "Tiến trình AI thất bại nhưng không trả về chi tiết lỗi.";
                    SetStatus(errorDetail);
                    MessageBox.Show(
                        this,
                        errorDetail,
                        "Lỗi xử lý AI",
                        MessageBoxButton.OK,
                        MessageBoxImage.Error);
                }
            }
        }
        catch (OperationCanceledException)
        {
            ProgressBar.IsIndeterminate = false;
            ProgressBar.Value = 0;
            SetStatus("Đã hủy tiến trình xóa watermark.");
        }
        catch (Exception ex)
        {
            SetStatus($"Lỗi: {ex.Message}");
        }
        finally
        {
            ProgressBar.IsIndeterminate = false;
            if (ReferenceEquals(_processingCts, runCts))
            {
                _processingCts = null;
            }
            runCts.Dispose();
            SetProcessingState(false);
        }
    }

    private void CancelButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isAutoDetecting && _autoDetectCts != null && !_autoDetectCts.IsCancellationRequested)
        {
            CancelButton.IsEnabled = false;
            SetStatus("Đang hủy quá trình quét nhận diện...");
            CancelAutoDetect();
            return;
        }

        var cts = _processingCts;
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

    private void SetStatus(string text)
    {
        StatusText.Text = text;
        StatusText.ToolTip = text;
    }

    private void SetAutoDetectingState(bool isAutoDetecting)
    {
        _isAutoDetecting = isAutoDetecting;
        UpdateInteractionControls();
    }

    private void SetProcessingState(bool isProcessing)
    {
        _isProcessing = isProcessing;
        UpdateInteractionControls();
    }

    private void UpdateInteractionControls()
    {
        var isBusy = _isProcessing || _isAutoDetecting;

        StartButton.IsEnabled = !isBusy;
        CancelButton.Visibility = isBusy ? Visibility.Visible : Visibility.Collapsed;
        CancelButton.IsEnabled = isBusy;
        BrowseButton.IsEnabled = !isBusy;
        PreviewTimeSlider.IsEnabled = !isBusy && _videoDurationSeconds > 0.2;
        UpdateTimeRangeControlsEnabled();
        AddBoxButton.IsEnabled = !isBusy;
        ClearBoxesButton.IsEnabled = !isBusy && _savedBoxes.Count > 0;
        AutoDetectButton.IsEnabled = !isBusy;
        if (AutoDetectRoiButton != null)
        {
            AutoDetectRoiButton.IsEnabled = !isBusy && !string.IsNullOrWhiteSpace(_videoPath) && _targetW > 4 && _targetH > 4;
        }
        AutoDetectCurrentFrameCheckBox.IsEnabled = !isBusy;
        StaticWatermarkRadio.IsEnabled = !isBusy;
        DynamicWatermarkRadio.IsEnabled = !isBusy;
        FastModeRadio.IsEnabled = !isBusy;
        BalancedModeRadio.IsEnabled = !isBusy;
        AiModeRadio.IsEnabled = !isBusy;
        PerfProfileComboBox.IsEnabled = !isBusy;
        TopLeftButton.IsEnabled = !isBusy;
        TopRightButton.IsEnabled = !isBusy;
        BottomLeftButton.IsEnabled = !isBusy;
        BottomRightButton.IsEnabled = !isBusy;

        if (SavedBoxesWrapPanel != null)
        {
            foreach (var child in SavedBoxesWrapPanel.Children)
            {
                if (child is Border border && border.Child is StackPanel panel)
                {
                    foreach (var item in panel.Children)
                    {
                        if (item is Button btn)
                        {
                            btn.IsEnabled = !isBusy;
                        }
                    }
                }
            }
        }
    }

    #endregion
}
