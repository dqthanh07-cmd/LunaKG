using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using LunaMedia.Player.Models;
using LunaMedia.Player.Services;
using Microsoft.Win32;

namespace LunaMedia.Player;

/// <summary>
/// Interaction logic for MainWindow.xaml
/// Giao diện Lunar Obsidian Fluent (Concept A), phát nhạc/video qua LibVLC (AudioPlayerService),
/// nạp siêu dữ liệu TagLibSharp (MetadataService), đồng bộ lời bài hát cuộn trực tiếp (LyricsService),
/// bộ cân bằng Equalizer 10 dải tần nội tuyến, lưu trữ danh sách phát và hẹn giờ ngủ (SleepTimerService).
/// </summary>
public partial class MainWindow : Window
{
    private enum RepeatMode
    {
        Off,
        All,
        One
    }

    private enum StageTab
    {
        Lyrics,
        Video,
        Equalizer,
        YouTube
    }

    private static readonly HashSet<string> SupportedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        // Định dạng phổ biến & nén
        ".mp3", ".wav", ".wma", ".m4a", ".aac", ".mp4",
        // Lossless chuẩn studio
        ".flac", ".ogg", ".opus", ".oga", ".alac", ".aiff", ".aif", ".ape", ".wv",
        // Audiophile DSD & MIDI
        ".dsf", ".dff", ".mid", ".midi", ".kar",
        // Container & định dạng mở rộng
        ".mka", ".ac3", ".dts", ".mpc", ".spx", ".tta", ".weba"
    };

    private static readonly HashSet<string> LosslessFormats = new(StringComparer.OrdinalIgnoreCase)
    {
        "FLAC", "DSF", "DFF", "WAV", "ALAC", "AIFF", "AIF", "APE", "WV", "TTA"
    };

    private const string AudioFileFilter =
        "Tất cả định dạng âm thanh/video (*.mp3;*.flac;*.wav;*.m4a;*.mp4;...)|*.mp3;*.wav;*.wma;*.m4a;*.aac;*.mp4;*.flac;*.ogg;*.opus;*.oga;*.alac;*.aiff;*.aif;*.ape;*.wv;*.dsf;*.dff;*.mid;*.midi;*.kar;*.mka;*.ac3;*.dts;*.mpc;*.spx;*.tta;*.weba|" +
        "Âm thanh chất lượng cao Lossless (*.flac;*.wav;*.alac;*.ape;*.wv;*.dsf;*.dff)|*.flac;*.wav;*.alac;*.ape;*.wv;*.dsf;*.dff;*.aiff;*.aif|" +
        "Tệp nhạc cụ MIDI (*.mid;*.midi)|*.mid;*.midi;*.kar|" +
        "Tất cả tệp (*.*)|*.*";

    private readonly AudioPlayerService _audioPlayer;
    private readonly MetadataService _metadataService;
    private readonly LyricsService _lyricsService;
    private readonly SleepTimerService _sleepTimer;
    private readonly PlaylistStorageService _playlistStorage;
    private readonly YouTubeService _youtubeService;

    private readonly DispatcherTimer _visualizerTimer;
    private readonly CancellationTokenSource _cts = new();
    private CancellationTokenSource? _youtubeSearchCts;
    private CancellationTokenSource? _youtubeResolveCts;
    private Views.VoiceStudioWindow? _voiceStudioWindow;
    private CancellationTokenSource? _youtubeDownloadCts;

    private string _youtubeDownloadFolder = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.MyVideos),
        "LunaMedia");
    private string? _lastDownloadedFilePath;
    private bool _isSearchingYouTube;
    private bool _isResolvingYouTubeStream;
    private bool _isAddingYouTubeSelection;
    private bool _isDownloadingYouTube;

    private Track? _currentTrack;
    private TrackLyrics? _currentLyrics;
    private int _activeLyricIndex = -2;
    private bool _isCurrentTrackVideo;
    private bool _isSeeking;
    private bool _isAddingTracks;
    private bool _isUpdatingEqUi;
    private bool _isSwitchingStageTab;
    private bool _isUpdatingVolumeUi;
    private double _lastNonZeroVolume = 0.65;
    private double _waveStep;

    private bool _filterFavoritesOnly;
    private RepeatMode _repeatMode = RepeatMode.Off;
    private StageTab _activeStageTab = StageTab.Lyrics;

    private Slider[] _eqBandSliders = null!;
    private TextBlock[] _eqBandValueTexts = null!;

    public MainWindow()
    {
        _audioPlayer = AudioPlayerService.Instance;
        _metadataService = MetadataService.Instance;
        _lyricsService = LyricsService.Instance;
        _sleepTimer = SleepTimerService.Instance;
        _playlistStorage = PlaylistStorageService.Instance;
        _youtubeService = YouTubeService.Instance;

        Tracks = new ObservableCollection<Track>();
        LyricLines = new ObservableCollection<LyricLineItem>();
        YouTubeResults = new ObservableCollection<YouTubeVideoItem>();
        DataContext = this;

        _isUpdatingEqUi = true;
        _isSwitchingStageTab = true;
        try
        {
            InitializeComponent();
        }
        finally
        {
            _isUpdatingEqUi = false;
            _isSwitchingStageTab = false;
        }

        // Gắn LibVLC vào VideoView để video hiển thị trong LunaMedia thay vì
        // tạo cửa sổ Direct3D riêng có nút đóng tách biệt với cửa sổ chính.
        VideoSurface.MediaPlayer = _audioPlayer.MediaPlayer;

        // Thiết lập âm lượng khởi đầu cho AudioPlayerService
        var initialVolume = (int)Math.Round(VolumeSlider.Value * 100);
        _lastNonZeroVolume = VolumeSlider.Value > 0.01 ? VolumeSlider.Value : 0.65;
        _audioPlayer.SetVolume(initialVolume);
        UpdateVolumeUi(VolumeSlider.Value, _audioPlayer.IsMuted);

        // Đăng ký sự kiện từ AudioPlayerService
        _audioPlayer.StateChanged += AudioPlayer_StateChanged;
        _audioPlayer.PositionChanged += AudioPlayer_PositionChanged;
        _audioPlayer.DurationChanged += AudioPlayer_DurationChanged;
        _audioPlayer.CurrentTrackChanged += AudioPlayer_CurrentTrackChanged;
        _audioPlayer.MediaEnded += AudioPlayer_MediaEnded;
        _audioPlayer.ErrorOccurred += AudioPlayer_ErrorOccurred;
        _audioPlayer.VolumeChanged += AudioPlayer_VolumeChanged;

        // Hook slider scrubbing display & list interactions
        PositionSlider.ValueChanged += PositionSlider_ValueChanged;
        TrackList.MouseDoubleClick += TrackList_MouseDoubleClick;
        TrackList.KeyDown += TrackList_KeyDown;

        // Visualizer timer cho hiệu ứng sóng hồ dao động (Stardust Lake Ripple Visualizer)
        _visualizerTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(70) };
        _visualizerTimer.Tick += VisualizerTimer_Tick;

        // Khởi tạo các hệ thống tính năng
        SetupCollectionView();
        SetupEqualizer();
        SetupSleepTimer();

        // Trạng thái giao diện khởi đầu
        UpdateFilterButtonVisuals();
        UpdateYouTubeFolderToolTip();
        SwitchStageTab(StageTab.Lyrics);
        UpdateNowPlayingUi(null);
        ResetVisualizerBars();

        // Khôi phục danh sách phát đã lưu từ lần trước khi mở cửa sổ
        Loaded += MainWindow_Loaded;
    }

    public ObservableCollection<Track> Tracks { get; }

    public ObservableCollection<LyricLineItem> LyricLines { get; }

    public ObservableCollection<YouTubeVideoItem> YouTubeResults { get; }

    #region Window & Shell Dragging / Window Controls

    private void TopHeaderBar_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton != MouseButton.Left)
        {
            return;
        }

        if (e.ClickCount == 2)
        {
            ToggleMaximizeRestore();
            e.Handled = true;
            return;
        }

        if (e.LeftButton == MouseButtonState.Pressed)
        {
            try
            {
                if (WindowState == WindowState.Maximized)
                {
                    var relativeX = e.GetPosition(this).X / Math.Max(ActualWidth, 1);
                    var screenPos = PointToScreen(e.GetPosition(this));
                    var dpi = VisualTreeHelper.GetDpi(this);

                    WindowState = WindowState.Normal;
                    Left = (screenPos.X / dpi.DpiScaleX) - (RestoreBounds.Width * relativeX);
                    Top = (screenPos.Y / dpi.DpiScaleY) - 24;
                }

                DragMove();
            }
            catch (InvalidOperationException)
            {
                // Bỏ qua ngoại lệ nếu chuột nhả ngay lúc gọi DragMove
            }
        }
    }

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        if (RootOuterGrid == null || RootWindowBorder == null || MaximizeButton == null)
        {
            return;
        }

        if (WindowState == WindowState.Maximized)
        {
            RootOuterGrid.Margin = new Thickness(0);
            RootWindowBorder.CornerRadius = new CornerRadius(0);
            RootWindowBorder.BorderThickness = new Thickness(0);
            if (TopHeaderBar != null) TopHeaderBar.CornerRadius = new CornerRadius(0);
            if (BottomTransportDock != null) BottomTransportDock.CornerRadius = new CornerRadius(0);
            MaximizeButton.Content = "❐";
            MaximizeButton.ToolTip = "Khôi phục kích thước";
            AutomationProperties.SetName(MaximizeButton, "Khôi phục kích thước");
        }
        else
        {
            RootOuterGrid.Margin = new Thickness(14);
            RootWindowBorder.CornerRadius = new CornerRadius(20);
            RootWindowBorder.BorderThickness = new Thickness(1.2);
            if (TopHeaderBar != null) TopHeaderBar.CornerRadius = new CornerRadius(19, 19, 0, 0);
            if (BottomTransportDock != null) BottomTransportDock.CornerRadius = new CornerRadius(0, 0, 19, 19);
            MaximizeButton.Content = "▢";
            MaximizeButton.ToolTip = "Phóng to";
            AutomationProperties.SetName(MaximizeButton, "Phóng to");
        }
    }

    private void ToggleMaximizeRestore()
    {
        WindowState = WindowState == WindowState.Maximized
            ? WindowState.Normal
            : WindowState.Maximized;
    }

    private void Minimize_Click(object sender, RoutedEventArgs e)
    {
        WindowState = WindowState.Minimized;
    }

    private void Maximize_Click(object sender, RoutedEventArgs e)
    {
        ToggleMaximizeRestore();
    }

    private void Close_Click(object sender, RoutedEventArgs e)
    {
        Close();
    }

    private void ToggleSidebar_Click(object sender, RoutedEventArgs e)
    {
        if (SidebarRail == null)
        {
            return;
        }

        var show = SidebarRail.Visibility != Visibility.Visible;
        SidebarRail.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        SidebarToggleButton.ToolTip = show ? "Thu gọn thanh điều hướng" : "Mở thanh điều hướng";
    }

    private void WatermarkRemoverButton_Click(object sender, RoutedEventArgs e)
    {
        var removerWindow = new Views.WatermarkRemoverWindow
        {
            Owner = this
        };
        removerWindow.ShowDialog();
    }

    private void VoiceStudioButton_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceStudioWindow != null)
        {
            if (_voiceStudioWindow.WindowState == WindowState.Minimized)
            {
                _voiceStudioWindow.WindowState = WindowState.Normal;
            }
            _voiceStudioWindow.Activate();
            return;
        }

        _voiceStudioWindow = new Views.VoiceStudioWindow(
            onAddAudioToPlaylist: path => OpenMediaFromVoiceStudio(path, playImmediately: false),
            onPlayAudio: path => OpenMediaFromVoiceStudio(path, playImmediately: true))
        {
            Owner = this
        };
        _voiceStudioWindow.Closed += (_, _) => _voiceStudioWindow = null;
        _voiceStudioWindow.Show();
    }

    private void OpenMediaFromVoiceStudio(string path, bool playImmediately)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            ShowStatus("Tệp từ Voice Studio không còn tồn tại trên đĩa.");
            return;
        }

        var ext = Path.GetExtension(path);
        if (!SupportedExtensions.Contains(ext))
        {
            if (playImmediately)
            {
                try
                {
                    Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
                }
                catch (Exception ex)
                {
                    ShowStatus($"Không thể mở tệp: {ex.Message}");
                }
            }
            else
            {
                ShowStatus($"Đã lưu tệp đầu ra tại: {path}");
            }
            return;
        }

        var existing = Tracks.FirstOrDefault(t =>
            string.Equals(t.FilePath, path, StringComparison.OrdinalIgnoreCase));

        if (existing is null)
        {
            AddTracks([path]);
            existing = Tracks.FirstOrDefault(t =>
                string.Equals(t.FilePath, path, StringComparison.OrdinalIgnoreCase));
        }

        if (playImmediately && existing != null)
        {
            _isAddingTracks = true;
            try
            {
                TrackList.SelectedItem = existing;
            }
            finally
            {
                _isAddingTracks = false;
            }

            TrackList.ScrollIntoView(existing);
            StartTrack(existing);
        }
    }

    private void AppLogoImage_ImageFailed(object sender, ExceptionRoutedEventArgs e)
    {
        if (AppLogoFallback != null)
        {
            AppLogoFallback.Visibility = Visibility.Visible;
        }
    }

    #endregion

    #region Stage Tabs & Sidebar Navigation

    private void StageTab_Checked(object sender, RoutedEventArgs e)
    {
        if (_isSwitchingStageTab)
        {
            return;
        }

        if (ReferenceEquals(sender, TabStageLyrics))
        {
            SwitchStageTab(StageTab.Lyrics);
        }
        else if (ReferenceEquals(sender, TabStageVideo))
        {
            SwitchStageTab(StageTab.Video);
        }
        else if (ReferenceEquals(sender, TabStageEq))
        {
            SwitchStageTab(StageTab.Equalizer);
        }
        else if (ReferenceEquals(sender, StageTabYouTube))
        {
            SwitchStageTab(StageTab.YouTube);
        }
    }

    private void SwitchStageTab(StageTab tab)
    {
        _activeStageTab = tab;
        _isSwitchingStageTab = true;
        try
        {
            if (TabStageLyrics != null) TabStageLyrics.IsChecked = tab == StageTab.Lyrics;
            if (TabStageVideo != null) TabStageVideo.IsChecked = tab == StageTab.Video;
            if (TabStageEq != null) TabStageEq.IsChecked = tab == StageTab.Equalizer;
            if (StageTabYouTube != null) StageTabYouTube.IsChecked = tab == StageTab.YouTube;
        }
        finally
        {
            _isSwitchingStageTab = false;
        }

        if (StageLyricsView != null)
        {
            StageLyricsView.Visibility = tab == StageTab.Lyrics ? Visibility.Visible : Visibility.Collapsed;
        }

        if (VideoPane != null)
        {
            VideoPane.Visibility = tab == StageTab.Video ? Visibility.Visible : Visibility.Collapsed;
            UpdateVideoSurfaceVisibility();
        }

        if (EqualizerPane != null)
        {
            EqualizerPane.Visibility = tab == StageTab.Equalizer ? Visibility.Visible : Visibility.Collapsed;
            if (tab == StageTab.Equalizer)
            {
                SyncEqUiFromService();
            }
        }

        if (YouTubeStagePanel != null)
        {
            YouTubeStagePanel.Visibility = tab == StageTab.YouTube ? Visibility.Visible : Visibility.Collapsed;
        }

        UpdateSidebarActiveState();
    }

    private void UpdateVideoSurfaceVisibility()
    {
        if (VideoSurface == null || VideoEmptyPlaceholder == null)
        {
            return;
        }

        // Chỉ hiển thị VideoSurface (airspace) khi tab Video đang mở VÀ có tệp video đang phát,
        // giúp hiển thị trạng thái chờ thân thiện khi không có video.
        var showVideo = _activeStageTab == StageTab.Video && _isCurrentTrackVideo;
        VideoSurface.Visibility = showVideo ? Visibility.Visible : Visibility.Collapsed;
        VideoEmptyPlaceholder.Visibility = showVideo ? Visibility.Collapsed : Visibility.Visible;
    }

    private void UpdateSidebarActiveState()
    {
        if (NavNowPlayingButton == null)
        {
            return;
        }

        NavNowPlayingButton.Tag = _activeStageTab == StageTab.Lyrics ? "Active" : null;
        NavVideoButton.Tag = _activeStageTab == StageTab.Video ? "Active" : null;
        if (NavYouTubeButton != null) NavYouTubeButton.Tag = _activeStageTab == StageTab.YouTube ? "Active" : null;
        NavEqButton.Tag = _activeStageTab == StageTab.Equalizer ? "Active" : null;
        NavAllTracksButton.Tag = !_filterFavoritesOnly && PlaylistDrawer.Visibility == Visibility.Visible ? "ActiveSubtle" : null;
        NavFavoritesButton.Tag = _filterFavoritesOnly && PlaylistDrawer.Visibility == Visibility.Visible ? "ActiveSubtle" : null;
    }

    private void NavNowPlaying_Click(object sender, RoutedEventArgs e)
    {
        SwitchStageTab(StageTab.Lyrics);
    }

    private void NavAllTracks_Click(object sender, RoutedEventArgs e)
    {
        _filterFavoritesOnly = false;
        PlaylistDrawer.Visibility = Visibility.Visible;
        UpdateFilterButtonVisuals();
        ApplyFilter();
        UpdateSidebarActiveState();
    }

    private void NavFavorites_Click(object sender, RoutedEventArgs e)
    {
        _filterFavoritesOnly = true;
        PlaylistDrawer.Visibility = Visibility.Visible;
        UpdateFilterButtonVisuals();
        ApplyFilter();
        UpdateSidebarActiveState();
    }

    private void NavVideo_Click(object sender, RoutedEventArgs e)
    {
        SwitchStageTab(StageTab.Video);
    }

    private void NavYouTube_Click(object sender, RoutedEventArgs e)
    {
        SwitchStageTab(StageTab.YouTube);
    }

    private void NavEq_Click(object sender, RoutedEventArgs e)
    {
        SwitchStageTab(StageTab.Equalizer);
    }

    private void DockEqButton_Click(object sender, RoutedEventArgs e)
    {
        SwitchStageTab(_activeStageTab == StageTab.Equalizer ? StageTab.Lyrics : StageTab.Equalizer);
    }

    #endregion

    #region State Persistence & Window Loading

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        try
        {
            var state = await _playlistStorage.LoadStateAsync(_cts.Token).ConfigureAwait(false);
            var restoredTracks = _playlistStorage.RestoreTracks(state);

            if (restoredTracks.Count > 0)
            {
                await Dispatcher.InvokeAsync(() =>
                {
                    _isAddingTracks = true;
                    try
                    {
                        foreach (var track in restoredTracks)
                        {
                            Tracks.Add(track);
                        }
                    }
                    finally
                    {
                        _isAddingTracks = false;
                    }

                    UpdatePlaylistSummary();
                    ApplyFilter();

                    // Khôi phục bài hát phát gần nhất
                    Track? targetTrack = null;
                    if (!string.IsNullOrWhiteSpace(state.CurrentTrackPath))
                    {
                        targetTrack = Tracks.FirstOrDefault(t =>
                            string.Equals(t.FilePath, state.CurrentTrackPath, StringComparison.OrdinalIgnoreCase));
                    }

                    targetTrack ??= Tracks.FirstOrDefault();

                    if (targetTrack != null)
                    {
                        ShowTrackInfoPreview(targetTrack);
                        _isAddingTracks = true;
                        try
                        {
                            TrackList.SelectedItem = targetTrack;
                        }
                        finally
                        {
                            _isAddingTracks = false;
                        }

                        _ = LoadLyricsForTrackAsync(targetTrack);
                    }
                });

                // Tải bổ sung ảnh bìa và metadata còn thiếu bất đồng bộ trên luồng nền
                _ = LoadMetadataQueueAsync(restoredTracks, _cts.Token);
            }
        }
        catch
        {
            // Bảo toàn dữ liệu theo AGENTS.md: không sập khi đọc tệp lưu trữ lỗi
        }
    }

    private void RequestSaveState()
    {
        _ = _playlistStorage.SaveStateAsync(
            Tracks,
            _currentTrack,
            _audioPlayer.Position,
            _audioPlayer.Volume,
            _audioPlayer.IsMuted,
            _cts.Token
        );
    }

    #endregion

    #region File & Folder Import Dialogs

    private void OpenFiles_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "Chọn tệp âm thanh",
            Filter = AudioFileFilter,
            Multiselect = true,
            CheckFileExists = true
        };

        if (dialog.ShowDialog(this) == true)
        {
            AddTracks(dialog.FileNames);
        }
    }

    private void OpenFolder_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog
        {
            Title = "Chọn thư mục chứa nhạc",
            Multiselect = false
        };

        if (dialog.ShowDialog(this) == true)
        {
            try
            {
                var files = SafeEnumerateAudioFiles(dialog.FolderName)
                    .OrderBy(path => path, StringComparer.CurrentCultureIgnoreCase)
                    .ToList();

                AddTracks(files);
            }
            catch (UnauthorizedAccessException)
            {
                ShowStatus("Không có quyền đọc thư mục đã chọn.");
            }
            catch (IOException)
            {
                ShowStatus("Không thể đọc thư mục đã chọn.");
            }
            catch (Exception ex)
            {
                ShowStatus($"Lỗi khi quét thư mục: {ex.Message}");
            }
        }
    }

    private static IEnumerable<string> SafeEnumerateAudioFiles(string rootPath)
    {
        var files = new List<string>();
        var dirs = new Stack<string>();
        dirs.Push(rootPath);

        while (dirs.Count > 0)
        {
            var dir = dirs.Pop();
            try
            {
                foreach (var file in Directory.EnumerateFiles(dir, "*"))
                {
                    if (SupportedExtensions.Contains(Path.GetExtension(file)))
                    {
                        files.Add(file);
                    }
                }

                foreach (var subDir in Directory.EnumerateDirectories(dir))
                {
                    dirs.Push(subDir);
                }
            }
            catch (UnauthorizedAccessException)
            {
                // Bỏ qua thư mục không có quyền truy cập an toàn
            }
            catch (IOException)
            {
                // Bỏ qua đường dẫn bị lỗi I/O
            }
        }

        return files;
    }

    private void AddTracks(IEnumerable<string> paths)
    {
        var knownPaths = new HashSet<string>(Tracks.Select(track => track.FilePath), StringComparer.OrdinalIgnoreCase);
        var addedTracks = new List<Track>();

        _isAddingTracks = true;
        try
        {
            foreach (var path in paths)
            {
                if (!File.Exists(path) || !SupportedExtensions.Contains(Path.GetExtension(path)) || !knownPaths.Add(path))
                {
                    continue;
                }

                var track = new Track(path);
                Tracks.Add(track);
                addedTracks.Add(track);
            }
        }
        finally
        {
            _isAddingTracks = false;
        }

        UpdatePlaylistSummary();
        ApplyFilter();
        RequestSaveState();

        if (addedTracks.Count > 0)
        {
            ShowStatus($"Đã thêm {addedTracks.Count} bài hát. Đang tải thông tin chi tiết…");

            if (_currentTrack is null && Tracks.Count > 0)
            {
                ShowTrackInfoPreview(Tracks[0]);
                _isAddingTracks = true;
                try
                {
                    TrackList.SelectedIndex = 0;
                }
                finally
                {
                    _isAddingTracks = false;
                }

                _ = LoadLyricsForTrackAsync(Tracks[0]);
            }

            // Tiến trình đọc metadata TagLibSharp bất đồng bộ trên luồng nền (Task.Run)
            _ = LoadMetadataQueueAsync(addedTracks, _cts.Token);
        }
        else
        {
            ShowStatus("Không tìm thấy tệp âm thanh mới trong lựa chọn này.");
        }
    }

    private async Task LoadMetadataQueueAsync(List<Track> tracks, CancellationToken ct)
    {
        try
        {
            await Task.Run(async () =>
            {
                // Giới hạn số luồng đọc I/O đĩa song song để tránh giật lag hệ thống
                using var throttler = new SemaphoreSlim(4);
                var tasks = tracks.Select(async track =>
                {
                    await throttler.WaitAsync(ct).ConfigureAwait(false);
                    try
                    {
                        if (ct.IsCancellationRequested || track.IsStream)
                        {
                            return;
                        }

                        await _metadataService.PopulateTrackAsync(track, ct).ConfigureAwait(false);

                        // Nếu bài hát này đang là bài hiện tại trên UI, cập nhật thông tin ngay
                        if (ReferenceEquals(track, _currentTrack))
                        {
                            await Dispatcher.InvokeAsync(() =>
                            {
                                if (ReferenceEquals(track, _currentTrack))
                                {
                                    UpdateNowPlayingUi(track);
                                    if (track.Duration > TimeSpan.Zero)
                                    {
                                        DurationText.Text = FormatTime(track.Duration);
                                        PositionSlider.Maximum = Math.Max(track.Duration.TotalSeconds, 1);
                                    }
                                }
                            });
                        }
                    }
                    catch
                    {
                        // Giữ thông tin mặc định an toàn theo AGENTS.md
                    }
                    finally
                    {
                        throttler.Release();
                    }
                });

                await Task.WhenAll(tasks).ConfigureAwait(false);
            }, ct).ConfigureAwait(false);

            await Dispatcher.InvokeAsync(() =>
            {
                UpdatePlaylistSummary();
                if (!_audioPlayer.IsPlaying && _currentTrack != null)
                {
                    UpdateNowPlayingUi(_currentTrack);
                }
                else if (!_audioPlayer.IsPlaying)
                {
                    ShowStatus("Đã nạp đầy đủ thông tin danh sách phát.");
                }
            });
        }
        catch (OperationCanceledException)
        {
            // Bỏ qua khi đóng cửa sổ
        }
        catch (Exception)
        {
        }
    }

    #endregion

    #region Search & Favorites Filtering

    private void SetupCollectionView()
    {
        var view = CollectionViewSource.GetDefaultView(Tracks);
        if (view != null)
        {
            view.Filter = FilterTrack;
        }
    }

    private bool FilterTrack(object obj)
    {
        if (obj is not Track track)
        {
            return false;
        }

        if (_filterFavoritesOnly && !track.IsFavorite)
        {
            return false;
        }

        return true;
    }

    private void ApplyFilter()
    {
        CollectionViewSource.GetDefaultView(Tracks)?.Refresh();
        UpdatePlaylistSummary();
    }

    private void AllButton_Click(object sender, RoutedEventArgs e)
    {
        _filterFavoritesOnly = false;
        UpdateFilterButtonVisuals();
        UpdateSidebarActiveState();
        ApplyFilter();
    }

    private void FavoritesButton_Click(object sender, RoutedEventArgs e)
    {
        _filterFavoritesOnly = true;
        UpdateFilterButtonVisuals();
        UpdateSidebarActiveState();
        ApplyFilter();
    }

    private void UpdateFilterButtonVisuals()
    {
        if (AllButton == null || FavoritesButton == null)
        {
            return;
        }

        AllButton.IsChecked = !_filterFavoritesOnly;
        FavoritesButton.IsChecked = _filterFavoritesOnly;
    }

    private void FavoriteButton_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is Track track)
        {
            ToggleTrackFavorite(track);
            e.Handled = true;
        }
    }

    private void DockFavoriteButton_Click(object sender, RoutedEventArgs e)
    {
        if (_currentTrack != null)
        {
            ToggleTrackFavorite(_currentTrack);
        }
    }

    private void ToggleTrackFavorite(Track track)
    {
        track.IsFavorite = !track.IsFavorite;

        if (ReferenceEquals(track, _currentTrack))
        {
            UpdateDockFavoriteVisual();
        }

        if (_filterFavoritesOnly)
        {
            ApplyFilter();
        }
        else
        {
            UpdatePlaylistSummary();
        }

        RequestSaveState();
    }

    private void UpdateDockFavoriteVisual()
    {
        if (DockFavoriteButton == null)
        {
            return;
        }

        var isFav = _currentTrack?.IsFavorite == true;
        DockFavoriteButton.IsEnabled = _currentTrack != null;
        DockFavoriteButton.Content = isFav ? "♥" : "♡";
        DockFavoriteButton.Tag = isFav ? "Favorite" : null;
        DockFavoriteButton.ToolTip = _currentTrack == null
            ? "Yêu thích"
            : (isFav ? "Bỏ yêu thích bài đang phát" : "Thêm bài đang phát vào yêu thích");
    }

    #endregion

    #region Playback Controls & Logic

    private void PlayPause_Click(object sender, RoutedEventArgs e)
    {
        if (_currentTrack is null)
        {
            if (TrackList.SelectedItem is Track selected)
            {
                StartTrack(selected);
            }
            else if (TrackList.Items.Count > 0 && TrackList.Items[0] is Track firstVisible)
            {
                TrackList.SelectedIndex = 0;
                StartTrack(firstVisible);
            }
            else if (Tracks.Count > 0)
            {
                TrackList.SelectedItem = Tracks[0];
                StartTrack(Tracks[0]);
            }
            else
            {
                ShowStatus("Hãy thêm bài hát để bắt đầu nghe nhạc.");
            }
            return;
        }

        if (_audioPlayer.IsPlaying)
        {
            _audioPlayer.Pause();
            PlayPauseButton.Content = "▶";
            ShowStatus("Đã tạm dừng.");
            _visualizerTimer.Stop();
        }
        else
        {
            if (_audioPlayer.IsPaused)
            {
                _audioPlayer.Play();
            }
            else if (_currentTrack.IsStream)
            {
                _audioPlayer.PlayStream(_currentTrack, _currentTrack.FilePath, _currentTrack.StreamAudioUrl);
            }
            else
            {
                _audioPlayer.Play(_currentTrack);
            }

            PlayPauseButton.Content = "⏸";
            UpdateNowPlayingUi(_currentTrack);
            _visualizerTimer.Start();
        }
    }

    private void Stop_Click(object sender, RoutedEventArgs e)
    {
        _audioPlayer.Stop();
        PlayPauseButton.Content = "▶";
        PositionSlider.Value = 0;
        PositionText.Text = "0:00";
        _visualizerTimer.Stop();
        ResetVisualizerBars();
        ShowStatus("Đã dừng phát.");
    }

    private void Previous_Click(object sender, RoutedEventArgs e) => PlayRelative(-1);

    private void Next_Click(object sender, RoutedEventArgs e) => PlayRelative(1);

    private void Repeat_Click(object sender, RoutedEventArgs e)
    {
        _repeatMode = (RepeatMode)(((int)_repeatMode + 1) % 3);
        switch (_repeatMode)
        {
            case RepeatMode.Off:
                RepeatButton.Tag = null;
                RepeatButton.Opacity = 0.7;
                RepeatButton.Content = "⟳";
                RepeatButton.ToolTip = "Lặp lại: Tắt";
                AutomationProperties.SetName(RepeatButton, "Lặp lại: Tắt");
                ShowStatus("Chế độ lặp lại: Tắt");
                break;
            case RepeatMode.All:
                RepeatButton.Tag = "Active";
                RepeatButton.Opacity = 1.0;
                RepeatButton.Content = "⟳";
                RepeatButton.ToolTip = "Lặp lại: Toàn bộ danh sách";
                AutomationProperties.SetName(RepeatButton, "Lặp lại: Toàn bộ danh sách");
                ShowStatus("Chế độ lặp lại: Toàn bộ danh sách");
                break;
            case RepeatMode.One:
                RepeatButton.Tag = "Active";
                RepeatButton.Opacity = 1.0;
                RepeatButton.Content = "🔂";
                RepeatButton.ToolTip = "Lặp lại: 1 bài hát";
                AutomationProperties.SetName(RepeatButton, "Lặp lại: 1 bài hát");
                ShowStatus("Chế độ lặp lại: 1 bài hát");
                break;
        }
    }

    private void PlayRelative(int offset)
    {
        var count = TrackList.Items.Count;
        if (count == 0)
        {
            ShowStatus("Danh sách phát đang trống.");
            return;
        }

        var currentIndex = TrackList.SelectedIndex;
        if (currentIndex < 0)
        {
            currentIndex = 0;
        }

        var nextIndex = (currentIndex + offset + count) % count;
        if (TrackList.Items[nextIndex] is not Track nextTrack)
        {
            return;
        }

        if (TrackList.SelectedIndex == nextIndex)
        {
            StartTrack(nextTrack);
        }
        else
        {
            TrackList.SelectedIndex = nextIndex;
        }

        TrackList.ScrollIntoView(nextTrack);
    }

    private void StartTrack(Track track)
    {
        if (!track.IsStream && !File.Exists(track.FilePath))
        {
            ShowStatus("Tệp không còn tồn tại trên đĩa. Hãy xóa và thêm lại.");
            _currentTrack = null;
            _isCurrentTrackVideo = false;
            PlayPauseButton.Content = "▶";
            UpdateNowPlayingUi(null);
            ResetVisualizerBars();
            return;
        }

        try
        {
            _currentTrack = track;
            _isCurrentTrackVideo = IsVideoTrack(track);
            UpdateNowPlayingUi(track);

            if (_isCurrentTrackVideo)
            {
                SwitchStageTab(StageTab.Video);
            }
            else if (_activeStageTab == StageTab.Video)
            {
                SwitchStageTab(StageTab.Lyrics);
            }

            if (track.Duration > TimeSpan.Zero)
            {
                DurationText.Text = FormatTime(track.Duration);
                PositionSlider.Maximum = Math.Max(track.Duration.TotalSeconds, 1);
            }
            else
            {
                PositionSlider.Maximum = 1;
                DurationText.Text = "0:00";
            }

            PositionSlider.Value = 0;
            PositionText.Text = "0:00";

            var success = track.IsStream
                ? _audioPlayer.PlayStream(track, track.FilePath, track.StreamAudioUrl)
                : _audioPlayer.Play(track);

            if (success)
            {
                PlayPauseButton.Content = "⏸";
                _visualizerTimer.Start();
            }
            else
            {
                PlayPauseButton.Content = "▶";
                ShowStatus(track.IsStream
                    ? "Không thể phát luồng trực tuyến này (link có thể đã hết hạn)."
                    : "Không thể bắt đầu phát tệp âm thanh này.");
                ResetVisualizerBars();
            }

            // Nạp lời bài hát bất đồng bộ cho tệp cục bộ; luồng YouTube hiển thị trạng thái trực tuyến
            if (track.IsStream)
            {
                ShowEmptyLyricsState(
                    "Đang phát trực tuyến từ YouTube",
                    "Chế độ xem/nghe không quảng cáo qua lõi LibVLC Native (hỗ trợ EQ 10 dải và Hẹn giờ ngủ).");
                SetLyricsStatusPill("Trực tuyến", isSynced: false, isVisible: true);
            }
            else
            {
                _ = LoadLyricsForTrackAsync(track);
                RequestSaveState();
            }
        }
        catch (Exception ex)
        {
            PlayPauseButton.Content = "▶";
            ShowStatus($"Lỗi khi phát nhạc: {ex.Message}");
            ResetVisualizerBars();
        }
    }

    private void ShowTrackInfoPreview(Track track)
    {
        _currentTrack = track;
        _isCurrentTrackVideo = IsVideoTrack(track);
        UpdateNowPlayingUi(track);

        if (track.Duration > TimeSpan.Zero)
        {
            DurationText.Text = FormatTime(track.Duration);
            PositionSlider.Maximum = Math.Max(track.Duration.TotalSeconds, 1);
        }
    }

    private void ClearPlaylist_Click(object sender, RoutedEventArgs e)
    {
        Stop_Click(sender, e);
        Tracks.Clear();
        TrackList.SelectedIndex = -1;
        _currentTrack = null;
        _currentLyrics = null;
        _activeLyricIndex = -2;
        _isCurrentTrackVideo = false;

        UpdateNowPlayingUi(null);
        ShowEmptyLyricsState(
            "Sẵn sàng đồng bộ lời bài hát",
            "Thêm bài hát hoặc tệp .lrc cùng tên để hiển thị lời cuộn song song tại đây.");

        DurationText.Text = "0:00";
        PositionText.Text = "0:00";
        PositionSlider.Value = 0;
        PositionSlider.Maximum = 1;

        if (_activeStageTab == StageTab.Video)
        {
            SwitchStageTab(StageTab.Lyrics);
        }

        UpdatePlaylistSummary();
        ApplyFilter();
        RequestSaveState();
        ShowStatus("Đã xóa danh sách phát.");
    }

    private void TrackList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_isAddingTracks)
        {
            return;
        }

        if (TrackList.SelectedItem is Track track && !ReferenceEquals(track, _currentTrack))
        {
            StartTrack(track);
        }
    }

    private void TrackList_MouseDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (TrackList.SelectedItem is Track track)
        {
            StartTrack(track);
        }
    }

    private void TrackList_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && TrackList.SelectedItem is Track track)
        {
            StartTrack(track);
            e.Handled = true;
        }
    }

    #endregion

    #region Real-Time Synchronized Lyrics Integration

    private async Task LoadLyricsForTrackAsync(Track track)
    {
        _currentLyrics = null;
        _activeLyricIndex = -2;

        if (track.IsStream)
        {
            ShowEmptyLyricsState(
                "Đang phát trực tuyến từ YouTube",
                "Chế độ xem/nghe không quảng cáo qua lõi LibVLC Native (hỗ trợ EQ 10 dải và Hẹn giờ ngủ).");
            SetLyricsStatusPill("Trực tuyến", isSynced: false, isVisible: true);
            return;
        }

        ShowEmptyLyricsState("Đang tìm lời bài hát…", "Kiểm tra tệp .lrc cùng thư mục và thẻ lời nhúng trong tệp âm thanh.");
        SetLyricsStatusPill("Đang tải lời…", isSynced: false, isVisible: true);

        try
        {
            var lyrics = await _lyricsService.LoadLyricsAsync(track.FilePath, _cts.Token).ConfigureAwait(false);
            if (!ReferenceEquals(track, _currentTrack))
            {
                return;
            }

            _currentLyrics = lyrics;

            await Dispatcher.InvokeAsync(() =>
            {
                if (!ReferenceEquals(track, _currentTrack))
                {
                    return;
                }

                LyricLines.Clear();

                if (lyrics.IsSynced && lyrics.Lines.Count > 0)
                {
                    foreach (var line in lyrics.Lines)
                    {
                        var displayText = string.IsNullOrWhiteSpace(line.Text) ? "♪  ♪  ♪" : line.Text;
                        LyricLines.Add(new LyricLineItem(line.Timestamp, displayText, isTimed: true));
                    }

                    LyricsEmptyState.Visibility = Visibility.Collapsed;
                    LyricsList.Visibility = Visibility.Visible;
                    LyricsHintText.Visibility = Visibility.Visible;
                    SetLyricsStatusPill("LRC Đồng bộ", isSynced: true, isVisible: true);

                    UpdateActiveLyricLine(_audioPlayer.Position, forceScroll: true);
                }
                else if (lyrics.HasLyrics)
                {
                    var rawLines = lyrics.PlainLyrics.Split(new[] { "\r\n", "\n" }, StringSplitOptions.None);
                    foreach (var raw in rawLines)
                    {
                        var trimmed = raw.Trim();
                        if (!string.IsNullOrEmpty(trimmed))
                        {
                            LyricLines.Add(new LyricLineItem(TimeSpan.Zero, trimmed, isTimed: false) { IsNear = true });
                        }
                    }

                    if (LyricLines.Count > 0)
                    {
                        LyricsEmptyState.Visibility = Visibility.Collapsed;
                        LyricsList.Visibility = Visibility.Visible;
                        LyricsHintText.Visibility = Visibility.Collapsed;
                        SetLyricsStatusPill("Lời thuần", isSynced: false, isVisible: true);
                    }
                    else
                    {
                        ShowNoLyricsFoundState();
                    }
                }
                else
                {
                    ShowNoLyricsFoundState();
                }
            });
        }
        catch (OperationCanceledException)
        {
            // Bỏ qua khi đóng ứng dụng
        }
        catch
        {
            if (ReferenceEquals(track, _currentTrack))
            {
                await Dispatcher.InvokeAsync(ShowNoLyricsFoundState);
            }
        }
    }

    private void ShowNoLyricsFoundState()
    {
        ShowEmptyLyricsState(
            "Chưa có lời bài hát",
            "Đặt tệp .lrc cùng tên trong thư mục bài hát hoặc sử dụng tệp có nhúng lời bài hát.");
        SetLyricsStatusPill("Chưa có lời", isSynced: false, isVisible: _currentTrack != null);
    }

    private void ShowEmptyLyricsState(string title, string subtitle)
    {
        LyricLines.Clear();
        _activeLyricIndex = -2;

        if (LyricsEmptyTitle != null) LyricsEmptyTitle.Text = title;
        if (LyricsEmptySubtitle != null) LyricsEmptySubtitle.Text = subtitle;
        if (LyricsEmptyState != null) LyricsEmptyState.Visibility = Visibility.Visible;
        if (LyricsList != null) LyricsList.Visibility = Visibility.Collapsed;
        if (LyricsHintText != null) LyricsHintText.Visibility = Visibility.Collapsed;
    }

    private void SetLyricsStatusPill(string label, bool isSynced, bool isVisible)
    {
        if (LyricsStatusPill == null || LyricsStatusPillText == null)
        {
            return;
        }

        LyricsStatusPill.Visibility = isVisible ? Visibility.Visible : Visibility.Collapsed;
        LyricsStatusPillText.Text = label;
        LyricsStatusPill.Tag = isSynced ? "Synced" : null;
    }

    private void UpdateActiveLyricLine(TimeSpan position, bool forceScroll = false)
    {
        if (_currentLyrics == null || !_currentLyrics.IsSynced || LyricLines.Count == 0)
        {
            return;
        }

        var index = _currentLyrics.GetCurrentLineIndex(position);
        if (index == _activeLyricIndex && !forceScroll)
        {
            return;
        }

        _activeLyricIndex = index;

        for (int i = 0; i < LyricLines.Count; i++)
        {
            var item = LyricLines[i];
            item.IsActive = i == index;
            item.IsNear = index >= 0
                ? Math.Abs(i - index) == 1
                : i <= 1;
        }

        if (LyricsList != null)
        {
            LyricsList.SelectedIndex = index >= 0 && index < LyricLines.Count ? index : -1;
            if (index >= 0 && index < LyricLines.Count)
            {
                ScrollLyricItemIntoFocus(index);
            }
        }
    }

    private void ScrollLyricItemIntoFocus(int index)
    {
        if (LyricsList == null || index < 0 || index >= LyricLines.Count)
        {
            return;
        }

        // Đưa dòng đang hát vào vùng nhìn thoải mái (ưu tiên tiến nhẹ để không sát mép dưới)
        var lookAheadIndex = Math.Min(index + 2, LyricLines.Count - 1);
        LyricsList.ScrollIntoView(LyricLines[lookAheadIndex]);
        LyricsList.ScrollIntoView(LyricLines[index]);
    }

    private void LyricLine_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        if (sender is FrameworkElement fe && fe.DataContext is LyricLineItem item && item.IsTimed && _currentTrack != null)
        {
            _audioPlayer.Seek(item.Timestamp);

            var targetSeconds = Math.Clamp(item.Timestamp.TotalSeconds, PositionSlider.Minimum, PositionSlider.Maximum);
            PositionSlider.Value = targetSeconds;
            PositionText.Text = FormatTime(item.Timestamp);
            UpdateActiveLyricLine(item.Timestamp, forceScroll: true);

            e.Handled = true;
        }
    }

    #endregion

    #region Equalizer Control & Handlers

    private void SetupEqualizer()
    {
        _eqBandSliders = new[]
        {
            EqBand0Slider, EqBand1Slider, EqBand2Slider, EqBand3Slider, EqBand4Slider,
            EqBand5Slider, EqBand6Slider, EqBand7Slider, EqBand8Slider, EqBand9Slider
        };

        _eqBandValueTexts = new[]
        {
            EqBand0ValueText, EqBand1ValueText, EqBand2ValueText, EqBand3ValueText, EqBand4ValueText,
            EqBand5ValueText, EqBand6ValueText, EqBand7ValueText, EqBand8ValueText, EqBand9ValueText
        };

        EqEnableCheckBox.IsChecked = _audioPlayer.IsEqualizerEnabled;
        SyncEqUiFromService();
    }

    private void EqEnable_Click(object sender, RoutedEventArgs e)
    {
        if (_audioPlayer == null || EqEnableCheckBox == null)
        {
            return;
        }

        var enabled = EqEnableCheckBox.IsChecked == true;
        _audioPlayer.SetEqualizerEnabled(enabled);
        UpdateEqStatusIndicators();
    }

    private void EqPreset_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_isUpdatingEqUi || _audioPlayer == null || EqPresetComboBox?.SelectedItem is not ComboBoxItem item)
        {
            return;
        }

        var presetName = item.Content?.ToString();
        if (Enum.TryParse<EqualizerPreset>(presetName, true, out var preset))
        {
            _audioPlayer.ApplyPreset(preset);
            SyncEqUiFromService();
        }
    }

    private void EqSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_isUpdatingEqUi || _audioPlayer == null)
        {
            return;
        }

        if (ReferenceEquals(sender, EqPreampSlider))
        {
            var db = (float)EqPreampSlider.Value;
            _audioPlayer.SetPreamp(db);
            if (EqPreampValueText != null)
            {
                EqPreampValueText.Text = FormatDb(db);
            }
        }
        else if (_eqBandSliders != null)
        {
            for (uint i = 0; i < 10 && i < _eqBandSliders.Length; i++)
            {
                if (ReferenceEquals(sender, _eqBandSliders[i]))
                {
                    var db = (float)_eqBandSliders[i].Value;
                    _audioPlayer.SetBandAmp(i, db);
                    if (_eqBandValueTexts != null && i < _eqBandValueTexts.Length && _eqBandValueTexts[i] != null)
                    {
                        _eqBandValueTexts[i].Text = FormatDb(db);
                    }
                    break;
                }
            }
        }

        UpdateEqStatusIndicators();
    }

    private void ResetEq_Click(object sender, RoutedEventArgs e)
    {
        if (_audioPlayer == null)
        {
            return;
        }

        _audioPlayer.ApplyPreset(EqualizerPreset.Flat);
        _audioPlayer.SetPreamp(0.0f);
        SyncEqUiFromService();
    }

    private void SyncEqUiFromService()
    {
        if (_audioPlayer == null || EqPreampSlider == null || _eqBandSliders == null || EqPresetComboBox == null)
        {
            return;
        }

        _isUpdatingEqUi = true;
        try
        {
            EqPreampSlider.Value = _audioPlayer.Preamp;
            if (EqPreampValueText != null)
            {
                EqPreampValueText.Text = FormatDb(_audioPlayer.Preamp);
            }

            var amps = _audioPlayer.BandAmps;
            for (int i = 0; i < 10 && i < amps.Count && i < _eqBandSliders.Length; i++)
            {
                if (_eqBandSliders[i] != null)
                {
                    _eqBandSliders[i].Value = amps[i];
                }

                if (_eqBandValueTexts != null && i < _eqBandValueTexts.Length && _eqBandValueTexts[i] != null)
                {
                    _eqBandValueTexts[i].Text = FormatDb(amps[i]);
                }
            }

            var presetName = _audioPlayer.CurrentPreset.ToString();
            for (int i = 0; i < EqPresetComboBox.Items.Count; i++)
            {
                if (EqPresetComboBox.Items[i] is ComboBoxItem cbi &&
                    string.Equals(cbi.Content?.ToString(), presetName, StringComparison.OrdinalIgnoreCase))
                {
                    EqPresetComboBox.SelectedIndex = i;
                    break;
                }
            }
        }
        finally
        {
            _isUpdatingEqUi = false;
        }

        UpdateEqStatusIndicators();
    }

    private void UpdateEqStatusIndicators()
    {
        if (_audioPlayer == null)
        {
            return;
        }

        var enabled = _audioPlayer.IsEqualizerEnabled;
        var presetLabel = enabled ? _audioPlayer.CurrentPreset.ToString() : "Tắt";

        if (SidebarEqBadgeText != null)
        {
            SidebarEqBadgeText.Text = presetLabel;
        }

        if (SidebarEqBadgeBorder != null)
        {
            SidebarEqBadgeBorder.Tag = enabled ? "Active" : null;
        }

        if (DockEqButton != null)
        {
            DockEqButton.Tag = enabled ? "Active" : null;
            DockEqButton.ToolTip = enabled
                ? $"Bộ cân bằng EQ đang bật ({_audioPlayer.CurrentPreset})"
                : "Mở bộ cân bằng âm thanh 10 dải (EQ)";
        }
    }

    private static string FormatDb(double db)
    {
        if (Math.Abs(db) < 0.05)
        {
            return "0.0 dB";
        }

        return db > 0 ? $"+{db:0.0} dB" : $"{db:0.0} dB";
    }

    #endregion

    #region Sleep Timer Control & Handlers

    private void SetupSleepTimer()
    {
        _sleepTimer.Tick += SleepTimer_Tick;
        _sleepTimer.TimerStarted += SleepTimer_StateChanged;
        _sleepTimer.TimerCancelled += SleepTimer_StateChanged;
        _sleepTimer.TimerExpired += SleepTimer_StateChanged;
        UpdateSleepTimerVisuals();
    }

    private void SleepTimerButton_Click(object sender, RoutedEventArgs e)
    {
        SleepTimerPanel.Visibility = SleepTimerPanel.Visibility == Visibility.Visible
            ? Visibility.Collapsed
            : Visibility.Visible;
    }

    private void CloseSleepTimer_Click(object sender, RoutedEventArgs e)
    {
        SleepTimerPanel.Visibility = Visibility.Collapsed;
    }

    private void SleepTimerOption_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is string tag)
        {
            if (tag == "0")
            {
                _sleepTimer.Cancel();
                ShowStatus("Đã tắt hẹn giờ ngủ.");
            }
            else if (tag == "end_track")
            {
                _sleepTimer.StartEndOfTrack(enableFadeOut: true);
                ShowStatus("Hẹn giờ: Dừng phát khi hết bài hát hiện tại.");
            }
            else if (int.TryParse(tag, out var minutes))
            {
                _sleepTimer.StartCountdownMinutes(minutes, enableFadeOut: true);
                ShowStatus($"Hẹn giờ tắt nhạc sau {minutes} phút.");
            }
        }

        SleepTimerPanel.Visibility = Visibility.Collapsed;
        UpdateSleepTimerVisuals();
    }

    private void SleepTimer_Tick(object? sender, TimeSpan remaining)
    {
        UpdateSleepTimerVisuals();
    }

    private void SleepTimer_StateChanged(object? sender, EventArgs e)
    {
        UpdateSleepTimerVisuals();
    }

    private void UpdateSleepTimerVisuals()
    {
        if (SleepTimerText == null || DockSleepTimerButton == null)
        {
            return;
        }

        if (_sleepTimer.IsActive)
        {
            var dockText = _sleepTimer.Mode == SleepTimerMode.EndOfTrack
                ? "Hết bài"
                : _sleepTimer.FormattedRemainingTime;

            SleepTimerText.Text = dockText;
            DockSleepTimerButton.Tag = "Active";
            DockSleepTimerButton.ToolTip = $"Hẹn giờ ngủ đang chạy: {dockText} (nhấp để đổi)";

            if (SidebarSleepBadgeBorder != null && SidebarSleepBadgeText != null)
            {
                SidebarSleepBadgeBorder.Visibility = Visibility.Visible;
                SidebarSleepBadgeText.Text = _sleepTimer.Mode == SleepTimerMode.EndOfTrack
                    ? "Hết bài"
                    : $"{Math.Max(1, (int)Math.Ceiling(_sleepTimer.RemainingTime.TotalMinutes))}p";
            }
        }
        else
        {
            SleepTimerText.Text = "Hẹn giờ";
            DockSleepTimerButton.Tag = null;
            DockSleepTimerButton.ToolTip = "Hẹn giờ tắt nhạc";

            if (SidebarSleepBadgeBorder != null)
            {
                SidebarSleepBadgeBorder.Visibility = Visibility.Collapsed;
            }
        }
    }

    #endregion

    #region Keyboard & Media Keys Support

    protected override void OnPreviewKeyDown(KeyEventArgs e)
    {
        base.OnPreviewKeyDown(e);

        // Phím Escape đóng popup hẹn giờ hoặc thoát ô tìm kiếm YouTube.
        if (e.Key == Key.Escape)
        {
            if (SleepTimerPanel.Visibility == Visibility.Visible)
            {
                SleepTimerPanel.Visibility = Visibility.Collapsed;
                e.Handled = true;
                return;
            }

            if (YouTubeSearchBox != null && YouTubeSearchBox.IsFocused)
            {
                if (!string.IsNullOrEmpty(YouTubeSearchBox.Text))
                {
                    YouTubeSearchBox.Clear();
                }
                else
                {
                    Keyboard.ClearFocus();
                }

                e.Handled = true;
                return;
            }
        }

        // Không chặn thao tác nếu người dùng đang nhập văn bản trong ô tìm kiếm YouTube.
        if (YouTubeSearchBox != null && YouTubeSearchBox.IsFocused)
        {
            return;
        }

        switch (e.Key)
        {
            case Key.Space:
                PlayPause_Click(this, new RoutedEventArgs());
                e.Handled = true;
                break;

            case Key.Left:
                // Tua lùi 5 giây
                var backTarget = Math.Max(0, _audioPlayer.Position.TotalSeconds - 5);
                var backTime = TimeSpan.FromSeconds(backTarget);
                _audioPlayer.Seek(backTime);
                PositionSlider.Value = backTarget;
                PositionText.Text = FormatTime(backTime);
                UpdateActiveLyricLine(backTime);
                e.Handled = true;
                break;

            case Key.Right:
                // Tua tới 5 giây
                var fwdTarget = Math.Min(PositionSlider.Maximum, _audioPlayer.Position.TotalSeconds + 5);
                var fwdTime = TimeSpan.FromSeconds(fwdTarget);
                _audioPlayer.Seek(fwdTime);
                PositionSlider.Value = fwdTarget;
                PositionText.Text = FormatTime(fwdTime);
                UpdateActiveLyricLine(fwdTime);
                e.Handled = true;
                break;

            case Key.Up:
                // Tăng âm lượng 5%
                VolumeSlider.Value = Math.Min(1.0, VolumeSlider.Value + 0.05);
                e.Handled = true;
                break;

            case Key.Down:
                // Giảm âm lượng 5%
                VolumeSlider.Value = Math.Max(0.0, VolumeSlider.Value - 0.05);
                e.Handled = true;
                break;

            case Key.MediaPlayPause:
                PlayPause_Click(this, new RoutedEventArgs());
                e.Handled = true;
                break;

            case Key.MediaNextTrack:
                Next_Click(this, new RoutedEventArgs());
                e.Handled = true;
                break;

            case Key.MediaPreviousTrack:
                Previous_Click(this, new RoutedEventArgs());
                e.Handled = true;
                break;

            case Key.MediaStop:
                Stop_Click(this, new RoutedEventArgs());
                e.Handled = true;
                break;
        }
    }

    #endregion

    #region Stardust Seek Bar & Volume

    private void PositionSlider_MouseDown(object sender, MouseButtonEventArgs e)
    {
        _isSeeking = true;
    }

    private void PositionSlider_MouseUp(object sender, MouseButtonEventArgs e)
    {
        SeekToSliderPosition();
    }

    private void PositionSlider_KeyUp(object sender, KeyEventArgs e)
    {
        if (e.Key is Key.Left or Key.Right or Key.Up or Key.Down or Key.PageUp or Key.PageDown or Key.Home or Key.End)
        {
            SeekToSliderPosition();
        }
    }

    private void PositionSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_isSeeking)
        {
            PositionText.Text = FormatTime(TimeSpan.FromSeconds(e.NewValue));
        }
    }

    private void SeekToSliderPosition()
    {
        _isSeeking = false;
        if (_currentTrack is null)
        {
            return;
        }

        var targetSeconds = PositionSlider.Value;
        var targetTime = TimeSpan.FromSeconds(targetSeconds);
        _audioPlayer.Seek(targetTime);
        PositionText.Text = FormatTime(targetTime);
        UpdateActiveLyricLine(targetTime, forceScroll: true);
    }

    private void VolumeSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_audioPlayer == null || _isUpdatingVolumeUi)
        {
            return;
        }

        var value = VolumeSlider.Value;
        if (value > 0.01)
        {
            _lastNonZeroVolume = value;
            if (_audioPlayer.IsMuted)
            {
                _audioPlayer.IsMuted = false;
            }
        }

        var vol = (int)Math.Round(value * 100);
        _audioPlayer.SetVolume(vol);
        UpdateVolumeUi(value, _audioPlayer.IsMuted);
    }

    private void VolumeMute_Click(object sender, RoutedEventArgs e)
    {
        if (_audioPlayer == null)
        {
            return;
        }

        var willMute = !_audioPlayer.IsMuted && VolumeSlider.Value > 0.001;
        if (willMute)
        {
            if (VolumeSlider.Value > 0.01)
            {
                _lastNonZeroVolume = VolumeSlider.Value;
            }

            _audioPlayer.IsMuted = true;
            UpdateVolumeUi(0.0, isMuted: true);
        }
        else
        {
            _audioPlayer.IsMuted = false;
            if (VolumeSlider.Value <= 0.001)
            {
                _isUpdatingVolumeUi = true;
                try
                {
                    VolumeSlider.Value = _lastNonZeroVolume > 0.01 ? _lastNonZeroVolume : 0.65;
                }
                finally
                {
                    _isUpdatingVolumeUi = false;
                }

                _audioPlayer.SetVolume((int)Math.Round(VolumeSlider.Value * 100));
            }

            UpdateVolumeUi(VolumeSlider.Value, isMuted: false);
        }
    }

    private void UpdateVolumeUi(double value, bool isMuted)
    {
        var effectiveValue = isMuted ? 0.0 : value;

        if (VolumeIcon != null)
        {
            VolumeIcon.Text = effectiveValue switch
            {
                <= 0.001 => "🔇",
                < 0.33 => "🔈",
                < 0.66 => "🔉",
                _ => "🔊"
            };
        }

        if (VolumePercentText != null)
        {
            var percent = (int)Math.Round(effectiveValue * 100);
            VolumePercentText.Text = $"{percent}%";
        }

        if (VolumeMuteButton != null)
        {
            VolumeMuteButton.ToolTip = isMuted || effectiveValue <= 0.001
                ? "Bật âm thanh"
                : "Tắt tiếng";
        }
    }

    #endregion

    #region AudioPlayerService Event Listeners

    private void AudioPlayer_StateChanged(object? sender, PlaybackStateChangedEventArgs e)
    {
        if (e.IsPlaying)
        {
            PlayPauseButton.Content = "⏸";
            _visualizerTimer.Start();
        }
        else if (e.IsPaused)
        {
            PlayPauseButton.Content = "▶";
            _visualizerTimer.Stop();
        }
        else
        {
            PlayPauseButton.Content = "▶";
            _visualizerTimer.Stop();
            ResetVisualizerBars();
        }
    }

    private void AudioPlayer_PositionChanged(object? sender, PositionChangedEventArgs e)
    {
        if (_isSeeking || _currentTrack is null)
        {
            return;
        }

        PositionSlider.Value = Math.Clamp(e.Position.TotalSeconds, PositionSlider.Minimum, PositionSlider.Maximum);
        PositionText.Text = FormatTime(e.Position);

        // Đồng bộ danh sách lời bài hát cuộn theo thời gian thực
        UpdateActiveLyricLine(e.Position);
    }

    private void AudioPlayer_DurationChanged(object? sender, TimeSpan duration)
    {
        if (duration > TimeSpan.Zero)
        {
            PositionSlider.Maximum = Math.Max(duration.TotalSeconds, 1);
            DurationText.Text = FormatTime(duration);

            if (_currentTrack != null && _currentTrack.Duration <= TimeSpan.Zero)
            {
                _currentTrack.Duration = duration;
                UpdateNowPlayingUi(_currentTrack);
                UpdatePlaylistSummary();
            }
        }
    }

    private void AudioPlayer_CurrentTrackChanged(object? sender, Track? track)
    {
        if (track == null)
        {
            _currentTrack = null;
            _isCurrentTrackVideo = false;
            UpdateNowPlayingUi(null);
            ShowEmptyLyricsState(
                "Sẵn sàng đồng bộ lời bài hát",
                "Đặt tệp .lrc cùng tên bài hát hoặc chọn tệp nhạc có nhúng lời để hiển thị tại đây.");
            if (_activeStageTab == StageTab.Video)
            {
                SwitchStageTab(StageTab.Lyrics);
            }
            return;
        }

        _currentTrack = track;
        _isCurrentTrackVideo = IsVideoTrack(track);
        UpdateNowPlayingUi(track);

        if (_isCurrentTrackVideo)
        {
            SwitchStageTab(StageTab.Video);
        }
        else if (_activeStageTab == StageTab.Video)
        {
            SwitchStageTab(StageTab.Lyrics);
        }
        else
        {
            UpdateVideoSurfaceVisibility();
        }
    }

    private void AudioPlayer_MediaEnded(object? sender, EventArgs e)
    {
        // Kiểm tra SleepTimerMode.EndOfTrack
        if (_sleepTimer.IsActive && _sleepTimer.Mode == SleepTimerMode.EndOfTrack)
        {
            _audioPlayer.Stop();
            _sleepTimer.Cancel();
            ShowStatus("Hẹn giờ ngủ: Đã dừng phát nhạc sau khi phát hết bài.");
            return;
        }

        if (_repeatMode == RepeatMode.One && _currentTrack != null)
        {
            StartTrack(_currentTrack);
            return;
        }

        var visibleCount = TrackList.Items.Count;
        if (visibleCount > 1)
        {
            if (_repeatMode == RepeatMode.Off && TrackList.SelectedIndex == visibleCount - 1)
            {
                // Đã phát hết bài cuối cùng và không lặp lại
                PlayPauseButton.Content = "▶";
                PositionSlider.Value = PositionSlider.Maximum;
                PositionText.Text = DurationText.Text;
                _visualizerTimer.Stop();
                ResetVisualizerBars();
                ShowStatus("Đã phát hết danh sách.");
            }
            else
            {
                PlayRelative(1);
            }
        }
        else if (_repeatMode == RepeatMode.All && visibleCount == 1 && TrackList.Items[0] is Track onlyTrack)
        {
            StartTrack(onlyTrack);
        }
        else
        {
            PlayPauseButton.Content = "▶";
            PositionSlider.Value = PositionSlider.Maximum;
            PositionText.Text = DurationText.Text;
            _visualizerTimer.Stop();
            ResetVisualizerBars();
            ShowStatus("Đã phát hết bài hát.");
        }
    }

    private void AudioPlayer_ErrorOccurred(object? sender, string errorMessage)
    {
        PlayPauseButton.Content = "▶";
        _visualizerTimer.Stop();
        ResetVisualizerBars();
        ShowStatus($"Thông báo: {errorMessage}");
    }

    private void AudioPlayer_VolumeChanged(object? sender, int volume)
    {
        var normalized = Math.Clamp(volume / 100.0, 0.0, 1.0);
        if (Math.Abs(VolumeSlider.Value - normalized) > 0.02)
        {
            _isUpdatingVolumeUi = true;
            try
            {
                VolumeSlider.Value = normalized;
            }
            finally
            {
                _isUpdatingVolumeUi = false;
            }
        }

        UpdateVolumeUi(normalized, _audioPlayer.IsMuted);
    }

    #endregion

    #region Stardust Lake Ripple Visualizer Simulation

    private void VisualizerTimer_Tick(object? sender, EventArgs e)
    {
        if (!_audioPlayer.IsPlaying || VisualizerWaves == null)
        {
            return;
        }

        _waveStep += 0.32;
        var count = VisualizerWaves.Children.Count;
        for (int i = 0; i < count; i++)
        {
            if (VisualizerWaves.Children[i] is Border bar)
            {
                // Dáng sóng mềm ở hai biên, dồi dào ở dải trung tâm
                var centerFactor = 1.0 - (Math.Abs(i - (count - 1) / 2.0) / Math.Max(count / 2.0, 1.0)) * 0.35;
                var dynamicPart = Math.Sin(_waveStep + i * 0.55) * 14.0 + Math.Cos(_waveStep * 0.65 + i * 0.33) * 9.0;
                var height = Math.Clamp((8.0 + Math.Abs(dynamicPart)) * centerFactor, 6.0, 38.0);
                bar.Height = height;
            }
        }
    }

    private void ResetVisualizerBars()
    {
        if (VisualizerWaves == null)
        {
            return;
        }

        double[] idlePattern =
        [
            8, 12, 16, 11, 19, 24, 15, 10, 17, 26, 20, 13, 22, 16,
            19, 25, 14, 18, 23, 15, 12, 20, 27, 21, 14, 17, 11, 8
        ];

        for (int i = 0; i < VisualizerWaves.Children.Count; i++)
        {
            if (VisualizerWaves.Children[i] is Border bar)
            {
                bar.Height = idlePattern[i % idlePattern.Length];
            }
        }
    }

    #endregion

    #region UI Helper Methods

    private void UpdateNowPlayingUi(Track? track)
    {
        if (track == null)
        {
            NowPlayingTitle.Text = "Chưa phát nhạc";
            StatusText.Text = "Chọn bài hát để bắt đầu hành trình âm nhạc.";
            AlbumArtImage.Source = null;
            AlbumArtFallback.Visibility = Visibility.Visible;

            DockTrackTitle.Text = "Chưa phát nhạc";
            DockTrackArtist.Text = "LunaKG";
            MiniAlbumArtImage.Source = null;
            MiniAlbumArtFallback.Visibility = Visibility.Visible;

            TrackFormatPill.Visibility = Visibility.Collapsed;
            LyricsStatusPill.Visibility = Visibility.Collapsed;
            StageFormatBadgeText.Text = "✦ LIBVLC AUDIO CORE";

            if (EngineStatusText != null)
            {
                EngineStatusText.Text = "Sẵn sàng giải mã Lossless 24-bit · FLAC, DSF, WAV, OPUS, MP4.";
            }

            UpdateDockFavoriteVisual();
            return;
        }

        NowPlayingTitle.Text = track.Title;
        StatusText.Text = string.IsNullOrWhiteSpace(track.Artist) ? track.Format : track.Artist;

        AlbumArtImage.Source = track.AlbumArt;
        AlbumArtFallback.Visibility = track.AlbumArt == null ? Visibility.Visible : Visibility.Collapsed;

        DockTrackTitle.Text = track.Title;
        DockTrackArtist.Text = string.IsNullOrWhiteSpace(track.Artist) ? track.Format : track.Artist;
        MiniAlbumArtImage.Source = track.AlbumArt;
        MiniAlbumArtFallback.Visibility = track.AlbumArt == null ? Visibility.Visible : Visibility.Collapsed;

        var format = string.IsNullOrWhiteSpace(track.Format) ? "AUDIO" : track.Format.ToUpperInvariant();
        var durationLabel = track.Duration > TimeSpan.Zero ? $" · {FormatTime(track.Duration)}" : string.Empty;

        TrackFormatPill.Visibility = Visibility.Visible;
        TrackFormatPillText.Text = $"{format}{durationLabel}";

        if (track.IsStream)
        {
            var isVideoStream = IsVideoTrack(track);
            StageFormatBadgeText.Text = isVideoStream
                ? $"✦ YOUTUBE HD{durationLabel}"
                : $"✦ YOUTUBE AUDIO{durationLabel}";
            if (EngineStatusText != null)
            {
                EngineStatusText.Text = isVideoStream
                    ? "Đang phát video YouTube không quảng cáo · Lõi LibVLC Native."
                    : "Đang phát âm thanh YouTube trực tuyến · Hỗ trợ EQ 10 dải.";
            }
        }
        else if (IsVideoFile(track.FilePath))
        {
            StageFormatBadgeText.Text = $"✦ VIDEO {format}{durationLabel}";
            if (EngineStatusText != null)
            {
                EngineStatusText.Text = $"Đang giải mã video {format} · Hiển thị trực tiếp trong sân khấu.";
            }
        }
        else if (LosslessFormats.Contains(format))
        {
            StageFormatBadgeText.Text = $"✦ HI-RES {format}{durationLabel}";
            if (EngineStatusText != null)
            {
                EngineStatusText.Text = $"Đang giải mã gốc Lossless ({format}) · Không nén lại âm thanh.";
            }
        }
        else
        {
            StageFormatBadgeText.Text = $"✦ {format} AUDIO{durationLabel}";
            if (EngineStatusText != null)
            {
                EngineStatusText.Text = $"Đang phát chuẩn {format} · Lõi xử lý âm thanh LibVLC.";
            }
        }

        UpdateDockFavoriteVisual();
    }

    private void UpdatePlaylistSummary()
    {
        var totalTracks = Tracks.Count;
        var favoriteCount = Tracks.Count(t => t.IsFavorite);
        var totalDuration = TimeSpan.Zero;
        foreach (var track in Tracks)
        {
            if (track.Duration > TimeSpan.Zero)
            {
                totalDuration += track.Duration;
            }
        }

        if (TrackCountText != null)
        {
            if (totalTracks == 0)
            {
                TrackCountText.Text = "Chưa có bài hát";
            }
            else if (totalDuration > TimeSpan.Zero)
            {
                TrackCountText.Text = $"{totalTracks} bài hát · {FormatTotalDuration(totalDuration)}";
            }
            else
            {
                TrackCountText.Text = $"{totalTracks} bài hát";
            }
        }

        if (SidebarAllCountText != null)
        {
            SidebarAllCountText.Text = totalTracks.ToString();
        }

        if (SidebarFavoritesCountText != null)
        {
            SidebarFavoritesCountText.Text = favoriteCount.ToString();
        }

        if (EmptyState != null)
        {
            var visibleCount = TrackList?.Items.Count ?? totalTracks;
            EmptyState.Visibility = visibleCount == 0 ? Visibility.Visible : Visibility.Collapsed;

            if (visibleCount == 0 && EmptyStateTitle != null && EmptyStateSubtitle != null)
            {
                if (totalTracks == 0)
                {
                    EmptyStateTitle.Text = "Danh sách phát đang trống";
                    EmptyStateSubtitle.Text = "Chọn '＋ Tệp' hoặc '📁 Mục' để thêm nhạc.";
                }
                else if (_filterFavoritesOnly)
                {
                    EmptyStateTitle.Text = "Chưa có bài hát yêu thích";
                    EmptyStateSubtitle.Text = "Nhấn biểu tượng ♡ trên bài hát để lưu vào Yêu thích.";
                }
                else
                {
                    EmptyStateTitle.Text = "Không tìm thấy kết quả";
                    EmptyStateSubtitle.Text = "Thử từ khóa khác hoặc nhấn Esc để xóa bộ lọc.";
                }
            }
        }
    }

    private void ShowStatus(string message)
    {
        if (StatusText != null)
        {
            StatusText.Text = message;
        }
    }

    private static bool IsVideoTrack(Track track)
    {
        if (track.IsStream)
        {
            return !string.Equals(track.Format, "YT AUDIO", StringComparison.OrdinalIgnoreCase);
        }

        return IsVideoFile(track.FilePath);
    }

    private static bool IsVideoFile(string filePath)
    {
        return string.Equals(Path.GetExtension(filePath), ".mp4", StringComparison.OrdinalIgnoreCase);
    }

    private static string FormatTime(TimeSpan time)
    {
        if (time < TimeSpan.Zero)
        {
            time = TimeSpan.Zero;
        }

        return time.TotalHours >= 1
            ? time.ToString(@"h\:mm\:ss")
            : time.ToString(@"m\:ss");
    }

    private static string FormatTotalDuration(TimeSpan total)
    {
        var hours = (int)total.TotalHours;
        var minutes = total.Minutes;

        if (hours > 0)
        {
            return minutes > 0 ? $"{hours} giờ {minutes} phút" : $"{hours} giờ";
        }

        if (minutes > 0)
        {
            return $"{minutes} phút";
        }

        return $"{Math.Max(1, total.Seconds)} giây";
    }

    #endregion

    #region YouTube (Ad-Free Stream & High-Quality Download)

    private void UpdateYouTubeFolderToolTip()
    {
        if (YouTubeFolderButton != null)
        {
            YouTubeFolderButton.ToolTip = $"Thư mục lưu tải xuống: {_youtubeDownloadFolder} (nhấp để thay đổi)";
        }
    }

    private YouTubeStreamQuality GetSelectedYouTubeStreamQuality()
    {
        if (YouTubeStreamQualityCombo?.SelectedItem is ComboBoxItem item &&
            item.Tag is string tag &&
            Enum.TryParse<YouTubeStreamQuality>(tag, ignoreCase: true, out var quality))
        {
            return quality;
        }

        return YouTubeStreamQuality.FullHd1080;
    }

    private void YouTubeResultsList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        UpdateSelectedYouTubeButton();
    }

    private void UpdateSelectedYouTubeButton()
    {
        if (AddSelectedYouTubeButton == null)
        {
            return;
        }

        var selectedCount = YouTubeResultsList?.SelectedItems.Count ?? 0;
        AddSelectedYouTubeButton.IsEnabled = selectedCount > 0 && !_isAddingYouTubeSelection;
        AddSelectedYouTubeButton.ToolTip = selectedCount > 0
            ? $"Thêm {selectedCount} video YouTube đã chọn vào danh sách phát. Luồng là mục tạm thời, không lưu sau khi thoát."
            : "Chọn nhiều kết quả YouTube bằng Ctrl/Shift để thêm vào danh sách phát.";
    }

    private async void AddSelectedYouTubeToPlaylist_Click(object sender, RoutedEventArgs e)
    {
        if (_isAddingYouTubeSelection || _isResolvingYouTubeStream)
        {
            return;
        }

        var selectedItems = YouTubeResultsList.SelectedItems
            .Cast<object>()
            .OfType<YouTubeVideoItem>()
            .ToList();
        if (selectedItems.Count == 0)
        {
            ShowStatus("Hãy chọn một hoặc nhiều kết quả YouTube trước.");
            return;
        }

        _isAddingYouTubeSelection = true;
        UpdateSelectedYouTubeButton();

        using var addCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
        var addedTracks = new List<Track>();
        var failedCount = 0;
        var quality = GetSelectedYouTubeStreamQuality();

        try
        {
            for (var index = 0; index < selectedItems.Count; index++)
            {
                addCts.Token.ThrowIfCancellationRequested();
                var item = selectedItems[index];
                YouTubeStatusText.Text = $"Đang thêm video vào danh sách ({index + 1}/{selectedItems.Count}): {item.Title}";

                try
                {
                    var stream = await _youtubeService.ResolvePlayableStreamAsync(item, quality, addCts.Token);
                    var streamTrack = new Track(
                        stream.PrimaryUrl,
                        stream.VideoItem.Title,
                        stream.VideoItem.Channel,
                        stream.VideoItem.Duration,
                        stream.IsAudioOnly ? "YT AUDIO" : "YT VIDEO")
                    {
                        IsStream = true,
                        StreamAudioUrl = stream.AudioSlaveUrl
                    };

                    _isAddingTracks = true;
                    try
                    {
                        Tracks.Add(streamTrack);
                    }
                    finally
                    {
                        _isAddingTracks = false;
                    }

                    addedTracks.Add(streamTrack);
                    if (!string.IsNullOrWhiteSpace(stream.VideoItem.ThumbnailUrl))
                    {
                        _ = LoadYouTubeThumbnailIntoTrackAsync(streamTrack, stream.VideoItem.ThumbnailUrl);
                    }
                }
                catch (OperationCanceledException) when (addCts.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception)
                {
                    failedCount++;
                }
            }
        }
        catch (OperationCanceledException) when (addCts.IsCancellationRequested)
        {
        }
        finally
        {
            _isAddingYouTubeSelection = false;
            UpdateSelectedYouTubeButton();
        }

        if (addCts.IsCancellationRequested)
        {
            return;
        }

        if (addedTracks.Count > 0)
        {
            _filterFavoritesOnly = false;
            UpdateFilterButtonVisuals();
            UpdateSidebarActiveState();
            ApplyFilter();
            UpdatePlaylistSummary();
            RequestSaveState();
            PlaylistDrawer.Visibility = Visibility.Visible;
            TrackList.ScrollIntoView(addedTracks[^1]);
        }

        if (addedTracks.Count == 0)
        {
            YouTubeStatusText.Text = "Không thêm được video nào vào danh sách phát.";
            ShowStatus("Không thêm được video YouTube đã chọn.");
            return;
        }

        YouTubeStatusText.Text = failedCount == 0
            ? $"Đã thêm {addedTracks.Count} luồng YouTube vào danh sách phát (mục tạm thời)."
            : $"Đã thêm {addedTracks.Count}/{selectedItems.Count}; {failedCount} video không lấy được luồng.";
        ShowStatus($"Đã thêm {addedTracks.Count} luồng YouTube vào danh sách phát. Các luồng này không lưu sau khi thoát.");

        if (failedCount == 0)
        {
            YouTubeResultsList.UnselectAll();
        }
    }

    private YouTubeDownloadPreset GetSelectedYouTubeDownloadPreset()
    {
        if (YouTubeDownloadPresetCombo?.SelectedItem is ComboBoxItem item &&
            item.Tag is string tag &&
            Enum.TryParse<YouTubeDownloadPreset>(tag, ignoreCase: true, out var preset))
        {
            return preset;
        }

        return YouTubeDownloadPreset.Mp41080;
    }

    private void YouTubeSearchBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        var hasText = !string.IsNullOrEmpty(YouTubeSearchBox?.Text);
        if (YouTubeSearchPlaceholder != null)
        {
            YouTubeSearchPlaceholder.Visibility = hasText ? Visibility.Collapsed : Visibility.Visible;
        }

        if (YouTubeSearchClearButton != null)
        {
            YouTubeSearchClearButton.Visibility = hasText ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    private void YouTubeSearchClearButton_Click(object sender, RoutedEventArgs e)
    {
        YouTubeSearchBox.Clear();
        YouTubeSearchBox.Focus();
    }

    private void YouTubeSearchBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter)
        {
            _ = SearchOrLoadYouTubeAsync();
            e.Handled = true;
        }
    }

    private void YouTubeSearchButton_Click(object sender, RoutedEventArgs e)
    {
        _ = SearchOrLoadYouTubeAsync();
    }

    private void YouTubeFolderButton_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog
        {
            Title = "Chọn thư mục lưu video / nhạc YouTube",
            Multiselect = false
        };

        if (Directory.Exists(_youtubeDownloadFolder))
        {
            dialog.InitialDirectory = _youtubeDownloadFolder;
        }

        if (dialog.ShowDialog(this) == true && !string.IsNullOrWhiteSpace(dialog.FolderName))
        {
            _youtubeDownloadFolder = dialog.FolderName;
            UpdateYouTubeFolderToolTip();
            YouTubeStatusText.Text = $"Đã chọn thư mục lưu: {_youtubeDownloadFolder}";
        }
    }

    private async Task SearchOrLoadYouTubeAsync()
    {
        var query = YouTubeSearchBox?.Text?.Trim() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(query))
        {
            YouTubeStatusText.Text = "Hãy nhập từ khóa tìm kiếm hoặc dán liên kết YouTube công khai.";
            YouTubeSearchBox?.Focus();
            return;
        }

        if (_isSearchingYouTube)
        {
            return;
        }

        _isSearchingYouTube = true;
        YouTubeSearchButton.IsEnabled = false;

        try
        {
            _youtubeSearchCts?.Cancel();
            _youtubeSearchCts?.Dispose();
        }
        catch
        {
        }

        var searchCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
        _youtubeSearchCts = searchCts;

        var isUrl = YouTubeService.IsValidYouTubeUrl(query);
        YouTubeStatusText.Text = isUrl
            ? "Đang lấy thông tin video từ liên kết YouTube…"
            : $"Đang tìm kiếm trên YouTube cho \"{query}\"…";

        try
        {
            var results = await _youtubeService.SearchOrResolveAsync(query, maxResults: 15, searchCts.Token);

            YouTubeResults.Clear();
            foreach (var item in results)
            {
                YouTubeResults.Add(item);
            }

            if (YouTubeResults.Count > 0)
            {
                YouTubeResultsList.Visibility = Visibility.Visible;
                YouTubeEmptyState.Visibility = Visibility.Collapsed;
                YouTubeStatusText.Text = isUrl
                    ? $"Đã nạp video: {YouTubeResults[0].Title}"
                    : $"Tìm thấy {YouTubeResults.Count} kết quả YouTube. Chọn '▶ Xem ngay' hoặc '⬇ Tải về'.";
            }
            else
            {
                YouTubeResultsList.Visibility = Visibility.Collapsed;
                YouTubeEmptyState.Visibility = Visibility.Visible;
                YouTubeStatusText.Text = "Không tìm thấy kết quả phù hợp trên YouTube.";
            }
        }
        catch (OperationCanceledException)
        {
            YouTubeStatusText.Text = "Đã hủy tìm kiếm YouTube.";
        }
        catch (Exception ex)
        {
            YouTubeStatusText.Text = $"Không thể tải kết quả YouTube: {ex.Message}";
        }
        finally
        {
            _isSearchingYouTube = false;
            YouTubeSearchButton.IsEnabled = true;
            if (ReferenceEquals(_youtubeSearchCts, searchCts))
            {
                _youtubeSearchCts = null;
            }
            searchCts.Dispose();
        }
    }

    private async void YouTubeWatchItem_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not FrameworkElement fe || fe.DataContext is not YouTubeVideoItem item)
        {
            return;
        }

        if (_isResolvingYouTubeStream)
        {
            YouTubeStatusText.Text = "Đang lấy luồng phát, vui lòng đợi trong giây lát…";
            return;
        }

        _isResolvingYouTubeStream = true;

        try
        {
            _youtubeResolveCts?.Cancel();
            _youtubeResolveCts?.Dispose();
        }
        catch
        {
        }

        var resolveCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
        _youtubeResolveCts = resolveCts;

        var quality = GetSelectedYouTubeStreamQuality();
        var qualityText = quality switch
        {
            YouTubeStreamQuality.AudioOnly => "Chỉ âm thanh",
            YouTubeStreamQuality.Hd720 => "720p HD",
            _ => "1080p Full HD"
        };

        YouTubeStatusText.Text = $"Đang lấy luồng phát ({qualityText}) cho \"{item.Title}\"…";

        try
        {
            var stream = await _youtubeService.ResolvePlayableStreamAsync(item, quality, resolveCts.Token);

            var streamTrack = new Track(
                stream.PrimaryUrl,
                stream.VideoItem.Title,
                stream.VideoItem.Channel,
                stream.VideoItem.Duration,
                stream.IsAudioOnly ? "YT AUDIO" : "YT VIDEO")
            {
                IsStream = true,
                StreamAudioUrl = stream.AudioSlaveUrl
            };

            _currentTrack = streamTrack;
            _isCurrentTrackVideo = !stream.IsAudioOnly;
            UpdateNowPlayingUi(streamTrack);

            if (streamTrack.Duration > TimeSpan.Zero)
            {
                DurationText.Text = FormatTime(streamTrack.Duration);
                PositionSlider.Maximum = Math.Max(streamTrack.Duration.TotalSeconds, 1);
            }
            else
            {
                PositionSlider.Maximum = 1;
                DurationText.Text = "0:00";
            }

            PositionSlider.Value = 0;
            PositionText.Text = "0:00";

            if (stream.IsAudioOnly)
            {
                SwitchStageTab(StageTab.Lyrics);
                ShowEmptyLyricsState(
                    "Đang phát âm thanh YouTube không quảng cáo",
                    "Hỗ trợ đầy đủ Bộ cân bằng EQ 10 dải, Hẹn giờ ngủ và điều khiển bàn phím.");
                SetLyricsStatusPill("YouTube Audio", isSynced: true, isVisible: true);
            }
            else
            {
                SwitchStageTab(StageTab.Video);
            }

            // Nạp ảnh bìa từ ThumbnailUrl bất đồng bộ an toàn (không chặn luồng phát)
            if (!string.IsNullOrWhiteSpace(stream.VideoItem.ThumbnailUrl))
            {
                _ = LoadYouTubeThumbnailIntoTrackAsync(streamTrack, stream.VideoItem.ThumbnailUrl);
            }

            var started = _audioPlayer.PlayStream(streamTrack, stream.PrimaryUrl, stream.AudioSlaveUrl);
            if (started)
            {
                PlayPauseButton.Content = "⏸";
                _visualizerTimer.Start();
                YouTubeStatusText.Text = $"Đang phát ({stream.QualityLabel}): {stream.VideoItem.Title}";
                StageFormatBadgeText.Text = stream.IsAudioOnly
                    ? $"✦ YOUTUBE AUDIO{(streamTrack.Duration > TimeSpan.Zero ? $" · {FormatTime(streamTrack.Duration)}" : string.Empty)}"
                    : $"✦ YOUTUBE {stream.QualityLabel.ToUpperInvariant()}{(streamTrack.Duration > TimeSpan.Zero ? $" · {FormatTime(streamTrack.Duration)}" : string.Empty)}";
            }
            else
            {
                PlayPauseButton.Content = "▶";
                ResetVisualizerBars();
                YouTubeStatusText.Text = "Không thể phát luồng YouTube bằng LibVLC. Hãy thử lại hoặc chọn mức 720p.";
            }
        }
        catch (OperationCanceledException)
        {
            YouTubeStatusText.Text = "Đã hủy lấy luồng phát YouTube.";
        }
        catch (Exception ex)
        {
            YouTubeStatusText.Text = $"Không thể mở luồng phát: {ex.Message}";
        }
        finally
        {
            _isResolvingYouTubeStream = false;
            if (ReferenceEquals(_youtubeResolveCts, resolveCts))
            {
                _youtubeResolveCts = null;
            }
            resolveCts.Dispose();
        }
    }

    private async Task LoadYouTubeThumbnailIntoTrackAsync(Track track, string thumbnailUrl)
    {
        try
        {
            if (!Uri.TryCreate(thumbnailUrl, UriKind.Absolute, out var uri) ||
                !string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            await Dispatcher.InvokeAsync(() =>
            {
                try
                {
                    var bitmap = new BitmapImage();
                    bitmap.BeginInit();
                    bitmap.CacheOption = BitmapCacheOption.OnLoad;
                    bitmap.UriSource = uri;
                    bitmap.EndInit();

                    void ApplyThumb()
                    {
                        if (bitmap.CanFreeze)
                        {
                            bitmap.Freeze();
                        }

                        track.AlbumArt = bitmap;
                        if (ReferenceEquals(track, _currentTrack))
                        {
                            UpdateNowPlayingUi(track);
                        }
                    }

                    if (bitmap.IsDownloading)
                    {
                        bitmap.DownloadCompleted += (_, _) => ApplyThumb();
                    }
                    else
                    {
                        ApplyThumb();
                    }
                }
                catch
                {
                }
            });
        }
        catch
        {
        }
    }

    private async void YouTubeDownloadItem_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not FrameworkElement fe || fe.DataContext is not YouTubeVideoItem item)
        {
            return;
        }

        if (_isDownloadingYouTube)
        {
            YouTubeStatusText.Text = "Đang có một lượt tải YouTube đang chạy. Hãy đợi hoàn tất hoặc nhấn '✕ Hủy'.";
            return;
        }

        _isDownloadingYouTube = true;
        _lastDownloadedFilePath = null;

        var preset = GetSelectedYouTubeDownloadPreset();
        var downloadCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
        _youtubeDownloadCts = downloadCts;

        YouTubeDownloadBanner.Visibility = Visibility.Visible;
        YouTubeCancelDownloadButton.Visibility = Visibility.Visible;
        YouTubeCancelDownloadButton.IsEnabled = true;
        YouTubeCompletedActionsPanel.Visibility = Visibility.Collapsed;
        YouTubeDownloadTitleText.Text = $"Đang tải: {item.Title}";
        YouTubeDownloadDetailText.Text = "Đang chuẩn bị luồng tải chất lượng cao…";
        YouTubeDownloadProgressBar.Value = 0;
        YouTubeDownloadProgressBar.IsIndeterminate = true;

        var progress = new Progress<YouTubeDownloadProgress>(p =>
        {
            if (downloadCts.IsCancellationRequested)
            {
                return;
            }

            YouTubeDownloadProgressBar.IsIndeterminate = p.IsIndeterminate;
            if (!p.IsIndeterminate)
            {
                YouTubeDownloadProgressBar.Value = Math.Clamp(p.Percent, 0, 100);
            }

            var metrics = new List<string>();
            if (!p.IsIndeterminate)
            {
                metrics.Add($"{p.Percent:0.#}%");
            }
            if (!string.IsNullOrWhiteSpace(p.SpeedText))
            {
                metrics.Add(p.SpeedText);
            }
            if (!string.IsNullOrWhiteSpace(p.EtaText))
            {
                metrics.Add($"còn {p.EtaText}");
            }

            var metricStr = string.Join(" · ", metrics);
            YouTubeDownloadDetailText.Text = string.IsNullOrWhiteSpace(metricStr)
                ? p.StageText
                : $"{metricStr} — {p.StageText}";
        });

        try
        {
            var result = await _youtubeService.DownloadAsync(
                item,
                preset,
                _youtubeDownloadFolder,
                progress,
                downloadCts.Token);

            YouTubeDownloadProgressBar.IsIndeterminate = false;
            YouTubeCancelDownloadButton.Visibility = Visibility.Collapsed;

            if (result.WasCanceled)
            {
                YouTubeDownloadProgressBar.Value = 0;
                YouTubeDownloadTitleText.Text = item.Title;
                YouTubeDownloadDetailText.Text = "Đã hủy lượt tải xuống.";
                YouTubePlayDownloadedButton.Visibility = Visibility.Collapsed;
                YouTubeCompletedActionsPanel.Visibility = Visibility.Visible;
                YouTubeStatusText.Text = "Đã hủy tải xuống từ YouTube.";
            }
            else if (result.Success && !string.IsNullOrWhiteSpace(result.OutputFilePath) && File.Exists(result.OutputFilePath))
            {
                _lastDownloadedFilePath = result.OutputFilePath;
                YouTubeDownloadProgressBar.Value = 100;
                YouTubeDownloadTitleText.Text = $"Đã tải xong: {Path.GetFileName(result.OutputFilePath)}";
                YouTubeDownloadDetailText.Text = $"Lưu tại: {result.OutputFilePath}";
                YouTubePlayDownloadedButton.Visibility = Visibility.Visible;
                YouTubeCompletedActionsPanel.Visibility = Visibility.Visible;
                YouTubeStatusText.Text = $"Tải thành công: {Path.GetFileName(result.OutputFilePath)}";

                if (YouTubeAutoAddCheckBox?.IsChecked == true)
                {
                    AddTracks([result.OutputFilePath]);
                }
            }
            else
            {
                var err = result.ErrorMessage ?? "Không thể tải video/nhạc YouTube.";
                YouTubeDownloadProgressBar.Value = 0;
                YouTubeDownloadTitleText.Text = $"Tải thất bại: {item.Title}";
                YouTubeDownloadDetailText.Text = err;
                YouTubePlayDownloadedButton.Visibility = Visibility.Collapsed;
                YouTubeCompletedActionsPanel.Visibility = Visibility.Visible;
                YouTubeStatusText.Text = err;
            }
        }
        catch (OperationCanceledException)
        {
            YouTubeDownloadProgressBar.IsIndeterminate = false;
            YouTubeDownloadProgressBar.Value = 0;
            YouTubeCancelDownloadButton.Visibility = Visibility.Collapsed;
            YouTubeDownloadDetailText.Text = "Đã hủy lượt tải xuống.";
            YouTubePlayDownloadedButton.Visibility = Visibility.Collapsed;
            YouTubeCompletedActionsPanel.Visibility = Visibility.Visible;
        }
        catch (Exception ex)
        {
            YouTubeDownloadProgressBar.IsIndeterminate = false;
            YouTubeCancelDownloadButton.Visibility = Visibility.Collapsed;
            YouTubeDownloadDetailText.Text = $"Lỗi tải xuống: {ex.Message}";
            YouTubePlayDownloadedButton.Visibility = Visibility.Collapsed;
            YouTubeCompletedActionsPanel.Visibility = Visibility.Visible;
            YouTubeStatusText.Text = $"Lỗi tải xuống: {ex.Message}";
        }
        finally
        {
            _isDownloadingYouTube = false;
            if (ReferenceEquals(_youtubeDownloadCts, downloadCts))
            {
                _youtubeDownloadCts = null;
            }
            downloadCts.Dispose();
        }
    }

    private void YouTubeCancelDownload_Click(object sender, RoutedEventArgs e)
    {
        var cts = _youtubeDownloadCts;
        if (cts is null || cts.IsCancellationRequested)
        {
            return;
        }

        YouTubeCancelDownloadButton.IsEnabled = false;
        YouTubeDownloadDetailText.Text = "Đang hủy tiến trình tải xuống…";

        try
        {
            cts.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void YouTubePlayDownloaded_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastDownloadedFilePath) || !File.Exists(_lastDownloadedFilePath))
        {
            YouTubeStatusText.Text = "Tệp vừa tải không còn tồn tại trên đĩa.";
            return;
        }

        var existing = Tracks.FirstOrDefault(t =>
            string.Equals(t.FilePath, _lastDownloadedFilePath, StringComparison.OrdinalIgnoreCase));

        if (existing is null)
        {
            AddTracks([_lastDownloadedFilePath]);
            existing = Tracks.FirstOrDefault(t =>
                string.Equals(t.FilePath, _lastDownloadedFilePath, StringComparison.OrdinalIgnoreCase));
        }

        if (existing != null)
        {
            _isAddingTracks = true;
            try
            {
                TrackList.SelectedItem = existing;
            }
            finally
            {
                _isAddingTracks = false;
            }

            TrackList.ScrollIntoView(existing);
            StartTrack(existing);
        }
    }

    private void YouTubeOpenDownloadFolder_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (!string.IsNullOrWhiteSpace(_lastDownloadedFilePath) && File.Exists(_lastDownloadedFilePath))
            {
                Process.Start("explorer.exe", $"/select,\"{_lastDownloadedFilePath}\"");
            }
            else if (Directory.Exists(_youtubeDownloadFolder))
            {
                Process.Start("explorer.exe", $"\"{_youtubeDownloadFolder}\"");
            }
        }
        catch
        {
        }
    }

    private void YouTubeCloseDownloadBanner_Click(object sender, RoutedEventArgs e)
    {
        if (!_isDownloadingYouTube)
        {
            YouTubeDownloadBanner.Visibility = Visibility.Collapsed;
        }
    }

    #endregion

    #region Window Cleanup

    private void Window_Closing(object? sender, CancelEventArgs e)
    {
        try { _youtubeSearchCts?.Cancel(); } catch { }
        try { _youtubeResolveCts?.Cancel(); } catch { }
        try { _youtubeDownloadCts?.Cancel(); } catch { }
        _cts.Cancel();
        _visualizerTimer.Stop();

        // Lưu trạng thái trước khi thoát
        try
        {
            _playlistStorage.SaveState(
                Tracks,
                _currentTrack,
                _audioPlayer.Position,
                _audioPlayer.Volume,
                _audioPlayer.IsMuted
            );
        }
        catch
        {
        }

        // Hủy đăng ký sự kiện audio player để tránh rò rỉ bộ nhớ hoặc callback về window đã đóng
        _audioPlayer.StateChanged -= AudioPlayer_StateChanged;
        _audioPlayer.PositionChanged -= AudioPlayer_PositionChanged;
        _audioPlayer.DurationChanged -= AudioPlayer_DurationChanged;
        _audioPlayer.CurrentTrackChanged -= AudioPlayer_CurrentTrackChanged;
        _audioPlayer.MediaEnded -= AudioPlayer_MediaEnded;
        _audioPlayer.ErrorOccurred -= AudioPlayer_ErrorOccurred;
        _audioPlayer.VolumeChanged -= AudioPlayer_VolumeChanged;

        _sleepTimer.Tick -= SleepTimer_Tick;
        _sleepTimer.TimerStarted -= SleepTimer_StateChanged;
        _sleepTimer.TimerCancelled -= SleepTimer_StateChanged;
        _sleepTimer.TimerExpired -= SleepTimer_StateChanged;
        _sleepTimer.Dispose();

        VideoSurface.MediaPlayer = null;
        _audioPlayer.Stop();
        _audioPlayer.Dispose();
    }

    #endregion
}
