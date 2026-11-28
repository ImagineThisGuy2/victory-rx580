using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using Ellipse = System.Windows.Shapes.Ellipse;
using System.Windows.Threading;
using Microsoft.Win32;
using ViRuntimeLauncher.Models;
using ViRuntimeLauncher.Services;

namespace ViRuntimeLauncher;

public partial class MainWindow : Window
{
    private const string SupportUrl = "https://turansoft.itch.io/troya";
    private const string MaskedScreenshotGameFolder = @"D:\Games\GTA6";
    private const int EstimatedTotalShadersForProgress = 25000;

    private readonly LauncherSettings _settings;
    private readonly ProcessSessionService _session = new();
    private readonly DispatcherTimer _idleMemoryTimer;
    private readonly StringBuilder _outputBuffer = new();
    private readonly string? _screenshotPath;
    private readonly LauncherViewMode? _viewOverride;
    private readonly bool _autoDryRun;
    private readonly bool _autoWarmDryRun;
    private readonly bool _autoShowAbout;

    private enum PrepareStage
    {
        None,
        Shaders,
        Pipelines,
    }

    private RuntimeBuildInfo _avBuild;
    private RuntimeBuildInfo _mainBuild;
    private (int Files, string Summary) _avShaderCache = (0, "Scanning cache...");
    private (int Files, string Summary) _mainShaderCache = (0, "Scanning cache...");
    private PipelineCacheInfo _avPipelineCache = new(false, 0, 0, 0, null, "Scanning...");
    private PipelineCacheInfo _mainPipelineCache = new(false, 0, 0, 0, null, "Scanning...");
    private bool _cacheScanCompleted;
    private int _cacheScanGeneration;
    private Task _cacheScanTask = Task.CompletedTask;
    private int _externalVictoryCount;
    private int _idleTickCount;
    private bool _pipelinePollInFlight;
    private bool _pulseAnimating;
    private LauncherViewMode _activeViewMode;
    private bool _initializing = true;
    private PrepareStage _prepareStage = PrepareStage.None;
    private RuntimeBuildInfo? _prepareBuild;
    private bool _userStopRequested;
    private int _warmTotalCount;
    private int _warmDoneCount;

    public MainWindow(
        string? screenshotPath = null,
        LauncherViewMode? viewOverride = null,
        bool autoDryRun = false,
        bool autoWarmDryRun = false,
        bool autoShowAbout = false)
    {
        _screenshotPath = screenshotPath;
        _viewOverride = viewOverride;
        _autoDryRun = autoDryRun;
        _autoWarmDryRun = autoWarmDryRun;
        _autoShowAbout = autoShowAbout;

        InitializeComponent();

        _settings = LauncherSettings.Load();
        _activeViewMode = _viewOverride ?? _settings.ViewMode;
        _avBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Av);
        _mainBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Main);

        _session.OutputLineReceived += line => Dispatcher.BeginInvoke(() => AppendOutput(line));
        _session.StatusParsed += ev => Dispatcher.BeginInvoke(() => ApplyParsedStatus(ev));
        _session.MemorySampled += snap => Dispatcher.BeginInvoke(() => UpdateMemoryReadout(snap));
        _session.SessionEnded += (code, watchdog) => Dispatcher.BeginInvoke(() => HandleSessionEnded(code, watchdog));

        _idleMemoryTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2) };
        _idleMemoryTimer.Tick += (_, _) =>
        {
            if (!_session.IsRunning)
            {
                UpdateMemoryReadout(SystemMemory.Sample(null));
                _idleTickCount++;
                if (!IsScreenshotMode && _idleTickCount % 2 == 0)
                {
                    PollExternalWarmProgressAsync();
                }
            }
        };

        StateChanged += (_, _) =>
        {
            RootBorder.Padding = WindowState == WindowState.Maximized ? new Thickness(7) : new Thickness(0);
        };

        Loaded += MainWindow_Loaded;
        Closed += (_, _) =>
        {
            _idleMemoryTimer.Stop();
            _session.Dispose();
        };

        HydrateUiFromSettings();
        ApplyViewMode(_activeViewMode, animate: false);
        _initializing = false;
        RefreshReadiness(animate: false);
        UpdateMemoryReadout(SystemMemory.Sample(null));
        _idleMemoryTimer.Start();
        _cacheScanTask = StartCacheScanAsync();
    }

    private bool IsScreenshotMode => !string.IsNullOrEmpty(_screenshotPath);

    private bool IsBasicMode => _activeViewMode == LauncherViewMode.Basic;

    private RuntimeBuildInfo EffectiveBuild =>
        IsBasicMode
            ? _mainBuild
            : (_settings.SelectedBuild == BuildProfileId.Rx580Av ? _avBuild : _mainBuild);

    private RuntimeBuildInfo AdvancedSelectedBuild =>
        _settings.SelectedBuild == BuildProfileId.Rx580Av ? _avBuild : _mainBuild;

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        if (LaunchPlanBuilder.IsRunningAsAdministrator())
        {
            AdminWarningBadge.Visibility = Visibility.Visible;
            BasicAdminWarningBadge.Visibility = Visibility.Visible;
        }

        if (_autoDryRun)
        {
            ShowPlayDryRun();
        }
        else if (_autoWarmDryRun)
        {
            ShowWarmDryRun();
        }
        else
        {
            SetOutput(
                "Ready. Use 'Dry Run' to inspect the launch environment and command line, or 'Play' to start the runtime.",
                "Idle");
        }

        if (_autoShowAbout)
        {
            AboutFlyoutOverlay.Visibility = Visibility.Visible;
        }

        var hardwareTask = RunHardwareCheckAsync();

        if (IsScreenshotMode)
        {
            await _cacheScanTask;
            await hardwareTask;
            if (_autoWarmDryRun)
            {
                ShowWarmDryRun();
            }
            await Task.Delay(260);
            CaptureWindowScreenshot(_screenshotPath!);
            Close();
        }
    }

    private HardwareReport? _hardware;

    private async Task RunHardwareCheckAsync()
    {
        var pulse = new DoubleAnimation(1.0, 0.25, TimeSpan.FromMilliseconds(600))
        {
            AutoReverse = true,
            RepeatBehavior = RepeatBehavior.Forever,
        };
        HardwareCheckingDot.BeginAnimation(OpacityProperty, pulse);

        HardwareReport report;
        try
        {
            report = await Task.Run(HardwareCheck.Run);
        }
        catch (Exception ex)
        {
            report = new HardwareReport([new HardwareItem("Check", "Failed", CheckLevel.Warn, ex.Message)]);
        }

        _hardware = report;
        HardwareRows.Children.Clear();
        foreach (var item in report.Items)
        {
            HardwareRows.Children.Add(MakeHardwareRow(item));
        }

        HardwareTitleText.Text = report.Worst switch
        {
            CheckLevel.Block => "SYSTEM CHECK · NOT SUPPORTED",
            CheckLevel.Warn => "SYSTEM CHECK · SEE WARNINGS",
            _ => "SYSTEM CHECK · OK",
        };
        HardwareTitleText.Foreground = (Brush)FindResource(report.Worst switch
        {
            CheckLevel.Block => "StatusErrBrush",
            CheckLevel.Warn => "StatusWarnBrush",
            _ => "StatusOkBrush",
        });

        RefreshReadiness(animate: false);
    }

    private FrameworkElement MakeHardwareRow(HardwareItem item)
    {
        string brush = item.Level switch
        {
            CheckLevel.Ok => "StatusOkBrush",
            CheckLevel.Info => "AccentBrush",
            CheckLevel.Warn => "StatusWarnBrush",
            _ => "StatusErrBrush",
        };

        var row = new Grid { Margin = new Thickness(0, 1, 0, 1), ToolTip = item.Hint, Background = Brushes.Transparent };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(44) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var dot = new Ellipse
        {
            Width = 6,
            Height = 6,
            Fill = (Brush)FindResource(brush),
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 8, 0),
        };
        var label = new TextBlock
        {
            Text = item.Label,
            FontSize = 11,
            Foreground = (Brush)FindResource("TextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var value = new TextBlock
        {
            Text = item.Value,
            FontSize = 11,
            Foreground = (Brush)FindResource(item.Level == CheckLevel.Ok ? "TextPrimaryBrush" : brush),
            TextTrimming = TextTrimming.CharacterEllipsis,
            MaxWidth = 190,
            VerticalAlignment = VerticalAlignment.Center,
        };
        Grid.SetColumn(label, 1);
        Grid.SetColumn(value, 2);
        row.Children.Add(dot);
        row.Children.Add(label);
        row.Children.Add(value);
        return row;
    }

    private void HydrateUiFromSettings()
    {
        BasicViewTab.IsChecked = _activeViewMode == LauncherViewMode.Basic;
        AdvancedViewTab.IsChecked = _activeViewMode == LauncherViewMode.Advanced;

        BasicQualityCombo.SelectedIndex = _settings.BasicQuality == QualityPreset.Performance ? 1 : 0;
        UpdateBasicQualityHint();

        BuildAvRadio.IsChecked = _settings.SelectedBuild == BuildProfileId.Rx580Av;
        BuildMainRadio.IsChecked = _settings.SelectedBuild == BuildProfileId.Rx580Main;

        SeriesSToggle.IsChecked = _settings.SeriesSProfile;
        AudioOffToggle.IsChecked = _settings.AudioOff;
        FrameGenToggle.IsChecked = _settings.FrameGeneration;
        CardAllToggle.IsChecked = _settings.CardCopiesAllBuffers;

        FsrCombo.SelectedIndex = _settings.Fsr switch
        {
            FsrMode.Performance => 1,
            FsrMode.UltraPerformance => 2,
            _ => 0,
        };

        UpdateBuildCards();
        UpdateGameFolderUi();
    }

    private bool IsPreparing => _prepareStage != PrepareStage.None;

    private bool ShouldShowBasicPrepCard() =>
        IsPreparing ||
        (_cacheScanCompleted &&
         (_mainShaderCache.Files < 10_000 ||
          (_mainPipelineCache.HasKnownPipelines && _mainPipelineCache.WarmDoneCount == 0)));

    private bool? _basicPrepShown;
    private const double BasicHeight = 476;
    private const double BasicHeightWithPrep = 576;

    /// The prep card appears only after the async cache scan, so the window must grow
    /// (or shrink back) then too, not only when the view mode is applied.
    private void FitBasicHeight(bool showPrep)
    {
        if (!IsBasicMode || WindowState != WindowState.Normal || _basicPrepShown == showPrep)
        {
            return;
        }

        _basicPrepShown = showPrep;
        double target = showPrep ? BasicHeightWithPrep : BasicHeight;
        double current = double.IsNaN(Height) || Height <= 0 ? ActualHeight : Height;
        if (Math.Abs(current - target) < 1)
        {
            return;
        }

        Height = target;
        if (IsLoaded)
        {
            Rect work = SystemParameters.WorkArea;
            Top = Math.Clamp(Top, work.Top, Math.Max(work.Top, work.Bottom - target));
        }
    }

    private void ApplyViewMode(LauncherViewMode mode, bool animate)
    {
        _activeViewMode = mode;
        bool basic = mode == LauncherViewMode.Basic;

        double targetWidth = basic ? 720 : 1000;
        _basicPrepShown = basic ? ShouldShowBasicPrepCard() : null;
        double targetHeight = basic ? (ShouldShowBasicPrepCard() ? BasicHeightWithPrep : BasicHeight) : 748;
        double targetMinWidth = basic ? 640 : 900;
        double targetMinHeight = basic ? 392 : 656;

        if (WindowState == WindowState.Normal)
        {
            if (IsLoaded)
            {
                // Capture current center BEFORE mutating MinWidth/MinHeight (which would resize the window early and drift it).
                double currentW = double.IsNaN(Width) || Width <= 0 ? ActualWidth : Width;
                double currentH = double.IsNaN(Height) || Height <= 0 ? ActualHeight : Height;
                double cx = Left + (currentW / 2.0);
                double cy = Top + (currentH / 2.0);

                MinWidth = 0;
                MinHeight = 0;
                Width = targetWidth;
                Height = targetHeight;
                MinWidth = targetMinWidth;
                MinHeight = targetMinHeight;

                Rect work = SystemParameters.WorkArea;
                double maxLeft = Math.Max(work.Left, work.Right - targetWidth);
                double maxTop = Math.Max(work.Top, work.Bottom - targetHeight);
                Left = Math.Clamp(cx - (targetWidth / 2.0), work.Left, maxLeft);
                Top = Math.Clamp(cy - (targetHeight / 2.0), work.Top, maxTop);
            }
            else
            {
                MinWidth = targetMinWidth;
                MinHeight = targetMinHeight;
                Width = targetWidth;
                Height = targetHeight;
            }
        }
        else
        {
            MinWidth = targetMinWidth;
            MinHeight = targetMinHeight;
        }

        BasicViewGrid.Visibility = basic ? Visibility.Visible : Visibility.Collapsed;
        AdvancedViewGrid.Visibility = basic ? Visibility.Collapsed : Visibility.Visible;
        FooterNoticeText.Text = basic
            ? "Free community project · Built on VIctory · Bring your own game copy"
            : "Free community project. Built on VIctory and community forks. Bring your own legally owned game copy.";

        if (animate)
        {
            UIElement target = basic ? BasicViewGrid : AdvancedViewGrid;
            target.BeginAnimation(OpacityProperty, new DoubleAnimation(0.0, 1.0, TimeSpan.FromMilliseconds(150)));
        }
        else
        {
            BasicViewGrid.Opacity = 1.0;
            AdvancedViewGrid.Opacity = 1.0;
        }
    }

    private void UpdateBasicQualityHint()
    {
        BasicQualityHintText.Text = _settings.BasicQuality == QualityPreset.Performance
            ? "Series S profile with FidelityFX FSR 2x scaling"
            : "Series S defaults for RX 580";
    }

    private Task StartCacheScanAsync()
    {
        int gen = ++_cacheScanGeneration;
        string avDir = _avBuild.CacheDirectory;
        string mainDir = _mainBuild.CacheDirectory;

        return Task.Run(async () =>
        {
            var avShaders = RuntimeBuilds.InspectShaderCache(avDir);
            var avPipes = RuntimeBuilds.InspectPipelineCache(avDir);
            var mainShaders = RuntimeBuilds.InspectShaderCache(mainDir);
            var mainPipes = RuntimeBuilds.InspectPipelineCache(mainDir);
            int extCount = _session.CountExternalVictoryProcesses();

            await Dispatcher.InvokeAsync(() =>
            {
                if (gen != _cacheScanGeneration)
                {
                    return;
                }

                _avShaderCache = avShaders;
                _avPipelineCache = avPipes;
                _mainShaderCache = mainShaders;
                _mainPipelineCache = mainPipes;
                _externalVictoryCount = extCount;
                _cacheScanCompleted = true;

                UpdateBuildCards();
                RefreshReadiness(animate: false);
            });
        });
    }

    private void PollExternalWarmProgressAsync()
    {
        if (_pipelinePollInFlight)
        {
            return;
        }

        _pipelinePollInFlight = true;
        string avDir = _avBuild.CacheDirectory;
        string mainDir = _mainBuild.CacheDirectory;

        _ = Task.Run(async () =>
        {
            try
            {
                int extCount = _session.CountExternalVictoryProcesses();
                var avPipes = RuntimeBuilds.InspectPipelineCache(avDir);
                var mainPipes = RuntimeBuilds.InspectPipelineCache(mainDir);

                await Dispatcher.InvokeAsync(() =>
                {
                    _externalVictoryCount = extCount;
                    _avPipelineCache = avPipes;
                    _mainPipelineCache = mainPipes;
                    if (!IsPreparing)
                    {
                        UpdateBuildCards();
                    }
                });
            }
            finally
            {
                _pipelinePollInFlight = false;
            }
        });
    }

    private void SetPrepareLoaderVisual(bool active, string? badgeText, double? progressPercent, bool indeterminate = false)
    {
        if (active)
        {
            PrepareActiveBadge.Visibility = Visibility.Visible;
            PrepareActiveBadgeText.Text = string.IsNullOrEmpty(badgeText) ? "Warming" : badgeText;
            if (!_pulseAnimating)
            {
                _pulseAnimating = true;
                var pulse = new DoubleAnimation(1.0, 0.25, TimeSpan.FromMilliseconds(750))
                {
                    AutoReverse = true,
                    RepeatBehavior = RepeatBehavior.Forever,
                };
                PreparePulseDot.BeginAnimation(OpacityProperty, pulse);
            }
        }
        else
        {
            PrepareActiveBadge.Visibility = Visibility.Collapsed;
            if (_pulseAnimating)
            {
                _pulseAnimating = false;
                PreparePulseDot.BeginAnimation(OpacityProperty, null);
                PreparePulseDot.Opacity = 1.0;
            }
        }

        if (indeterminate)
        {
            ShaderProgressBar.Visibility = Visibility.Visible;
            ShaderProgressBar.IsIndeterminate = true;
        }
        else if (progressPercent is double pct && pct > 0)
        {
            ShaderProgressBar.Visibility = Visibility.Visible;
            ShaderProgressBar.IsIndeterminate = false;
            ShaderProgressBar.Value = Math.Clamp(pct, 0.0, 100.0);
        }
        else if (!IsPreparing)
        {
            ShaderProgressBar.Visibility = Visibility.Collapsed;
            ShaderProgressBar.IsIndeterminate = false;
        }
    }

    private void UpdateBuildCards()
    {
        BuildAvDateText.Text = _avBuild.DateSummary;
        BuildAvDateText.Foreground = (Brush)FindResource(_avBuild.Exists ? "TextMutedBrush" : "StatusWarnBrush");

        BuildMainDateText.Text = _mainBuild.DateSummary;
        BuildMainDateText.Foreground = (Brush)FindResource(_mainBuild.Exists ? "TextMutedBrush" : "StatusWarnBrush");

        bool selectedAv = _settings.SelectedBuild == BuildProfileId.Rx580Av;
        var (_, cacheSummary) = selectedAv ? _avShaderCache : _mainShaderCache;
        var advPipe = selectedAv ? _avPipelineCache : _mainPipelineCache;
        string cacheLeaf = Path.GetFileName(AdvancedSelectedBuild.CacheDirectory);
        ShaderCacheStatusText.Text = $"1. Shaders  ·  {cacheLeaf}  ·  {cacheSummary}";
        PipelineCacheStatusText.Text = $"2. Pipelines  ·  {advPipe.StatusSummary}";

        if (!IsPreparing)
        {
            bool externalWarming = _externalVictoryCount > 0 && advPipe.HasKnownPipelines && (advPipe.ProgressPercent is null || advPipe.ProgressPercent < 100.0);
            bool scanning = !_cacheScanCompleted;
            if (scanning)
            {
                SetPrepareLoaderVisual(active: true, badgeText: "Scanning", progressPercent: null, indeterminate: true);
            }
            else if (externalWarming)
            {
                string badge = advPipe.ProgressPercent is double p
                    ? string.Create(CultureInfo.InvariantCulture, $"Warming · {p:0.0}%")
                    : "Warming";
                SetPrepareLoaderVisual(active: true, badgeText: badge, progressPercent: advPipe.ProgressPercent, indeterminate: advPipe.ProgressPercent is null);
            }
            else
            {
                SetPrepareLoaderVisual(active: false, badgeText: null, progressPercent: advPipe.ProgressPercent, indeterminate: false);
            }
        }

        // In Basic mode, show Prepare ONLY when shaders are missing, pipeline warm is pending, or preparation is running.
        bool showBasicPrep = ShouldShowBasicPrepCard();
        BasicShaderPrepCard.Visibility = showBasicPrep ? Visibility.Visible : Visibility.Collapsed;
        FitBasicHeight(showBasicPrep);
        if (!IsPreparing)
        {
            if (_mainShaderCache.Files < 10_000)
            {
                BasicShaderStatusText.Text = "Step 1: Translate shaders  ·  Step 2: " + _mainPipelineCache.StatusSummary;
            }
            else if (_mainPipelineCache.HasKnownPipelines)
            {
                BasicShaderStatusText.Text = $"Step 2: Warm recorded effects  ·  skipped: {_mainPipelineCache.WarmBadCount:N0} unstable effects";
            }
            else
            {
                BasicShaderStatusText.Text = _mainPipelineCache.StatusSummary;
            }
        }
    }

    private void UpdateGameFolderUi()
    {
        bool valid = LaunchPlanBuilder.IsValidGameFolder(_settings.GameFolder);

        if (valid)
        {
            GameFolderPathText.Text = IsScreenshotMode ? MaskedScreenshotGameFolder : _settings.GameFolder;
            var fi = new FileInfo(Path.Combine(_settings.GameFolder, LaunchPlanBuilder.GameExecutableName));
            GameFolderCheckIcon.Text = "\uE73E";
            GameFolderCheckIcon.Foreground = (Brush)FindResource("StatusOkBrush");
            GameFolderStatusText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"{LaunchPlanBuilder.GameExecutableName}  ·  {fi.Length / (1024.0 * 1024.0):0.0} MB");
            GameFolderStatusText.Foreground = (Brush)FindResource("TextSecondaryBrush");

            // Basic view: picker only, no full path details
            BasicGameFolderIcon.Text = "\uE73E";
            BasicGameFolderIcon.Foreground = (Brush)FindResource("StatusOkBrush");
            BasicGameFolderStatusText.Text = "Game files verified";
            BasicGameFolderStatusText.Foreground = (Brush)FindResource("TextSecondaryBrush");
            BasicBrowseButtonText.Text = "Change";
        }
        else if (!string.IsNullOrWhiteSpace(_settings.GameFolder))
        {
            GameFolderPathText.Text = IsScreenshotMode ? MaskedScreenshotGameFolder : _settings.GameFolder;
            GameFolderCheckIcon.Text = "\uE7BA";
            GameFolderCheckIcon.Foreground = (Brush)FindResource("StatusWarnBrush");
            GameFolderStatusText.Text = $"Missing {LaunchPlanBuilder.GameExecutableName} in selected folder";
            GameFolderStatusText.Foreground = (Brush)FindResource("StatusWarnBrush");

            BasicGameFolderIcon.Text = "\uE7BA";
            BasicGameFolderIcon.Foreground = (Brush)FindResource("StatusWarnBrush");
            BasicGameFolderStatusText.Text = "Executable not found in folder";
            BasicGameFolderStatusText.Foreground = (Brush)FindResource("StatusWarnBrush");
            BasicBrowseButtonText.Text = "Select";
        }
        else
        {
            GameFolderPathText.Text = "Select folder containing game_scarlett_master.exe";
            GameFolderCheckIcon.Text = "\uE946";
            GameFolderCheckIcon.Foreground = (Brush)FindResource("TextMutedBrush");
            GameFolderStatusText.Text = "Game installation folder not set";
            GameFolderStatusText.Foreground = (Brush)FindResource("TextMutedBrush");

            BasicGameFolderIcon.Text = "\uE946";
            BasicGameFolderIcon.Foreground = (Brush)FindResource("TextMutedBrush");
            BasicGameFolderStatusText.Text = "Not selected";
            BasicGameFolderStatusText.Foreground = (Brush)FindResource("TextMutedBrush");
            BasicBrowseButtonText.Text = "Select";
        }
    }

    private void RefreshReadiness(bool animate = true)
    {
        bool running = _session.IsRunning;
        bool validGame = LaunchPlanBuilder.IsValidGameFolder(_settings.GameFolder);
        bool validAdvExe = AdvancedSelectedBuild.Exists;
        bool validBasicExe = _mainBuild.Exists;

        // Advanced controls
        BrowseGameButton.IsEnabled = !running;
        BuildAvRadio.IsEnabled = !running;
        BuildMainRadio.IsEnabled = !running;
        SeriesSToggle.IsEnabled = !running;
        AudioOffToggle.IsEnabled = !running;
        FsrCombo.IsEnabled = !running;
        FrameGenToggle.IsEnabled = !running;
        CardAllToggle.IsEnabled = !running;
        PrepareShadersButton.IsEnabled = !running && validGame && validAdvExe;
        DryRunPlayButton.IsEnabled = !running && validGame;
        WarmDryRunButton.IsEnabled = !running && validGame;

        // Basic controls
        BasicBrowseGameButton.IsEnabled = !running;
        BasicQualityCombo.IsEnabled = !running;
        BasicPrepareShadersButton.IsEnabled = !running && validGame && validBasicExe;
        BasicMemoryRow.Visibility = running ? Visibility.Visible : Visibility.Collapsed;

        if (running)
        {
            PlayButton.Style = (Style)FindResource("StopButton");
            PlayButton.IsEnabled = true;
            PlayButtonIcon.Text = "\uE71A";
            PlayButtonLabel.Text = "Stop";

            BasicPlayButton.Style = (Style)FindResource("StopButton");
            BasicPlayButton.IsEnabled = true;
            BasicPlayButtonIcon.Text = "\uE71A";
            BasicPlayButtonLabel.Text = "Stop";
            return;
        }

        PlayButton.Style = (Style)FindResource("PrimaryButton");
        PlayButtonIcon.Text = "\uE768";
        PlayButtonLabel.Text = "Play";
        PlayButton.IsEnabled = validGame && validAdvExe && !(_hardware?.Blocks ?? false);

        BasicPlayButton.Style = (Style)FindResource("PrimaryButton");
        BasicPlayButtonIcon.Text = "\uE768";
        BasicPlayButtonLabel.Text = "Play";
        BasicPlayButton.IsEnabled = validGame && validBasicExe && !(_hardware?.Blocks ?? false);

        // Advanced headline
        string advHeadline;
        string advDot;
        if (!validGame)
        {
            advHeadline = "Select a game folder containing game_scarlett_master.exe";
            advDot = "StatusWarnBrush";
        }
        else if (!validAdvExe)
        {
            advHeadline = $"{AdvancedSelectedBuild.DisplayName} executable not found";
            advDot = "StatusErrBrush";
        }
        else
        {
            string profile = _settings.SeriesSProfile ? "Series S" : "Series X";
            advHeadline = $"Ready  ·  {AdvancedSelectedBuild.DisplayName}  ·  {profile}";
            advDot = "StatusOkBrush";
        }

        // Basic headline + one-line calm status
        string basicHeadline;
        string basicDot;
        string basicOneLine;
        if (!validGame)
        {
            basicHeadline = "Select your game folder to get started";
            basicDot = "StatusWarnBrush";
            basicOneLine = "Point to the folder containing game_scarlett_master.exe.";
        }
        else if (!validBasicExe)
        {
            basicHeadline = "Runtime executable not found";
            basicDot = "StatusErrBrush";
            basicOneLine = "Switch to Advanced view to inspect build paths.";
        }
        else if (_cacheScanCompleted && _mainShaderCache.Files < 10_000)
        {
            basicHeadline = "Shader preparation recommended";
            basicDot = "StatusWarnBrush";
            basicOneLine = "Prepare shaders once for smoother startup, or press Play directly.";
        }
        else
        {
            string quality = _settings.BasicQuality == QualityPreset.Performance ? "Performance" : "Balanced";
            basicHeadline = "Ready to play";
            basicDot = "StatusOkBrush";
            basicOneLine = $"Series S  ·  {quality}  ·  Memory guard active";
        }

        SetStatusHeadline(advHeadline, advDot, basicHeadline, basicDot, basicOneLine, animate);
    }

    private void SetStatusHeadline(
        string advText,
        string advDotKey,
        string basicText,
        string basicDotKey,
        string? basicOneLine,
        bool animate = true)
    {
        StatusHeadlineText.Text = advText;
        StatusDot.Fill = (Brush)FindResource(advDotKey);

        BasicStatusHeadlineText.Text = basicText;
        BasicStatusDot.Fill = (Brush)FindResource(basicDotKey);
        if (basicOneLine is not null)
        {
            BasicOneLineStatusText.Text = basicOneLine;
        }

        if (animate)
        {
            var fade = new DoubleAnimation(0.45, 1.0, TimeSpan.FromMilliseconds(150));
            if (IsBasicMode)
            {
                BasicStatusStrip.BeginAnimation(OpacityProperty, fade);
            }
            else
            {
                StatusStrip.BeginAnimation(OpacityProperty, fade);
            }
        }
    }

    private void UpdateMemoryReadout(MemorySnapshot snap)
    {
        if (snap.ProcessPrivateGb is double priv)
        {
            string vram = snap.ProcessVramGb is double v
                ? string.Create(CultureInfo.InvariantCulture, $"  ·  VRAM: {v:0.00} GB")
                : string.Empty;
            double limit = IsPreparing ? 20.0 : 28.0;
            string line = string.Create(
                CultureInfo.InvariantCulture,
                $"Process: {priv:0.00} / {limit:0} GB{vram}  ·  System Free: {snap.FreePhysicalGb:0.0} GB");
            MemoryReadoutText.Text = line;
            BasicMemoryReadoutText.Text = line;
        }
        else
        {
            string line = string.Create(
                CultureInfo.InvariantCulture,
                $"Process: --  ·  System Free: {snap.FreePhysicalGb:0.0} / {snap.TotalPhysicalGb:0.0} GB");
            MemoryReadoutText.Text = line;
            BasicMemoryReadoutText.Text = line;
        }
    }

    private void ApplyParsedStatus(SessionStatusEvent ev)
    {
        if (!string.IsNullOrEmpty(ev.Headline))
        {
            string brush = ev.Headline.Contains("device removed", StringComparison.OrdinalIgnoreCase)
                ? "StatusErrBrush"
                : "StatusOkBrush";
            SetStatusHeadline(ev.Headline, brush, ev.Headline, brush, ev.Headline, animate: false);
        }

        if (_prepareStage == PrepareStage.Shaders && ev.ShaderProgressPercent is double shaderPct)
        {
            double pct = Math.Clamp(shaderPct, 1.0, 99.0);
            string text = ev.Headline ?? string.Create(CultureInfo.InvariantCulture, $"Preparing shaders · {shaderPct:0}%");

            SetPrepareLoaderVisual(active: true, badgeText: "Step 1", progressPercent: pct, indeterminate: false);
            ShaderCacheStatusText.Text = text;

            BasicShaderPrepCard.Visibility = Visibility.Visible;
            BasicShaderProgressBar.Visibility = Visibility.Visible;
            BasicShaderProgressBar.IsIndeterminate = false;
            BasicShaderProgressBar.Value = pct;
            BasicShaderStatusText.Text = text;
            BasicOneLineStatusText.Text = text;
        }
        else if (_prepareStage == PrepareStage.Shaders && ev.CachedShadersCount is int count)
        {
            double pct = Math.Clamp(count * 100.0 / EstimatedTotalShadersForProgress, 2.0, 99.0);
            string text = string.Create(CultureInfo.InvariantCulture, $"1. Shaders  ·  {count:N0} shaders in cache");

            SetPrepareLoaderVisual(active: true, badgeText: "Step 1/2", progressPercent: pct, indeterminate: false);
            ShaderCacheStatusText.Text = text;

            BasicShaderPrepCard.Visibility = Visibility.Visible;
            BasicShaderProgressBar.Visibility = Visibility.Visible;
            BasicShaderProgressBar.IsIndeterminate = false;
            BasicShaderProgressBar.Value = pct;
            BasicShaderStatusText.Text = text;
            BasicOneLineStatusText.Text = text;
        }
        else if (_prepareStage == PrepareStage.Pipelines &&
                 (ev.WarmDoneCount is not null || ev.WarmTotalCount is not null || ev.WarmBadDelta is not null || !string.IsNullOrEmpty(ev.WarmProgressLine)))
        {
            if (ev.WarmTotalCount is int t && t > 0)
            {
                _warmTotalCount = t;
            }
            if (ev.WarmDoneCount is int d)
            {
                _warmDoneCount = d;
            }

            string cacheDir = (_prepareBuild ?? EffectiveBuild).CacheDirectory;
            var pipeInfo = RuntimeBuilds.InspectPipelineCache(cacheDir);

            string progressPart = _warmTotalCount > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{_warmDoneCount:N0} / {_warmTotalCount:N0}")
                : (ev.WarmProgressLine ?? "warming...");
            string text = string.Create(
                CultureInfo.InvariantCulture,
                $"2. Pipelines  ·  {progressPart}  ·  skipped: {pipeInfo.WarmBadCount:N0} unstable effects");

            BasicShaderPrepCard.Visibility = Visibility.Visible;
            BasicShaderProgressBar.Visibility = Visibility.Visible;

            if (_warmTotalCount > 0)
            {
                double pct = Math.Clamp(_warmDoneCount * 100.0 / _warmTotalCount, 2.0, 100.0);
                string badge = string.Create(CultureInfo.InvariantCulture, $"Step 2/2 · {pct:0.0}%");
                SetPrepareLoaderVisual(active: true, badgeText: badge, progressPercent: pct, indeterminate: false);
                BasicShaderProgressBar.IsIndeterminate = false;
                BasicShaderProgressBar.Value = pct;
            }
            else
            {
                SetPrepareLoaderVisual(active: true, badgeText: "Step 2/2", progressPercent: null, indeterminate: true);
            }

            PipelineCacheStatusText.Text = text;
            BasicShaderStatusText.Text = text;
            BasicOneLineStatusText.Text = text;
        }
    }

    private void HandleSessionEnded(int exitCode, string? watchdogReason)
    {
        var completedStage = _prepareStage;
        var prepBuild = _prepareBuild;
        bool userStopped = _userStopRequested;
        _userStopRequested = false;

        // If Step 1 (shaders) finished cleanly and was not stopped, chain into Step 2 (pipelines).
        if (completedStage == PrepareStage.Shaders && exitCode == 0 && string.IsNullOrEmpty(watchdogReason) && !userStopped && prepBuild is not null)
        {
            var pipeInfo = RuntimeBuilds.InspectPipelineCache(prepBuild.CacheDirectory);
            if (prepBuild.Id != BuildProfileId.Rx580Av)
            {
                // main-fps has one step: the game makes its pipelines itself while playing.
                _prepareStage = PrepareStage.None;
                _prepareBuild = null;
                HidePrepareProgressBars();
                AppendOutput("Shaders prepared. Press Play.");
                SetStatusHeadline("Shaders prepared · ready to play", "StatusOkBrush",
                    "Shaders prepared", "StatusOkBrush", "Shaders prepared. Press Play.");
                RefreshAfterSession();
                return;
            }

            if (!pipeInfo.HasKnownPipelines)
            {
                _prepareStage = PrepareStage.None;
                _prepareBuild = null;
                HidePrepareProgressBars();

                const string step2Msg = "Play once to record effects, then prepare again";
                AppendOutput($"Step 1/2 complete. Step 2/2 skipped: {step2Msg}.");
                SetStatusHeadline(
                    "Step 1 complete · Play once to record effects",
                    "StatusOkBrush",
                    "Step 1 complete",
                    "StatusOkBrush",
                    step2Msg);

                RefreshAfterSession();
                return;
            }

            AppendOutput($"Step 1/2 complete. Starting Step 2/2: Pipeline warm (skipped: {pipeInfo.WarmBadCount:N0} unstable effects)...");
            if (TryStartPipelineWarmStep(prepBuild, pipeInfo))
            {
                return;
            }
        }

        _prepareStage = PrepareStage.None;
        _prepareBuild = null;
        HidePrepareProgressBars();

        if (!string.IsNullOrEmpty(watchdogReason))
        {
            AppendOutput($"Session stopped by watchdog: {watchdogReason}");
            SetStatusHeadline("Stopped by RAM watchdog", "StatusWarnBrush", "Stopped by memory guard", "StatusWarnBrush", "Memory limit reached to keep Windows responsive.");
        }
        else if (userStopped)
        {
            AppendOutput("Session stopped by user.");
            SetStatusHeadline("Stopped", "StatusWarnBrush", "Stopped", "StatusWarnBrush", "Stopped.");
        }
        else
        {
            AppendOutput($"Process exited with code {exitCode}.");
            if (completedStage == PrepareStage.Pipelines && exitCode == 0)
            {
                var pipeInfo = prepBuild is not null
                    ? RuntimeBuilds.InspectPipelineCache(prepBuild.CacheDirectory)
                    : _mainPipelineCache;
                string doneMsg = string.Create(
                    CultureInfo.InvariantCulture,
                    $"Preparation complete · skipped: {pipeInfo.WarmBadCount:N0} unstable effects");
                SetStatusHeadline(doneMsg, "StatusOkBrush", "Preparation complete", "StatusOkBrush", doneMsg);
            }
            else if (exitCode != 0)
            {
                string msg = $"Session exited with code {exitCode}";
                SetStatusHeadline(msg, "StatusErrBrush", msg, "StatusErrBrush", msg);
            }
        }

        RefreshAfterSession();
    }

    private void HidePrepareProgressBars()
    {
        SetPrepareLoaderVisual(active: false, badgeText: null, progressPercent: null, indeterminate: false);
        BasicShaderProgressBar.Visibility = Visibility.Collapsed;
        BasicShaderProgressBar.IsIndeterminate = false;
    }

    private void RefreshAfterSession()
    {
        _avBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Av);
        _mainBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Main);
        UpdateBuildCards();
        RefreshReadiness(animate: false);
        UpdateMemoryReadout(SystemMemory.Sample(null));
        _cacheScanTask = StartCacheScanAsync();
    }

    private bool TryStartPipelineWarmStep(RuntimeBuildInfo build, PipelineCacheInfo pipeInfo)
    {
        var plan = LaunchPlanBuilder.BuildPipelineWarmPlan(_settings, build, jobs: 3);
        _prepareStage = PrepareStage.Pipelines;
        _prepareBuild = build;
        _warmTotalCount = 0;
        _warmDoneCount = 0;

        SetPrepareLoaderVisual(active: true, badgeText: "Step 2/2", progressPercent: pipeInfo.ProgressPercent, indeterminate: pipeInfo.ProgressPercent is null);
        BasicShaderPrepCard.Visibility = Visibility.Visible;
        BasicShaderProgressBar.Visibility = Visibility.Visible;
        BasicShaderProgressBar.IsIndeterminate = pipeInfo.ProgressPercent is null;
        if (pipeInfo.ProgressPercent is double p2)
        {
            BasicShaderProgressBar.Value = p2;
        }

        OutputModeText.Text = "· Pipeline Warm (Step 2/2)";
        AppendOutput($"Starting {plan.ModeLabel} (Idle priority, 3 jobs, < 3 GB free RAM guard)...\nLog: {plan.LogFilePath}");

        try
        {
            _session.Start(plan);
            string msg = string.Create(
                CultureInfo.InvariantCulture,
                $"Step 2/2 · Warming effects ({build.DisplayName}) · skipped: {pipeInfo.WarmBadCount:N0} unstable effects");
            PipelineCacheStatusText.Text = msg;
            BasicShaderStatusText.Text = msg;
            SetStatusHeadline(msg, "StatusOkBrush", "Step 2/2: Warming effects...", "StatusOkBrush", msg);
            RefreshReadiness(animate: false);
            return true;
        }
        catch (Exception ex)
        {
            _prepareStage = PrepareStage.None;
            _prepareBuild = null;
            HidePrepareProgressBars();
            AppendOutput($"Pipeline warm failed: {ex.Message}");
            SetStatusHeadline("Pipeline warm failed", "StatusErrBrush", "Pipeline warm failed", "StatusErrBrush", ex.Message);
            RefreshAfterSession();
            return false;
        }
    }

    private void SetOutput(string text, string modeLabel)
    {
        _outputBuffer.Clear();
        _outputBuffer.Append(text);
        OutputTextBox.Text = text;
        OutputModeText.Text = $"· {modeLabel}";
        OutputTextBox.ScrollToHome();
    }

    private void AppendOutput(string line)
    {
        if (_outputBuffer.Length > 48_000)
        {
            _outputBuffer.Remove(0, 16_000);
        }

        _outputBuffer.AppendLine(line);
        OutputTextBox.Text = _outputBuffer.ToString();
        OutputTextBox.ScrollToEnd();
    }

    private void ShowPlayDryRun()
    {
        var plan = LaunchPlanBuilder.BuildPlayPlan(_settings, AdvancedSelectedBuild, basicMode: false);
        string text = IsScreenshotMode
            ? LaunchPlanBuilder.FormatDryRun(plan, _settings.GameFolder, MaskedScreenshotGameFolder)
            : LaunchPlanBuilder.FormatDryRun(plan);
        SetOutput(text, "Dry Run · Play");
    }

    private void ShowWarmDryRun()
    {
        var pipeInfo = RuntimeBuilds.InspectPipelineCache(AdvancedSelectedBuild.CacheDirectory);
        string text = IsScreenshotMode
            ? LaunchPlanBuilder.FormatPrepareDryRun(_settings, AdvancedSelectedBuild, pipeInfo, _settings.GameFolder, MaskedScreenshotGameFolder)
            : LaunchPlanBuilder.FormatPrepareDryRun(_settings, AdvancedSelectedBuild, pipeInfo);
        SetOutput(text, "Dry Run · Prepare (2 steps)");
    }

    // Event handlers

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    private void ViewMode_Changed(object sender, RoutedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        LauncherViewMode next = BasicViewTab.IsChecked == true
            ? LauncherViewMode.Basic
            : LauncherViewMode.Advanced;
        if (next == _activeViewMode)
        {
            return;
        }

        _settings.ViewMode = next;
        _settings.Save();
        ApplyViewMode(next, animate: true);
        RefreshReadiness(animate: false);
    }

    private void BasicQualityCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        _settings.BasicQuality = BasicQualityCombo.SelectedIndex == 1
            ? QualityPreset.Performance
            : QualityPreset.Balanced;
        _settings.Save();
        UpdateBasicQualityHint();
        RefreshReadiness(animate: false);
    }

    private void BrowseGame_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog
        {
            Title = "Select folder containing game_scarlett_master.exe",
            Multiselect = false,
        };

        if (Directory.Exists(_settings.GameFolder))
        {
            dialog.InitialDirectory = _settings.GameFolder;
        }

        if (dialog.ShowDialog(this) != true)
        {
            return;
        }

        _settings.GameFolder = dialog.FolderName;
        _settings.Save();
        UpdateGameFolderUi();
        RefreshReadiness();
    }

    private void RefreshBuilds_Click(object sender, RoutedEventArgs e)
    {
        _avBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Av);
        _mainBuild = RuntimeBuilds.Inspect(BuildProfileId.Rx580Main);
        ShaderCacheStatusText.Text = "1. Shaders  ·  Refreshing...";
        PipelineCacheStatusText.Text = "2. Pipelines  ·  Refreshing...";
        UpdateGameFolderUi();
        RefreshReadiness();
        _cacheScanTask = StartCacheScanAsync();
    }

    private void BuildProfile_Changed(object sender, RoutedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        _settings.SelectedBuild = BuildAvRadio.IsChecked == true
            ? BuildProfileId.Rx580Av
            : BuildProfileId.Rx580Main;
        _settings.Save();
        UpdateBuildCards();
        RefreshReadiness();
    }

    private void Setting_Changed(object sender, RoutedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        _settings.SeriesSProfile = SeriesSToggle.IsChecked == true;
        _settings.AudioOff = AudioOffToggle.IsChecked == true;
        _settings.FrameGeneration = FrameGenToggle.IsChecked == true;
        _settings.CardCopiesAllBuffers = CardAllToggle.IsChecked == true;
        _settings.Save();
        RefreshReadiness(animate: false);
    }

    private void FsrCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        _settings.Fsr = FsrCombo.SelectedIndex switch
        {
            1 => FsrMode.Performance,
            2 => FsrMode.UltraPerformance,
            _ => FsrMode.Off,
        };
        _settings.Save();
    }

    private void DryRunPlay_Click(object sender, RoutedEventArgs e) => ShowPlayDryRun();

    private void WarmDryRun_Click(object sender, RoutedEventArgs e) => ShowWarmDryRun();

    private bool CheckExternalVictoryBlocked(string actionName)
    {
        int externalCount = _session.CountExternalVictoryProcesses();
        if (externalCount <= 0)
        {
            return false;
        }

        string msg = string.Create(
            CultureInfo.InvariantCulture,
            $"Blocked {actionName}: {externalCount} victory.exe process(es) already running (e.g. background pipeline warm). Wait for it to finish first.");
        SetOutput(msg + Environment.NewLine, "Blocked");
        SetStatusHeadline(
            "Another victory.exe is already running",
            "StatusWarnBrush",
            "Another session is running",
            "StatusWarnBrush",
            "A background victory.exe (such as pipeline warm) is active. Wait until it finishes.");
        return true;
    }

    private void PlayOrStop_Click(object sender, RoutedEventArgs e)
    {
        if (_session.IsRunning)
        {
            _userStopRequested = true;
            AppendOutput("Stopping active process...");
            BasicOneLineStatusText.Text = "Stopping runtime...";
            _session.Stop();
            return;
        }

        if (CheckExternalVictoryBlocked("Play"))
        {
            return;
        }

        var build = EffectiveBuild;

        // Without prepared shaders the first start draws a black world with broken text
        // for a long time while every pipeline is made on the fly.
        var (shaderFiles, _) = RuntimeBuilds.InspectShaderCache(build.CacheDirectory);
        // A prepared cache holds ~25k+ shader files; playing unprepared only adds a few hundred.
        if (shaderFiles < 10_000)
        {
            var answer = Dialogs.PrepareWarningDialog.Ask(this);
            if (answer == Dialogs.PrepareWarningChoice.Prepare)
            {
                PrepareShaders_Click(sender, e);
                return;
            }

            if (answer != Dialogs.PrepareWarningChoice.PlayAnyway)
            {
                return;
            }
        }

        var plan = LaunchPlanBuilder.BuildPlayPlan(_settings, build, basicMode: IsBasicMode);
        _prepareStage = PrepareStage.None;
        _prepareBuild = null;
        _userStopRequested = false;
        SetOutput($"Starting {plan.ModeLabel}...\nLog: {plan.LogFilePath}\n", "Live run.log");

        try
        {
            _session.Start(plan);
            string launching = $"Launching {build.DisplayName}...";
            SetStatusHeadline(launching, "StatusOkBrush", "Launching game...", "StatusOkBrush", "Starting runtime session...");
            RefreshReadiness(animate: false);
        }
        catch (Exception ex)
        {
            AppendOutput($"Launch failed: {ex.Message}");
            SetStatusHeadline("Launch failed", "StatusErrBrush", "Launch failed", "StatusErrBrush", ex.Message);
            RefreshReadiness(animate: false);
        }
    }

    private void PrepareShaders_Click(object sender, RoutedEventArgs e)
    {
        if (_session.IsRunning)
        {
            return;
        }

        if (CheckExternalVictoryBlocked("Prepare"))
        {
            return;
        }

        var build = EffectiveBuild;
        var plan = LaunchPlanBuilder.BuildWarmPlan(_settings, build, jobs: 4);
        _prepareStage = PrepareStage.Shaders;
        _prepareBuild = build;
        _userStopRequested = false;

        SetPrepareLoaderVisual(active: true, badgeText: "Step 1/2", progressPercent: null, indeterminate: true);
        BasicShaderPrepCard.Visibility = Visibility.Visible;
        BasicShaderProgressBar.Visibility = Visibility.Visible;
        BasicShaderProgressBar.IsIndeterminate = true;

        SetOutput($"Starting {plan.ModeLabel} (Idle priority, 4 jobs)...\nLog: {plan.LogFilePath}\n", "Prepare (Step 1/2)");

        try
        {
            _session.Start(plan);
            string warming = $"Step 1/2 · Preparing shaders ({build.DisplayName})...";
            SetStatusHeadline(warming, "StatusOkBrush", "Step 1/2: Preparing shaders...", "StatusOkBrush", "Translating shader cache at low priority...");
            RefreshReadiness(animate: false);
        }
        catch (Exception ex)
        {
            _prepareStage = PrepareStage.None;
            _prepareBuild = null;
            HidePrepareProgressBars();
            AppendOutput($"Preparation failed: {ex.Message}");
            SetStatusHeadline("Preparation failed", "StatusErrBrush", "Preparation failed", "StatusErrBrush", ex.Message);
            RefreshReadiness(animate: false);
        }
    }

    private void OpenLogs_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string logsDir = RuntimeBuilds.LogsRoot;
            Directory.CreateDirectory(logsDir);
            Process.Start(new ProcessStartInfo
            {
                FileName = logsDir,
                UseShellExecute = true,
            });
        }
        catch (Exception ex)
        {
            AppendOutput($"Could not open logs folder: {ex.Message}");
        }
    }

    private void CopyLog_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            Clipboard.SetText(OutputTextBox.Text);
        }
        catch
        {
            // Clipboard may be locked by another process.
        }
    }

    private void ClearLog_Click(object sender, RoutedEventArgs e)
    {
        SetOutput(string.Empty, _session.IsRunning ? "Live" : "Idle");
    }

    private void AboutVersion_Click(object sender, RoutedEventArgs e)
    {
        AboutFlyoutOverlay.Visibility = AboutFlyoutOverlay.Visibility == Visibility.Visible
            ? Visibility.Collapsed
            : Visibility.Visible;
    }

    private void AboutClose_Click(object sender, RoutedEventArgs e)
    {
        AboutFlyoutOverlay.Visibility = Visibility.Collapsed;
    }

    private void AboutBackdrop_MouseDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        AboutFlyoutOverlay.Visibility = Visibility.Collapsed;
    }

    private void SupportDeveloper_Click(object sender, RoutedEventArgs e)
    {
        AboutFlyoutOverlay.Visibility = Visibility.Collapsed;
        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = SupportUrl,
                UseShellExecute = true,
            });
        }
        catch (Exception ex)
        {
            AppendOutput($"Could not open browser: {ex.Message}");
        }
    }

    private void CaptureWindowScreenshot(string outputPath)
    {
        try
        {
            string? dir = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            UpdateLayout();
            var dpi = VisualTreeHelper.GetDpi(this);
            int pixelWidth = Math.Max(1, (int)Math.Round(ActualWidth * dpi.DpiScaleX));
            int pixelHeight = Math.Max(1, (int)Math.Round(ActualHeight * dpi.DpiScaleY));

            var rtb = new RenderTargetBitmap(pixelWidth, pixelHeight, dpi.PixelsPerInchX, dpi.PixelsPerInchY, PixelFormats.Pbgra32);
            rtb.Render(RootBorder);

            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(rtb));
            using var fs = File.Create(outputPath);
            encoder.Save(fs);
        }
        catch (Exception ex)
        {
            Debug.WriteLine(ex);
        }
    }
}
