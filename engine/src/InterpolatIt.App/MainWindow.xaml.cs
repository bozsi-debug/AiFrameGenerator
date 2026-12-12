using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using AIVideoFrameGeneration;
using InterpolatIt.Core;
using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Hardware;
using InterpolatIt.Core.Inference;
using InterpolatIt.Core.Pipeline;
using InterpolatIt.Core.Presentation;
using InterpolatIt.Timing;

namespace InterpolatIt.App;

public partial class MainWindow : Window
{
    private sealed record WindowItem(WindowInfo Info)
    {
        public string Label => string.IsNullOrEmpty(Info.ProcessName) ? Info.Title : $"{Info.Title} ({Info.ProcessName})";
    }

    private sealed record GpuChoice(GpuInfo? Info, bool Automatic)
    {
        public string Label => Info is null ? "No graphics card found" : Automatic ? $"Automatic ({Info.Name.Replace("NVIDIA ", "")})" : Info.Name;
    }

    /// <summary>An output cadence: the display's own rate, the source times the multiplier, or a fixed rate.</summary>
    private sealed record CadenceChoice(int? Fps, bool Display = false, int DisplayHz = 0)
    {
        public string Label => Display ? DisplayHz > 0 ? $"Match display ({DisplayHz} Hz)" : "Match display"
            : Fps is int value ? $"{value} FPS" : "Source × multiplier";

        public string Key => Display ? "display" : Fps is null ? "multiplier" : "fixed";
    }

    private sealed record ModelItem(RifeModel Model, bool Available, string Tip)
    {
        public string Label => Model.DisplayName;
    }

    /// <summary>Seconds between lines of the log that is written when none was asked for.</summary>
    private const int QuietLogInterval = 5;

    private readonly StartupOptions _startup = App.Options;
    private readonly Settings _settings;
    private readonly DispatcherTimer _timer;
    private readonly GpuTelemetry _gpu = new();
    private readonly DateTime _started = DateTime.UtcNow;
    private DateTime _nextLogLine;
    private HotkeyService? _hotkeys;
    private InterpolationSession? _session;
    private Task _transition = Task.CompletedTask;
    private bool _ready;
    private bool _closing;
    private bool _allowClose;
    private int _sessionNumber;
    private nint _activeWindow;
    private CancellationTokenSource? _install;
    private int? _tensorRtCapability;
    private IReadOnlyList<GpuInfo> _cards = [];
    private ModelRegistry? _models;
    private string? _logPath;
    private nint _displayWindow = -1;
    private DisplayReport? _display;
    private DateTime _nextDisplayCheck;
    private InterpolationSession? _recorded;

    public MainWindow()
    {
        InitializeComponent();
        _settings = _startup.NoSettings ? new Settings() : SettingsStore.Load();
        _logPath = PrepareLog();
        FillModels(_startup.Model ?? _settings.Model);
        SelectTag(ProfileList, _startup.Profile ?? _settings.Profile);
        SelectTag(FactorList, (_startup.Factor is >= 2 and <= 4 ? _startup.Factor : _settings.Factor).ToString(CultureInfo.InvariantCulture));
        SelectTag(AspectList, _startup.Aspect ?? _settings.Aspect);
        TargetList.DisplayMemberPath = nameof(CadenceChoice.Label);
        FillCadences(0, _startup.FollowDisplay ? "display" : _startup.TargetFps is not null ? "fixed" : _settings.Cadence ?? "display",
            _startup.TargetFps ?? _settings.TargetFps);
        FrameGenerationSwitch.IsChecked = _settings.FrameGeneration && !_startup.UpscaleOnly;
        UpscaleSwitch.IsChecked = _settings.Upscaling || _startup.Upscale || _startup.UpscaleOnly;
        SceneSwitch.IsChecked = _settings.SceneChanges;
        DuplicateSwitch.IsChecked = _settings.FilterDuplicates || _startup.FilterDuplicates;
        BlackBarsSwitch.IsChecked = _settings.RemoveBlackBars || _startup.RemoveBlackBars;
        // Automatic is the fastest card: Windows lists the high-performance adapter first.
        _cards = GpuDevice.List();
        var gpus = new[] { new GpuChoice(_cards.FirstOrDefault(), true) }.Concat(_cards.Select(card => new GpuChoice(card, false))).ToArray();
        GpuList.ItemsSource = gpus;
        GpuList.SelectedItem = gpus.FirstOrDefault(choice => !choice.Automatic && choice.Info!.Id == _settings.Gpu) ?? gpus[0];
        SelectTag(EngineList, _startup.Engine ?? _settings.Engine);
        ApplyHardware();
        RefreshWindows();
        ShowModelNote();
        _timer = new DispatcherTimer(TimeSpan.FromMilliseconds(350), DispatcherPriority.Background,
            (_, _) => RefreshStatus(), Dispatcher);
        _ready = true;
        SetControls(active: false, busy: false);
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        RestoreSize();
        _hotkeys = new HotkeyService(this);
        if (!_hotkeys.Register(HotkeyService.Control | HotkeyService.Alt, 0x49, ToggleFrameGeneration))
            HotkeyText.Text = "Ctrl+Alt+I is in use";
        if (_startup.Benchmark is not null)
            Dispatcher.BeginInvoke(() =>
            {
                var benchmark = new BenchmarkWindow(RunBenchmark) { Owner = this };
                benchmark.Show();
                benchmark.Start();
            }, DispatcherPriority.ApplicationIdle);
        if (_startup.StartOnTitle is string title)
            Dispatcher.BeginInvoke(() =>
            {
                var match = WindowEnumerator.FindByTitle(title);
                if (match is null) { ShowIdle("Source window was not found."); return; }
                RefreshWindows(match.Handle);
                Toggle();
            }, DispatcherPriority.ApplicationIdle);
    }

    private void RefreshWindows(nint selected = 0)
    {
        nint keep = selected != 0 ? selected : (WindowList.SelectedItem as WindowItem)?.Info.Handle ?? 0;
        var items = WindowEnumerator.GetCapturableWindows().Select(info => new WindowItem(info)).ToList();
        WindowList.ItemsSource = items;
        WindowList.SelectedItem = items.FirstOrDefault(item => item.Info.Handle == keep)
            ?? (keep == 0 ? SuggestedWindow(items) : null);
    }

    /// <summary>Preselects the likely film window on a fresh list. Capture still waits for the user to start it.</summary>
    private static WindowItem? SuggestedWindow(List<WindowItem> items)
    {
        return items.FirstOrDefault(item => item.Info.Title.Contains("Jellyfin", StringComparison.OrdinalIgnoreCase))
            ?? items.FirstOrDefault(item => item.Info.ProcessName.Equals("comet", StringComparison.OrdinalIgnoreCase));
    }

    private void Refresh_Click(object sender, RoutedEventArgs e) => RefreshWindows();
    private void WindowList_DropDownOpened(object? sender, EventArgs e) => RefreshWindows();
    private void Toggle_Click(object sender, RoutedEventArgs e) => Toggle();

    /// <summary>
    /// Lists the cadences for a display of <paramref name="displayHz"/> (0 when unknown) and selects the one given. The
    /// fixed rates include the display's own one, so that 165 or 240 Hz can be chosen as well.
    /// </summary>
    private void FillCadences(int displayHz, string key, int? fps)
    {
        var fixedRates = PacingPolicy.ManualTargetFpsOptions
            .Concat(displayHz >= PacingPolicy.MinManualTargetFps && displayHz <= PacingPolicy.MaxManualTargetFps ? new[] { displayHz } : Array.Empty<int>())
            .Concat(key == "fixed" && fps is int kept && !PacingPolicy.ManualTargetFpsOptions.Contains(kept) ? new[] { kept } : Array.Empty<int>())
            .Distinct().Order();
        var choices = new[] { new CadenceChoice(null, Display: true, DisplayHz: displayHz), new CadenceChoice(null) }
            .Concat(fixedRates.Select(rate => new CadenceChoice(rate))).ToArray();
        bool ready = _ready;
        _ready = false;                 // only the list changes, not the choice
        TargetList.ItemsSource = choices;
        TargetList.SelectedItem = choices.FirstOrDefault(choice => choice.Key == key && (key != "fixed" || choice.Fps == fps)) ?? choices[0];
        _ready = ready;
        FactorList.IsEnabled = SelectedCadence?.Key == "multiplier";
    }

    /// <summary>Puts the refresh rate of the source window's display into the list once it is known (or changes).</summary>
    private void ShowDisplayRate(int displayHz)
    {
        if (SelectedCadence is not { } current || TargetList.ItemsSource is not CadenceChoice[] choices || choices[0].DisplayHz == displayHz) return;
        FillCadences(displayHz, current.Key, current.Fps);
    }

    private void Option_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready) return;
        FactorList.IsEnabled = SelectedCadence?.Key == "multiplier";
        ShowModelNote();
        SaveSettings();
    }

    private RifeModel SelectedModel => (ModelList.SelectedItem as ModelItem)?.Model ?? ModelCatalog.Current.Default;

    /// <summary>Lists every version of the registry. One that cannot run is greyed out and says why.</summary>
    private void FillModels(string? wanted)
    {
        string directory = "";
        try
        {
            directory = ModelRegistry.LocateModelsDirectory();
            _models = ModelRegistry.Load(directory);
        }
        catch (IOException error) { Log("models: " + error.Message); }
        var items = ModelCatalog.Current.Models.Select(model =>
        {
            string tip = Text.Get(model.Tooltip, _settings.Language);
            string? problem = ModelCatalog.Problem(model, directory);
            return new ModelItem(model, problem is null, problem is null ? tip
                : tip + Environment.NewLine + Text.Get("model.unavailable", _settings.Language, problem));
        }).ToList();
        var container = new Style(typeof(ComboBoxItem), TryFindResource(typeof(ComboBoxItem)) as Style);
        container.Setters.Add(new Setter(IsEnabledProperty, new System.Windows.Data.Binding(nameof(ModelItem.Available))));
        ModelList.ItemContainerStyle = container;
        ModelList.ItemsSource = items;
        ModelList.SelectedItem = items.FirstOrDefault(item => item.Available && item.Model == ModelCatalog.Current.Find(wanted))
            ?? items.First(item => item.Model == ModelCatalog.Current.Default);
        ModelInfoIcon.ToolTip = ((ModelItem)ModelList.SelectedItem).Tip;
    }

    private void Model_Changed(object sender, SelectionChangedEventArgs e)
    {
        ModelInfoIcon.ToolTip = (ModelList.SelectedItem as ModelItem)?.Tip;
        Option_Changed(sender, e);
    }

    /// <summary>The engine runs another network where the chosen one would move unevenly. Say so next to the choice.</summary>
    private void ShowModelNote()
    {
        string? note = null;
        var chosen = _models?.Models.FirstOrDefault(m => m.Id == SelectedModel.Id && m.Precision == "fp16");
        if (chosen is not null && _models!.ForAnyTimestep(chosen) is var used && used != chosen)
            note = Text.Get(SelectedTarget is null ? "model.replacedMaybe" : "model.replacedFixed", _settings.Language,
                ModelCatalog.Current.Find(used.Id)!.DisplayName, SelectedModel.DisplayName);
        ModelNote.Text = note ?? "";
        ModelNote.Visibility = note is null ? Visibility.Collapsed : Visibility.Visible;
    }

    private void About_Click(object sender, RoutedEventArgs e) => new AboutWindow { Owner = this }.ShowDialog();

    /// <summary>The present state of the hardware, as the System block shows it.</summary>
    private SystemReport CreateReport() => SystemReport.Create(
        typeof(MainWindow).Assembly.GetName().Version?.ToString(3) ?? "", _cards, SelectedGpu, _gpu.Available ? new NvidiaReading(
            _gpu.Driver, _gpu.TemperatureC, _gpu.CoreClockMHz, _gpu.MemoryClockMHz, _gpu.PowerWatts, _gpu.LoadPercent, _gpu.VramUsedMiB) : null,
        _display);

    private void ShowSystem(DateTime now)
    {
        nint window = _session is not null ? _activeWindow : (WindowList.SelectedItem as WindowItem)?.Info.Handle ?? 0;
        if (window != _displayWindow || now >= _nextDisplayCheck)       // the window can move to another display
        {
            _displayWindow = window;
            _nextDisplayCheck = now.AddSeconds(3);
            _display = Displays.Of(window);
            ShowDisplayRate(_display?.RefreshHz ?? 0);
        }
        var report = CreateReport();
        if (report.Selected is not { } gpu) { SystemText.Text = "No graphics card found."; return; }
        string engines = _tensorRtCapability is null ? "DirectML" : "TensorRT, DirectML";
        var lines = new List<string>
        {
            $"{gpu.Name}  ·  {gpu.VramMiB / 1024.0:F0} GB  ·  driver {report.Nvidia?.Driver ?? gpu.DriverVersion ?? "unknown"}  ·  {engines}",
        };
        if (report.Nvidia is { } n)
            lines.Add(string.Join("  ·  ", new[]
            {
                n.CoreClockMHz is uint core ? $"{core} MHz core" : null, n.MemoryClockMHz is uint memory ? $"{memory} MHz memory" : null,
                n.PowerWatts is double watts ? $"{watts:F0} W" : null,
            }.Where(part => part is not null)));
        lines.Add(report.Display is { } display ? $"Source display {display.Width} × {display.Height}, {display.RefreshHz} Hz" +
                (display.Hdr ? $", HDR (SDR content {display.SdrWhiteNits} nits)" : "")
            : "Source display unknown until a window is selected");
        SystemText.Text = string.Join("\n", lines);
    }

    private void Feature_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready) return;
        SaveSettings();
        if (_closing || !_transition.IsCompleted) return;
        if (_session is null) { SetControls(active: false, busy: false); return; }
        _transition = RestartEffectsAsync(_activeWindow);
    }

    private GpuInfo? SelectedGpu => (GpuList.SelectedItem as GpuChoice)?.Info;
    private bool TensorRtReady => _tensorRtCapability is int capability && TensorRtInstallation.IsInstalled(SettingsStore.TensorRtDirectory, capability);
    private bool UseTensorRt => SelectedTag(EngineList) != "dml" && TensorRtReady;

    private void Gpu_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready) return;
        ApplyHardware();
        SaveSettings();
    }

    /// <summary>Fits the choices to what the selected card can do.</summary>
    private void ApplyHardware()
    {
        var gpu = SelectedGpu;
        _gpu.Select(gpu?.VendorId ?? 0, gpu?.DeviceId ?? 0);
        _tensorRtCapability = gpu is { IsNvidia: true } ? TensorRtInstallation.SupportedCapability(gpu.Luid) : null;
        if (gpu is null || !GpuClassifier.Engines(GpuClassifier.Classify(gpu.VendorId, gpu.Name)).Contains(GpuClassifier.TensorRt))
            _tensorRtCapability = null;
        TensorRtItem.Visibility = _tensorRtCapability is null ? Visibility.Collapsed : Visibility.Visible;
        if (_tensorRtCapability is null && SelectedTag(EngineList) == "tensorrt") SelectTag(EngineList, "auto");
        UpscaleSwitch.IsEnabled = gpu is { IsNvidia: true };
        if (!UpscaleSwitch.IsEnabled) UpscaleSwitch.IsChecked = false;

        string engine = SelectedTag(EngineList);
        bool offer = engine != "dml" && _tensorRtCapability is not null && !TensorRtReady;
        InstallButton.Visibility = offer ? Visibility.Visible : Visibility.Collapsed;
        if (offer && _install is null)
        {
            InstallButton.Content = $"Download TensorRT from NVIDIA ({TensorRtInstallation.DownloadBytes(_tensorRtCapability!.Value) / 1_000_000} MB)";
            InstallText.Text = "TensorRT runs the AI about twice as fast. DirectML is used until it is installed.";
        }
        else if (!offer)
            InstallText.Text = "";
        InstallPanel.Visibility = InstallText.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void Install_Click(object sender, RoutedEventArgs e)
    {
        if (_install is not null) { _install.Cancel(); return; }
        if (_tensorRtCapability is not int capability) return;
        using var cancel = _install = new CancellationTokenSource();
        InstallButton.Content = "Cancel download";
        string? problem = null;
        try
        {
            var progress = new Progress<double>(share => { if (_install is not null) InstallText.Text = $"Downloading TensorRT, {share:P0}"; });
            await TensorRtInstallation.InstallAsync(SettingsStore.TensorRtDirectory, capability, progress, cancel.Token);
        }
        catch (OperationCanceledException) { }
        catch (Exception error) when (error is IOException or System.Net.Http.HttpRequestException or InvalidDataException or UnauthorizedAccessException)
        {
            problem = "TensorRT could not be installed. " + error.Message;
        }
        _install = null;
        if (_closing) return;
        ApplyHardware();
        if (problem is not null) InstallText.Text = problem;
    }

    private void SaveSettings()
    {
        if (_startup.NoSettings) return;
        _settings.Gpu = GpuList.SelectedItem is GpuChoice { Automatic: false, Info: { } card } ? card.Id : null;
        _settings.Engine = SelectedTag(EngineList);
        _settings.Model = SelectedModel.Id;
        _settings.Profile = SelectedTag(ProfileList);
        _settings.Factor = SelectedFactor;
        _settings.TargetFps = SelectedTarget;
        _settings.Cadence = SelectedCadence?.Key ?? "display";
        _settings.Aspect = SelectedTag(AspectList);
        _settings.FrameGeneration = FrameGenerationSwitch.IsChecked == true;
        _settings.Upscaling = UpscaleSwitch.IsChecked == true;
        _settings.SceneChanges = SceneSwitch.IsChecked == true;
        _settings.FilterDuplicates = DuplicateSwitch.IsChecked == true;
        _settings.RemoveBlackBars = BlackBarsSwitch.IsChecked == true;
        RememberSize();
        SettingsStore.Save(_settings);
    }

    private static string SelectedTag(ComboBox selector) => (string)((ComboBoxItem)selector.SelectedItem).Tag;
    private static void SelectTag(ComboBox selector, string value)
    {
        selector.SelectedItem = selector.Items.OfType<ComboBoxItem>().FirstOrDefault(option => Equals(option.Tag, value))
            ?? selector.Items[0];
    }

    private CadenceChoice? SelectedCadence => TargetList.SelectedItem as CadenceChoice;

    /// <summary>The fixed output rate chosen, or null for the display's rate or the multiplier.</summary>
    private int? SelectedTarget => SelectedCadence?.Fps;
    private bool FollowDisplay => SelectedCadence?.Display == true;
    private int SelectedFactor => int.Parse(SelectedTag(FactorList), CultureInfo.InvariantCulture);
    private bool FrameGeneration => FrameGenerationSwitch.IsChecked == true;
    private bool OtherEffects => UpscaleSwitch.IsChecked == true || BlackBarsSwitch.IsChecked == true ||
        SelectedAspect != AspectCropMode.Off;
    private AspectCropMode SelectedAspect => Enum.Parse<AspectCropMode>(SelectedTag(AspectList));

    private async Task RestartEffectsAsync(nint window)
    {
        await StopAsync();
        if (!_closing && (FrameGeneration || OtherEffects)) await StartAsync(window);
    }

    private void ToggleFrameGeneration()
    {
        if (_closing || !_transition.IsCompleted) return;
        if (_session is null)
        {
            FrameGenerationSwitch.IsChecked = true;
            Toggle();
        }
        else if (FrameGeneration && !OtherEffects) Toggle();
        else FrameGenerationSwitch.IsChecked = !FrameGeneration;
    }

    private void Toggle()
    {
        if (_closing || !_transition.IsCompleted) return;
        if (_session is not null) _transition = StopAsync();
        else if (WindowList.SelectedItem is WindowItem item) _transition = StartAsync(item.Info.Handle);
        else ShowIdle("Choose the source window.");
    }

    private async Task StartAsync(nint window)
    {
        if (!FrameGeneration && !OtherEffects)
        {
            ShowIdle("Choose an effect before starting.");
            return;
        }
        SetControls(active: true, busy: true);
        StateText.Text = "Starting capture";
        _lateHistory.Clear();
        string? pacingLog = _startup.PacingLogPath is string path
            ? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!,
                $"{Path.GetFileNameWithoutExtension(path)}-{++_sessionNumber}.csv")
            : null;
        var options = new EngineOptions
        {
            TargetWindow = window,
            Factor = SelectedFactor,
            ManualTargetFps = SelectedTarget,
            FollowDisplay = FollowDisplay,
            Passthrough = !FrameGeneration,
            Upscale = UpscaleSwitch.IsChecked == true,
            AspectCrop = SelectedAspect,
            RemoveBlackBars = BlackBarsSwitch.IsChecked == true,
            DetectSceneChanges = SceneSwitch.IsChecked == true,
            FilterDuplicates = DuplicateSwitch.IsChecked == true,
            BackendId = "dml",
            StrictGpu = true,
            AdapterLuid = SelectedGpu?.Luid,
            TensorRtDirectory = UseTensorRt ? SettingsStore.TensorRtDirectory : null,
            CacheDirectory = Path.Combine(SettingsStore.DataDirectory, "cache"),
            ModelId = SelectedModel.Id,
            AutomaticProfile = SelectedTag(ProfileList) == "auto",
            MaxInferencePixels = SelectedTag(ProfileList) switch
            {
                "auto" => (SelectedTarget is > 60 || FollowDisplay || SelectedTarget is null && SelectedFactor > 2)
                    ? 640 * 384 : 832 * 448,
                "balanced" => 832 * 448,
                "quality" => 1280 * 704,
                _ => 640 * 384,
            },
            PacingLogPath = pacingLog,
            RaiseGpuPriority = false,
        };
        try
        {
            var session = await Task.Run(() => InterpolationSession.Start(options));
            _session = session;
            _activeWindow = window;
            session.Stopped += reason => Dispatcher.BeginInvoke(() => SessionStopped(session, reason));
            if (!session.IsRunning) _ = Dispatcher.BeginInvoke(() => SessionStopped(session, session.StopReason ?? "Capture ended."));
            Log($"start: {options.ModelId}, {(options.TensorRtDirectory is null ? options.BackendId : "tensorrt")}, x{options.Factor}, requested {(options.FollowDisplay ? "display" : options.ManualTargetFps?.ToString() ?? "multiplier")}, passthrough {options.Passthrough}, upscale {options.Upscale}");
            Log("system: " + CreateReport().ToJson());
        }
        catch (Exception error)
        {
            Log($"start failed: {error.Message}");
            ShowIdle(error.Message);
        }
        SetControls(active: _session is not null, busy: false);
    }

    private void SessionStopped(InterpolationSession ended, string reason)
    {
        if (_closing || _session != ended) return;
        _transition = StopAsync(reason);
    }

    private async Task StopAsync(string? reason = null)
    {
        var session = _session;
        if (session is null) return;
        _session = null;
        SetControls(active: false, busy: true);
        StateText.Text = "Stopping capture";
        try
        {
            await Task.Run(session.Dispose);
            Log("capture and inference released");
            ShowIdle(reason);
        }
        catch (Exception error)
        {
            Log($"stop failed: {error.Message}");
            ShowIdle(error.Message);
        }
        SetControls(active: false, busy: false);
    }

    private void SetControls(bool active, bool busy)
    {
        WindowList.IsEnabled = RefreshButton.IsEnabled = OptionsGrid.IsEnabled = !active && !busy;
        PictureGrid.IsEnabled = FilterGrid.IsEnabled = HardwareGrid.IsEnabled = !active && !busy;
        FeatureGrid.IsEnabled = !busy;
        ToggleButton.IsEnabled = !busy;
        BenchmarkButton.IsEnabled = !active && !busy;
        ToggleButton.Content = FrameGeneration ? (active ? "Turn Frame Generation off" : "Turn Frame Generation on")
            : (active ? "Stop processing" : "Start processing");
    }

    private void ShowIdle(string? detail = null)
    {
        StateText.Text = "Frame Generation off";
        SourceText.Text = GeneratedText.Text = ActualText.Text = "—";
        DetailText.Text = detail ?? "Select a window to begin.";
        EffectsText.Text = "";
    }

    private void RefreshStatus()
    {
        DateTime now = DateTime.UtcNow;
        _gpu.Refresh();
        ShowSystem(now);
        GpuText.Text = !_gpu.Available ? "Load and memory readings are available on NVIDIA cards only." : $"GPU {_gpu.Usage}  ·  {_gpu.Temperature}  ·  VRAM {_gpu.Memory}";
        if (_session is { } session)
        {
            EngineStats stats = session.Stats;
            // --record FILE: what the overlay shows, from the moment it shows generated frames until the session ends.
            if (_startup.RecordPath is string record && _recorded != session && stats.State == EngineState.Interpolating && stats.Width > 0)
            {
                _recorded = session;
                try { Log($"recording {session.StartRecording(record).Codec} to {record}"); }
                catch (InvalidOperationException error) { Log("recording failed: " + error.Message); }
            }
            SourceText.Text = Rate(stats.SourceFps);
            GeneratedText.Text = Rate(stats.Generated.Rate());
            ActualText.Text = Rate(stats.ActualFps);
            StateText.Text = stats.State switch
            {
                EngineState.Starting => "Preparing RIFE",
                EngineState.Interpolating => session.Options.Passthrough ? "Showing processed window" : "Frame Generation on",
                EngineState.Waiting => "Waiting for motion",
                EngineState.Bypass => session.Options.Passthrough ? "Showing processed window" : "Showing original window",
                _ => stats.State.ToString(),
            };
            double actual = stats.ActualFps;
            string resolution = stats.Width > 0 ? $"{stats.Width} × {stats.Height}" : "—";
            string timing = actual > 0 ? $"{1000 / actual:F1} ms frame interval" : "—";
            string requested = stats.RequestedTargetFps is int fps ? $" (requested {fps})"
                : stats.FollowsDisplay && stats.TargetNote is null ? " (display rate)" : "";
            string limited = stats.TargetFpsLimited ? " · limited by display" : "";
            string displayRate = stats.RefreshHz > 0 ? $"{stats.RefreshHz:F1} Hz display" : "Display refresh unavailable";
            string loadLimited = !session.Options.Passthrough && stats.State == EngineState.Interpolating &&
                stats.TargetFps > 0 && actual > 0 && actual < stats.TargetFps * 0.90
                ? " · output below target" : "";
            string pipelineLabel = session.Options.Passthrough ? "Capture and presentation"
                : $"{stats.Backend}  ·  {stats.Model}  ·  {stats.InferenceWidth} × {stats.InferenceHeight} inference";
            string? idle = stats.State == EngineState.Waiting && stats.Arrived.Rate() <= 0
                ? "The selected window is sending no new frames. Start playback and keep the video visible." : null;
            DetailText.Text = stats.Message ?? idle ?? $"{pipelineLabel}  ·  {resolution}\n"
                + $"{timing}  ·  {stats.InferenceMs:F1} ms inference  ·  {stats.DelayMs:F1} ms scheduled video delay\n"
                + $"{displayRate}  ·  {Rate(stats.TargetFps)} FPS target{requested}{limited}{loadLimited}\n"
                + $"{stats.SceneCuts} cuts  ·  {stats.Duplicates} duplicates  ·  {stats.LatePresents + stats.StaleDropped + stats.Misses} missed / dropped";
            EffectsText.Text = string.Join("\n", new[] {
                stats.Preparation,
                stats.TargetNote,
                BelowTargetReason(stats, now),
                stats.TensorRtProblem is string trouble ? $"TensorRT is not used: {trouble}" : null,
                stats.CropStatus,
                session.Options.Upscale ? stats.Upscaling
                    ? $"RTX Video {stats.UpscaleInputWidth} × {stats.UpscaleInputHeight} → {stats.UpscaleWidth} × {stats.UpscaleHeight} internally"
                    : stats.UpscaleProblem ?? "Checking RTX Video support" : null
            }.Where(text => !string.IsNullOrEmpty(text)));
            if (_logPath is not null && now >= _nextLogLine)
            {
                _nextLogLine = now.AddSeconds(_startup.LogPath is null ? QuietLogInterval : _startup.DiagnosticInterval);
                Log($"{StateText.Text} | source {SourceText.Text} generated {GeneratedText.Text} actual {ActualText.Text} | " +
                    $"target {stats.TargetFps:F1} refresh {stats.RefreshHz:F1} inference {stats.InferenceMs:F1} delay {stats.DelayMs:F1} | " +
                    $"{stats.Backend} | {stats.Diagnostics()} | GPU {_gpu.Usage} temp {_gpu.Temperature} VRAM {_gpu.Memory}" +
                    $" | fx {EffectsText.Text.Replace('\n', ' ')}");
            }
        }
        if (_startup.ExitAfter > 0 && (now - _started).TotalSeconds >= _startup.ExitAfter && !_closing)
            Close();
    }

    private static string Rate(double value) => value > 0 ? value.ToString("0.#", CultureInfo.InvariantCulture) : "—";

    private string? PrepareLog()
    {
        if (_startup.LogPath is string requested) return requested;
        try
        {
            Directory.CreateDirectory(SettingsStore.DataDirectory);
            File.WriteAllText(SettingsStore.SessionLogPath, "");
            return SettingsStore.SessionLogPath;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { return null; }
    }

    private void Log(string text)
    {
        if (_logPath is not string path) return;
        try { File.AppendAllText(path, $"{(DateTime.UtcNow - _started).TotalSeconds,6:F1}s {text}{Environment.NewLine}"); }
        catch (IOException) { }
    }

    protected override async void OnClosing(CancelEventArgs e)
    {
        base.OnClosing(e);
        if (_allowClose) return;
        e.Cancel = true;
        if (_closing) return;
        _closing = true;
        if (_ready) SaveSettings();             // the window's size
        _install?.Cancel();
        _benchmarkCancel?.Cancel();
        _timer.Stop();
        _hotkeys?.Dispose();
        await System.Windows.Threading.Dispatcher.Yield();
        try
        {
            Task graceful = FinishAsync();
            if (await Task.WhenAny(graceful, Task.Delay(6000)) == graceful) await graceful;
            else Log("exit deadline reached; releasing the process and its GPU resources");
        }
        finally
        {
            _gpu.Dispose();
            _allowClose = true;
            Close();
        }
    }

    private async Task FinishAsync()
    {
        await _transition;
        await StopAsync();
    }
}
