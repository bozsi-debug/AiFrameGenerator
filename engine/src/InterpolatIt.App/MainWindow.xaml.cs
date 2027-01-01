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
        public string Label => Info is null ? Loc.T("gpu.none") : Automatic ? Loc.T("gpu.automatic", Info.Label.Replace("NVIDIA ", "")) : Info.Label;
    }

    /// <summary>An output cadence: the display's own rate, the source times the multiplier, or a fixed rate.</summary>
    private sealed record CadenceChoice(int? Fps, bool Display = false, int DisplayHz = 0)
    {
        public string Label => Display ? DisplayHz > 0 ? Loc.T("cadence.displayHz", DisplayHz) : Loc.T("cadence.display")
            : Fps is int value ? Loc.T("cadence.fps", value) : Loc.T("cadence.multiplier");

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
    private bool _hotkeyInUse, _controlsActive, _controlsBusy;
    private Func<string> _idleDetail = () => Loc.T("idle.select");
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
        Loc.Instance.Use(_startup.Language ?? _settings.Language);
        Themes.Apply(Themes.Find(_startup.Theme ?? _settings.Theme));
        ThemeList.ItemsSource = Themes.All;
        ThemeList.SelectedItem = Themes.Current;
        LanguageList.ItemsSource = Loc.Languages;
        LanguageList.SelectedItem = Loc.Languages.First(choice => choice.Code == Loc.Instance.Language);
        Loc.Instance.Changed += RefreshTexts;
        _logPath = PrepareLog();
        FillModels(_startup.Model ?? _settings.Model);
        SelectTag(ProfileList, _startup.Profile ?? _settings.Profile);
        SelectTag(FactorList, (_startup.Factor is >= 2 and <= 10 ? _startup.Factor : _settings.Factor).ToString(CultureInfo.InvariantCulture));
        SelectTag(AspectList, _startup.Aspect ?? _settings.Aspect);
        TargetList.DisplayMemberPath = nameof(CadenceChoice.Label);
        FillCadences(0, _startup.FollowDisplay ? "display" : _startup.TargetFps is not null ? "fixed" : _settings.Cadence ?? "display",
            _startup.TargetFps ?? _settings.TargetFps);
        FrameGenerationSwitch.IsChecked = _settings.FrameGeneration && !_startup.UpscaleOnly;
        UpscaleSwitch.IsChecked = _settings.Upscaling || _startup.Upscale || _startup.UpscaleOnly;
        SceneSwitch.IsChecked = _settings.SceneChanges;
        DuplicateSwitch.IsChecked = _settings.FilterDuplicates || _startup.FilterDuplicates;
        BlackBarsSwitch.IsChecked = _settings.RemoveBlackBars || _startup.RemoveBlackBars;
        FsrZoomSwitch.IsChecked = _settings.FsrZoom || _startup.FsrZoom;
        SharpenSwitch.IsChecked = _settings.Sharpening || _startup.Sharpen is not null;
        SharpenSlider.Value = Math.Clamp(_startup.Sharpen ?? _settings.SharpeningStrength, 0, 200);
        ShowSharpening();
        HudSwitch.IsChecked = _settings.ShowFps || _startup.FpsCorner is not null;
        SelectTag(HudList, (_startup.FpsCorner ?? _settings.FpsCorner).ToString());
        HudList.IsEnabled = HudSwitch.IsChecked == true;
        // Automatic is the fastest card: Windows lists the high-performance adapter first.
        _cards = GpuDevice.List();
        var gpus = new[] { new GpuChoice(_cards.FirstOrDefault(), true) }.Concat(_cards.Select(card => new GpuChoice(card, false))).ToArray();
        GpuList.ItemsSource = gpus;
        GpuList.SelectedItem = gpus.FirstOrDefault(choice => !choice.Automatic && choice.Info!.Id == _settings.Gpu)
            ?? gpus.FirstOrDefault(choice => !choice.Automatic && choice.Info!.Model == _settings.Gpu) ?? gpus[0];
        SelectTag(EngineList, _startup.Engine ?? _settings.Engine);
        ApplyHardware();
        RefreshWindows();
        ShowModelNote();
        VersionText.Text = Loc.T("about.version", typeof(MainWindow).Assembly.GetName().Version?.ToString(3) ?? "");
        ShowActivated = _startup.OpenAt is null;
        PrepareTabs();
        _timer = new DispatcherTimer(TimeSpan.FromMilliseconds(350), DispatcherPriority.Background,
            (_, _) => RefreshStatus(), Dispatcher);
        _ready = true;
        ShowIdle();
        SetControls(active: false, busy: false);
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        RestoreSize();
        _hotkeys = new HotkeyService(this);
        if (!_hotkeys.Register(HotkeyService.Control | HotkeyService.Alt, 0x49, ToggleFrameGeneration))
        {
            _hotkeyInUse = true;
            HotkeyText.Text = Loc.T("hotkey.inUse");
        }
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
                if (match is null) { ShowIdle(() => Loc.T("idle.notFound")); return; }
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
            string tip = Loc.T(model.Tooltip);
            string? problem = ModelCatalog.Problem(model, directory);
            return new ModelItem(model, problem is null, problem is null ? tip
                : tip + Environment.NewLine + Loc.T("model.unavailable", problem));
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
            note = Loc.T(SelectedTarget is null ? "model.replacedMaybe" : "model.replacedFixed",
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
        if (report.Selected is not { } gpu) { SystemText.Text = Loc.T("system.noGpu"); return; }
        string engines = _tensorRtCapability is null ? "DirectML" : "TensorRT, DirectML";
        var lines = new List<string>
        {
            $"{gpu.Name}  ·  {GpuMemory.Label(gpu.VramMiB)}  ·  {Loc.T("system.driver", report.Nvidia?.Driver ?? gpu.DriverVersion ?? Loc.T("system.unknown"))}  ·  {engines}",
        };
        if (report.Nvidia is { } n)
            lines.Add(string.Join("  ·  ", new[]
            {
                n.CoreClockMHz is uint core ? Loc.T("system.core", core) : null, n.MemoryClockMHz is uint memory ? Loc.T("system.memory", memory) : null,
                n.PowerWatts is double watts ? $"{watts:F0} W" : null,
            }.Where(part => part is not null)));
        lines.Add(report.Display is { } display ? Loc.T("system.display", display.Width, display.Height, display.RefreshHz) +
                (display.Hdr ? ", " + Loc.T("system.hdr", display.SdrWhiteNits) : "")
            : Loc.T("system.displayUnknown"));
        SystemText.Text = string.Join("\n", lines);
    }

    private void Sharpen_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready) return;
        ShowSharpening();
        SaveSettings();
        if (_closing || !_transition.IsCompleted) return;
        if (_session is null) { SetControls(active: false, busy: false); return; }
        // Any other running session just shows the picture differently from the next frame on; one that ran
        // for the sharpening alone has nothing left to do.
        if (!FrameGeneration && !OtherEffects) _transition = StopAsync();
    }

    private void SharpenSlider_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_ready) return;
        ShowSharpening();
        SaveSettings();
    }

    private void SharpenPreset_Click(object sender, RoutedEventArgs e)
    {
        SharpenSlider.Value = double.Parse((string)((FrameworkElement)sender).Tag, CultureInfo.InvariantCulture);
        SharpenSwitch.IsChecked = true;
    }

    /// <summary>Shows the strength and hands the sharpening to a running session (it applies at once).</summary>
    private void ShowSharpening()
    {
        if (SharpenValue is null || SharpenNote is null) return;     // the slider reports its first value while the window is built
        SharpenValue.Text = $"{SharpenSlider.Value:0} %";
        bool beyond = SharpenSlider.Value > 100;      // past FSR's own range: the note turns to the warning colour
        SharpenNote.SetResourceReference(TextBlock.ForegroundProperty, beyond ? "AppWarning" : "AppMuted");
        SharpenValue.SetResourceReference(TextBlock.ForegroundProperty, beyond ? "AppWarning" : "AppText");
        if (_session is { } session) session.Sharpening = SharpenAmount;
    }

    /// <summary>The fps readout to draw into the picture, or null for none.</summary>
    private HudOptions? SelectedHud => HudSwitch.IsChecked == true ? new HudOptions(SelectedCorner) : null;
    private HudCorner SelectedCorner => Enum.Parse<HudCorner>(SelectedTag(HudList));

    /// <summary>A running session shows, moves or hides the readout from its next frame on.</summary>
    private void Hud_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready) return;
        HudList.IsEnabled = HudSwitch.IsChecked == true;
        SaveSettings();
        if (_session is { } session) session.Hud = SelectedHud;
    }

    private static string? FsrStatus(InterpolationSession session, EngineStats stats)
    {
        if (stats.FsrProblem is string problem) return Loc.T("fsr.notUsed", problem);
        if (stats.Sharpening <= 0 && !stats.FsrZoomed)
            return session.Sharpening > 0 ? Loc.T("fsr.waits") : null;
        string amount = stats.Sharpening.ToString("P0", CultureInfo.InvariantCulture);
        string what = stats.FsrZoomed && stats.Sharpening > 0 ? Loc.T("fsr.both", amount)
            : stats.FsrZoomed ? Loc.T("fsr.zoom") : Loc.T("fsr.sharpen", amount);
        return stats.FsrMs > 0 ? $"{what}  ·  {Loc.T("fsr.cost", stats.FsrMs.ToString("F2", CultureInfo.InvariantCulture))}" : what;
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
        _gpu.Select(gpu?.VendorId ?? 0, gpu?.DeviceId ?? 0, gpu?.PciBus);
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
            InstallButton.Content = Loc.T("install.download", TensorRtInstallation.DownloadBytes(_tensorRtCapability!.Value) / 1_000_000);
            InstallText.Text = Loc.T("install.why");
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
        InstallButton.Content = Loc.T("install.cancel");
        string? problem = null;
        try
        {
            var progress = new Progress<double>(share => { if (_install is not null) InstallText.Text = Loc.T("install.progress", share.ToString("P0", CultureInfo.InvariantCulture)); });
            await TensorRtInstallation.InstallAsync(SettingsStore.TensorRtDirectory, capability, progress, cancel.Token);
        }
        catch (OperationCanceledException) { }
        catch (Exception error) when (error is IOException or System.Net.Http.HttpRequestException or InvalidDataException or UnauthorizedAccessException)
        {
            problem = Loc.T("install.failed", error.Message);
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
        _settings.FsrZoom = FsrZoomSwitch.IsChecked == true;
        _settings.Sharpening = SharpenSwitch.IsChecked == true;
        _settings.SharpeningStrength = (int)Math.Round(SharpenSlider.Value);
        _settings.ShowFps = HudSwitch.IsChecked == true;
        _settings.FpsCorner = SelectedCorner;
        _settings.Theme = Themes.Current.Key;
        _settings.Language = Loc.Instance.Language;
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
        SelectedAspect != AspectCropMode.Off || SharpenSwitch.IsChecked == true;

    /// <summary>The FSR 1 sharpening to apply: 0 when switched off, else the slider's strength (0 to 2; above 1 it
    /// goes beyond FSR's own range).</summary>
    private float SharpenAmount => SharpenSwitch.IsChecked == true ? (float)(SharpenSlider.Value / 100) : 0f;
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
        else ShowIdle(() => Loc.T("idle.choose"));
    }

    private async Task StartAsync(nint window)
    {
        if (!FrameGeneration && !OtherEffects)
        {
            ShowIdle(() => Loc.T("idle.chooseEffect"));
            return;
        }
        SetControls(active: true, busy: true);
        StateText.Text = Loc.T("state.starting");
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
            Sharpening = SharpenAmount,
            FsrZoom = FsrZoomSwitch.IsChecked == true,
            Hud = SelectedHud,
            DetectSceneChanges = SceneSwitch.IsChecked == true,
            FilterDuplicates = DuplicateSwitch.IsChecked == true,
            CutTracePath = _startup.CutTracePath,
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
            if (!session.IsRunning) _ = Dispatcher.BeginInvoke(() => SessionStopped(session, session.StopReason ?? Loc.T("idle.captureEnded")));
            Log($"start: {options.ModelId}, {(options.TensorRtDirectory is null ? options.BackendId : "tensorrt")}, x{options.Factor}, requested {(options.FollowDisplay ? "display" : options.ManualTargetFps?.ToString() ?? "multiplier")}, passthrough {options.Passthrough}, upscale {options.Upscale}, sharpen {options.Sharpening:P0}, fsr zoom {options.FsrZoom}");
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
        StateText.Text = Loc.T("state.stopping");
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
        FeatureGrid.IsEnabled = UpscaleGrid.IsEnabled = SharpenGrid.IsEnabled = HudGrid.IsEnabled = !busy;
        ToggleButton.IsEnabled = !busy;
        BenchmarkButton.IsEnabled = !active && !busy;
        _controlsActive = active;
        _controlsBusy = busy;
        ToggleButton.Content = Loc.T(FrameGeneration ? (active ? "toggle.off" : "toggle.on") : (active ? "toggle.stop" : "toggle.start"));
    }

    /// <summary>Shows the idle state; a reason that comes from elsewhere (an error) is shown as it is.</summary>
    private void ShowIdle(string? detail = null) => ShowIdle(detail is null ? null : () => detail);

    private void ShowIdle(Func<string>? detail)
    {
        _idleDetail = detail ?? (() => Loc.T("idle.select"));
        StateText.Text = Loc.T("state.off");
        SourceText.Text = GeneratedText.Text = ActualText.Text = "—";
        DetailText.Text = "";
        EffectsText.Text = _idleDetail();
    }

    /// <summary>Lists the same items again, so that the shown choice takes its text in the new language.</summary>
    private static void Rebind(ComboBox box)
    {
        var items = box.ItemsSource;
        var selected = box.SelectedItem;
        box.ItemsSource = null;
        box.ItemsSource = items;
        box.SelectedItem = selected;
    }

    private void Theme_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || ThemeList.SelectedItem is not Theme theme) return;
        Themes.Apply(theme);
        SaveSettings();
    }

    private void Language_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready || LanguageList.SelectedItem is not LanguageChoice language) return;
        Loc.Instance.Use(language.Code);
        SaveSettings();
    }

    /// <summary>Sets the texts that come from code again in the new language (bound texts follow by themselves).</summary>
    private void RefreshTexts()
    {
        bool ready = _ready;
        _ready = false;                 // refilled lists keep their choice; nothing is saved or restarted
        try
        {
            Rebind(GpuList);
            Rebind(TargetList);
            Rebind(ThemeList);
            FillModels(SelectedModel.Id);
        }
        finally { _ready = ready; }
        ShowModelNote();
        if (_install is null) ApplyHardware();
        VersionText.Text = Loc.T("about.version", typeof(MainWindow).Assembly.GetName().Version?.ToString(3) ?? "");
        HotkeyText.Text = Loc.T(_hotkeyInUse ? "hotkey.inUse" : "hotkey.toggles");
        SetControls(_controlsActive, _controlsBusy);
        if (_session is null && _transition.IsCompleted) ShowIdle(_idleDetail);
        RefreshStatus();
    }

    private void RefreshStatus()
    {
        DateTime now = DateTime.UtcNow;
        _gpu.Refresh();
        ShowSystem(now);
        GpuText.Text = !_gpu.Available ? Loc.T("gpu.nvidiaOnly") : $"GPU {_gpu.Usage}  ·  {_gpu.Temperature}  ·  VRAM {_gpu.Memory}";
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
                EngineState.Starting => Loc.T("state.preparing"),
                EngineState.Interpolating => Loc.T(session.Options.Passthrough ? "state.processed" : "state.on"),
                EngineState.Waiting => Loc.T("state.waiting"),
                EngineState.Bypass => Loc.T(session.Options.Passthrough ? "state.processed" : "state.original"),
                _ => stats.State.ToString(),
            };
            double actual = stats.ActualFps;
            string resolution = stats.Width > 0 ? $"{stats.Width} × {stats.Height}" : "—";
            string timing = actual > 0 ? Loc.T("detail.frameInterval", (1000 / actual).ToString("F1", CultureInfo.InvariantCulture)) : "—";
            string requested = stats.RequestedTargetFps is int fps ? " " + Loc.T("detail.requested", fps)
                : stats.FollowsDisplay && stats.TargetNote is null ? " " + Loc.T("detail.displayRate") : "";
            string limited = stats.TargetFpsLimited ? " · " + Loc.T("detail.limited") : "";
            string displayRate = stats.RefreshHz > 0 ? Loc.T("detail.displayHz", stats.VisibleRefreshHz.ToString("F1", CultureInfo.InvariantCulture)) : Loc.T("detail.noRefresh");
            string loadLimited = !session.Options.Passthrough && stats.State == EngineState.Interpolating &&
                stats.TargetFps > 0 && actual > 0 && actual < stats.VisibleTargetFps * 0.90
                ? " · " + Loc.T("detail.belowTarget") : "";
            string pipelineLabel = session.Options.Passthrough ? Loc.T("detail.capture")
                : $"{stats.Backend}  ·  {stats.Model}  ·  {Loc.T("detail.inference", stats.InferenceWidth, stats.InferenceHeight)}";
            string? idle = stats.State == EngineState.Waiting && stats.Arrived.Rate() <= 0 ? Loc.T("detail.noFrames") : null;
            DetailText.Text = $"{pipelineLabel}  ·  {resolution}\n"
                + Loc.T("detail.timing", timing, stats.InferenceMs.ToString("F1", CultureInfo.InvariantCulture), stats.DelayMs.ToString("F1", CultureInfo.InvariantCulture)) + "\n"
                + $"{displayRate}  ·  {Loc.T("detail.target", Rate(stats.VisibleTargetFps))}{requested}{limited}{loadLimited}\n"
                + Loc.T("detail.counts", stats.SceneCuts, stats.Duplicates, stats.LatePresents + stats.StaleDropped + stats.Misses);
            EffectsText.Text = string.Join("\n", new[] {
                stats.Message ?? idle,
                stats.Preparation,
                stats.TargetNote,
                BelowTargetReason(stats, now),
                !stats.Hdr ? null : stats.HdrVideo ? Loc.T("effects.hdrVideo")
                    : stats.HdrProblem is string noHdr ? Loc.T("effects.hdrAsSdr", noHdr) : Loc.T("effects.hdrDesktop"),
                stats.TensorRtProblem is string trouble ? Loc.T("effects.tensorRtNotUsed", trouble) : null,
                stats.CropStatus,
                session.Options.Upscale ? stats.Upscaling
                    ? Loc.T("effects.rtx", stats.UpscaleInputWidth, stats.UpscaleInputHeight, stats.UpscaleWidth, stats.UpscaleHeight)
                    : stats.UpscaleProblem ?? Loc.T("effects.rtxChecking") : null,
                FsrStatus(session, stats)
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
