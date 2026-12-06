using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using AIVideoFrameGeneration;
using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Pipeline;

namespace InterpolatIt.App;

public partial class MainWindow : Window
{
    private sealed record WindowItem(WindowInfo Info)
    {
        public string Label => string.IsNullOrEmpty(Info.ProcessName) ? Info.Title : $"{Info.Title} ({Info.ProcessName})";
    }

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

    public MainWindow()
    {
        InitializeComponent();
        _settings = _startup.NoSettings ? new Settings() : SettingsStore.Load();
        ModelList.SelectedIndex = (_startup.Model ?? _settings.Model) == "rife-v4.25" ? 1 : 0;
        ProfileList.SelectedIndex = _settings.Profile switch { "balanced" => 1, "quality" => 2, _ => 0 };
        RefreshWindows();
        _timer = new DispatcherTimer(TimeSpan.FromMilliseconds(350), DispatcherPriority.Background,
            (_, _) => RefreshStatus(), Dispatcher);
        _ready = true;
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        _hotkeys = new HotkeyService(this);
        if (!_hotkeys.Register(HotkeyService.Control | HotkeyService.Alt, 0x49, Toggle))
            HotkeyText.Text = "Ctrl+Alt+I is in use";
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
        WindowList.SelectedItem = items.FirstOrDefault(item => item.Info.Handle == keep);
    }

    private void Refresh_Click(object sender, RoutedEventArgs e) => RefreshWindows();
    private void WindowList_DropDownOpened(object? sender, EventArgs e) => RefreshWindows();
    private void Toggle_Click(object sender, RoutedEventArgs e) => Toggle();

    private void Option_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready || _startup.NoSettings) return;
        _settings.Model = SelectedTag(ModelList);
        _settings.Profile = SelectedTag(ProfileList);
        SettingsStore.Save(_settings);
    }

    private static string SelectedTag(ComboBox selector) => (string)((ComboBoxItem)selector.SelectedItem).Tag;

    private void Toggle()
    {
        if (_closing || !_transition.IsCompleted) return;
        if (_session is not null) _transition = StopAsync();
        else if (WindowList.SelectedItem is WindowItem item) _transition = StartAsync(item.Info.Handle);
        else ShowIdle("Choose the source window.");
    }

    private async Task StartAsync(nint window)
    {
        SetControls(active: true, busy: true);
        StateText.Text = "Starting capture";
        string? pacingLog = _startup.PacingLogPath is string path
            ? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!,
                $"{Path.GetFileNameWithoutExtension(path)}-{++_sessionNumber}.csv")
            : null;
        var options = new EngineOptions
        {
            TargetWindow = window,
            Factor = 2,
            BackendId = "dml",
            RequireNvidia = true,
            CacheDirectory = Path.Combine(SettingsStore.DataDirectory, "cache"),
            ModelId = SelectedTag(ModelList),
            MaxInferencePixels = SelectedTag(ProfileList) switch
            {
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
            session.Stopped += reason => Dispatcher.BeginInvoke(() => SessionStopped(session, reason));
            if (!session.IsRunning) _ = Dispatcher.BeginInvoke(() => SessionStopped(session, session.StopReason ?? "Capture ended."));
            Log($"start: {options.ModelId}, {options.BackendId}, x{options.Factor}");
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
        ToggleButton.IsEnabled = !busy;
        ToggleButton.Content = active ? "Turn Frame Generation off" : "Turn Frame Generation on";
    }

    private void ShowIdle(string? detail = null)
    {
        StateText.Text = "Frame Generation off";
        SourceText.Text = GeneratedText.Text = ActualText.Text = "—";
        DetailText.Text = detail ?? "Select a window to begin 2× interpolation.";
    }

    private void RefreshStatus()
    {
        DateTime now = DateTime.UtcNow;
        _gpu.Refresh();
        GpuText.Text = $"GPU {_gpu.Usage}  ·  {_gpu.Temperature}  ·  VRAM {_gpu.Memory}";
        if (_session is { } session)
        {
            EngineStats stats = session.Stats;
            SourceText.Text = Rate(stats.SourceFps);
            GeneratedText.Text = Rate(stats.Generated.Rate());
            ActualText.Text = Rate(stats.ActualFps);
            StateText.Text = stats.State switch
            {
                EngineState.Starting => "Preparing RIFE",
                EngineState.Interpolating => "Frame Generation on",
                EngineState.Waiting => "Waiting for motion",
                EngineState.Bypass => "Showing original window",
                _ => stats.State.ToString(),
            };
            double actual = stats.ActualFps;
            string resolution = stats.Width > 0 ? $"{stats.Width} × {stats.Height}" : "—";
            string timing = actual > 0 ? $"{1000 / actual:F1} ms frame interval" : "—";
            DetailText.Text = stats.Message ?? $"{stats.Backend}  ·  {stats.Model}  ·  {resolution}\n"
                + $"{timing}  ·  {stats.InferenceMs:F1} ms inference  ·  {stats.DelayMs:F1} ms scheduled video delay\n"
                + $"{stats.RefreshHz:F1} Hz display  ·  {stats.TargetFps:F1} FPS target  ·  {stats.SceneCuts} scene cuts";
            if (_startup.LogPath is not null && now >= _nextLogLine)
            {
                _nextLogLine = now.AddSeconds(1);
                Log($"{StateText.Text} | source {SourceText.Text} generated {GeneratedText.Text} actual {ActualText.Text} | " +
                    $"target {stats.TargetFps:F1} refresh {stats.RefreshHz:F1} inference {stats.InferenceMs:F1} delay {stats.DelayMs:F1} | " +
                    $"{stats.Backend} | {stats.Diagnostics()}");
            }
        }
        if (_startup.ExitAfter > 0 && (now - _started).TotalSeconds >= _startup.ExitAfter && !_closing)
            Close();
    }

    private static string Rate(double value) => value > 0 ? value.ToString("0.#", CultureInfo.InvariantCulture) : "—";

    private void Log(string text)
    {
        if (_startup.LogPath is not string path) return;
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
