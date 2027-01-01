using System.Globalization;
using System.Windows;
using System.Windows.Threading;
using InterpolatIt.Core.Presentation;

namespace InterpolatIt.App;

/// <summary>
/// Command-line options, all optional and meant for unattended checks of the application itself:
/// <c>--start-on-title TEXT</c> starts on the first window whose title contains TEXT,
/// <c>--factor N</c> / <c>--model ID</c> override the saved choices for this run,
/// <c>--log FILE</c> writes a status line per second, <c>--exit-after SECONDS</c> closes the application.
/// </summary>
public sealed record StartupOptions(string? StartOnTitle, string? LogPath, double ExitAfter, int Factor, string? Model)
{
    /// <summary><c>--pacing-log FILE</c>: the engine's per-refresh log (numbers only), one file per start.</summary>
    public string? PacingLogPath { get; init; }
    public int? TargetFps { get; init; }

    /// <summary><c>--target-fps display</c>: output at the display's refresh rate.</summary>
    public bool FollowDisplay { get; init; }
    public string? Profile { get; init; }
    public string? Engine { get; init; }
    public bool UpscaleOnly { get; init; }
    public bool Upscale { get; init; }
    public string? Aspect { get; init; }
    public bool RemoveBlackBars { get; init; }

    /// <summary><c>--sharpen PERCENT</c>: start with FSR 1 sharpening at this strength (1 to 200).</summary>
    public int? Sharpen { get; init; }

    /// <summary><c>--fsr-zoom</c>: enlarge a fullscreen crop with FSR 1.</summary>
    public bool FsrZoom { get; init; }

    /// <summary><c>--fps-readout [CORNER]</c>: start with the fps readout in that corner (TopLeft, BottomRight ...).</summary>
    public HudCorner? FpsCorner { get; init; }

    /// <summary><c>--language CODE</c> / <c>--theme KEY</c>: the interface language and colour scheme for this run.</summary>
    public string? Language { get; init; }
    public string? Theme { get; init; }
    public bool FilterDuplicates { get; init; }
    public int DiagnosticInterval { get; init; } = 1;

    /// <summary><c>--record FILE</c>: where the Record button / Ctrl+Alt+R writes (default: a dated file in
    /// Videos\Interpolate-it).</summary>
    public string? RecordPath { get; init; }

    /// <summary><c>--cut-trace FILE</c>: write what the scene-cut check sees, to replay it (diagnostics).</summary>
    public string? CutTracePath { get; init; }

    /// <summary><c>--no-settings</c>: start from the defaults and save nothing (a check must not depend on, or
    /// change, what the user chose last time).</summary>
    public bool NoSettings { get; init; }

    /// <summary><c>--enhance</c>: start with "Clean up compressed video" switched on.</summary>
    public bool Enhance { get; init; }

    /// <summary><c>--render-windows FOLDER [--width N]</c>: draw every page of the main window, with the tabs on every
    /// side, into PNG files without showing them anywhere, then exit. For looking at the layout from a script.</summary>
    public string? RenderWindowsTo { get; init; }
    public int RenderWidth { get; init; }

    /// <summary><c>--tab rendering|fsr|info</c> and <c>--tabs top|left|right|bottom</c>: the page to open with, and the side of the tabs.</summary>
    public string? Tab { get; init; }
    public string? Tabs { get; init; }

    /// <summary><c>--benchmark [dml|tensorrt]</c>: runs the benchmark at start (all engines unless one is named).</summary>
    public string? Benchmark { get; init; }

    /// <summary><c>--open-at X,Y</c>: open on the display at that point instead of the one with the mouse pointer,
    /// without taking the keyboard from the window in use. For tests.</summary>
    public Point? OpenAt { get; init; }

    /// <summary>Nobody is watching: an error is logged and ends the run instead of waiting in a message box.</summary>
    public bool Unattended => ExitAfter > 0;

    public static StartupOptions Parse(string[] args)
    {
        string? Value(string name)
        {
            int i = Array.FindIndex(args, a => a.Equals("--" + name, StringComparison.OrdinalIgnoreCase));
            return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
        }
        double.TryParse(Value("exit-after"), NumberStyles.Float, CultureInfo.InvariantCulture, out double exitAfter);
        int.TryParse(Value("factor"), out int factor);
        int.TryParse(Value("target-fps"), out int targetFps);
        int.TryParse(Value("log-interval"), out int diagnosticInterval);
        int.TryParse(Value("sharpen"), out int sharpen);
        string[] at = Value("open-at")?.Split(',') ?? [];
        return new StartupOptions(Value("start-on-title"), Value("log"), exitAfter, factor, Value("model"))
        {
            PacingLogPath = Value("pacing-log"),
            TargetFps = targetFps > 0 ? targetFps : null,
            FollowDisplay = string.Equals(Value("target-fps"), "display", StringComparison.OrdinalIgnoreCase),
            Profile = Value("profile"),
            Engine = Value("engine"),
            UpscaleOnly = args.Contains("--upscale-only", StringComparer.OrdinalIgnoreCase),
            Upscale = args.Contains("--upscale", StringComparer.OrdinalIgnoreCase),
            Aspect = Value("aspect"),
            RemoveBlackBars = args.Contains("--remove-black-bars", StringComparer.OrdinalIgnoreCase),
            Sharpen = sharpen > 0 ? Math.Clamp(sharpen, 1, 200) : null,
            FsrZoom = args.Contains("--fsr-zoom", StringComparer.OrdinalIgnoreCase),
            FpsCorner = args.Contains("--fps-readout", StringComparer.OrdinalIgnoreCase)
                ? Enum.TryParse(Value("fps-readout"), ignoreCase: true, out HudCorner corner) ? corner : HudCorner.TopLeft : null,
            Language = Value("language"),
            Theme = Value("theme"),
            FilterDuplicates = args.Contains("--filter-duplicates", StringComparer.OrdinalIgnoreCase),
            DiagnosticInterval = Math.Clamp(diagnosticInterval, 1, 60),
            RecordPath = Value("record"),
            CutTracePath = Value("cut-trace"),
            NoSettings = args.Any(a => a.Equals("--no-settings", StringComparison.OrdinalIgnoreCase)),
            Enhance = args.Any(a => a.Equals("--enhance", StringComparison.OrdinalIgnoreCase)),
            RenderWindowsTo = Value("render-windows"),
            RenderWidth = int.TryParse(Value("width"), out int width) ? Math.Clamp(width, 300, 4000) : 704,
            Tab = Value("tab"),
            Tabs = Value("tabs"),
            OpenAt = at.Length == 2 && int.TryParse(at[0], out int left) && int.TryParse(at[1], out int top) ? new Point(left, top) : null,
            Benchmark = args.Contains("--benchmark", StringComparer.OrdinalIgnoreCase)
                ? Value("benchmark") is string only && !only.StartsWith("--", StringComparison.Ordinal) ? only : "all" : null,
        };
    }
}

public partial class App : Application
{
    public static StartupOptions Options { get; private set; } = new(null, null, 0, 0, null);

    protected override void OnStartup(StartupEventArgs e)
    {
        // --benchmark-pattern: this process is only the benchmark's test film (started by the benchmark itself).
        int pattern = Array.FindIndex(e.Args, a => a.Equals("--benchmark-pattern", StringComparison.OrdinalIgnoreCase));
        if (pattern >= 0)
        {
            nint near = pattern + 1 < e.Args.Length && long.TryParse(e.Args[pattern + 1], out long handle) ? (nint)handle : 0;
            int parent = pattern + 2 < e.Args.Length && int.TryParse(e.Args[pattern + 2], out int id) ? id : 0;
            int code = InterpolatIt.Core.Benchmark.BenchmarkPattern.Run(near, parent, window =>
            {
                Console.Out.WriteLine(string.Create(CultureInfo.InvariantCulture, $"window {(long)window}"));
                Console.Out.Flush();
            });
            Environment.Exit(code);
        }

        // Numbers are shown and logged the same way everywhere (the readout drawn in the target window has a
        // bitmap font with a decimal point only).
        CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.DefaultThreadCurrentUICulture = CultureInfo.CurrentUICulture = CultureInfo.GetCultureInfo("en-US");
        Options = StartupOptions.Parse(e.Args);
        DispatcherUnhandledException += OnUnhandledException;
        base.OnStartup(e);
        if (Options.RenderWindowsTo is not string folder)
        {
            StartupUri = new Uri("MainWindow.xaml", UriKind.Relative);
            return;
        }
        new MainWindow().Render(folder, Options.RenderWidth);
        Shutdown();
    }

    private static void OnUnhandledException(object sender, DispatcherUnhandledExceptionEventArgs e)
    {
        if (Options.LogPath is string log)
        {
            try { System.IO.File.AppendAllText(log, $"unhandled {e.Exception}\n"); } catch (System.IO.IOException) { }
        }
        e.Handled = true;
        if (Options.Unattended)
        {
            Current.Shutdown(1);        // a message box would wait for nobody
            return;
        }
        MessageBox.Show(e.Exception.Message, "AI Video Frame Generation", MessageBoxButton.OK, MessageBoxImage.Error);
    }
}
