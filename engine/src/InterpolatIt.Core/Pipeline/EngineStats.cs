using InterpolatIt.Core.Native;
using InterpolatIt.Timing;
using InterpolatIt.Core.Presentation;

namespace InterpolatIt.Core.Pipeline;

/// <summary>Counts events and reports their rate over the last second. Safe for one writer and many readers.</summary>
public sealed class RateMeter
{
    private readonly double[] _times = new double[512];
    private long _count;

    public long Total => Interlocked.Read(ref _count);

    public void Mark() => Mark(Qpc.Now);

    public void Mark(double now)
    {
        long n = Interlocked.Read(ref _count);
        _times[n & 511] = now;
        Interlocked.Exchange(ref _count, n + 1);
    }

    /// <summary>Events per second over the last <paramref name="window"/> seconds.</summary>
    public double Rate(double window = 1.0)
    {
        long n = Interlocked.Read(ref _count);
        if (n < 2) return 0;
        double now = Qpc.Now;
        int inWindow = 0;
        double newest = _times[(n - 1) & 511];
        double oldest = newest;
        for (long i = n - 1; i >= Math.Max(0, n - 512); i--)
        {
            double t = _times[i & 511];
            if (now - t > window) break;
            inWindow++;
            oldest = t;
        }
        if (inWindow < 2) return 0;
        double span = newest - oldest;
        return span > 0 ? (inWindow - 1) / span : 0;
    }
}

/// <summary>Live numbers of a running session; all members can be read from any thread.</summary>
public sealed class EngineStats
{
    public RateMeter Arrived { get; } = new();          // frames delivered by the capture
    public RateMeter Accepted { get; } = new();         // frames accepted into the source timeline
    public RateMeter Presented { get; } = new();        // successful output presents
    internal RateMeter Displayed { get; } = new();      // distinct display refreshes confirmed by DXGI
    public RateMeter Generated { get; } = new();        // interpolated frames rendered

    private long _duplicates, _offGrid, _minor, _late, _misses, _stale, _cuts, _reanchors, _handovers;
    public long Duplicates => Interlocked.Read(ref _duplicates);
    public long OffGridDropped => Interlocked.Read(ref _offGrid);

    private long _overlayRepairs;

    /// <summary>Times the overlay window was found hidden, cloaked or underneath its target and was put right.</summary>
    public long OverlayRepairs => Interlocked.Read(ref _overlayRepairs);
    internal void CountOverlayRepair(string problem)
    {
        Interlocked.Increment(ref _overlayRepairs);
        LastOverlayProblem = problem;
    }

    /// <summary>What was wrong with the overlay the last time it had to be put right.</summary>
    public string? LastOverlayProblem { get; private set; }

    /// <summary>Frames skipped because next to nothing changed in them compared with the source's usual frames.</summary>
    public long MinorDropped => Interlocked.Read(ref _minor);
    internal void CountMinor() => Interlocked.Increment(ref _minor);
    public long LatePresents => Interlocked.Read(ref _late);
    public long Misses => Interlocked.Read(ref _misses);
    public long StaleDropped => Interlocked.Read(ref _stale);
    public long SceneCuts => Interlocked.Read(ref _cuts);
    public long Reanchors => Interlocked.Read(ref _reanchors);

    /// <summary>Changes of the cadence that the output went through without a break.</summary>
    public long Handovers => Interlocked.Read(ref _handovers);
    internal void CountDuplicate() => Interlocked.Increment(ref _duplicates);
    internal void CountOffGrid() => Interlocked.Increment(ref _offGrid);
    internal void CountLate() => Interlocked.Increment(ref _late);
    internal void CountMiss() => Interlocked.Increment(ref _misses);
    internal void CountStale(int n) => Interlocked.Add(ref _stale, n);
    internal void CountCut() => Interlocked.Increment(ref _cuts);
    internal void CountReanchor() => Interlocked.Increment(ref _reanchors);
    internal void CountHandover() => Interlocked.Increment(ref _handovers);

    /// <summary>Effective output rate the engine is aiming for; 0 when idle.</summary>
    public double TargetFps { get; internal set; }

    /// <summary>Requested manual rate, or null when pacing uses a source multiplier.</summary>
    public int? RequestedTargetFps { get; internal set; }

    /// <summary>The source window's display is in HDR: frames are captured in 16 bits. They are scaled back to SDR,
    /// unless the window shows HDR video (<see cref="HdrVideo"/>).</summary>
    public bool Hdr { get; internal set; }

    /// <summary>The window shows HDR video, and the overlay shows it with the same absolute brightness.</summary>
    public bool HdrVideo { get; internal set; }

    /// <summary>Why HDR video is shown as SDR although it was recognised; null otherwise.</summary>
    public string? HdrProblem { get => _hdrProblem; internal set => _hdrProblem = value; }
    private volatile string? _hdrProblem;

    /// <summary>Shares of the picture that only HDR content has (see <see cref="Gpu.HdrContent"/>), measured last.</summary>
    public Gpu.HdrContent HdrContent { get; internal set; }

    /// <summary>Windows' "SDR content brightness" of that display in nits; 0 when it is not in HDR.</summary>
    public double SdrWhiteNits { get; internal set; }

    /// <summary>The output follows the display's refresh rate (see <see cref="EngineOptions.FollowDisplay"/>).</summary>
    public bool FollowsDisplay { get; internal set; }

    /// <summary>Why the output runs below the display's rate although it was asked to follow it; null otherwise.</summary>
    public string? TargetNote { get; internal set; }

    /// <summary>The measured display refresh rate is below the requested manual rate.</summary>
    public bool TargetFpsLimited => RequestedTargetFps is int requested && RefreshHz > 0 &&
        PacingPolicy.IsManualTargetLimited(requested, 1.0 / RefreshHz);

    /// <summary>Locked source rate, or the recent average while the cadence is free; 0 when unknown.</summary>
    public double SourceFps { get; internal set; }

    /// <summary>Measured display refresh rate, or zero when no measurement is available.</summary>
    public double RefreshHz { get; internal set; }

    /// <summary>The refresh rate Windows has set for the display the window is on, or zero when unknown. With displays
    /// of different rates it can be lower than <see cref="RefreshHz"/>: Windows draws all of them at the rate of the
    /// fastest one, and the slower one leaves pictures out.</summary>
    public int DisplayHz { get; internal set; }

    /// <summary>New pictures per second the window's display can show, where that is less than Windows draws.</summary>
    private double DisplayLimit => LimitOf(RefreshHz, DisplayHz);

    internal static double LimitOf(double refreshHz, int displayHz)
        // Windows gives whole numbers (59.94 Hz as 59), so a small difference is none.
        => displayHz > 0 && refreshHz > Math.Max(1.03 * displayHz, displayHz + 1.5) ? displayHz : double.PositiveInfinity;

    /// <summary><see cref="TargetFps"/>, or what the window's display can show of it.</summary>
    public double VisibleTargetFps => Math.Min(TargetFps, DisplayLimit);

    /// <summary><see cref="RefreshHz"/>, or the rate of the window's display where that is a slower one.</summary>
    public double VisibleRefreshHz => Math.Min(RefreshHz, DisplayLimit);
    public double DelayMs { get; internal set; }
    public double InferenceMs { get; internal set; }
    public int Lag { get; internal set; } = 2;
    public bool CadenceLocked { get; internal set; }
    public string Pacing { get; internal set; } = "";
    public string Backend { get; internal set; } = "";

    /// <summary>What is being prepared while playback already runs, if anything.</summary>
    public string? Preparation { get => _preparation; internal set => _preparation = value; }
    private volatile string? _preparation;

    /// <summary>Why a requested TensorRT is not used.</summary>
    public string? TensorRtProblem { get => _tensorRtProblem; internal set => _tensorRtProblem = value; }
    private volatile string? _tensorRtProblem;
    public string Model { get; internal set; } = "";
    public string GpuPriority { get; internal set; } = "";
    public int InferenceWidth { get; internal set; }
    public int InferenceHeight { get; internal set; }
    public int Width { get; internal set; }
    public int Height { get; internal set; }
    public EngineState State { get; internal set; } = EngineState.Starting;
    public string? Message { get; internal set; }

    /// <summary>Share of the picture that changes strongly from one accepted frame to the next (running average).</summary>
    public double StrongChange { get; internal set; }

    /// <summary>Locks on the source cadence that fell apart (see CadenceEstimator.LockFailures).</summary>
    public int LockFailures { get; internal set; }

    /// <summary>The clean-up of compressed video is being applied to the frames that are shown.</summary>
    public bool Enhancing { get; internal set; }

    /// <summary>Why the clean-up is not being applied although it is switched on; null otherwise.</summary>
    public string? EnhanceProblem { get; internal set; }

    /// <summary>Time the clean-up takes per real frame (running average).</summary>
    public double EnhanceMs { get; internal set; }

    /// <summary>Size at which the driver does the clean-up (the window's, or smaller for a large window).</summary>
    public int EnhanceWidth { get; internal set; }
    public int EnhanceHeight { get; internal set; }

    /// <summary>Frames are going through verified RTX VSR enlargement and projection to their window size.</summary>
    public bool Upscaling { get; internal set; }
    public string? UpscaleProblem { get; internal set; }
    public double UpscaleMs { get; internal set; }
    public int UpscaleInputWidth { get; internal set; }
    public int UpscaleInputHeight { get; internal set; }
    public int UpscaleWidth { get; internal set; }
    public int UpscaleHeight { get; internal set; }

    /// <summary>FSR 1 sharpening amount applied to the latest presented picture (0 = none).</summary>
    public float Sharpening { get; internal set; }

    /// <summary>The latest presented picture was a crop enlarged with FSR 1 (EASU).</summary>
    public bool FsrZoomed { get; internal set; }

    /// <summary>Graphics-card time of the FSR 1 passes per presented picture (timestamp queries, running
    /// average); 0 while not measured.</summary>
    public double FsrMs { get; internal set; }

    /// <summary>Why FSR 1 could not be used, if it could not.</summary>
    public string? FsrProblem { get; internal set; }

    private volatile string? _cropStatus;

    /// <summary>What the fullscreen presentation crop is applying or waiting for, if requested.</summary>
    public string? CropStatus { get => _cropStatus; internal set => _cropStatus = value; }

    /// <summary>Seconds of presents the latest frame statistics covered at once. Next to nothing on the main display;
    /// for a second one Windows updates them only every few tenths of a second.</summary>
    internal double StatisticsSpan { get; set; }

    /// <summary>Overlay frames per second observed in DXGI frame statistics, as far as the window's display can show
    /// them, or zero without recent confirmation.</summary>
    public double ActualFps => Math.Min(Displayed.Rate(1 + 1.5 * Math.Min(StatisticsSpan, 2)), DisplayLimit);

    /// <summary>One line with the counters that explain how a session is going (for logs).</summary>
    public string Diagnostics()
    {
        var invariant = System.Globalization.CultureInfo.InvariantCulture;
        string cleanUp = Enhancing ? string.Create(invariant, $" | clean-up {EnhanceMs:F1} ms at {EnhanceWidth}x{EnhanceHeight}")
            : EnhanceProblem is null ? "" : $" | clean-up not active: {EnhanceProblem}";
        string upscale = Upscaling
            ? string.Create(invariant, $" | RTX VSR {UpscaleInputWidth}x{UpscaleInputHeight} -> {UpscaleWidth}x{UpscaleHeight} -> window, {UpscaleMs:F1} ms")
            : UpscaleProblem is null ? "" : $" | RTX VSR unavailable: {UpscaleProblem}";
        string fsr = Sharpening > 0 || FsrZoomed
            ? string.Create(invariant, $" | FSR 1{(FsrZoomed ? " zoom" : "")}{(Sharpening > 0 ? $" sharpen {Sharpening:P0}" : "")} {FsrMs:F2} ms GPU")
            : FsrProblem is null ? "" : $" | FSR 1 unavailable: {FsrProblem}";
        string hdr = !Hdr ? "" : string.Create(invariant, $" | HDR, SDR white {SdrWhiteNits:F0} nits, ") +
            (HdrVideo ? "HDR video: passthrough" : HdrProblem is null ? "SDR video" : $"HDR video as SDR ({HdrProblem})") +
            string.Create(invariant, $", brighter {HdrContent.Brighter:P3} outside {HdrContent.Outside:P3}");
        return string.Create(invariant,
            $"{Width}x{Height} | per s: arrived {Arrived.Rate():F0} accepted {Accepted.Rate():F0} generated {Generated.Rate():F0} presented {Presented.Rate():F0} shown {ActualFps:F0} | " +
            $"dropped: dup {Duplicates} off-grid {OffGridDropped} minor {MinorDropped} | late {LatePresents} stale {StaleDropped} miss {Misses} | " +
            $"cuts {SceneCuts} anchors {Reanchors} handovers {Handovers} lock-failures {LockFailures} overlay-repairs {OverlayRepairs}{(LastOverlayProblem is null ? "" : $" ({LastOverlayProblem})")} | change {StrongChange:P0} | " +
            $"{Model} {(CadenceLocked ? "locked" : "free")} | clock {DisplayClock.Source}{(double.IsFinite(DisplayLimit) ? $" | on a {DisplayHz} Hz display" : "")}" +
            $"{hdr}{(TargetNote is string note ? " | " + note : "")}" +
            $"{cleanUp}{upscale}{fsr}{(CropStatus is string crop ? " | " + crop : "")}");
    }
}
