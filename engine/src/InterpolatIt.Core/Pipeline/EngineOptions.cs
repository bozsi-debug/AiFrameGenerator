namespace InterpolatIt.Core.Pipeline;

public sealed class EngineOptions
{
    /// <summary>The window to capture and cover.</summary>
    public required nint TargetWindow { get; init; }

    /// <summary>Requested multiplier, 2 to 10 in the window. The output snaps to the nearest display-synchronous rate.</summary>
    public int Factor { get; init; } = 2;

    /// <summary>Fixed output rate in frames per second, capped by the measured display rate. Null uses Factor.</summary>
    public int? ManualTargetFps { get; init; }

    /// <summary>Output at the display's own refresh rate, whatever the source's rate (ManualTargetFps and Factor are
    /// then not used). When the graphics card cannot keep up, the rate is lowered to a whole fraction of it.</summary>
    public bool FollowDisplay { get; init; }

    public InterpolatIt.Core.Presentation.AspectCropMode AspectCrop { get; init; }
    public bool RemoveBlackBars { get; init; }
    public bool DetectSceneChanges { get; init; } = true;
    public bool FilterDuplicates { get; init; } = true;
    public bool AutomaticProfile { get; init; }

    /// <summary>Step aside when the graphics card is too slow for frame generation (see
    /// <see cref="InterpolatIt.Timing.SlowCardGate"/>): the window then shows itself at its own rate. The benchmark
    /// keeps measuring instead.</summary>
    public bool StepAsideWhenTooSlow { get; init; } = true;

    /// <summary>Diagnostics: every inference takes at least this many milliseconds longer, to see what the engine
    /// does on a slower card.</summary>
    public double ExtraInferenceMs { get; init; }

    /// <summary>Delay line without AI: every captured frame is shown unchanged a fixed number of refreshes later.
    /// Used to verify capture, overlay alignment and pacing in isolation.</summary>
    public bool Passthrough { get; init; }

    /// <summary>Model id from rife-models.json.</summary>
    public string ModelId { get; init; } = "rife-v4.25";

    /// <summary>"nv", "dml", "cpu" ... or null for the best available backend.</summary>
    public string? BackendId { get; init; }

    public string? ModelsDirectory { get; init; }
    public string? CacheDirectory { get; init; }

    /// <summary>Direct3D adapter for capture, inference and presentation. Null picks the high-performance one.</summary>
    public long? AdapterLuid { get; init; }

    /// <summary>Folder with the TensorRT libraries, or null to use <see cref="BackendId"/> only.</summary>
    public string? TensorRtDirectory { get; init; }

    /// <summary>Refuse to run parts of the network on the CPU.</summary>
    public bool StrictGpu { get; init; }

    /// <summary>Per-refresh CSV log of what the presenter did (verification and tuning).</summary>
    public string? PacingLogPath { get; init; }

    /// <summary>The fps readout to draw in the overlay from the start, or null for none. It can be changed while
    /// running (<see cref="InterpolationSession.Hud"/>).</summary>
    public InterpolatIt.Core.Presentation.HudOptions? Hud { get; init; }

    /// <summary>Start with interpolation switched on.</summary>
    public bool StartEnabled { get; init; } = true;

    /// <summary>Start with the clean-up of compressed video switched on: every real frame goes through the
    /// graphics driver's video enhancement before the in-between frames are made from it (see
    /// <see cref="Gpu.VideoEnhancer"/>). It can be switched while running.</summary>
    public bool Enhance { get; init; }

    /// <summary>Use NVIDIA RTX Video Super Resolution to enlarge the video before fitting it to the output bounds.</summary>
    public bool Upscale { get; init; }

    /// <summary>AMD FSR 1 sharpening (RCAS) of every picture the overlay shows: 0 = off, 1 = the strongest FSR
    /// allows, up to 2 = beyond it. It can be changed while running (<see cref="InterpolationSession.Sharpening"/>).</summary>
    public float Sharpening { get; init; }

    /// <summary>Enlarge a fullscreen crop with AMD FSR 1 (EASU) instead of bilinear filtering.</summary>
    public bool FsrZoom { get; init; }

    /// <summary>Recordings get the sound of the application the target window belongs to (not the rest of the
    /// system). When Windows will not capture it, the recording is made without sound.</summary>
    public bool RecordSound { get; init; } = true;

    /// <summary>Largest inference resolution in pixels (width x height); the governor never goes above it.</summary>
    public int MaxInferencePixels { get; init; } = 1280 * 704;

    /// <summary>Exactly this inference size whatever the window's shape (the benchmark: the same work everywhere), or
    /// null to fit it to the window. Both sides must be multiples of 64.</summary>
    public (int Width, int Height)? InferenceSize { get; init; }

    /// <summary>Where inside a refresh interval frames are presented (0 = at the compositor tick, 1 = at the next).</summary>
    public double PresentPhase { get; init; } = 0.5;

    /// <summary>DXGI sync interval for the overlay's presents: 1 (takes effect at the next vblank; deterministic,
    /// the default) or 0 (available to the compositor at once; which composition it lands in then depends on
    /// the compositor's own timing).</summary>
    public int SyncInterval { get; init; } = 1;

    /// <summary>Let the engine correct its present-to-glass lag from DXGI frame statistics.</summary>
    public bool CalibrateLag { get; init; } = true;

    /// <summary>Write the pipeline's decisions (frames accepted or dropped, cadence lock, model switches) to
    /// standard error, one line each. Diagnostics only.</summary>
    public bool TraceEvents { get; init; }

    /// <summary>Diagnostics: write what the scene-cut check sees (the tile brightness of every used frame and the
    /// decision) to this file, to replay it with <c>InterpolatIt.Cli cut-replay</c>. Null writes nothing.</summary>
    public string? CutTracePath { get; init; }

    /// <summary>Diagnostics: capture 16-bit frames (as for a display in HDR) whatever the display, to check the
    /// conversion back to 8 bits on an SDR display, where the result must equal an 8-bit capture.</summary>
    public bool ForceHdrCapture { get; init; }

    /// <summary>How HDR video on a display in HDR is treated; see <see cref="HdrVideoMode"/>.</summary>
    public HdrVideoMode HdrVideo { get; init; }

    /// <summary>Diagnostics: write a few in-between frames together with the two real frames they were made
    /// from (PNG) into this folder, once the session has been interpolating for a few seconds.</summary>
    public string? DumpFramesDirectory { get; init; }

    /// <summary>Ask the GPU scheduler to run the engine's work ahead of other applications' (see
    /// <see cref="Gpu.GpuDevice.RaiseSchedulingPriority"/>).</summary>
    public bool RaiseGpuPriority { get; init; } = true;
}

/// <summary>What happens with the brightness of a window on a display in HDR.</summary>
public enum HdrVideoMode
{
    /// <summary>HDR video is recognised and shown with its own brightness; anything else is handled as SDR.</summary>
    Auto,

    /// <summary>Everything is handled as SDR: shadows in 8 bits, highlights clipped at SDR white (tests).</summary>
    Never,

    /// <summary>Every 16-bit capture is handled as HDR video (tests; with <see cref="EngineOptions.ForceHdrCapture"/>
    /// also on an SDR display).</summary>
    Always,
}

public enum EngineState
{
    Starting,       // creating capture, overlay, model session
    Waiting,        // running, but nothing to show: source idle, cadence still unknown, or target not coverable
    Interpolating,  // generated frames are on screen
    Bypass,         // switched off by the user, the source already runs at the output rate, or the card is too slow
    Stopped,
    Failed,
}
