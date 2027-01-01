using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using InterpolatIt.Core.Presentation;

namespace InterpolatIt.App;

internal sealed class Settings
{
    /// <summary>Vendor and device id of the chosen graphics card, or null for automatic.</summary>
    public string? Gpu { get; set; }
    public string Engine { get; set; } = "auto";

    /// <summary>Language of the interface, a code from <see cref="Loc.Languages"/> ("en", "hu", "de" ...).</summary>
    public string Language { get; set; } = "en";

    /// <summary>Colour scheme, a key from <see cref="Themes.All"/>.</summary>
    public string Theme { get; set; } = "green";
    public string Model { get; set; } = "rife-v4.6";
    public string Profile { get; set; } = "auto";
    public int Factor { get; set; } = 2;
    public int? TargetFps { get; set; }

    /// <summary>"display" (the display's own refresh rate), "multiplier" (Factor) or "fixed" (TargetFps). Absent in
    /// settings saved before 1.2: those keep a fixed rate, and the former automatic multiplier becomes "display".</summary>
    public string? Cadence { get; set; }
    public bool FrameGeneration { get; set; } = true;
    public bool Upscaling { get; set; }
    public bool SceneChanges { get; set; } = true;

    /// <summary>Off by default: films have no repeated frames. It is meant for game streams.</summary>
    public bool FilterDuplicates { get; set; }
    public string Aspect { get; set; } = "Off";
    public bool RemoveBlackBars { get; set; }

    /// <summary>AMD FSR 1 sharpening, off by default; its strength in percent (0 to 200; above 100
    /// beyond FSR's own range) is kept while it is off.</summary>
    public bool Sharpening { get; set; }
    public int SharpeningStrength { get; set; } = 50;

    /// <summary>Enlarge a fullscreen crop with AMD FSR 1 instead of bilinear filtering.</summary>
    public bool FsrZoom { get; set; }

    /// <summary>The fps readout in a corner of the picture, off by default.</summary>
    public bool ShowFps { get; set; }

    [JsonConverter(typeof(JsonStringEnumConverter))]
    public HudCorner FpsCorner { get; set; }

    /// <summary>The side of the window the tabs are on ("top", "left", "right", "bottom") and the page that was open.
    /// Absent in settings saved before the window had tabs.</summary>
    public string? Tabs { get; set; }
    public string Tab { get; set; } = "rendering";

    /// <summary>The window's size when the user last resized it (device-independent pixels); null: fit the content.</summary>
    public double? WindowWidth { get; set; }
    public double? WindowHeight { get; set; }
}

internal static class SettingsStore
{
    public static string DataDirectory { get; } = Path.Combine(
        Environment.GetEnvironmentVariable("AVFG_PROJECT_ROOT") ?? AppContext.BaseDirectory, "data", "capture");

    public static string TensorRtDirectory { get; } = Path.Combine(
        Path.GetDirectoryName(DataDirectory)!, "tensorrt", InterpolatIt.Core.Inference.TensorRtInstallation.Version);

    /// <summary>Counters of the latest run, for diagnosis. Each start begins a new file.</summary>
    public static string SessionLogPath { get; } = Path.Combine(DataDirectory, "last-session.log");

    private static string SettingsPath => Path.Combine(DataDirectory, "settings.json");

    public static Settings Load()
    {
        try
        {
            if (File.Exists(SettingsPath))
                return Upgrade(JsonSerializer.Deserialize<Settings>(File.ReadAllText(SettingsPath)) ?? new Settings());
        }
        catch (Exception error) when (error is IOException or JsonException or UnauthorizedAccessException) { }
        return Upgrade(new Settings());
    }

    internal static Settings Upgrade(Settings settings)
    {
        if (settings.Cadence is not ("display" or "multiplier" or "fixed"))
            settings.Cadence = settings.TargetFps is null ? "display" : "fixed";
        // The window without tabs was much taller. Its size does not suit the one with tabs.
        if (settings.Tabs is null) (settings.Tabs, settings.WindowWidth, settings.WindowHeight) = ("top", null, null);
        if (settings.Cadence == "fixed" && settings.TargetFps is null) settings.Cadence = "display";
        return settings;
    }

    public static void Save(Settings settings)
    {
        string staged = SettingsPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            Directory.CreateDirectory(DataDirectory);
            File.WriteAllText(staged, JsonSerializer.Serialize(settings));
            File.Move(staged, SettingsPath, overwrite: true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
        finally
        {
            try { File.Delete(staged); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
        }
    }
}
