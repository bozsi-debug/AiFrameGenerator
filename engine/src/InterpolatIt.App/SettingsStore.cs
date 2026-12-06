using System.IO;
using System.Text.Json;

namespace InterpolatIt.App;

internal sealed class Settings
{
    public string Model { get; set; } = "rife-v4.6";
    public string Profile { get; set; } = "performance";
}

internal static class SettingsStore
{
    public static string DataDirectory { get; } = Path.Combine(
        Environment.GetEnvironmentVariable("AVFG_PROJECT_ROOT") ?? AppContext.BaseDirectory, "data", "capture");

    private static string SettingsPath => Path.Combine(DataDirectory, "settings.json");

    public static Settings Load()
    {
        try
        {
            if (File.Exists(SettingsPath))
                return JsonSerializer.Deserialize<Settings>(File.ReadAllText(SettingsPath)) ?? new Settings();
        }
        catch (Exception error) when (error is IOException or JsonException or UnauthorizedAccessException) { }
        return new Settings();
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
