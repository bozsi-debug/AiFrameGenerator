using System.Text.Json;
using System.Text.RegularExpressions;
using InterpolatIt.Core.Hardware;

namespace InterpolatIt.Core.World;

/// <summary>One line of what the world builder reports while it works.</summary>
public sealed record WorldReport
{
    /// <summary>look, place, people or pack.</summary>
    public string? Step { get; init; }
    public double Share { get; init; }

    /// <summary>Seconds that are left, estimated.</summary>
    public double Left { get; init; }
    public bool Done { get; init; }
    public string? File { get; init; }

    /// <summary>video_memory, memory, unfit (this picture cannot become a good world) or failed.</summary>
    public string? Error { get; init; }
    public string? Text { get; init; }

    /// <summary>Answer to the question what this computer can do.</summary>
    public bool Ok { get; init; }
    public string? Reason { get; init; }

    /// <summary>What the finished scene took, or what a scene in a room will take.</summary>
    public double Seconds { get; init; }

    /// <summary>What a scene under the open sky will take.</summary>
    public double Longest { get; init; }

    private static readonly JsonSerializerOptions Names = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

    /// <summary>Reads one line; null when it is not a report.</summary>
    public static WorldReport? Read(string line)
    {
        line = line.Trim();
        if (!line.StartsWith('{') || !line.EndsWith('}')) return null;
        try { return JsonSerializer.Deserialize<WorldReport>(line, Names); }
        catch (JsonException) { return null; }
    }
}

/// <summary>A world that has been built and can be entered.</summary>
public sealed record BuiltWorld(string Name, string Title)
{
    public override string ToString() => Title;
}

/// <summary>
/// The folder with everything Enter World needs beside the program: its own Python, the networks, the builder and the
/// viewer page with the finished worlds. Without it the program does not offer the feature.
/// </summary>
public sealed partial class WorldKit(string root)
{
    /// <summary>What a card must have. The networks need CUDA and half precision units that came with the RTX cards.</summary>
    public const long LeastVideoMemory = 7_500L << 20, LeastMemory = 15L << 30;

    public string Root { get; } = Path.GetFullPath(root);
    public string Script => Path.Combine(Root, "scripts", "world.py");
    public string Viewer => Path.Combine(Root, "viewer");
    public string Levels => Path.Combine(Viewer, "levels");

    public string Python => new[] { Path.Combine(Root, "python", "python.exe"), Path.Combine(Root, "venv", "Scripts", "python.exe") }
        .FirstOrDefault(File.Exists) ?? Path.Combine(Root, "python", "python.exe");

    /// <summary>What has to be downloaded; comes with the program. Null in the edition without Enter World.</summary>
    public WorldFiles? Files { get; init; }

    /// <summary>Its large parts are there: Python and the networks.</summary>
    public bool Prepared => Files is null ? File.Exists(Python) && Directory.Exists(Path.Combine(Root, "models")) : WorldSetup.IsComplete(Root, Files);
    public bool Installed => Prepared && File.Exists(Script) && File.Exists(Path.Combine(Viewer, "index.html"));

    /// <summary>Strong enough to build a world in minutes: an RTX card with 8 GB, and 16 GB of memory.</summary>
    public static bool Suits(uint vendorId, string card, long videoMemory, long memory)
        => GpuClassifier.Classify(vendorId, card) == GpuClass.NvidiaRtx && videoMemory >= LeastVideoMemory && memory >= LeastMemory;

    /// <summary>
    /// The builder's own files (Python source and the viewer page) come with the program; the folder gets the ones that
    /// changed. The large parts, Python and the networks, stay as they are.
    /// </summary>
    public int Refresh(string shipped)
    {
        int changed = 0;
        foreach (string part in new[] { "scripts", "viewer" })
        {
            string from = Path.Combine(shipped, part);
            if (!Directory.Exists(from)) continue;
            foreach (string file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
            {
                string to = Path.Combine(Root, part, Path.GetRelativePath(from, file));
                if (File.Exists(to) && File.ReadAllBytes(to).AsSpan().SequenceEqual(File.ReadAllBytes(file))) continue;
                Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                File.Copy(file, to, overwrite: true);
                changed++;
            }
        }
        return changed;
    }

    public string PicturesOf(string name) => Path.Combine(Root, "clips", name);
    public string FileOf(string name) => Path.Combine(Levels, name + ".js");

    /// <summary>The finished worlds, newest first. The list is kept by the builder for the viewer page: LIST=[...].</summary>
    public IReadOnlyList<BuiltWorld> Worlds()
    {
        try
        {
            return [.. ReadList(File.ReadAllText(Path.Combine(Levels, "list.js"))).Where(world => File.Exists(FileOf(world.Name)))
                .OrderByDescending(world => File.GetLastWriteTimeUtc(FileOf(world.Name)))];
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { return []; }
    }

    internal static IReadOnlyList<BuiltWorld> ReadList(string text)
    {
        int from = text.IndexOf('['), to = text.LastIndexOf(']');
        if (from < 0 || to < from) return [];
        try
        {
            using var list = JsonDocument.Parse(text[from..(to + 1)]);
            return [.. list.RootElement.EnumerateArray()
                .Select(item => new BuiltWorld(item.GetProperty("name").GetString() ?? "", item.GetProperty("title").GetString() ?? ""))
                .Where(world => IsName(world.Name))];
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or InvalidOperationException) { return []; }
    }

    /// <summary>Names become file names and arguments: letters, digits, - and _ only.</summary>
    public static bool IsName(string name) => name.Length is > 0 and < 80 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_');

    public static string NewName(DateTime now) => "w" + now.ToString("yyyyMMdd-HHmmss", System.Globalization.CultureInfo.InvariantCulture);

    [GeneratedRegex(@"^(?:.+_)?(w\d{8}-\d{6})(?:\..+)?$")]
    private static partial Regex OwnName();

    /// <summary>
    /// Names of worlds that a forced exit left unfinished: their pictures or working files are still there. Only names
    /// that the program gave itself count, and the builder's logs do not.
    /// </summary>
    public IReadOnlyList<string> Unfinished()
    {
        var names = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string folder in new[] { Path.Combine(Root, "clips"), Path.Combine(Root, "out") })
        {
            if (!Directory.Exists(folder)) continue;
            foreach (string path in Directory.EnumerateFileSystemEntries(folder))
                if (!path.EndsWith(".log", StringComparison.OrdinalIgnoreCase) && OwnName().Match(Path.GetFileName(path)) is { Success: true } own)
                    names.Add(own.Groups[1].Value);
        }
        return [.. names];
    }

    /// <summary>Deletes one finished world. The list drops it by itself, because its file is gone.</summary>
    public void Delete(BuiltWorld world)
    {
        if (IsName(world.Name)) File.Delete(FileOf(world.Name));
    }
}
