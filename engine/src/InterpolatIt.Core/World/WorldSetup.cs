using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace InterpolatIt.Core.World;

/// <summary>One download of <see cref="WorldFiles"/>. Several sources are the parts of one file, in order.</summary>
public sealed record WorldFile
{
    /// <summary>file: stays at <see cref="Path"/>. python, zip: is unpacked. wheel: is installed into the unpacked Python.</summary>
    public string Kind { get; init; } = "file";
    public string Path { get; init; } = "";
    public long Size { get; init; }
    public string Sha256 { get; init; } = "";
    public string[] Sources { get; init; } = [];
}

/// <summary>The list of everything Enter World needs beside the program (world/files.json, made by tools/world_files.py).</summary>
public sealed record WorldFiles
{
    /// <summary>Size of every part but the last, for files that come in several.</summary>
    public long Part { get; init; }

    /// <summary>What the builder adds on its first run.</summary>
    public long Made { get; init; }
    public WorldFile[] Files { get; init; } = [];

    /// <summary>What the finished packages need on the disk, against their packed size.</summary>
    private const double Unpacked = 1.7;

    public long DownloadBytes => Files.Sum(file => file.Size);
    public long DiskBytes => Made + Files.Sum(file => file.Kind == "file" ? file.Size : (long)(file.Size * Unpacked));

    private static readonly JsonSerializerOptions Names = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

    public static WorldFiles? Read(string path)
    {
        try { return JsonSerializer.Deserialize<WorldFiles>(File.ReadAllText(path), Names); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException) { return null; }
    }
}

/// <summary>How far the setup is. Step: download, unpack or packages.</summary>
public readonly record struct WorldSetupStep(string Step, long Done, long Total);

/// <summary>There is not enough space on the drive.</summary>
public sealed class NoSpaceException(long needed) : IOException("Not enough space.")
{
    public long Needed { get; } = needed;
}

/// <summary>
/// Fetches the parts of Enter World from their original places into its folder, checks every one of them against its
/// pinned SHA-256 and installs the builder's own Python there. An interrupted download goes on where it stopped.
/// Nothing outside the folder is touched.
/// </summary>
public sealed class WorldSetup(string root, WorldFiles list, HttpMessageHandler? handler = null)
{
    private const int Tries = 6;
    private static readonly TimeSpan Silence = TimeSpan.FromSeconds(60);

    private readonly string _root = Path.GetFullPath(root);

    private string Downloads => Path.Combine(_root, "download");
    private string PythonFolder => Path.Combine(_root, "python");

    /// <summary>Says that something was unpacked completely; named after its content.</summary>
    private string Mark(string sha256) => Path.Combine(_root, "installed", sha256[..16]);

    private WorldFile[] Wheels => [.. list.Files.Where(file => file.Kind == "wheel")];
    private string WheelsMark => Mark(Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(string.Concat(Wheels.Select(file => file.Sha256))))));

    /// <summary>
    /// Everything is there. The markers count only while a setup is under way: a folder that was prepared by hand
    /// (tools/assemble_world.py) has none.
    /// </summary>
    public static bool IsComplete(string root, WorldFiles list)
        => File.Exists(Path.Combine(root, "python", "python.exe")) && Directory.Exists(Path.Combine(root, "python", "Lib", "site-packages", "torch"))
            && !Directory.Exists(Path.Combine(root, "download"))
            && list.Files.Where(file => file.Kind == "file").All(file => new FileInfo(Path.Combine(root, file.Path)) is { Exists: true } there && there.Length == file.Size);

    private bool Has(WorldFile file) => file.Kind switch
    {
        "file" => new FileInfo(Path.Combine(_root, file.Path)) is { Exists: true } there && there.Length == file.Size,
        "wheel" => File.Exists(WheelsMark),
        _ => File.Exists(Mark(file.Sha256)),
    };

    /// <summary>Bytes that still have to be fetched.</summary>
    public long Missing() => list.Files.Where(file => !Has(file)).Sum(file => file.Size - Math.Min(file.Size, Fetched(file)));

    private string Target(WorldFile file) => file.Kind == "file" ? Path.Combine(_root, file.Path) : Path.Combine(Downloads, file.Path);

    private long Fetched(WorldFile file)
    {
        string target = Target(file);
        return new FileInfo(target) is { Exists: true } whole ? whole.Length : new FileInfo(target + ".partial") is { Exists: true } part ? part.Length : 0;
    }

    /// <param name="runPython">Runs the builder's Python with these arguments and returns its exit code.</param>
    public async Task InstallAsync(Func<string[], CancellationToken, Task<int>> runPython, IProgress<WorldSetupStep>? progress, CancellationToken cancel)
    {
        foreach (var file in list.Files)
            if (Path.IsPathRooted(file.Path) || file.Path.Split('/', '\\').Contains("..") || file.Sha256.Length != 64) throw new InvalidDataException("The list of files is damaged.");
        Directory.CreateDirectory(Downloads);                               // says that a setup is under way until the end
        var open = list.Files.Where(file => !Has(file)).ToArray();
        long needed = open.Sum(file => file.Size - Math.Min(file.Size, Fetched(file)) + (file.Kind == "file" ? 0 : (long)(file.Size * 1.7)));
        needed += list.Made + (1L << 30);
        if (new DriveInfo(Path.GetPathRoot(_root)!).AvailableFreeSpace < needed) throw new NoSpaceException(needed);

        long total = list.DownloadBytes, done = total - open.Sum(file => file.Size);
        using var http = new HttpClient(handler ?? new SocketsHttpHandler { ConnectTimeout = TimeSpan.FromSeconds(30), AutomaticDecompression = DecompressionMethods.None }, disposeHandler: handler is null) { Timeout = Timeout.InfiniteTimeSpan };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("AIVideoFrameGeneration");
        foreach (var file in open)
        {
            long before = done;
            await FetchAsync(http, file, bytes => progress?.Report(new("download", before + bytes, total)), cancel);
            done += file.Size;
        }

        foreach (var file in open.Where(file => file.Kind is "python" or "zip"))
        {
            progress?.Report(new("unpack", 0, 0));
            await Task.Run(() => Unpack(file), cancel);
        }
        if (open.Any(file => file.Kind == "wheel"))
        {
            progress?.Report(new("packages", 0, 0));
            string wanted = Path.Combine(Downloads, "wheels.txt");
            await File.WriteAllLinesAsync(wanted, Wheels.Select(file => new Uri(Target(file)).AbsoluteUri), cancel);
            int code = await runPython(["-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--no-cache-dir", "--no-input",
                "--disable-pip-version-check", "--no-warn-script-location", "--quiet", "-r", wanted], cancel);
            if (code != 0) throw new IOException($"The Python packages could not be installed (pip ended with {code}).");
            foreach (string library in Directory.EnumerateFiles(Path.Combine(PythonFolder, "Lib", "site-packages", "torch", "lib"), "*.lib")) File.Delete(library);      // only for compilers
            Done(WheelsMark);
        }
        Directory.Delete(Downloads, recursive: true);
    }

    private static void Done(string mark)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(mark)!);
        File.WriteAllText(mark, "");
    }

    private void Unpack(WorldFile file)
    {
        if (file.Kind == "zip") ZipFile.ExtractToDirectory(Target(file), _root, overwriteFiles: true);
        else
        {
            if (Directory.Exists(PythonFolder)) Directory.Delete(PythonFolder, recursive: true);      // from a setup that was interrupted
            if (File.Exists(WheelsMark)) File.Delete(WheelsMark);
            using var packed = new GZipStream(File.OpenRead(Target(file)), CompressionMode.Decompress);
            TarFile.ExtractToDirectory(packed, _root, overwriteFiles: true);                          // its only folder is python/
        }
        Done(Mark(file.Sha256));
    }

    /// <summary>One file with all its parts. It gets its final name only after its checksum was found right.</summary>
    private async Task FetchAsync(HttpClient http, WorldFile file, Action<long> report, CancellationToken cancel)
    {
        string target = Target(file), partial = target + ".partial";
        if (File.Exists(target) && new FileInfo(target).Length == file.Size) return;
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        for (int attempt = 1; ; attempt++)
        {
            long had = File.Exists(partial) ? new FileInfo(partial).Length : 0;
            try
            {
                await ReceiveAsync(http, file, partial, report, cancel);
                string sum;
                await using (var whole = File.OpenRead(partial)) sum = Convert.ToHexStringLower(await SHA256.HashDataAsync(whole, cancel));
                if (sum == file.Sha256) break;
                File.Delete(partial);
                throw new IOException($"{Path.GetFileName(file.Path)} arrived damaged.");
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested) { throw; }
            catch (Exception error) when (error is IOException or HttpRequestException or OperationCanceledException && error is not NoSpaceException)
            {
                bool further = File.Exists(partial) && new FileInfo(partial).Length > had + (1 << 24);
                if (further) attempt = 0;                                  // it goes on, so it may stumble again
                if (attempt >= Tries) throw new IOException($"{Path.GetFileName(file.Path)}: {error.Message}", error);
                await Task.Delay(TimeSpan.FromSeconds(handler is null ? Math.Min(30, 2 << attempt) : 0), cancel);
            }
        }
        File.Move(partial, target, overwrite: true);
    }

    private async Task ReceiveAsync(HttpClient http, WorldFile file, string partial, Action<long> report, CancellationToken cancel)
    {
        await using var to = new FileStream(partial, FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read, 1 << 20, useAsync: true);
        if (to.Length > file.Size) to.SetLength(0);
        to.Position = to.Length;
        var buffer = new byte[1 << 20];
        report(to.Position);
        while (to.Position < file.Size)
        {
            int part = file.Sources.Length == 1 ? 0 : (int)(to.Position / list.Part);
            long from = file.Sources.Length == 1 ? to.Position : to.Position % list.Part;
            long end = file.Sources.Length == 1 ? file.Size : Math.Min(file.Size, (part + 1) * list.Part);
            using var silent = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            silent.CancelAfter(Silence);
            using var request = new HttpRequestMessage(HttpMethod.Get, file.Sources[part]);
            if (from > 0) request.Headers.Range = new RangeHeaderValue(from, null);
            using var answer = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, silent.Token);
            answer.EnsureSuccessStatusCode();
            if (from > 0 && answer.StatusCode != HttpStatusCode.PartialContent)
            {
                to.SetLength(to.Position = part * (file.Sources.Length == 1 ? 0 : list.Part));      // this server starts again from the beginning
            }
            await using var body = await answer.Content.ReadAsStreamAsync(silent.Token);
            while (to.Position < end)
            {
                silent.CancelAfter(Silence);
                int read = await body.ReadAsync(buffer.AsMemory(0, (int)Math.Min(buffer.Length, end - to.Position)), silent.Token);
                if (read == 0) throw new IOException("The connection was closed.");
                await to.WriteAsync(buffer.AsMemory(0, read), cancel);
                report(to.Position);
            }
        }
    }
}
