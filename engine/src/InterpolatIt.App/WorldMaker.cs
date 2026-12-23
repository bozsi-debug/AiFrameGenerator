using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using AIVideoFrameGeneration;
using InterpolatIt.Core.World;

namespace InterpolatIt.App;

/// <summary>
/// Runs the world builder (Python, in <see cref="WorldKit.Root"/>) and passes on what it reports. The process is put
/// into its own job object before its first instruction, so it ends with the program however that ends.
/// </summary>
internal sealed class WorldMaker(WorldKit kit)
{
    private const int PollMilliseconds = 400;

    /// <summary>What this computer can do and how long a scene will take. Null when the builder could not be asked.</summary>
    public async Task<WorldReport?> CheckAsync(CancellationToken cancel)
    {
        try { return await RunAsync(["check"], null, cancel); }
        catch (Exception error) when (error is IOException or Win32Exception or UnauthorizedAccessException) { return null; }
    }

    /// <summary>Runs the builder's own Python for the setup, with no settings of another Python on this computer.</summary>
    public async Task<int> PythonAsync(string[] arguments, CancellationToken cancel)
    {
        using var job = new ProcessJob();
        using var process = job.Start(kit.Python, kit.Root, ["-E", "-s", .. arguments[..2], "--isolated", .. arguments[2..]]);
        try { process.PriorityClass = ProcessPriorityClass.BelowNormal; }
        catch (Exception error) when (error is Win32Exception or InvalidOperationException) { }
        await process.WaitForExitAsync(cancel);
        return process.ExitCode;
    }

    /// <summary>Builds a world from the pictures in <see cref="WorldKit.PicturesOf"/>. Nothing but the finished world is kept.</summary>
    public async Task<WorldReport> MakeAsync(string name, string title, IProgress<WorldReport> progress, CancellationToken cancel)
    {
        bool done = false;
        try
        {
            var last = await RunAsync(["make", name, "--title=" + title], progress, cancel);
            done = last is { Done: true };
            return last is { Done: true } or { Error: not null } ? last : new WorldReport { Error = "failed" };
        }
        finally { Tidy(name, done); }
    }

    private async Task<WorldReport?> RunAsync(string[] arguments, IProgress<WorldReport>? progress, CancellationToken cancel)
    {
        string folder = Directory.CreateDirectory(Path.Combine(kit.Root, "out")).FullName;
        string lines = Path.Combine(folder, "progress-" + Guid.NewGuid().ToString("N") + ".txt");
        Environment.SetEnvironmentVariable("HF_HUB_OFFLINE", "1");          // inherited: the networks are here already
        WorldReport? last = null;
        long read = 0;
        try
        {
            using var job = new ProcessJob();                               // leaving this block ends the builder
            using var process = job.Start(kit.Python, kit.Root, ["-E", "-s", "-X", "utf8", "-W", "ignore", kit.Script, .. arguments, "--progress=" + lines]);
            try { process.PriorityClass = ProcessPriorityClass.BelowNormal; }
            catch (Exception error) when (error is Win32Exception or InvalidOperationException) { }
            while (true)
            {
                bool ended = process.HasExited;
                foreach (string line in NewLines(lines, ref read))
                    if (WorldReport.Read(line) is { } report)
                    {
                        last = report;
                        progress?.Report(report);
                    }
                if (ended) return last;
                await Task.Delay(PollMilliseconds, cancel);
            }
        }
        finally
        {
            Remove(lines);
        }
    }

    private static void Remove(string file)
    {
        try { File.Delete(file); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }      // the next start tries again
    }

    /// <summary>
    /// Removes what a forced exit left behind, first of all the pictures of the film. A builder never outlives its
    /// program, so nothing is in use while no other copy of the program runs.
    /// </summary>
    public int TidyUnfinished()
    {
        using var self = Process.GetCurrentProcess();
        var copies = Process.GetProcessesByName(self.ProcessName);
        bool alone = copies.Length <= 1;
        foreach (var copy in copies) copy.Dispose();
        if (!alone) return 0;
        var names = kit.Unfinished();
        foreach (string name in names) Tidy(name, done: false);
        string work = Path.Combine(kit.Root, "out");
        if (Directory.Exists(work))
            foreach (string file in Directory.GetFiles(work, "progress-*.txt")) Remove(file);
        return names.Count;
    }

    /// <summary>The complete lines that were added to a file since the last call.</summary>
    private static List<string> NewLines(string path, ref long read)
    {
        var lines = new List<string>();
        if (!File.Exists(path)) return lines;
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        file.Position = read;
        using var bytes = new MemoryStream();
        file.CopyTo(bytes);
        byte[] added = bytes.ToArray();
        int end = Array.LastIndexOf(added, (byte)'\n');
        if (end < 0) return lines;
        read += end + 1;
        lines.AddRange(System.Text.Encoding.UTF8.GetString(added, 0, end).Split('\n', StringSplitOptions.RemoveEmptyEntries));
        return lines;
    }

    /// <summary>Removes the film's pictures, and after a stop also what the builder had written so far.</summary>
    public void Tidy(string name, bool done)
    {
        if (!WorldKit.IsName(name)) return;
        try
        {
            if (Directory.Exists(kit.PicturesOf(name))) Directory.Delete(kit.PicturesOf(name), recursive: true);
            if (done) return;
            string work = Path.Combine(kit.Root, "out"), parts = Path.Combine(work, "v4_" + name);
            if (Directory.Exists(parts)) Directory.Delete(parts, recursive: true);
            foreach (string file in Directory.GetFiles(work, "*_" + name + ".*").Where(file => !file.EndsWith(".log", StringComparison.OrdinalIgnoreCase)))
                File.Delete(file);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
    }
}
