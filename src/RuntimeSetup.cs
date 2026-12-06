using System;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;

namespace AIVideoFrameGeneration
{
    internal static class RuntimeSetup
    {
        private const string ArchiveUrl = "https://github.com/shinchiro/mpv-winbuild-cmake/releases/download/20261204/mpv-x86_64-20261204-git-97f1d50712.7z";
        private const string ArchiveHash = "6c80424a11a5efd1f08b2a444af4111eec2d480ee5eef0992c2103d5058a9325";

        public static string Executable(string root)
        {
            return Path.Combine(root, "runtime", "mpv", "mpv.exe");
        }

        public static async Task InstallAsync(string root, ProcessJob job, IProgress<string> progress,
            CancellationToken cancellation)
        {
            string runtime = Path.Combine(root, "runtime");
            string live = Path.Combine(runtime, "mpv");
            string staging = Path.Combine(runtime, ".setup-" + Guid.NewGuid().ToString("N"));
            string archive = Path.Combine(staging, "mpv.7z");
            string extracted = Path.Combine(staging, "extracted");
            string backup = Path.Combine(staging, "previous");
            Directory.CreateDirectory(extracted);
            try
            {
                progress.Report("Downloading MPV package...");
                string curl = Path.Combine(Environment.SystemDirectory, "curl.exe");
                await RunAsync(job, curl, staging, cancellation, "--disable", "--fail", "--location", "--silent",
                    "--connect-timeout", "10", "--max-time", "65", "--retry", "1",
                    "--output", archive, ArchiveUrl).ConfigureAwait(false);
                using (SHA256 sha = SHA256.Create())
                using (FileStream input = File.OpenRead(archive))
                {
                    string actual = BitConverter.ToString(sha.ComputeHash(input)).Replace("-", "");
                    if (!String.Equals(actual, ArchiveHash, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("MPV package failed SHA-256 verification.");
                }

                cancellation.ThrowIfCancellationRequested();
                progress.Report("Extracting MPV into the portable runtime...");
                string tar = Path.Combine(Environment.SystemDirectory, "tar.exe");
                await RunAsync(job, tar, staging, cancellation, "-xf", archive, "-C", extracted).ConfigureAwait(false);
                if (!File.Exists(Path.Combine(extracted, "mpv.exe")))
                    throw new InvalidDataException("The MPV package did not contain mpv.exe.");

                cancellation.ThrowIfCancellationRequested();
                if (Directory.Exists(live)) Directory.Move(live, backup);
                try { Directory.Move(extracted, live); }
                catch
                {
                    if (Directory.Exists(backup)) Directory.Move(backup, live);
                    throw;
                }
            }
            finally
            {
                // Preserve the previous runtime in staging if rollback itself failed.
                if (Directory.Exists(live) || !Directory.Exists(backup))
                {
                    try { Directory.Delete(staging, true); }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                }
            }
        }

        private static async Task RunAsync(ProcessJob job, string executable, string directory,
            CancellationToken cancellation, params string[] arguments)
        {
            cancellation.ThrowIfCancellationRequested();
            using (Process child = job.Start(executable, directory, arguments))
            {
                while (!child.HasExited) await Task.Delay(100, cancellation).ConfigureAwait(false);
                if (child.ExitCode != 0)
                    throw new IOException(Path.GetFileName(executable) + " exited with code " + child.ExitCode + ".");
            }
        }
    }
}
