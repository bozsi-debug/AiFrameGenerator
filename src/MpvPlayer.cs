using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Pipes;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace AIVideoFrameGeneration
{
    internal sealed class MpvPlayer : IDisposable
    {
        private readonly Process process;
        private readonly NamedPipeClientStream pipe;
        private readonly SemaphoreSlim commands = new SemaphoreSlim(1);
        private readonly JavaScriptSerializer json = new JavaScriptSerializer();
        private StreamWriter writer;
        private StreamReader reader;
        private int request;

        public MpvPlayer(string root, IntPtr videoWindow, ProcessJob job)
        {
            string pipeName = "avfg-" + Guid.NewGuid().ToString("N");
            string data = Path.Combine(root, "data");
            string positions = Path.Combine(data, "positions");
            Directory.CreateDirectory(positions);
            string executable = RuntimeSetup.Executable(root);
            process = job.Start(executable, Path.GetDirectoryName(executable),
                "--no-config", "--no-terminal", "--no-load-scripts", "--no-ytdl",
                "--idle=yes", "--keep-open=no",
                "--no-osc", "--no-input-default-bindings", "--no-input-media-keys",
                "--no-input-vo-keyboard", "--vo=gpu-next", "--gpu-context=d3d11",
                "--hwdec=d3d11va", "--wid=" + unchecked((uint)videoWindow.ToInt64()),
                "--input-ipc-server=" + pipeName, "--save-position-on-quit=yes",
                "--resume-playback-check-mtime=yes", "--gpu-shader-cache-dir=" + Path.Combine(data, "shaders"),
                "--watch-later-directory=" + positions);
            pipe = new NamedPipeClientStream(".", pipeName, PipeDirection.InOut, PipeOptions.Asynchronous);
        }

        public bool HasExited { get { return process.HasExited; } }

        public async Task ConnectAsync()
        {
            await Task.Run(() => pipe.Connect(5000)).ConfigureAwait(false);
            var utf8 = new UTF8Encoding(false);
            reader = new StreamReader(pipe, utf8, false, 4096, true);
            writer = new StreamWriter(pipe, utf8, 4096, true) { NewLine = "\n" };
        }

        public async Task<object> CommandAsync(params object[] command)
        {
            await commands.WaitAsync().ConfigureAwait(false);
            try
            {
                int id = ++request;
                var message = new { command = command, request_id = id };
                await writer.WriteLineAsync(json.Serialize(message)).ConfigureAwait(false);
                await writer.FlushAsync().ConfigureAwait(false);
                using (var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(4)))
                using (timeout.Token.Register(() => pipe.Dispose()))
                {
                    while (true)
                    {
                        string line = await reader.ReadLineAsync().ConfigureAwait(false);
                        if (line == null) throw new EndOfStreamException("MPV IPC disconnected.");
                        var response = json.Deserialize<Dictionary<string, object>>(line);
                        object key;
                        if (!response.TryGetValue("request_id", out key) || !id.Equals(key)) continue;
                        string error = Convert.ToString(response["error"]);
                        if (error == "property unavailable") return null;
                        if (error != "success") throw new InvalidOperationException("MPV: " + error + ".");
                        object result;
                        response.TryGetValue("data", out result);
                        return result;
                    }
                }
            }
            finally { commands.Release(); }
        }

        public Task<object> ReadAsync(string property)
        {
            return CommandAsync("get_property", property);
        }

        public Task<object> SetAsync(string property, object value)
        {
            return CommandAsync("set_property", property, value);
        }

        public async Task QuitAsync()
        {
            if (HasExited) return;
            try { await CommandAsync("quit").ConfigureAwait(false); }
            catch (IOException) { }
            catch (InvalidOperationException) { }
            await Task.Run(() => process.WaitForExit(1500)).ConfigureAwait(false);
        }

        public void Dispose()
        {
            pipe.Dispose();
            if (!process.HasExited)
            {
                try { process.Kill(); }
                catch (InvalidOperationException) { }
            }
            process.Dispose();
        }
    }
}
