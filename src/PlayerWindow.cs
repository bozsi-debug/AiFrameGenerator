using System;
using System.Collections;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace AIVideoFrameGeneration
{
    internal sealed class PlayerWindow : Form
    {
        private static readonly Color Canvas = Color.FromArgb(17, 20, 22);
        private static readonly Color Surface = Color.FromArgb(25, 30, 32);
        private static readonly Color Border = Color.FromArgb(52, 61, 64);
        private static readonly Color Ink = Color.FromArgb(239, 244, 241);
        private static readonly Color Muted = Color.FromArgb(161, 174, 170);
        private static readonly Color Accent = Color.FromArgb(141, 222, 68);
        private readonly string root;
        private readonly ProcessJob job = new ProcessJob();
        private readonly GpuTelemetry gpu = new GpuTelemetry();
        private readonly CancellationTokenSource lifetime = new CancellationTokenSource();
        private readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 500 };
        private readonly Dictionary<string, Label> metrics = new Dictionary<string, Label>();
        private readonly Panel video = new Panel { Dock = DockStyle.Fill, BackColor = Color.Black };
        private readonly Panel top = new Panel { Dock = DockStyle.Top, Height = 68, BackColor = Canvas };
        private readonly Panel bottom = new Panel { Dock = DockStyle.Bottom, Height = 105, BackColor = Canvas };
        private readonly Panel sidebar = new Panel { Dock = DockStyle.Right, Width = 252, BackColor = Surface };
        private readonly Label empty = MakeLabel("Open a local video to begin", Muted, 13);
        private readonly Label status = MakeLabel("", Muted, 9);
        private readonly Label position = MakeLabel("0:00 / 0:00", Ink, 10);
        private readonly TrackBar seek = new TrackBar { Dock = DockStyle.Fill, Maximum = 1000, TickStyle = TickStyle.None };
        private readonly Button open = MakeButton("Open video", true, 104);
        private readonly Button setup = MakeButton("Setup / Repair", false, 119);
        private readonly Button pause = MakeButton("Pause", false, 74);
        private readonly Button stop = MakeButton("Stop", false, 63);
        private readonly Button fullscreen = MakeButton("Fullscreen", false, 115);
        private readonly ComboBox audio = MakeSelector("Audio track", 140);
        private readonly ComboBox subtitles = MakeSelector("Subtitle track", 140);
        private readonly ComboBox fit = MakeSelector("Screen fit", 124);
        private MpvPlayer player;
        private Rectangle windowBounds;
        private FormWindowState windowState;
        private DateTime showTransportUntil;
        private bool full, busy, polling, changingTracks, closing, allowClose;
        private bool playing;
        private double duration;

        public PlayerWindow(string root, string initialPath)
        {
            this.root = root;
            Text = "AI Video Frame Generation";
            BackColor = Canvas;
            ForeColor = Ink;
            Font = new Font(Program.Typeface, 11);
            AutoScaleMode = AutoScaleMode.Dpi;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(1240, 730);
            MinimumSize = new Size(990, 550);
            KeyPreview = true;
            SetStyle(ControlStyles.OptimizedDoubleBuffer, true);

            Controls.Add(video);
            Controls.Add(sidebar);
            Controls.Add(bottom);
            Controls.Add(top);
            BuildHeader();
            BuildSidebar();
            BuildTransport();
            empty.Dock = DockStyle.Fill;
            empty.TextAlign = ContentAlignment.MiddleCenter;
            video.Controls.Add(empty);
            status.Text = File.Exists(RuntimeSetup.Executable(root)) ? "Ready" : "Run Setup / Repair to install MPV.";
            SetPlayback(false);

            open.Click += async (sender, args) => await ChooseFileAsync();
            setup.Click += async (sender, args) => await InstallAsync();
            pause.Click += async (sender, args) => await TogglePauseAsync();
            stop.Click += async (sender, args) => await StopAsync();
            fullscreen.Click += (sender, args) => ToggleFullscreen();
            audio.SelectedIndexChanged += async (sender, args) => await SelectTrackAsync(audio, "aid");
            subtitles.SelectedIndexChanged += async (sender, args) => await SelectTrackAsync(subtitles, "sid");
            fit.SelectedIndexChanged += async (sender, args) => await ApplyFitAsync();
            seek.MouseUp += async (sender, args) => await SeekAsync();
            seek.KeyUp += async (sender, args) => await SeekAsync();
            timer.Tick += async (sender, args) => await RefreshAsync();
            FormClosing += ClosePlayer;
            Shown += async (sender, args) =>
            {
                timer.Start();
                await RefreshAsync();
                if (initialPath != null) await OpenAsync(initialPath);
            };
        }

        private void BuildHeader()
        {
            var layout = new TableLayoutPanel
            {
                Dock = DockStyle.Fill, Padding = new Padding(20, 12, 16, 10),
                ColumnCount = 3, RowCount = 1
            };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 115));
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 126));
            var title = MakeLabel(Text, Ink, 19);
            title.Font = new Font(Program.Typeface, 21, FontStyle.Bold);
            title.Dock = DockStyle.Fill;
            title.TextAlign = ContentAlignment.MiddleLeft;
            layout.Controls.Add(title, 0, 0);
            layout.Controls.Add(open, 1, 0);
            layout.Controls.Add(setup, 2, 0);
            top.Controls.Add(layout);
        }

        private void BuildSidebar()
        {
            var layout = new TableLayoutPanel
            {
                Dock = DockStyle.Fill, Padding = new Padding(17, 14, 17, 10),
                ColumnCount = 1, AutoScroll = true
            };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            var title = MakeLabel("Playback monitor", Ink, 13);
            title.Font = new Font(Program.Typeface, 14, FontStyle.Bold);
            title.Height = 36;
            layout.Controls.Add(title);
            foreach (string name in new[] {
                "Source FPS", "Filter output FPS", "Frame interval", "Dropped frames", "A/V sync",
                "Video resolution", "Display resolution", "Active backend", "GPU usage",
                "GPU temperature", "VRAM usage"
            })
            {
                Label heading = MakeLabel(name, Muted, 9);
                heading.Height = 17;
                heading.Dock = DockStyle.Top;
                layout.Controls.Add(heading);
                Label value = MakeLabel("—", Ink, 10);
                value.Dock = DockStyle.Top;
                value.Height = 26;
                layout.Controls.Add(value);
                metrics.Add(name, value);
            }
            sidebar.Controls.Add(layout);
        }

        private void BuildTransport()
        {
            var layout = new TableLayoutPanel
            {
                Dock = DockStyle.Fill, Padding = new Padding(15, 3, 15, 5),
                ColumnCount = 2, RowCount = 3
            };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 134));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 29));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 40));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            seek.AccessibleName = "Playback position";
            seek.Margin = new Padding(0);
            layout.Controls.Add(seek, 0, 0);
            position.Dock = DockStyle.Fill;
            position.TextAlign = ContentAlignment.MiddleRight;
            layout.Controls.Add(position, 1, 0);
            var actions = new FlowLayoutPanel { Dock = DockStyle.Fill, Margin = new Padding(0), WrapContents = false };
            actions.Controls.AddRange(new Control[] { pause, stop, fullscreen, audio, subtitles, fit });
            fit.Items.AddRange(new object[] { "Fit to screen", "Fill / crop" });
            fit.SelectedIndex = 0;
            layout.Controls.Add(actions, 0, 1);
            layout.SetColumnSpan(actions, 2);
            status.Dock = DockStyle.Fill;
            status.TextAlign = ContentAlignment.MiddleLeft;
            status.AutoEllipsis = true;
            layout.Controls.Add(status, 0, 2);
            layout.SetColumnSpan(status, 2);
            bottom.Controls.Add(layout);
        }

        private static Label MakeLabel(string text, Color color, float size)
        {
            return new Label { Text = text, AutoSize = false, ForeColor = color, Font = new Font(Program.Typeface, size + 1) };
        }

        private static Button MakeButton(string text, bool primary, int width)
        {
            var button = new Button
            {
                Text = text, Width = width, Height = 33, FlatStyle = FlatStyle.Flat,
                BackColor = primary ? Accent : Surface, ForeColor = primary ? Canvas : Ink,
                Margin = new Padding(2, 3, 5, 2), UseVisualStyleBackColor = false
            };
            button.FlatAppearance.BorderColor = primary ? Accent : Border;
            return button;
        }

        private static ComboBox MakeSelector(string name, int width)
        {
            return new ComboBox
            {
                AccessibleName = name, Width = width, DropDownStyle = ComboBoxStyle.DropDownList,
                BackColor = Surface, ForeColor = Ink, FlatStyle = FlatStyle.Flat, Margin = new Padding(8, 7, 5, 2)
            };
        }

        private async Task ChooseFileAsync()
        {
            using (var dialog = new OpenFileDialog())
            {
                dialog.Title = "Open local video";
                dialog.Filter = "Video files|*.mkv;*.mp4;*.webm;*.mov;*.avi;*.m4v;*.ts;*.mpg;*.wmv|All files|*.*";
                dialog.CheckFileExists = true;
                if (dialog.ShowDialog(this) == DialogResult.OK) await OpenAsync(dialog.FileName);
            }
        }

        private void SetBusy(bool value)
        {
            busy = value;
            open.Enabled = setup.Enabled = !value;
            SetPlayback(playing);
        }

        private async Task InstallAsync()
        {
            if (busy || closing) return;
            SetBusy(true);
            try
            {
                await ReleasePlayerAsync();
                await RuntimeSetup.InstallAsync(root, job, new Progress<string>(message =>
                {
                    if (!closing) status.Text = message;
                }), lifetime.Token);
                if (!closing) status.Text = "MPV is ready.";
            }
            catch (Exception error) { if (!closing) status.Text = "Setup failed. " + error.Message; }
            finally { if (!closing) SetBusy(false); }
        }

        private async Task OpenAsync(string path)
        {
            if (busy || closing) return;
            if (!File.Exists(path)) { status.Text = "The selected file could not be found."; return; }
            path = Path.GetFullPath(path);
            if (!File.Exists(RuntimeSetup.Executable(root)))
            {
                status.Text = "Run Setup / Repair to install MPV.";
                return;
            }

            SetBusy(true);
            string name = Path.GetFileName(path);
            status.Text = "Opening " + name;
            try
            {
                if (player == null || player.HasExited)
                {
                    if (player != null) player.Dispose();
                    player = new MpvPlayer(root, video.Handle, job);
                    await player.ConnectAsync();
                }
                SetPlayback(false);
                await player.SetAsync("pause", false);
                await player.CommandAsync("loadfile", path, "replace");
                await player.SetAsync("panscan", fit.SelectedIndex == 1 ? 1 : 0);
                for (int attempt = 0; attempt < 50 && !closing; attempt++)
                {
                    if (String.Equals(Convert.ToString(await player.ReadAsync("path")), path, StringComparison.OrdinalIgnoreCase)
                        && await player.ReadAsync("time-pos") != null)
                    {
                        await RefreshTracksAsync();
                        status.Text = name;
                        SetPlayback(true);
                        return;
                    }
                    await Task.Delay(100);
                }
                if (!closing) status.Text = "MPV could not start playing " + name;
            }
            catch (Exception error)
            {
                if (!closing)
                {
                    status.Text = "Playback failed. " + error.Message;
                    DiscardPlayer();
                }
            }
            finally { if (!closing) SetBusy(false); }
        }

        private async Task RefreshTracksAsync()
        {
            var tracks = await player.ReadAsync("track-list") as IEnumerable;
            changingTracks = true;
            try
            {
                audio.Items.Clear();
                subtitles.Items.Clear();
                audio.Items.Add(new Track("no", "Audio off"));
                subtitles.Items.Add(new Track("no", "Subtitles off"));
                audio.SelectedIndex = subtitles.SelectedIndex = 0;
                if (tracks == null) return;
                foreach (Dictionary<string, object> track in tracks)
                {
                    string type = Convert.ToString(track["type"]);
                    ComboBox selector = type == "audio" ? audio : subtitles;
                    if (type != "audio" && type != "sub") continue;
                    int id = Convert.ToInt32(track["id"]);
                    string detail = "";
                    object value;
                    if (track.TryGetValue("title", out value)) detail = Convert.ToString(value);
                    if (String.IsNullOrWhiteSpace(detail) && track.TryGetValue("lang", out value))
                        detail = Convert.ToString(value);
                    string label = (type == "audio" ? "Audio " : "Subtitle ") + id;
                    if (!String.IsNullOrWhiteSpace(detail)) label += " · " + detail;
                    int index = selector.Items.Add(new Track(id, label));
                    if (track.TryGetValue("selected", out value) && Convert.ToBoolean(value))
                        selector.SelectedIndex = index;
                }
            }
            finally { changingTracks = false; }
        }

        private async Task SelectTrackAsync(ComboBox selector, string property)
        {
            var track = selector.SelectedItem as Track;
            if (!changingTracks && track != null)
                await ControlAsync(() => player.SetAsync(property, track.Id));
        }

        private Task ApplyFitAsync()
        {
            return ControlAsync(() => player.SetAsync("panscan", fit.SelectedIndex == 1 ? 1 : 0));
        }

        private Task TogglePauseAsync()
        {
            return ControlAsync(() => player.CommandAsync("cycle", "pause"));
        }

        private Task SeekAsync()
        {
            return duration > 0
                ? ControlAsync(() => player.CommandAsync("seek", seek.Value * 100.0 / seek.Maximum, "absolute-percent+exact"))
                : Task.FromResult<object>(null);
        }

        private async Task StopAsync()
        {
            await ControlAsync(async () =>
            {
                await player.CommandAsync("write-watch-later-config");
                await player.CommandAsync("stop");
                SetPlayback(false);
                status.Text = "Ready";
                return null;
            });
        }

        private async Task ControlAsync(Func<Task<object>> send)
        {
            if (!playing || busy || closing || player == null) return;
            try { await send(); }
            catch (Exception error) { if (!closing) status.Text = error.Message; }
        }

        private async Task RefreshAsync()
        {
            if (polling || closing) return;
            polling = true;
            try
            {
                UpdateFullscreenTransport();
                gpu.Refresh();
                metrics["GPU usage"].Text = gpu.Usage;
                metrics["GPU temperature"].Text = gpu.Temperature;
                metrics["VRAM usage"].Text = gpu.Memory;
                Size screen = Screen.FromControl(this).Bounds.Size;
                metrics["Display resolution"].Text = Resolution(screen.Width, screen.Height);
                MpvPlayer active = player;
                if (!playing || busy || active == null) return;
                if (active.HasExited || Convert.ToBoolean(await active.ReadAsync("idle-active")))
                {
                    status.Text = active.HasExited ? "MPV stopped." : "Playback ended.";
                    SetPlayback(false);
                    return;
                }

                double time = Number(await active.ReadAsync("time-pos"));
                double length = Number(await active.ReadAsync("duration"));
                bool paused = Convert.ToBoolean(await active.ReadAsync("pause"));
                double inputFps = Number(await active.ReadAsync("container-fps"));
                double outputFps = Number(await active.ReadAsync("estimated-vf-fps"));
                object drops = await active.ReadAsync("frame-drop-count");
                object decoderDrops = await active.ReadAsync("decoder-frame-drop-count");
                object sync = await active.ReadAsync("avsync");
                int width = (int)Number(await active.ReadAsync("width"));
                int height = (int)Number(await active.ReadAsync("height"));
                string decoder = Convert.ToString(await active.ReadAsync("hwdec-current"));
                bool configured = Convert.ToBoolean(await active.ReadAsync("vo-configured"));
                if (!playing || busy || closing || player != active) return;

                duration = length;
                position.Text = FormatTime(time) + " / " + FormatTime(duration);
                if (MouseButtons == MouseButtons.None && duration > 0)
                    seek.Value = (int)Math.Max(0, Math.Min(seek.Maximum, time / duration * seek.Maximum));
                seek.Enabled = duration > 0;
                pause.Text = paused ? "Play" : "Pause";
                metrics["Source FPS"].Text = inputFps > 0 ? inputFps.ToString("0.##") : "—";
                metrics["Filter output FPS"].Text = outputFps > 0 ? outputFps.ToString("0.##") : "—";
                metrics["Frame interval"].Text = outputFps > 0 ? (1000 / outputFps).ToString("0.00") + " ms" : "—";
                metrics["Dropped frames"].Text = drops != null ? (Number(drops) + Number(decoderDrops)).ToString("0") : "—";
                metrics["A/V sync"].Text = sync != null ? (Number(sync) * 1000).ToString("+0;-0;0") + " ms" : "—";
                metrics["Video resolution"].Text = width > 0 && height > 0 ? Resolution(width, height) : "—";
                metrics["Active backend"].Text = configured
                    ? (decoder == "d3d11va" ? "D3D11 · D3D11VA decode" : "D3D11 · software decode")
                    : "—";
            }
            catch (Exception error)
            {
                if (!closing && !busy)
                {
                    status.Text = "Playback monitoring failed. " + error.Message;
                    DiscardPlayer();
                }
            }
            finally { polling = false; }
        }

        private static double Number(object value) { return Convert.ToDouble(value); }
        private static string Resolution(int width, int height) { return width + " × " + height; }
        private static string FormatTime(double value)
        {
            TimeSpan time = TimeSpan.FromSeconds(Math.Max(0, value));
            return time.TotalHours >= 1
                ? (int)time.TotalHours + ":" + time.Minutes.ToString("00") + ":" + time.Seconds.ToString("00")
                : time.Minutes + ":" + time.Seconds.ToString("00");
        }

        private void SetPlayback(bool value)
        {
            playing = value;
            seek.Enabled = pause.Enabled = stop.Enabled = audio.Enabled = subtitles.Enabled = value && !busy;
            empty.Visible = !value;
            if (value) return;
            duration = 0;
            seek.Value = 0;
            position.Text = "0:00 / 0:00";
            pause.Text = "Pause";
            foreach (var metric in metrics)
                if (metric.Key != "Display resolution" && metric.Key != "VRAM usage" &&
                    !metric.Key.StartsWith("GPU", StringComparison.Ordinal))
                    metric.Value.Text = "—";
        }

        protected override bool ProcessCmdKey(ref Message message, Keys keys)
        {
            if (keys == Keys.F11 || (keys == Keys.Escape && full))
            {
                ToggleFullscreen();
                return true;
            }
            return base.ProcessCmdKey(ref message, keys);
        }

        private void ToggleFullscreen()
        {
            if (!full)
            {
                windowBounds = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
                windowState = WindowState;
                Rectangle screen = Screen.FromControl(this).Bounds;
                WindowState = FormWindowState.Normal;
                FormBorderStyle = FormBorderStyle.None;
                Bounds = screen;
                top.Hide();
                sidebar.Hide();
                bottom.Dock = DockStyle.None;
                bottom.Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom;
                bottom.SetBounds(0, ClientSize.Height - bottom.Height, ClientSize.Width, bottom.Height);
                bottom.BringToFront();
                showTransportUntil = DateTime.UtcNow.AddSeconds(3);
            }
            else
            {
                Controls.SetChildIndex(bottom, 2);
                bottom.Dock = DockStyle.Bottom;
                bottom.Show();
                FormBorderStyle = FormBorderStyle.Sizable;
                Bounds = windowBounds;
                WindowState = windowState;
                top.Show();
                sidebar.Show();
            }
            full = !full;
            fullscreen.Text = full ? "Exit fullscreen" : "Fullscreen";
        }

        private void UpdateFullscreenTransport()
        {
            if (!full) return;
            Rectangle transport = RectangleToScreen(bottom.Bounds);
            bottom.Visible = !playing || DateTime.UtcNow < showTransportUntil ||
                transport.Contains(Cursor.Position) || audio.DroppedDown || subtitles.DroppedDown || fit.DroppedDown;
        }

        private async Task ReleasePlayerAsync()
        {
            MpvPlayer active = player;
            player = null;
            SetPlayback(false);
            if (active == null) return;
            try { await active.QuitAsync(); }
            finally { active.Dispose(); }
        }

        private void DiscardPlayer()
        {
            MpvPlayer active = player;
            player = null;
            SetPlayback(false);
            if (active != null) active.Dispose();
        }

        private async void ClosePlayer(object sender, FormClosingEventArgs args)
        {
            if (allowClose) return;
            args.Cancel = true;
            if (closing) return;
            closing = true;
            timer.Stop();
            lifetime.Cancel();
            status.Text = "Closing playback...";
            try
            {
                if (!busy && player != null)
                {
                    Task quit = player.QuitAsync();
                    if (await Task.WhenAny(quit, Task.Delay(2300)) == quit) await quit;
                }
            }
            catch (Exception) { }
            finally
            {
                job.Dispose();
                if (player != null) player.Dispose();
                gpu.Dispose();
                timer.Dispose();
                lifetime.Dispose();
                allowClose = true;
                BeginInvoke(new Action(Close));
            }
        }

        private sealed class Track
        {
            public readonly object Id;
            private readonly string title;
            public Track(object id, string title) { Id = id; this.title = title; }
            public override string ToString() { return title; }
        }
    }
}
