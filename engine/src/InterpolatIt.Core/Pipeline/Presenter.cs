using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Native;
using InterpolatIt.Core.Presentation;
using InterpolatIt.Timing;
using Vortice.DXGI;

namespace InterpolatIt.Core.Pipeline;

/// <summary>
/// The presentation loop: one decision per display refresh.
/// <para>
/// It wakes on the compositor clock (DWM's tick at the display's vblank), keeps the overlay glued to the target
/// window, and at a fixed phase inside the refresh interval presents the frame that is due.
/// </para>
/// <para>
/// Refresh numbering used throughout the engine ("glass" convention): a frame belongs to the refresh at which
/// it is on the display. Capture timestamps are already in that convention (Windows.Graphics.Capture stamps a
/// frame with the vblank at which it reaches the glass, and hands it over about one refresh earlier), and so
/// are DXGI frame statistics for our own presents.
/// </para>
/// <para>
/// Measured on Windows 11 26300 (frame statistics and the screen probe agree): a frame presented in the middle
/// of interval r is shown at refresh r + 2. The sync interval decides how reliably:
/// with 0 the frame is available to the compositor at once, and the compositor's own latch moment moves around
/// the tick by a millisecond or more (further under GPU load), so 0.5-7 % of the frames landed one refresh
/// early at phase 0.5, 6 % early at phase 0.15 and 9 % late at phase 0.9. With 1 the present takes effect at
/// the next vblank whatever the compositor does: 729 of 730 frames on plan, at the same lag. Hence sync
/// interval 1, presented mid-interval (very late presents, phase 0.85, missed the vblank 2 % of the time).
/// </para>
/// </summary>
internal sealed class Presenter
{
    /// <summary>
    /// Earliest point in a refresh interval at which a waiting frame is presented. Measured with sync interval 1:
    /// presents at phase 0.1 landed on the planned refresh 1107 times out of 1107 (0.25: 1122 of 1124, 0.5: 1106
    /// of 1111, under the same load) - the earlier the copy is submitted, the less a busy GPU can delay it.
    /// </summary>
    private const double EarliestPhase = 0.1;

    private readonly SessionContext _ctx;
    private readonly ShownFrames _shownFrames = new();
    private readonly List<double> _shownTimes = new(512);
    private readonly sbyte[] _lagWindow = new sbyte[40];
    private int _lagWindowNext, _lagWindowCount;

    public Presenter(SessionContext ctx) => _ctx = ctx;

    public void Run()
    {
        var ctx = _ctx;
        Thread.CurrentThread.Priority = ThreadPriority.Highest;
        uint taskIndex = 0;
        nint mmcss = Avrt.AvSetMmThreadCharacteristicsW("Games", ref taskIndex);
        using var timer = new HighResolutionTimer();
        WindowSwapChain? chain = null;
        CropPresenter? crop = null;
        FsrSharpener? sharpener = null;
        GpuTimer? fsrTimer = null;
        HdrOutput? hdrOutput = null;
        // The FSR shaders take a moment to compile: off this thread, so that switching sharpening on never
        // holds up a present. Until they are ready the picture is shown unsharpened.
        Task fsrShaders = Task.Run(FsrSharpener.Compile);
        try
        {
            if (ctx.Options.AspectCrop != AspectCropMode.Off || ctx.Options.RemoveBlackBars)
            {
                try
                {
                    crop = new CropPresenter(ctx.Gpu, ctx.Options.AspectCrop, ctx.Options.RemoveBlackBars, ctx.Options.FsrZoom);
                    ctx.Stats.CropStatus = crop.Status;
                }
                catch (Exception e) when (e is InvalidOperationException or SharpGen.Runtime.SharpGenException)
                {
                    ctx.Stats.CropStatus = "Crop unavailable: " + e.Message;
                }
            }
            double period = ctx.Clock.Period;
            bool measuredRefresh = ctx.Clock.HasMeasuredPeriod;
            long refresh = 0;
            double lastTick = double.NaN, lastPresent = double.NegativeInfinity;
            int presentsWhileCloaked = 0, timeouts = 0;
            RECT bounds = ctx.Overlay.Bounds;
            double nextLogFlush = Qpc.Now + 0.5, nextOverlayCheck = 0;

            while (!ctx.Stop.IsCancellationRequested)
            {
                if (!DisplayClock.WaitForTick(100))
                {
                    // Display off, session locked or remote session: nothing can be shown. Do not spin.
                    if (++timeouts > 5)
                    {
                        ctx.Overlay.SetCloaked(true);
                        if (crop is not null)
                        {
                            crop.Reset("Crop waiting for presentation");
                            ctx.Stats.CropStatus = crop.Status;
                        }
                        Thread.Sleep(50);
                    }
                    continue;
                }
                timeouts = 0;
                double tick = Qpc.Now;
                long steps = !measuredRefresh || double.IsNaN(lastTick)
                    ? 1 : Math.Max(1, (long)Math.Round((tick - lastTick) / period));
                refresh += steps;
                lastTick = tick;
                int lag;
                lock (ctx.Timing)
                {
                    ctx.Clock.Update(refresh, tick);
                    period = ctx.Clock.Period;
                    measuredRefresh = ctx.Clock.HasMeasuredPeriod;
                    lag = ctx.Scheduler.Lag;
                }
                if (measuredRefresh) ctx.Stats.RefreshHz = 1.0 / period;
                ctx.Stats.Lag = lag;

                // ---- the target window ------------------------------------------------------------------
                TargetState target = ctx.Tracker.Poll(checkFullscreen: true);
                if (!target.Exists)
                {
                    ctx.RequestStop("the target window was closed");
                    break;
                }
                bool coverable = target.Coverable && ctx.Enabled;
                if (coverable && (target.Bounds.Width != ctx.ContentWidth || target.Bounds.Height != ctx.ContentHeight))
                    coverable = false;      // the capture has not caught up with a resize yet
                if (!coverable)
                {
                    if (!ctx.Overlay.IsCloaked) ctx.Overlay.SetCloaked(true);
                    presentsWhileCloaked = 0;
                    ctx.Queue.Clear();
                    if (crop is not null)
                    {
                        crop.Reset("Crop waiting for presentation");
                        ctx.Stats.CropStatus = crop.Status;
                    }
                    Log(tick, refresh, "cloak", lag, 0, null, 0, 0, chain, period);
                    continue;
                }
                if (!Same(target.Bounds, bounds) || chain is null)
                {
                    bool resized = chain is null || target.Bounds.Width != bounds.Width || target.Bounds.Height != bounds.Height;
                    bounds = target.Bounds;
                    ctx.Overlay.SetBounds(bounds);
                    ctx.Overlay.SetRoundedCorners(!target.FillsMonitor);
                    if (resized)
                    {
                        ctx.Overlay.SetCloaked(true);
                        presentsWhileCloaked = 0;
                        if (chain is null) chain = new WindowSwapChain(ctx.Gpu, ctx.Overlay.Handle, bounds.Width, bounds.Height);
                        else chain.Resize(bounds.Width, bounds.Height);
                        ctx.Queue.Clear();
                    }
                }
                if (chain is null) continue;
                // One refresh after the first present the new picture is the window's content: safe to show.
                if (ctx.Overlay.IsCloaked && presentsWhileCloaked >= 1)
                {
                    ctx.Overlay.SetCloaked(false);
                    ctx.Stats.State = ctx.Options.Passthrough ? EngineState.Bypass : EngineState.Interpolating;
                }

                // ---- present the frame that is due ---------------------------------------------------------
                // As early as possible, as late as necessary. A present made anywhere in this interval is shown
                // at refresh + lag, so a frame that is already waiting goes out at once: its copy then has
                // nearly the whole interval to get through a busy GPU, and it is on its way before this
                // interval's capture arrives and starts an inference. A frame that is still being generated is
                // waited for until the phase the scheduler's deadlines are based on; only then does an overdue
                // frame get the slot.
                double latest = tick + ctx.Phase * period;
                timer.WaitUntil(Math.Min(latest, tick + EarliestPhase * period));
                long due = refresh + lag;
                bool had;
                QueuedFrame frame;
                int stale;
                while (!(had = ctx.Queue.TryTakeDue(due, onTimeOnly: true, out frame, out stale)))
                {
                    if (Qpc.Now >= latest)
                    {
                        had = ctx.Queue.TryTakeDue(due, onTimeOnly: false, out frame, out stale);
                        break;
                    }
                    timer.WaitUntil(latest, ctx.Queue.ArrivedHandle);
                }
                if (stale > 0) ctx.Stats.CountStale(stale);
                // The pipeline may free a queued frame (a resize, or the end of the session) while it is used here:
                // it stays pinned until the present and the recording are done. One that is freed already is skipped.
                if (had && !frame.Frame.TryPin()) had = false;
                using var pinned = new GpuFrame.Pinned(had ? frame.Frame : null);
                if (had && frame.Frame.Width == chain.Width && frame.Frame.Height == chain.Height
                    && (frame.Frame.Hdr == chain.Hdr || ChangeFormat(chain, frame.Frame.Hdr)))
                {
                    uint presentId;
                    bool recorded = ctx.Recorder is not null && !ctx.Overlay.IsCloaked;
                    var picture = frame.Frame.Texture;          // what the recording gets
                    using (ctx.Gpu.UseContext())
                    {
                        float amount = ctx.Sharpening;
                        if (amount > 0 && sharpener is null && fsrShaders.IsCompleted)
                            sharpener = CreateSharpener(fsrShaders);
                        else if (amount <= 0 && sharpener is not null)
                        {
                            sharpener.Dispose();        // gives back its picture-sized texture
                            sharpener = null;
                        }
                        bool sharpen = amount > 0 && sharpener is not null;
                        bool timed = sharpen || crop is { Fsr: true };
                        if (timed) (fsrTimer ??= new GpuTimer(ctx.Gpu)).Begin();
                        if (frame.Frame.Hdr)
                        {
                            // The crop and the sharpening work on the encoded picture, as they do in SDR; the last step
                            // turns it into light for the 16-bit back buffer.
                            hdrOutput ??= new HdrOutput(ctx.Gpu);
                            var view = frame.Frame.View;
                            if (crop is not null && crop.Draw(hdrOutput.Between(0, chain.Width, chain.Height).Target, frame.Frame, target.IsFullscreen, tick))
                                view = hdrOutput.Between(0, chain.Width, chain.Height).View;
                            if (sharpen)
                            {
                                var sharpened = hdrOutput.Between(1, chain.Width, chain.Height);
                                sharpener!.Draw(view, chain.Width, chain.Height, sharpened.Target, amount);
                                view = sharpened.View;
                            }
                            hdrOutput.Present(view, chain.Width, chain.Height, chain.BackBufferTarget);
                            if (recorded) picture = hdrOutput.ToSdr(frame.Frame, ctx.Stats.SdrWhiteNits).Texture;
                        }
                        else if (sharpen)
                        {
                            var scratch = sharpener!.Scratch(chain.Width, chain.Height);
                            bool cropped = crop is not null && crop.Draw(scratch.Target, frame.Frame, target.IsFullscreen, tick);
                            sharpener.Draw(cropped ? scratch.View : frame.Frame.View, chain.Width, chain.Height, chain.BackBufferTarget, amount);
                        }
                        else if (crop is null || !crop.Draw(chain.BackBufferTarget, frame.Frame, target.IsFullscreen, tick))
                            ctx.Gpu.Context.CopyResource(chain.BackBuffer, frame.Frame.Texture);
                        if (timed) fsrTimer!.End();
                        else fsrTimer?.Reset();
                        ctx.Stats.Sharpening = sharpen ? amount : 0;
                        ctx.Stats.FsrZoomed = crop is { Fsr: true, Zoomed: true };
                        ctx.Stats.FsrMs = sharpen || ctx.Stats.FsrZoomed ? fsrTimer?.Milliseconds ?? 0 : 0;
                        ctx.DrawHud?.Invoke(chain, target.IsFullscreen);
                        chain.Present(ctx.SyncInterval);
                        presentId = chain.LastPresentCount;
                        if (crop is not null && target.IsFullscreen)
                            crop.Sample(frame.Frame, frame.Refresh, tick);      // also generated frames: real ones can be rare
                    }
                    if (crop is not null && !ctx.Overlay.IsCloaked) ctx.Stats.CropStatus = crop.Status;
                    // The recording takes the frame itself (without the fps readout), stamped with the refresh
                    // it is shown on. While the overlay is still cloaked the window's own frames are what is on
                    // screen, and the pipeline records those. (Outside the context scope: the recorder has a lock
                    // of its own, which Media Foundation's callbacks take too.)
                    if (recorded)
                        ctx.Recorder?.AddFrame(picture, frame.Frame.Width, frame.Frame.Height, tick + lag * period);
                    double now = Qpc.Now;
                    ctx.Stats.Presented.Mark(now);
                    lastPresent = now;
                    int late = (int)(due - frame.Refresh);
                    if (late > 0) ctx.Stats.CountLate();
                    if (ctx.Overlay.IsCloaked) presentsWhileCloaked++;
                    _shownFrames.Presented(presentId, due, !ctx.Overlay.IsCloaked);
                    Log(tick, refresh, "present", lag, late, frame, ctx.Queue.Count, presentId, chain, period);
                }
                else
                {
                    // Nothing due. If the source has gone quiet, step aside: the real window then shows with no
                    // delay at all, which is what the user wants while a video is paused or a page sits still.
                    // Not too eagerly, though: stepping aside and coming back each make the picture jump by the
                    // playback delay, and a stream that hiccups for a tenth of a second (measured on a game
                    // streamed over the network: several times a minute) should just stand still for that long.
                    // Until then the last frame stays up - the newest real one, see the pipeline's flush.
                    double idle = Math.Max(6 * ctx.SourcePeriod, 0.5);
                    if (!ctx.Overlay.IsCloaked && tick - lastPresent > idle)
                    {
                        ctx.Overlay.SetCloaked(true);
                        presentsWhileCloaked = 0;
                        ctx.Stats.State = EngineState.Waiting;
                        if (crop is not null)
                        {
                            crop.Reset("Crop waiting for presentation");
                            ctx.Stats.CropStatus = crop.Status;
                        }
                    }
                    Log(tick, refresh, had ? "size" : "none", lag, 0, null, ctx.Queue.Count, 0, chain, period);
                }

                // Ten times a second: is the overlay really where it should be? (Measured: in two of twelve test
                // runs it had ended up underneath its target - an owned window is not kept above an owner from
                // another process as reliably as the documentation suggests - and nothing but this check noticed.)
                if (tick >= nextOverlayCheck)
                {
                    nextOverlayCheck = tick + 0.1;
                    DisplayClock.Follow(ctx.Options.TargetWindow);     // Windows 10: the vblank of the window's display
                    if (ctx.Overlay.Verify() is string problem)
                    {
                        ctx.Stats.CountOverlayRepair(problem);
                        if (ctx.Options.TraceEvents) Console.Error.WriteLine($"overlay: {problem}; corrected");
                    }
                }

                if (tick >= nextLogFlush)
                {
                    nextLogFlush = tick + 0.5;
                    lock (ctx.Timing) ctx.Scheduler.Control(tick);
                }
            }
        }
        catch (Exception e)
        {
            ctx.RequestStop($"presenter failed: {e.GetType().Name}: {e.Message}", failed: true);
        }
        finally
        {
            ctx.Overlay.SetCloaked(true);
            if (crop is not null) ctx.Stats.CropStatus = null;
            ctx.Stats.Sharpening = 0;
            ctx.Stats.FsrZoomed = false;
            ctx.Stats.FsrMs = 0;
            sharpener?.Dispose();
            fsrTimer?.Dispose();
            hdrOutput?.Dispose();
            crop?.Dispose();
            chain?.Dispose();
            if (mmcss != 0) Avrt.AvRevertMmThreadCharacteristics(mmcss);
        }
    }

    /// <summary>The first frame of HDR video, or the first one after it: the overlay changes over. When it cannot, the
    /// reason goes to the pipeline, which then goes on with 8-bit frames.</summary>
    private bool ChangeFormat(WindowSwapChain chain, bool hdr)
    {
        if (hdr && _ctx.HdrProblem is not null) return false;
        string? problem = chain.SetHdr(hdr);
        if (_ctx.Options.TraceEvents) Console.Error.WriteLine($"overlay: {(hdr ? "16-bit scRGB" : "8-bit")}{(problem is null ? "" : ": " + problem)}");
        if (problem is not null && hdr) _ctx.HdrProblem = problem;
        return problem is null;
    }

    private static bool Same(RECT a, RECT b) => a.Left == b.Left && a.Top == b.Top && a.Right == b.Right && a.Bottom == b.Bottom;

    /// <summary>The sharpener, or null with the reason in the stats when its shaders did not compile or the
    /// card refused them (then it is not tried again in this session).</summary>
    private FsrSharpener? CreateSharpener(Task shaders)
    {
        if (_ctx.Stats.FsrProblem is not null) return null;
        try
        {
            shaders.GetAwaiter().GetResult();
            return new FsrSharpener(_ctx.Gpu);
        }
        catch (Exception e) when (e is InvalidOperationException or SharpGen.Runtime.SharpGenException)
        {
            _ctx.Stats.FsrProblem = e.Message;
            return null;
        }
    }

    /// <summary>
    /// Writes the pacing row and uses DXGI frame statistics to count what was shown and to check on which refresh our
    /// presents really became visible, i.e. whether the assumed lag is right.
    /// </summary>
    private void Log(double tick, long refresh, string action, int lag, int late, QueuedFrame? frame, int queue,
        uint presentId, WindowSwapChain? chain, double period)
    {
        var ctx = _ctx;
        FrameStatistics s = default;
        bool hasStats = chain is not null && chain.TryGetFrameStatistics(out s);
        double syncTime = hasStats ? Qpc.FromTicks(s.SyncQPCTime) : 0;

        if (hasStats && _shownFrames.IsNew(s.PresentCount) && s.SyncQPCTime != 0)
        {
            double shownAt = syncTime + ((long)s.PresentRefreshCount - s.SyncRefreshCount) * period;
            _shownTimes.Clear();
            long? newest = _shownFrames.Read(s.PresentCount, s.PresentRefreshCount, shownAt, period, _shownTimes);
            foreach (double at in _shownTimes) ctx.Stats.Displayed.Mark(at);
            ctx.Stats.StatisticsSpan = _shownFrames.Span;
            if (newest is long planned)
            {
                // When did that present reach the screen, in our own refresh numbering?
                long shown;
                lock (ctx.Timing) shown = ctx.Clock.CountAt(shownAt + 0.25 * period);
                int delta = (int)(shown - planned);
                ctx.LastLagError = delta;
                Interlocked.Increment(ref ctx.LagHistogram[Math.Clamp(delta, -2, 2) + 2]);

                // The lag is a property of how the overlay is being composed and only changes when that does
                // (composed <-> direct flip). Single early or late frames are jitter in the compositor's own
                // timing; reacting to them would shift the whole schedule back and forth. So: change the lag
                // only when nearly all of the last presents agree on the same error.
                _lagWindow[_lagWindowNext] = (sbyte)Math.Clamp(delta, -3, 3);
                _lagWindowNext = (_lagWindowNext + 1) % _lagWindow.Length;
                if (_lagWindowCount < _lagWindow.Length) _lagWindowCount++;
                if (delta != 0 && _lagWindowCount == _lagWindow.Length && ctx.CalibrateLag)
                {
                    int agree = 0;
                    foreach (sbyte d in _lagWindow) if (d == delta) agree++;
                    if (agree >= _lagWindow.Length * 9 / 10)
                    {
                        lock (ctx.Timing) ctx.Scheduler.OnLagChanged(Math.Clamp(lag + delta, 1, 5));
                        _lagWindowCount = 0;
                    }
                }
            }
        }

        ctx.Log?.Row(tick, refresh, action, frame?.Refresh ?? 0, frame is null ? "" : frame.Value.Kind == PlannedKind.Real ? "real" : "interp",
            frame?.FrameA ?? -1, frame?.FrameB ?? -1, frame?.T ?? 0, late, queue, ctx.Overlay.IsCloaked, lag, presentId,
            hasStats ? s.PresentCount : 0, hasStats ? s.PresentRefreshCount : 0, hasStats ? s.SyncRefreshCount : 0, syncTime);
    }
}
