using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Inference;
using InterpolatIt.Core.Native;
using InterpolatIt.Core.Util;
using InterpolatIt.Timing;

namespace InterpolatIt.Core.Pipeline;

public sealed partial class InterpolationSession
{
    /// <summary>
    /// An off-grid frame that changes less of the picture than this is the page drawing over the video, not content.
    /// A film frame changes most of the picture. A subtitle line, the player's controls or the cursor change a strip of
    /// it, often more than a few percent (a subtitle line on a 3440 x 1440 display is about 5%). Taken as content,
    /// such a frame broke the cadence lock at every subtitle and the picture stopped and then rushed to catch up.
    /// </summary>
    private const float MinorChange = 0.15f;

    /// <summary>Accepted frames after which a source that has not locked is treated as free-running. Well beyond
    /// the eleven frames a steady source needs to lock: starting free and locking a moment later costs two
    /// restarts of the timeline (and, the first time, preparing a second network).</summary>
    private const int FramesBeforeFreeMode = 24;

    /// <summary>Preparing the other network holds the picture for up to a second. After the first seconds of a session
    /// (<see cref="SettlingTime"/>) that is only done for a pacing that lasts this long: a film that loses its cadence
    /// for a moment finds it again sooner.</summary>
    private const double PacingLasts = 4, SettlingTime = 5;

    /// <summary>A frame that reaches the pipeline this long after it was on the glass was waiting behind a stall.
    /// (Normally a frame arrives about one refresh before its own timestamp, or a few tens of milliseconds
    /// after it while the previous frame's interpolations are still being made.)</summary>
    private const double StaleFrameAge = 0.120;

    /// <summary>Time without a conversion after which the driver's clean-up is "cold": the longer it has been idle,
    /// the slower its next call (measured at 1920x1080: 5 ms at 60 conversions per second, 10 ms at 30, 18 ms at
    /// 4 and 60 ms at 2 per second).</summary>
    private const double EnhanceIdle = 0.150;

    /// <summary>
    /// The real pipeline. Per captured frame: copy it, downscale + analyse it, decide whether it belongs to the
    /// content's cadence, plan the output frames it makes possible, and render them (inference + synthesis) in
    /// the order they are due.
    /// </summary>
    private void RunInterpolation()
    {
        var ctx = _ctx;
        var stats = ctx.Stats;
        stats.State = EngineState.Starting;

        var registry = ModelRegistry.Load(Options.ModelsDirectory);
        InferenceBackend backend = ChooseBackend();
        // The model the user chose runs every cadence whose timesteps are exact fractions (30 fps x2: always
        // 0.5). A cadence that does not divide the display's rate (25 fps on 120 Hz) or a free-running source
        // needs timesteps anywhere between two frames, and there the model that follows the timestep most
        // faithfully is used instead: with RIFE 4.25 a flat object stays on the nearest frame below t = 0.2,
        // which showed as uneven motion and doubled pictures (25 fps x4: 109 distinct pictures per second
        // instead of 120).
        ModelInfo chosen = registry.Find(Options.ModelId, backend.Precision);
        ModelInfo anyTimestep = registry.ForAnyTimestep(chosen);
        ModelInfo model = chosen;
        stats.Backend = backend.DisplayName;
        stats.Model = model.Id;
        lock (ctx.Timing) ctx.Scheduler.Epsilon = EpsilonFor(model);
        var sessionOptions = new FlowSessionOptions
        {
            CacheDirectory = Options.CacheDirectory,
            StrictGpu = Options.StrictGpu,
        };

        using var color = new DisplayColorWatch(Options.TargetWindow);
        using var capture = new WgcCapture(ctx.Gpu, Options.TargetWindow, color.Current.Hdr || Options.ForceHdrCapture);
        // Keep enough textures for the playback delay and the frames currently being processed.
        // Use the display cap so a high request on a slower monitor does not enlarge the texture pool.
        double initialRefresh = stats.RefreshHz;
        int manualCapacity = Options.FollowDisplay
            ? (int)Math.Ceiling((initialRefresh > 0 ? initialRefresh : 60) * ctx.Scheduler.MaxDelay) + 3
            : Options.ManualTargetFps is int targetFps
                ? (int)Math.Ceiling(Math.Min(targetFps, initialRefresh > 0 ? initialRefresh : targetFps) * ctx.Scheduler.MaxDelay) + 3 : 0;
        using var store = new FrameStore(ctx.Gpu, realCapacity: Math.Max(12, manualCapacity),
            generatedCapacity: Math.Max(16, manualCapacity));
        using var analyzer = new FrameAnalyzer(ctx.Gpu);
        using var cutTrace = Options.CutTracePath is string tracePath
            ? new BinaryWriter(new FileStream(tracePath, FileMode.Create, FileAccess.Write, FileShare.Read)) : null;
        analyzer.CutTrace = cutTrace;
        using var synthesizer = new Synthesizer(ctx.Gpu);
        using var upscaler = new UpscalePipeline(ctx);
        using var hdr = new HdrFollower(this);
        var estimator = new CadenceEstimator(ctx.Clock.Period);
        var faint = new FaintRedrawGate();
        var plan = new List<PlannedFrame>(16);
        var sessions = new Dictionary<string, IFlowEstimator>();      // per model, for the current inference size
        IFlowEstimator? flow = null;
        double flowSince = 0, otherModelSince = double.NaN;
        using TensorRtSupply? tensorRt = CreateTensorRt();
        NativeBuffer? tensor = null;

        IFlowEstimator SessionFor(ModelInfo m, int width, int height)
        {
            if (sessions.TryGetValue(m.Id, out IFlowEstimator? existing))
            {
                stats.Backend = existing.BackendName;
                return existing;
            }
            var previous = stats.State;
            stats.State = EngineState.Starting;
            stats.Message = $"preparing {m.Id} at {width}x{height}";
            var created = tensorRt?.TryLoad(m, width, height) ?? FlowSession.Create(backend, m, width, height, sessionOptions);
            stats.Backend = created.BackendName;
            sessions[m.Id] = created;
            stats.Message = null;
            stats.State = previous == EngineState.Starting ? EngineState.Waiting : previous;
            return created;
        }
        WaitHandle[] handles = [capture.FrameSignal, ctx.Stop.Token.WaitHandle];

        long id = 0;
        long accepted = 0;                  // frames accepted since the cadence estimator last started from scratch
        double lastAcceptedTime = 0, lastAcceptedAt = double.NaN;
        bool wasEnabled = true, skippingStale = false, flushed = true, bypassed = false;
        bool planning = false;              // the scheduler has the frame before this one
        double previousTime = double.NegativeInfinity;
        double atDisplayRateSince = double.NaN, belowDisplayRateSince = double.NaN;
        (long, long) maskPair = (-1, -1);
        int dumped = 0;
        // The small Turing tier can start with less slack. The actual first-ready time updates this estimate.
        double generation = Options.MaxInferencePixels <= InferenceSizing.Tiers[0] && chosen.Id == "rife-v4.6" ? 0.007 : 0.012;
        double inferenceMs = 0;
        int maxPixels = InferenceSizing.TierAtOrBelow(Options.MaxInferencePixels);
        double nextBudgetCheck = Qpc.Now + 4;
        long missedAtBudgetCheck = 0;
        int configuredBudget = 0;
        // Following the display: whether the card keeps up is judged over two checks in a row, so that a moment of
        // load elsewhere (a window opening) does not halve the rate for the rest of the session.
        double nextRateCheck = Qpc.Now + 8;
        long missedAtRateCheck = 0;
        int strainedChecks = 0;
        // A lowered rate is tried again after a calm minute (the load may have come from another application). When
        // that fails within half a minute, the card simply cannot do it and the rate stays lowered.
        double calmSince = double.NaN, raisedAt = double.NegativeInfinity;
        bool stayLowered = false;
        int inferenceWidth = 0, inferenceHeight = 0;
        var repeats = new RepeatFilter();
        var slowCard = new SlowCardGate();

        // The driver's clean-up of compressed video (optional): applied to a real frame just before it is first
        // put to use, so that frames that are never shown cost nothing.
        VideoEnhancer? enhancer = null;
        GpuFrame? untouched = null;         // the frame enhanced last, as it was captured
        long untouchedId = -1;
        bool enhanceAsked = false, enhanceOn = false;
        (int Width, int Height) enhanceSize = (0, 0);
        double enhanceMs = 0, lastEnhancedAt = 0;
        double enhanceUsualMs = 8;          // one conversion on a GPU that is awake, from the check when it was prepared
        double discardBefore = 0;           // frames shown before this moment are dropped (see the stale-frame rule)

        void ResetTimeline()
        {
            lock (ctx.Timing) ctx.Scheduler.Reset();
            ctx.Queue.Clear();
            planning = false;
        }

        // Creates the video processor for this window size and finds out whether the driver really enhances
        // (it never says so itself). A few tenths of a second.
        bool PrepareEnhancer(int width, int height)
        {
            stats.Enhancing = false;
            if (enhancer is null)
            {
                enhancer = VideoEnhancer.TryCreate(ctx.Gpu, out string? unavailable);
                if (enhancer is null)
                {
                    stats.EnhanceProblem = unavailable;
                    return false;
                }
            }
            var (workWidth, workHeight) = VideoEnhancer.WorkSize(width, height);
            if ((long)workWidth * workHeight < VideoEnhancer.MinPixels)
            {
                stats.EnhanceProblem = "the window is too small for the graphics driver's clean-up (about 640x360 at least)";
                return false;
            }
            try
            {
                enhancer.Configure(width, height, width, height);
                EnhancerCheck check = enhancer.Check();
                Trace($"clean-up at {width}x{height} via {workWidth}x{workHeight}: {(check.Engaged ? "engaged" : "NOT engaged")}, " +
                      $"{check.ChangedShare:P1} of the test picture changed, {check.Milliseconds:F1} ms");
                enhanceUsualMs = Math.Max(2, check.Milliseconds);
                if (!check.Engaged)
                {
                    stats.EnhanceProblem = "the graphics driver leaves the picture as it is: switch on RTX Video Super Resolution in the " +
                                           "NVIDIA app (System > Video), then switch the clean-up off and on again";
                    return false;
                }
            }
            catch (SharpGen.Runtime.SharpGenException e)
            {
                stats.EnhanceProblem = $"the graphics driver refused the video conversion ({e.Message.Trim()})";
                return false;
            }
            untouched?.Dispose();
            untouched = new GpuFrame(ctx.Gpu, width, height);
            stats.EnhanceWidth = workWidth;
            stats.EnhanceHeight = workHeight;
            stats.EnhanceProblem = null;
            stats.Enhancing = true;
            return true;
        }

        // Cleans up a real frame in place, once. The picture as captured is kept for the static-pixel test of the
        // pair this frame will form with the next one.
        void Enhance(GpuFrame real)
        {
            if (!enhanceOn || real.Enhanced) return;
            double t0 = Qpc.Now;
            using (ctx.Gpu.UseContext()) ctx.Gpu.Context.CopyResource(untouched!.Texture, real.Texture);
            untouchedId = real.Id;
            double t1 = Qpc.Now;
            enhancer!.Process(real.Texture, real.Texture);
            real.Enhanced = true;
            double t2 = Qpc.Now;
            ctx.Gpu.WaitForGpu();
            lastEnhancedAt = Qpc.Now;
            double ms = (lastEnhancedAt - t0) * 1000;
            if (ms > 15)
                Trace($"clean-up of frame {real.Id} took {ms:F0} ms: copy {(t1 - t0) * 1000:F1}, handing over {(t2 - t1) * 1000:F1}, waiting for the GPU {(Qpc.Now - t2) * 1000:F1}");
            enhanceMs = enhanceMs == 0 ? ms : 0.9 * enhanceMs + 0.1 * ms;
            stats.EnhanceMs = enhanceMs;
        }

        try
        {
            stats.State = EngineState.Waiting;
            while (!ctx.Stop.IsCancellationRequested)
            {
                // Wake for every captured frame, and often enough to notice that the source has gone quiet.
                WaitHandle.WaitAny(handles, (int)Math.Clamp(2500 * ctx.SourcePeriod, 30, 100));
                upscaler.Synchronize();
                if (capture.IsClosed) { ctx.RequestStop("the target window was closed"); break; }

                while (!ctx.Stop.IsCancellationRequested && capture.TryAcquire(out CapturedFrame? frame))
                {
                    using (frame)
                    {
                        stats.Arrived.Mark();
                        FollowDisplayColor(color, capture, store, hdr);
                        int w = frame!.ContentWidth, h = frame.ContentHeight;
                        double budgetTime = Qpc.Now;
                        if (tensorRt?.IsCompiling == true)
                        {
                            // Compiling loads the GPU and DirectML is the slower engine: neither says what TensorRT can do.
                            missedAtBudgetCheck = missedAtRateCheck = stats.Misses + stats.LatePresents;
                            nextBudgetCheck = budgetTime + 4;
                            nextRateCheck = budgetTime + 8;
                            strainedChecks = 0;
                        }
                        if (Options.AutomaticProfile && configuredBudget == maxPixels &&
                            maxPixels > InferenceSizing.Tiers[0] && budgetTime >= nextBudgetCheck &&
                            stats.State == EngineState.Interpolating && stats.SourceFps > 0)
                        {
                            long missed = stats.Misses + stats.LatePresents;
                            double workPerSource = stats.InferenceMs * Math.Max(1, stats.TargetFps / stats.SourceFps - 1);
                            if (missed - missedAtBudgetCheck >= Math.Max(5, 0.05 * 4 * stats.TargetFps) || workPerSource > 0.55 * 1000 / stats.SourceFps)
                            {
                                maxPixels = InferenceSizing.Lower(maxPixels);
                                discardBefore = budgetTime;
                                nextRateCheck = budgetTime + 8;     // a smaller network first, then a lower rate
                                strainedChecks = 0;
                                Trace($"automatic inference budget lowered to {maxPixels} pixels");
                            }
                            missedAtBudgetCheck = missed;
                            nextBudgetCheck = budgetTime + 4;
                        }

                        if (Options.FollowDisplay && budgetTime >= nextRateCheck)
                        {
                            nextRateCheck = budgetTime + 4;
                            long missed = stats.Misses + stats.LatePresents;
                            if (stats.State == EngineState.Interpolating && stats.SourceFps > 0 && stats.InferenceMs > 0 &&
                                stats.TargetFps > 0 && (!Options.AutomaticProfile || maxPixels <= InferenceSizing.Tiers[0]))
                            {
                                int spacing;
                                double refreshHz;
                                lock (ctx.Timing)
                                {
                                    spacing = ctx.Scheduler.FixedSpacing;
                                    refreshHz = 1.0 / ctx.Clock.Period;
                                }
                                double lower = refreshHz / (spacing + 1);
                                bool strained = PacingPolicy.DisplayRateStrained(missed - missedAtRateCheck, 4, stats.TargetFps, stats.SourceFps, stats.InferenceMs);
                                strainedChecks = strained ? strainedChecks + 1 : 0;
                                if (strained || double.IsNaN(calmSince)) calmSince = budgetTime;
                                if (strainedChecks >= 2 && lower > 1.05 * stats.SourceFps)
                                {
                                    if (budgetTime - raisedAt < 30) stayLowered = true;
                                    lock (ctx.Timing) ctx.Scheduler.FixedSpacing = spacing + 1;
                                    stats.TargetNote = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                                        $"Output lowered to {lower:F0} FPS: the graphics card could not keep up with {refreshHz:F0} FPS.");
                                    Trace($"display rate lowered to every {spacing + 1}. refresh ({lower:F1} fps)");
                                    strainedChecks = 0;
                                    calmSince = budgetTime;
                                }
                                else if (spacing > 1 && !stayLowered && budgetTime - calmSince >= 60 &&
                                         stats.InferenceMs / 1000 * Math.Max(0, refreshHz / (spacing - 1) - stats.SourceFps) < 0.6)
                                {
                                    lock (ctx.Timing) ctx.Scheduler.FixedSpacing = spacing - 1;
                                    stats.TargetNote = spacing - 1 == 1 ? null : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                                        $"Output lowered to {refreshHz / (spacing - 1):F0} FPS: the graphics card could not keep up with {refreshHz:F0} FPS.");
                                    Trace($"display rate raised to every {spacing - 1}. refresh");
                                    raisedAt = calmSince = budgetTime;
                                }
                            }
                            missedAtRateCheck = missed;
                        }

                        // ---- (re)configure for the window size ---------------------------------------------
                        if (w != store.Width || h != store.Height || configuredBudget != maxPixels)
                        {
                            configuredBudget = maxPixels;
                            ResetTimeline();
                            estimator.Reset();
                            faint.Reset();
                            accepted = 0;
                            repeats.Clear();
                            slowCard.Reset();                       // other work for the card: judged afresh
                            ctx.ContentWidth = 0;                   // keeps the overlay cloaked meanwhile
                            store.Configure(w, h);
                            enhanceOn = false;                      // prepared for the new size when it is first needed
                            enhancer?.ForgetSources();              // its views of the frames that were just replaced
                            enhanceSize = (0, 0);
                            untouchedId = -1;
                            stats.Enhancing = false;
                            var (iw, ih) = Options.InferenceSize ?? (tensorRt is null
                                ? InferenceSizing.For(w, h, maxPixels, chosen.Multiple)
                                : InferenceSizing.ForCompiled(w, h, maxPixels, chosen.Multiple));
                            if (iw != inferenceWidth || ih != inferenceHeight)
                            {
                                // The networks are per inference size. Which one is needed shows once the
                                // source's cadence is known, so nothing is built here.
                                tensorRt?.Abandon();
                                foreach (var old in sessions.Values) old.Dispose();
                                sessions.Clear();
                                flow = null;
                                inferenceWidth = iw;
                                inferenceHeight = ih;
                            }
                            analyzer.Configure(iw, ih);
                            analyzer.Reset();
                            synthesizer.Configure(iw, ih);
                            tensor?.Dispose();
                            tensor = new NativeBuffer(analyzer.TensorBytes);
                            stats.Width = w; stats.Height = h;
                            stats.InferenceWidth = iw; stats.InferenceHeight = ih;
                            ctx.ContentWidth = w;
                            ctx.ContentHeight = h;
                        }

                        // ---- frames from before a stall are history ---------------------------------------
                        // When this thread was held up (a network being prepared takes seconds), the capture
                        // pool still holds the few frames it had room for. Their timestamps continue the old
                        // cadence, so they would be scheduled as if nothing had happened - seconds behind.
                        // (The cadence estimator is left alone: it sees a gap and re-locks quickly.)
                        // After a short stall of our own making (preparing the clean-up: a few tenths of a second)
                        // some of the waiting frames are younger than that, and just as much history: scheduled,
                        // they would set the delay to their lateness, and that is only given back a refresh per
                        // half minute (measured: 158 ms instead of 33 ms).
                        if (Qpc.Now - frame.Time > StaleFrameAge || frame.Time < discardBefore)
                        {
                            Trace($"stale frame dropped, {(Qpc.Now - frame.Time) * 1000:F0} ms old");
                            if (!skippingStale)
                            {
                                ResetTimeline();
                                skippingStale = true;
                            }
                            continue;
                        }
                        skippingStale = false;

                        // ---- analysis ---------------------------------------------------------------------
                        double analysisBegan = Qpc.Now;
                        GpuFrame stored = store.StoreReal(frame, id);
                        FrameStats fs = analyzer.Analyze(stored.View, w, h, w, h, 0, stored.Hdr ? color.Current.WhiteNits : 0);
                        if (Qpc.Now - analysisBegan > 0.025) Trace($"copy + analysis of frame {id} took {(Qpc.Now - analysisBegan) * 1000:F0} ms");
                        double time = frame.Time;                   // the refresh at which this frame is on the glass
                        RepeatKind repeat = Options.FilterDuplicates && fs.HasPrevious
                            ? repeats.Check(fs.StrongFraction, fs.ChangedTiles == 0, time, ctx.SourcePeriod) : RepeatKind.None;
                        if (repeat == RepeatKind.Identical)
                        {
                            stats.CountDuplicate();
                            stored.Id = -1;                         // the slot can be reused at once
                            continue;
                        }
                        // While the overlay has stepped aside, this frame is what the screen shows.
                        if (ctx.Recorder is { } recorder && ctx.Overlay.IsCloaked) recorder.AddFrame(hdr.ForRecording(stored), w, h, frame.Time);

                        // A near-copy of the previous picture, or a blip in a corner (see RepeatFilter).
                        if (repeat == RepeatKind.NearCopy)
                        {
                            stats.CountMinor();
                            stored.Id = -1;
                            continue;
                        }

                        // ---- cadence gate -----------------------------------------------------------------
                        GridClass grid = estimator.Classify(time);
                        if (grid == GridClass.OffGrid && (fs.ChangedFraction < MinorChange || (fs.HasPrevious && fs.StrongTiles == 0))
                            && !faint.LooksLikeFilm(fs))
                        {
                            // (Nothing that changes clearly is no film frame either when it is off the grid: the
                            // repeated picture of a pulldown changes a fifth of a dark, grainy video by noise alone.)
                            // (A frame that changes as much as the film's own frames is one of them, a refresh late:
                            // a Short whose moving part covers 11% of the window lost its lock at every such frame.)
                            // A caret blink or a hover highlight between two content frames. The next content
                            // frame is a complete picture and contains it, so nothing is lost by skipping it.
                            // A faint or small redraw (an ambient glow, a progress bar) says nothing about the film's rate: it does not
                            // count towards giving up the lock - unless nothing else has been accepted for a while
                            // (a dark, slow scene can change as little as a glow, and the lock may be stale).
                            if (!faint.IsMinor(fs) || Qpc.Now - lastAcceptedAt > Math.Max(4 * ctx.SourcePeriod, 0.25))
                                estimator.NoteDropped();
                            stats.CountOffGrid();
                            Trace($"frame {id}: off the grid, dropped (+{(time - lastAcceptedTime) * 1000:F1} ms, changed {fs.ChangedFraction:P1} strongly {fs.StrongFraction:P1})");
                            stored.Id = -1;
                            continue;
                        }
                        if (faint.ShouldDrop(fs, time))
                        {
                            // A faint or small redraw between the frames of playing motion (see the gate). Also on
                            // the grid: the browser sends such a redraw a refresh before the film frame now and
                            // then, and taken for the film frame it pushed the real one off the grid and broke
                            // the lock (measured on YouTube Shorts: every few seconds).
                            stats.CountMinor();
                            Trace($"frame {id}: faint or small redraw, dropped (+{(time - lastAcceptedTime) * 1000:F1} ms, changed {fs.ChangedFraction:P1} strongly {fs.StrongFraction:P1})");
                            stored.Id = -1;
                            continue;
                        }
                        SourceStamp stamp = estimator.Accept(time);
                        analyzer.CopyTensor(tensor!.Pointer);       // only now: most frames that arrive are dropped above
                        faint.Accepted(fs, time);
                        stats.Accepted.Mark();
                        accepted++;
                        flushed = false;
                        lastAcceptedAt = Qpc.Now;
                        bool cut = analyzer.AcceptAndCheckCut() && Options.DetectSceneChanges;
                        if (cut)
                        {
                            stats.CountCut();
                            repeats.Restart(time);
                        }
                        else if (fs.HasPrevious)
                        {
                            repeats.Use(fs.StrongFraction, time);
                            stats.StrongChange = 0.95 * stats.StrongChange + 0.05 * fs.StrongFraction;
                        }
                        stats.LockFailures = estimator.LockFailures;
                        if (Options.TraceEvents)
                        {
                            Trace($"frame {id}: +{(time - lastAcceptedTime) * 1000:F2} ms ({(time - lastAcceptedTime) / ctx.Clock.Period:F2} refreshes), " +
                                  $"age {(Qpc.Now - time) * 1000:F1} ms, {stamp.Mode}{(stamp.Discontinuity ? " discontinuity" : "")}" +
                                  $"{(stamp.Discontinuity && stamp.Mode == CadenceMode.Free && estimator.LastUnlockReason is string why ? $" ({why})" : "")}" +
                                  $"{(estimator.PulldownCycle > 0 ? $" pulldown {estimator.PulldownCycle}" : "")} period {estimator.Period * 1000:F2}, " +
                                  $"changed {fs.ChangedFraction:P1} strongly {fs.StrongFraction:P1}, accepted {accepted}");
                            lastAcceptedTime = time;
                        }
                        upscaler.Process(stored);

                        bool locked = stamp.Mode == CadenceMode.Locked;
                        double period = estimator.PeriodFor(stamp, planning ? ctx.SourcePeriod : double.NaN);
                        // A cadence given up without a pause leaves no interval behind: the film goes on as it did.
                        if (!(period > 0) && planning && time - previousTime <= 2 * ctx.SourcePeriod) period = ctx.SourcePeriod;
                        previousTime = time;
                        if (period > 0) ctx.SourcePeriod = period;
                        stats.CadenceLocked = locked;
                        stats.SourceFps = period > 0 ? 1.0 / period : 0;

                        // ---- the on/off switch -------------------------------------------------------------
                        bool enabled = ctx.Enabled;
                        if (!enabled)
                        {
                            // Off: keep following the cadence (cheap) so that switching on is immediate, but do
                            // not upload, infer or queue anything.
                            if (wasEnabled) ResetTimeline();
                            wasEnabled = false;
                            stats.State = EngineState.Bypass;
                            stats.TargetFps = 0;
                            id++;
                            continue;
                        }
                        if (!wasEnabled)
                        {
                            ResetTimeline();
                            slowCard.Reset();                       // switching on again is a new try
                        }
                        wasEnabled = true;

                        // Nothing is shown before the cadence is known: a schedule built on a guess would have
                        // to be thrown away (visibly) a moment later.
                        // (Nor while there is no period at all: right after a gap in the source the estimator has
                        // no interval yet, and a plan made with "not a number" asked for the other network.)
                        // Once something is shown, it goes on: a cadence that is lost again in the first second of a session
                        // left the picture standing until so many frames had come.
                        bool cadenceKnown = (locked || planning || accepted >= FramesBeforeFreeMode) && period > 0;
                        if ((Options.ManualTargetFps.HasValue || Options.FollowDisplay) && stats.RefreshHz <= 0) { id++; continue; }

                        // ---- the network for this cadence, built on first need ------------------------------
                        if (flow is null)
                        {
                            if (!cadenceKnown) { id++; continue; }
                            double refresh;
                            int fixedSpacing;
                            lock (ctx.Timing)
                            {
                                refresh = ctx.Clock.Period;
                                fixedSpacing = ctx.Scheduler.FixedSpacing;
                            }
                            var initialPacing = fixedSpacing > 0
                                ? PacingPolicy.Select(period, refresh, Options.Factor, locked, fixedSpacing)
                                : PacingPolicy.Select(period, refresh, Options.Factor, locked, manualTargetFps: ctx.Scheduler.ManualTargetFps);
                            model = initialPacing.Kind == PacingKind.Continuous ? anyTimestep : chosen;
                            Trace($"cadence known ({(locked ? $"locked at {1 / period:F2} fps" : "free")}): preparing {model.Id}");
                            flow = SessionFor(model, inferenceWidth, inferenceHeight);      // seconds, the first time
                            flow.SubmitFrame(tensor.Pointer);
                            flowSince = Qpc.Now;
                            stats.Model = model.Id;
                            lock (ctx.Timing) ctx.Scheduler.Epsilon = EpsilonFor(model);
                            // That was a stall. A locked source re-locks within a few frames and must not be
                            // taken for a free one meanwhile (that would call for the other network);
                            // a free source simply carries on.
                            // A compiled network loads so quickly that the waiting frames pass for fresh ones.
                            discardBefore = Qpc.Now;
                            ResetTimeline();
                            if (locked) accepted = 0;
                            id++;
                            continue;
                        }
                        if (tensorRt?.TakeReady(inferenceWidth, inferenceHeight) is var (readyModel, readySession))
                        {
                            // Seamless: the new network starts from the frame the old one saw last.
                            if (readyModel == model)
                            {
                                readySession.SubmitFrame(flow.LatestFrame);
                                flow = readySession;
                                stats.Backend = readySession.BackendName;
                                inferenceMs = 0;
                            }
                            if (sessions.Remove(readyModel.Id, out var replaced)) replaced.Dispose();
                            sessions[readyModel.Id] = readySession;
                        }
                        if (flow is FlowSession) tensorRt?.Request(model, inferenceWidth, inferenceHeight);
                        flow.SubmitFrame(tensor.Pointer);           // this frame is now the newer one of the pair
                        if (!cadenceKnown)
                        {
                            planning = false;
                            lock (ctx.Timing) ctx.Scheduler.Interrupt();
                            id++;
                            continue;
                        }

                        // ---- the clean-up switch -------------------------------------------------------------
                        // (Not for HDR video: the driver takes SDR pictures. The frames it knows are let go of, because
                        // their textures are being replaced.)
                        bool enhanceWanted = ctx.Enhance && !stored.Hdr;
                        if (stored.Hdr && enhancer is not null)
                        {
                            enhancer.Dispose();
                            enhancer = null;
                            enhanceSize = (0, 0);
                        }
                        if (enhanceWanted != enhanceAsked || (enhanceWanted && enhanceSize != (w, h)))
                        {
                            enhanceAsked = enhanceWanted;
                            enhanceSize = (w, h);
                            enhanceOn = false;
                            untouchedId = -1;
                            stats.EnhanceMs = enhanceMs = 0;
                            if (!enhanceWanted)
                            {
                                // Frames already cleaned up stay as they are; the next pair blends from one to the other.
                                stats.Enhancing = false;
                                stats.EnhanceProblem = null;
                            }
                            else
                            {
                                enhanceOn = PrepareEnhancer(w, h);
                                Trace(enhanceOn ? "clean-up on" : $"clean-up not available: {stats.EnhanceProblem}");
                                // That was a stall of a few tenths of a second: what was planned is history, and
                                // so are the frames that were captured meanwhile.
                                lastEnhancedAt = discardBefore = Qpc.Now;
                                ResetTimeline();
                                if (locked) accepted = 0;
                                id++;
                                continue;
                            }
                        }

                        if (stored.Hdr) stats.EnhanceProblem = ctx.Enhance ? "the graphics driver's clean-up takes SDR pictures, and this is HDR video" : null;

                        // ---- a clean-up that has been idle is slow ---------------------------------------------
                        // After a pause in the source (or the moment between preparing and the first frame) the
                        // first conversions take 30-60 ms instead of 5. Scheduled, they come late and push the delay
                        // up for minutes. So the cold start is taken here, on a frame that is then not scheduled.
                        if (enhanceOn && Qpc.Now - lastEnhancedAt > Math.Max(EnhanceIdle, 3 * ctx.SourcePeriod))
                        {
                            // (A GPU that has clocked down needs some load to come back: a few conversions, until
                            // one of them is about as quick as usual.)
                            double began = Qpc.Now;
                            for (int round = 0; round < 6; round++)
                            {
                                double roundBegan = Qpc.Now;
                                enhancer!.Process(stored.Texture, untouched!.Texture);
                                ctx.Gpu.WaitForGpu();
                                if (round > 0 && (Qpc.Now - roundBegan) * 1000 < 1.5 * enhanceUsualMs) break;
                            }
                            untouchedId = -1;
                            Trace($"clean-up was idle for {(began - lastEnhancedAt) * 1000:F0} ms: warmed up in {(Qpc.Now - began) * 1000:F0} ms");
                            lastEnhancedAt = discardBefore = Qpc.Now;
                            ResetTimeline();
                            id++;
                            continue;
                        }

                        // ---- plan -----------------------------------------------------------------------------
                        double now = Qpc.Now;
                        plan.Clear();
                        PacingMode mode;
                        double refreshPeriod;
                        lock (ctx.Timing)
                        {
                            long before = ctx.Scheduler.ReanchorCount, handed = ctx.Scheduler.HandoverCount;
                            ctx.Scheduler.OnSourceFrame(id, stamp, cut, now, generation, period, plan);
                            if (ctx.Scheduler.ReanchorCount != before) stats.CountReanchor();
                            if (ctx.Scheduler.HandoverCount != handed) stats.CountHandover();
                            mode = ctx.Scheduler.Mode;
                            refreshPeriod = ctx.Clock.Period;
                            stats.DelayMs = ctx.Scheduler.Delay * 1000;
                        }
                        planning = true;
                        double outputRate = PacingPolicy.OutputRate(mode, refreshPeriod);
                        stats.TargetFps = stats.RefreshHz > 0 ? outputRate : 0;
                        stats.Pacing = mode.ManualTargetFps is int requested
                            ? $"Manual {requested} FPS"
                            : mode.Kind == PacingKind.Stepped
                                ? $"x{mode.Factor} exact"
                                : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{outputRate * period:F2}x continuous");

                        // ---- the model that suits this pacing ---------------------------------------------------
                        ModelInfo wanted = mode.Kind == PacingKind.Continuous ? anyTimestep : chosen;
                        // What is planned between the previous frame and this one is made by the network that has seen both.
                        ModelInfo pairModel = model;
                        IFlowEstimator pairFlow = flow;
                        bool prepared = sessions.ContainsKey(wanted.Id);
                        if (wanted == model) otherModelSince = double.NaN;
                        else if (double.IsNaN(otherModelSince)) otherModelSince = now;
                        if (wanted != model && (prepared || now - otherModelSince >= PacingLasts || now - flowSince < SettlingTime))
                        {
                            // For the other network this frame is the first of its next pair.
                            Trace($"pacing {stats.Pacing}: switching from {model.Id} to {wanted.Id}{(prepared ? "" : " (to be prepared)")}");
                            model = wanted;
                            flow = SessionFor(model, inferenceWidth, inferenceHeight);
                            flow.SubmitFrame(tensor.Pointer);
                            stats.Model = model.Id;
                            lock (ctx.Timing) ctx.Scheduler.Epsilon = EpsilonFor(model);
                            if (!prepared)
                            {
                                // Building it took seconds: what was planned is history. Start over.
                                discardBefore = Qpc.Now;
                                ResetTimeline();
                                if (locked) accepted = 0;
                                id++;
                                continue;
                            }
                        }

                        // ---- a source that already runs at the output rate needs no in-between frames -----------
                        // Stepping aside (and coming back) makes the picture jump by the playback delay, so it is
                        // only done for a source that stays there: a second at the display's rate to step aside,
                        // half a second below it to come back.
                        double bypassRate = mode.ManualTargetFps.HasValue
                            ? outputRate - PacingPolicy.MaxSteppedSlipsPerSecond
                            : 0.9 * outputRate;
                        if (period > 0 && 1.0 / period >= bypassRate)
                        {
                            belowDisplayRateSince = double.NaN;
                            if (double.IsNaN(atDisplayRateSince)) atDisplayRateSince = now;
                            if (now - atDisplayRateSince >= 1.0) bypassed = true;
                        }
                        else
                        {
                            atDisplayRateSince = double.NaN;
                            if (double.IsNaN(belowDisplayRateSince)) belowDisplayRateSince = now;
                            if (now - belowDisplayRateSince >= 0.5) bypassed = false;
                        }
                        if (bypassed)
                        {
                            stats.State = EngineState.Bypass;
                            stats.Message = "the source already reaches the output rate";
                            ctx.Queue.Clear();
                            id++;
                            continue;
                        }

                        // ---- a card too slow for frame generation --------------------------------------------
                        // When it cannot make even one in-between frame per source frame, the overlay shows fewer
                        // pictures than the window itself (see SlowCardGate): it steps aside, as above.
                        bool wasAside = slowCard.Aside;
                        bool measuring = Options.StepAsideWhenTooSlow && stats.State == EngineState.Interpolating &&
                            tensorRt?.IsCompiling != true && !(Options.AutomaticProfile && maxPixels > InferenceSizing.Tiers[0]);
                        if (slowCard.Update(now, measuring, stats.InferenceMs, stats.SourceFps, stats.ActualFps))
                        {
                            if (!wasAside)
                                Trace($"too slow: {slowCard.AsideInferenceMs:F1} ms per in-between frame at {stats.SourceFps:F1} fps, " +
                                      $"{stats.ActualFps:F1} fps shown: stepping aside");
                            stats.State = EngineState.Bypass;
                            stats.Message = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                                $"the graphics card is too slow for frame generation ({slowCard.AsideInferenceMs:F0} ms per in-between frame, " +
                                $"a new video frame every {1000 / stats.SourceFps:F0} ms): the original picture is shown");
                            ctx.Queue.Clear();
                            id++;
                            continue;
                        }
                        if (wasAside) Trace("trying frame generation again");
                        stats.Message = null;

                        // ---- render the plan in the order it is due -----------------------------------------
                        bool first = true;
                        foreach (PlannedFrame p in plan)
                        {
                            if (p.Kind == PlannedKind.Real)
                            {
                                GpuFrame? real = store.FindReal(p.FrameA);
                                if (real is not null)
                                {
                                    Enhance(real);
                                    ctx.Queue.Enqueue(new QueuedFrame(p.Refresh, real, PlannedKind.Real, p.FrameA, p.FrameA, 0f));
                                }
                                continue;
                            }
                            GpuFrame? a = store.FindReal(p.FrameA), b = store.FindReal(p.FrameB);
                            if (a is null || b is null) continue;
                            if (a.Hdr != b.Hdr) continue;           // HDR video was recognised between the two
                            double deadline;
                            lock (ctx.Timing) deadline = ctx.Scheduler.Deadline(p.Refresh);
                            if (Qpc.Now > deadline + refreshPeriod)
                            {
                                // Hopelessly late (the system stalled): generating it would only delay the rest.
                                stats.CountMiss();
                                lock (ctx.Timing) ctx.Scheduler.OnMiss(Qpc.Now);
                                continue;
                            }

                            if (maskPair != (p.FrameA, p.FrameB))
                            {
                                // Once per pair: which pixels are the same in both real frames (and stay as they are).
                                // That is asked of the frames as they were captured: the clean-up changes every
                                // pixel a little, and not identically from one frame to the next.
                                var before = a.Enhanced && untouchedId == a.Id ? untouched!.View : a.View;
                                synthesizer.BuildPairMask(before, b.View, w, h, b.Hdr);
                                maskPair = (p.FrameA, p.FrameB);
                            }
                            Enhance(a);
                            Enhance(b);
                            double t0 = Qpc.Now;
                            pairFlow.Run(Math.Clamp(p.T, (float)pairModel.MinTimestep, 1f - (float)pairModel.MinTimestep));
                            if (Options.ExtraInferenceMs > 0)
                                for (double until = t0 + Options.ExtraInferenceMs / 1000; Qpc.Now < until;) Thread.Sleep(1);
                            double t1 = Qpc.Now;
                            synthesizer.UploadField(pairFlow.Flow, pairFlow.MaskLogit);
                            GpuFrame target = store.NextGenerated(b.Hdr);
                            synthesizer.Render(a.View, b.View, w, h, w, h, target.Target);
                            ctx.Gpu.WaitForGpu();                   // the frame really exists before it is queued
                            double ready = Qpc.Now;
                            if (t1 - t0 > 0.015) Trace($"inference for pair {p.FrameA}/{p.FrameB} took {(t1 - t0) * 1000:F0} ms");
                            if (ready - t1 > 0.015) Trace($"mask, clean-up and synthesis for pair {p.FrameA}/{p.FrameB} took {(ready - t1) * 1000:F0} ms");
                            if (Options.DumpFramesDirectory is string dumpTo && !b.Hdr && dumped < 3 && stats.Generated.Total > 300 + 40 * dumped)
                            {
                                // Diagnostics: the two real frames, what was made of them, and how large the flow is.
                                Directory.CreateDirectory(dumpTo);
                                string name = Path.Combine(dumpTo, $"dump{dumped}-pair{p.FrameA}-{p.FrameB}-t{p.T:F2}");
                                Png.WriteBgra(name + "-a.png", ctx.Gpu.ReadBack(a.Texture, w, h), w, h, w * 4);
                                Png.WriteBgra(name + "-b.png", ctx.Gpu.ReadBack(b.Texture, w, h), w, h, w * 4);
                                Png.WriteBgra(name + "-out.png", ctx.Gpu.ReadBack(target.Texture, w, h), w, h, w * 4);
                                if (enhanceOn && untouchedId == b.Id)
                                    Png.WriteBgra(name + "-b-as-captured.png", ctx.Gpu.ReadBack(untouched!.Texture, w, h), w, h, w * 4);
                                unsafe
                                {
                                    var flowValues = new ReadOnlySpan<ushort>((void*)pairFlow.Flow, 4 * pairFlow.Width * pairFlow.Height);
                                    float largest = 0;
                                    foreach (ushort bits in flowValues) largest = MathF.Max(largest, MathF.Abs((float)BitConverter.UInt16BitsToHalf(bits)));
                                    Console.Error.WriteLine($"dump {dumped}: pair {p.FrameA}/{p.FrameB} t={p.T:F2} largest flow {largest:F1} px, texture a {a.Texture.NativePointer:X} b {b.Texture.NativePointer:X} -> {name}-*.png");
                                }
                                dumped++;
                            }
                            ctx.Queue.Enqueue(new QueuedFrame(p.Refresh, target, PlannedKind.Interpolated, p.FrameA, p.FrameB, p.T));
                            stats.Generated.Mark(ready);
                            lock (ctx.Timing) ctx.Scheduler.OnFrameReady(p.Refresh, ready);

                            inferenceMs = inferenceMs == 0 ? (t1 - t0) * 1000 : 0.9 * inferenceMs + 0.1 * (t1 - t0) * 1000;
                            stats.InferenceMs = inferenceMs;
                            if (first)
                            {
                                // Track the slow end of "frame in hand -> first generated frame ready".
                                double g = ready - now;
                                generation = g > generation ? g : 0.98 * generation + 0.02 * g;
                                first = false;
                            }
                        }
                        id++;
                    }
                }

                // ---- the source has gone quiet ----------------------------------------------------------
                // A paused video or a stalled stream: the last picture planned is usually an in-between one.
                // Put the newest real frame on screen, so that what stays there is what the window shows.
                if (!flushed && ctx.Enabled && !bypassed && !slowCard.Aside && Qpc.Now - lastAcceptedAt > Math.Max(2.5 * ctx.SourcePeriod, 0.030))
                {
                    flushed = true;
                    PlannedFrame last;
                    bool pending;
                    lock (ctx.Timing) pending = ctx.Scheduler.Flush(Qpc.Now, out last);
                    if (pending && store.FindReal(last.FrameA) is GpuFrame newest)
                    {
                        Enhance(newest);
                        ctx.Queue.Enqueue(new QueuedFrame(last.Refresh, newest, PlannedKind.Real, last.FrameA, last.FrameA, 0f));
                    }
                }
                _log?.Flush();
            }
        }
        finally
        {
            foreach (var s in sessions.Values) s.Dispose();
            tensor?.Dispose();
            untouched?.Dispose();
            enhancer?.Dispose();
        }
    }

    /// <summary>
    /// A slot this close to a real frame shows that frame instead of an interpolation: just inside the range in
    /// which the model follows the timestep (below it the network returns the frame anyway, and an inference is
    /// saved). The position error is at most this fraction of the motion between two frames.
    /// </summary>
    private static double EpsilonFor(ModelInfo model) => Math.Clamp(model.MinTimestep - 0.005, 0.02, 0.2);

    /// <summary>Keeps the capture format, the HDR scale and the display's rate in step with the source window's display.</summary>
    private void FollowDisplayColor(DisplayColorWatch color, WgcCapture capture, FrameStore store, HdrFollower hdr)
    {
        DisplayColor current = color.Current;
        if (current.Hdr != capture.HighDynamicRange && !Options.ForceHdrCapture)
        {
            Trace(current.Hdr ? $"display in HDR, SDR white {current.SdrWhiteNits:F0} nits: 16-bit capture" : "display in SDR: 8-bit capture");
            capture.SetHighDynamicRange(current.Hdr);
        }
        store.CaptureScale = current.CaptureScale;
        hdr.Follow(current, store);
        _ctx.Stats.Hdr = current.Hdr;
        _ctx.Stats.SdrWhiteNits = current.Hdr ? current.SdrWhiteNits : 0;
        _ctx.Stats.DisplayHz = color.RefreshHz;
    }

    private readonly double _traceStart = Qpc.Now;

    private void Trace(string message)
    {
        if (Options.TraceEvents) Console.Error.WriteLine($"[{Qpc.Now - _traceStart,8:F3}] {message}");
    }

    private TensorRtSupply? CreateTensorRt()
    {
        if (Options.TensorRtDirectory is not string directory) return null;
        var adapter = _ctx.Gpu.Adapter;
        var backend = TensorRtBackend.TryCreate(directory, Options.CacheDirectory ?? Path.GetTempPath(),
            GpuDevice.LuidToInt64(adapter.Luid), adapter.Description, out string? reason);
        _ctx.Stats.TensorRtProblem = reason;
        return backend is null ? null : new TensorRtSupply(backend, _ctx.Stats);
    }

    private InferenceBackend ChooseBackend()
    {
        if (Options.BackendId is string requestedId)
        {
            var available = EpCatalog.GetBackends();
            // One card can be listed twice (a virtual display driver adds a second adapter with the same name).
            var adapter = _ctx.Gpu.Adapter;
            long luid = GpuDevice.LuidToInt64(adapter.Luid);
            var candidates = available.Where(b => b.Id.Equals(requestedId, StringComparison.OrdinalIgnoreCase)).ToList();
            var match = candidates.FirstOrDefault(b => !b.IsGpu || b.AdapterLuid == luid)
                ?? candidates.FirstOrDefault(b => b.VendorId == adapter.VendorId && b.DeviceId == adapter.DeviceId);
            if (match is not null) return match;
            // DirectML ships with the runtime. An explicit request never downloads or falls back to another provider.
            if (!requestedId.Equals("nv", StringComparison.OrdinalIgnoreCase) || Options.StrictGpu)
                throw new InvalidOperationException($"Backend '{requestedId}' is unavailable on the selected GPU. Found: {string.Join(", ", available)}.");
        }
        // Vendor providers come from the Windows ML catalog; getting one ready can mean a download on first use.
        foreach (var provider in EpCatalog.ListCatalogProviders())
        {
            bool wanted = provider.Name.Contains("NvTensorRtRtx", StringComparison.OrdinalIgnoreCase)
                          || provider.Name.Contains("AMDGPU", StringComparison.OrdinalIgnoreCase);
            if (!wanted) continue;
            _ctx.Stats.Message = provider.ReadyState == "Ready" ? null : $"getting {provider.Name} ready";
            var (ok, detail) = EpCatalog.EnsureProviderAsync(provider.Name).GetAwaiter().GetResult();
            if (!ok) Console.Error.WriteLine($"warning: {provider.Name} is not available: {detail}");
        }
        _ctx.Stats.Message = null;

        var backends = EpCatalog.GetBackends();
        if (backends.Count == 0) throw new InvalidOperationException("ONNX Runtime reports no execution provider.");
        if (Options.BackendId is string wantedId)
            return backends.FirstOrDefault(b => b.Id.Equals(wantedId, StringComparison.OrdinalIgnoreCase))
                   ?? throw new InvalidOperationException($"Backend '{wantedId}' is not available. Available: {string.Join(", ", backends.Select(b => b.Id).Distinct())}.");
        return backends[0];
    }
}
