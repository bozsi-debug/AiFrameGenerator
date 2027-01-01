namespace InterpolatIt.Timing;

/// <summary>
/// Turns accepted source frames into a plan: which output frame (a real frame, or an interpolation at timestep t)
/// becomes visible on which display refresh.
/// <para>
/// Planning happens when source frame B arrives, for the stretch between the previous frame A and B. Stepped
/// mode counts slots (slot = v0 + ((tick - tick0) * N + k) * m), so phases never flip on timing jitter;
/// continuous mode gives each output refresh the content time it stands for (time of refresh minus the
/// playback delay D). A manual target may alternate between adjacent whole-refresh spacings. A frame between
/// A and B can only be made once B is here, so D is at least the interpolation window plus capture latency,
/// generation time and the present lead.
/// </para>
/// </summary>
public sealed class FrameScheduler
{
    private readonly VBlankClock _clock;
    private readonly SlackController _slack = new();

    private PacingMode _mode;
    private bool _anchored;
    private long _prevId;
    private SourceStamp _prev;
    private long _lastPlanned = long.MinValue;
    private double _lastContent;            // content time of the picture planned last

    // stepped
    private long _tick0, _slot0, _nextIndex;
    private int _pendingShift;              // refreshes by which the slack controller wants the slots moved
    // continuous
    private long _nextSlot;
    private double _manualSlotRemainder;
    private double _delayTarget;            // both: the delay to keep

    public FrameScheduler(VBlankClock clock, int factor, int lag = 2, int? manualTargetFps = null)
    {
        if (manualTargetFps is int target)
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(target);
        _clock = clock;
        Factor = factor;
        Lag = lag;
        ManualTargetFps = manualTargetFps;
    }

    /// <summary>Requested multiplier N.</summary>
    public int Factor { get; set; }

    public int? ManualTargetFps { get; }

    /// <summary>Output on every <c>FixedSpacing</c>-th refresh whatever the source's rate (1 = the display's own
    /// rate), or 0 to choose the spacing from <see cref="Factor"/>. Ignored when a manual target is set. A change
    /// takes effect at the next source frame (which re-anchors the plan).</summary>
    public int FixedSpacing
    {
        get => _fixedSpacing;
        set => _fixedSpacing = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }

    private int _fixedSpacing;

    /// <summary>L: a frame presented during refresh interval u is the one on screen for refresh u + L. What a
    /// "refresh" is anchored to (the compositor's tick or the glass) is the caller's convention, as long as the
    /// source timestamps use the same one; the lag is measured, not assumed (see OnLagChanged).</summary>
    public int Lag { get; private set; }

    /// <summary>phi: position inside the refresh interval at which Present is called (0..1).</summary>
    public double Phase { get; set; } = 0.5;

    /// <summary>Safety margin kept between "frame ready" and its deadline.</summary>
    public double Guard { get; set; } = 0.001;

    /// <summary>Continuous mode shows the real frame when a slot is within this fraction of it. RIFE itself
    /// returns the nearest frame for timesteps below about 0.07, so nothing is lost and an inference is saved.</summary>
    public double Epsilon { get; set; } = 0.06;

    public PacingMode Mode => _mode;

    /// <summary>D: seconds between a source frame's timestamp and the refresh that shows it.</summary>
    public double Delay { get; private set; }

    /// <summary>Times the plan was started afresh. The picture stands still for about one source frame.</summary>
    public long ReanchorCount { get; private set; }

    /// <summary>Times the plan moved on to another timeline (the cadence was lost or found, the source changed its rate
    /// a little) without a break in the output.</summary>
    public long HandoverCount { get; private set; }

    public long SlipCount { get; private set; }

    /// <summary>Time between calling Present for a frame and the refresh that shows it.</summary>
    public double Lead => (Lag - Phase) * _clock.Period;

    /// <summary>A frame planned for <paramref name="refresh"/> must be complete on the GPU by this time.</summary>
    public double Deadline(long refresh) => _clock.TimeOf(refresh) - Lead;

    public void Reset()
    {
        _anchored = false;
        _lastPlanned = long.MinValue;
        _lastShownReal = -1;
        _slack.Clear();
    }

    /// <summary>A source frame was left out of the plan: the next one starts it afresh, because what lies between the frame
    /// planned last and that one is not known. What is planned already is still shown.</summary>
    public void Interrupt() => _anchored = false;

    /// <summary>
    /// Plans the output frames that source frame <paramref name="frameId"/> makes possible and appends them to
    /// <paramref name="plan"/> in refresh order.
    /// </summary>
    /// <param name="stamp">Result of <see cref="CadenceEstimator.Accept"/> for this frame.</param>
    /// <param name="cutBefore">A scene cut separates this frame from the previous one: nothing is interpolated across it.</param>
    /// <param name="now">Current time (the frame is in our hands and its analysis is done).</param>
    /// <param name="generation">Expected time from now until the first generated frame of a pair is ready (p95).</param>
    /// <param name="freePeriod">Median source interval, used as the period while the cadence is free.</param>
    public void OnSourceFrame(long frameId, in SourceStamp stamp, bool cutBefore, double now, double generation,
        double freePeriod, List<PlannedFrame> plan)
    {
        bool locked = stamp.Mode == CadenceMode.Locked;
        double period = locked ? stamp.Period : freePeriod;
        var mode = SelectMode(period, locked);

        if (!_anchored || stamp.Discontinuity || mode != _mode)
        {
            bool sameSlots = mode.Kind == PacingKind.Continuous && _mode.Kind == PacingKind.Continuous
                && mode.RefreshesPerFrame == _mode.RefreshesPerFrame && mode.ManualTargetFps == _mode.ManualTargetFps;
            PacingMode before = _mode;
            _mode = mode;
            if (CanHandOver(stamp, period, sameSlots, now, generation))
                HandOver(before, frameId, stamp, cutBefore, period, locked, sameSlots, now, generation, plan);
            else
                Reanchor(frameId, stamp, period, now, generation, plan);
            _prev = stamp;
            _prevId = frameId;
            return;
        }

        var a = _prev;
        long aId = _prevId;
        _prev = stamp;
        _prevId = frameId;

        if (_mode.Kind == PacingKind.Stepped)
            PlanStepped(aId, a, frameId, stamp, cutBefore, now, generation, plan);
        else
            PlanContinuous(aId, a, frameId, stamp, cutBefore, period, locked, plan);
    }

    private const double KeepUntilSlowerBy = 0.65, KeepUntilFasterBy = 0.45;

    private PacingMode SelectMode(double period, bool locked)
    {
        if (ManualTargetFps is int target)
            return PacingPolicy.Select(period, _clock.Period, Factor, locked, manualTargetFps: target);
        if (_fixedSpacing > 0)
            return PacingPolicy.Select(period, _clock.Period, Factor, locked, _fixedSpacing);

        // Keep the current slot spacing unless the exact value has clearly moved on: the measured periods wobble,
        // and 24 fps "x2" on 120 Hz sits exactly between two spacings (2.5 refreshes per output frame).
        // The band is lopsided on purpose. A slower output is only taken when the exact value is well past the
        // midpoint; a faster one already at the midpoint, because a tie goes to the faster output wherever the
        // source came from (a game stream dipping from 60 to 30 fps and recovering to 40 was left at 60 fps
        // output, 1.5 frames per source frame, where 120 fps was just as near).
        if (_anchored && period > 0)
        {
            double off = PacingPolicy.ExactRefreshesPerFrame(period, _clock.Period, Factor) - _mode.RefreshesPerFrame;
            if (off < KeepUntilSlowerBy && off > -KeepUntilFasterBy)
                return PacingPolicy.Select(period, _clock.Period, Factor, locked, _mode.RefreshesPerFrame);
        }
        return PacingPolicy.Select(period, _clock.Period, Factor, locked);
    }

    /// <summary>
    /// The least delay with which the frames between the previous source frame and <paramref name="b"/> can be ready.
    /// </summary>
    private double LeastDelay(in SourceStamp b, double period, double now, double generation)
    {
        double capture = now - b.Time;      // not clamped: a capture API may deliver a frame ahead of its timestamp
        return Math.Max(_clock.Period, Window(_mode, period) + capture + Math.Max(0, generation) + Lead + Guard);
    }

    /// <summary>Seconds of source time in which the pictures lie that one new source frame makes possible.</summary>
    private double Window(PacingMode mode, double period) => mode.Kind == PacingKind.Stepped
        ? period * (1.0 - 1.0 / mode.Factor) : period > 0 ? period : 1.0 / PacingPolicy.OutputRate(mode, _clock.Period);

    private void Reanchor(long frameId, in SourceStamp b, double period, double now, double generation, List<PlannedFrame> plan)
    {
        double minDelay = Math.Max(_clock.Period, LeastDelay(b, period, now, generation) + 0.5 * _clock.Period);

        if (_mode.Kind == PacingKind.Stepped)
        {
            _slot0 = Math.Max(_clock.FirstAtOrAfter(b.Time + minDelay), _lastPlanned == long.MinValue ? long.MinValue : _lastPlanned + 1);
            _tick0 = b.Tick;
            _nextIndex = 1;
            _pendingShift = 0;
            Delay = _delayTarget = _clock.TimeOf(_slot0) - b.Time;
            Emit(plan, _slot0, PlannedKind.Real, frameId, frameId, 0f, b.Time);
        }
        else
        {
            // Put a slot exactly on this frame: the cycle of timesteps then contains the real frames themselves
            // (25 fps at 60 fps output repeats twelve phases; anchored anywhere else, none of them is a real
            // frame and the two nearest ones collapse onto the same picture).
            _nextSlot = _clock.FirstAtOrAfter(b.Time + minDelay);
            if (_lastPlanned != long.MinValue && _nextSlot <= _lastPlanned) _nextSlot = _lastPlanned + 1;
            Delay = _delayTarget = _clock.TimeOf(_nextSlot) - b.Time;
            _manualSlotRemainder = 0.5;    // round each cumulative slot position to the closest refresh
        }
        _anchored = true;
        _slack.Clear();
        ReanchorCount++;
    }

    /// <summary>A gap in the source of up to this many periods is bridged when the plan changes over.</summary>
    private const double LongestBridge = 1.75;

    /// <summary>Seconds of delay beyond the least that are given back by gliding.</summary>
    private const double LongestGlide = 0.060;

    /// <summary>
    /// Whether the plan can go over to a new timeline without a break: the source itself plays on, and only what is known
    /// about its rhythm has changed. (Films in a browser lose and find their cadence every few seconds when it presents
    /// frames a refresh late. Starting afresh each time left out the pictures of a whole source frame: 48 FPS fell to
    /// 45, 60 to 56 and 120 to 113 for a second.)
    /// </summary>
    private bool CanHandOver(in SourceStamp b, double period, bool sameSlots, double now, double generation)
    {
        if (!_anchored || _lastPlanned == long.MinValue) return false;
        double usual = Math.Max(period > 0 ? period : 0, _prev.Period > 0 ? _prev.Period : 0);
        double gap = b.Time - _prev.Time;
        if (!(usual > 0 && gap > 0 && gap <= LongestBridge * usual)) return false;
        // Slots that go on as they are can only glide to another delay, at ten milliseconds per second. One that is far too
        // short (the source became slower) or far too long (the plan was made after a stall) has to be put right at once.
        double spare = Delay - LeastDelay(b, period > 0 ? period : usual, now, generation);
        return !sameSlots || (spare >= -_clock.Period && spare <= LongestGlide);
    }

    private void HandOver(PacingMode before, long frameId, in SourceStamp b, bool cut, double period, bool locked, bool sameSlots, double now,
        double generation, List<PlannedFrame> plan)
    {
        if (!(period > 0)) period = _prev.Period > 0 ? _prev.Period : b.Time - _prev.Time;
        double least = LeastDelay(b, period, now, generation) + 0.5 * _clock.Period;
        HandoverCount++;
        _pendingShift = 0;
        if (sameSlots)
        {
            // The slots go on as they are. The delay glides to where slots and real frames meet again (see Reanchor),
            // and far more of it than needed is given back.
            _delayTarget = Math.Min(_delayTarget, least + SurplusRefreshes * _clock.Period);
            PlanContinuous(_prevId, _prev, frameId, b, cut, period, locked, plan);
            double spacing = SlotSpacing();
            double position = _nextSlot + (_mode.ManualTargetFps.HasValue ? _manualSlotRemainder - 0.5 : 0);
            double wanted = _nextSlot + (b.Time + _delayTarget - _clock.TimeOf(_nextSlot)) / _clock.Period;
            double aligned = _delayTarget + (position + Math.Round((wanted - position) / spacing) * spacing - wanted) * _clock.Period;
            while (aligned < least) aligned += spacing * _clock.Period;
            _delayTarget = aligned;
            return;
        }

        // What the delay has in reserve was found out by measuring, so it is kept.
        double delay = Math.Clamp(Delay + Window(_mode, period) - Window(before, period), least, least + SurplusRefreshes * _clock.Period);
        long slot = Math.Max(_lastPlanned + 1, _clock.FirstAtOrAfter(b.Time + delay - 0.5 * _clock.Period));
        Bridge(slot, _prevId, _prev, frameId, b, cut, period, now, generation, plan);
        Delay = _delayTarget = _clock.TimeOf(slot) - b.Time;
        _slack.Clear();
        if (_mode.Kind == PacingKind.Stepped)
        {
            _slot0 = slot;
            _tick0 = b.Tick;
            _nextIndex = 1;
            Emit(plan, slot, PlannedKind.Real, frameId, frameId, 0f, b.Time);
        }
        else
        {
            _nextSlot = slot;
            _manualSlotRemainder = 0.5;
        }
    }

    /// <summary>
    /// Plans the pictures between the one planned last and frame B, which gets the slot <paramref name="slotB"/>: as evenly
    /// as whole refreshes allow, whatever the two slots are apart.
    /// </summary>
    private void Bridge(long slotB, long aId, in SourceStamp a, long bId, in SourceStamp b, bool cut, double period, double now,
        double generation, List<PlannedFrame> plan)
    {
        int m = Math.Max(1, _mode.RefreshesPerFrame);
        // What cannot be ready any more is left out (B came late), and no more than a period and a half is caught up.
        long from = Math.Max(_lastPlanned, _clock.FirstAtOrAfter(now + 0.5 * Math.Max(0, generation) + Lead) - m);
        long distance = slotB - from;
        int count = (int)Math.Round((double)distance / m);
        double start = Math.Clamp(_lastContent, b.Time - 1.5 * period, b.Time);
        double gap = b.Time - a.Time;
        for (int i = 1; i < count; i++)
        {
            long v = from + (long)Math.Round((double)i * distance / count);
            double sigma = start + (b.Time - start) * (v - from) / distance;
            double t = (sigma - a.Time) / gap;
            if (cut) t = t >= 0.5 ? 1 : 0;
            if (t <= Epsilon)
                Emit(plan, v, PlannedKind.Real, aId, aId, 0f, Math.Min(sigma, a.Time));
            else if (t >= 1 - Epsilon)
                Emit(plan, v, PlannedKind.Real, bId, bId, 0f, b.Time);
            else
                Emit(plan, v, PlannedKind.Interpolated, aId, bId, (float)t, sigma);
        }
    }

    private void PlanStepped(long aId, in SourceStamp a, long bId, in SourceStamp b, bool cut, double now, double generation,
        List<PlannedFrame> plan)
    {
        int n = _mode.Factor, m = _mode.RefreshesPerFrame;
        long indexB = (b.Tick - _tick0) * n;            // slot index on which B itself is shown

        // The source is rarely an exact divisor of the display's rate: 23.976 FPS x5 is 119.88, and a 120 Hz display needs
        // one more picture every eight seconds. The slots then move by a refresh, and the frames between A and B are spread
        // over the longer (or shorter) stretch. (Waiting for frames to come late instead cost five of them each time.)
        double delay = _clock.TimeOf(_slot0 + indexB * m) - b.Time;
        int shift = _pendingShift;
        if (shift == 0 && Math.Abs(delay - _delayTarget) > 0.75 * _clock.Period)
            shift = (int)Math.Round((_delayTarget - delay) / _clock.Period);
        _pendingShift = 0;
        if (shift != 0)
        {
            _slot0 += shift;
            long slotB = _slot0 + indexB * m;
            Bridge(slotB, aId, a, bId, b, cut, b.Period, now, generation, plan);
            Emit(plan, slotB, PlannedKind.Real, bId, bId, 0f, b.Time);
            _nextIndex = indexB + 1;
            Delay = _clock.TimeOf(slotB) - b.Time;
            return;
        }

        for (long j = _nextIndex; j <= indexB; j++)
        {
            long k = j - (indexB - n);                  // position inside the last source interval before B
            long refresh = _slot0 + j * m;
            if (k <= 0) continue;                       // dropped-frame gap: A stays
            if (k == n || (cut && 2 * k >= n))
                Emit(plan, refresh, PlannedKind.Real, bId, bId, 0f, b.Time);
            else if (cut)                               // the first half before a cut is A's: shown again, as with a fixed rate
                Emit(plan, refresh, PlannedKind.Real, aId, aId, 0f, a.Time);
            else
                Emit(plan, refresh, PlannedKind.Interpolated, aId, bId, (float)k / n, b.Time - (n - k) * b.Period / n);
        }
        _nextIndex = indexB + 1;
        Delay = delay;
    }

    private void PlanContinuous(long aId, in SourceStamp a, long bId, in SourceStamp b, bool cut, double period,
        bool locked, List<PlannedFrame> plan)
    {
        double outputPeriod = 1.0 / PacingPolicy.OutputRate(_mode, _clock.Period);
        double spacing = SlotSpacing();
        double gap = b.Time - a.Time;
        double maxWindow = period > 0 ? (locked ? 1.25 : 1.5) * period : gap;
        double window = cut ? 0 : Math.Min(gap, maxWindow);     // only the last `window` before B is interpolated
        // Nothing is made across a scene cut. The cut itself comes halfway: A holds for the first half, B already
        // shows for the second. (Held for the whole interval, the old shot stood still for a full source frame -
        // 33 ms at 30 FPS - in the middle of smooth motion, which stood out at every cut.)
        double cutAt = cut ? b.Time - 0.5 * Math.Min(gap, maxWindow) : double.PositiveInfinity;

        long v = _nextSlot;
        for (; ; v += NextSlotSpacing(spacing))
        {
            double sigma = _clock.TimeOf(v) - Delay;            // content time this slot stands for
            if (sigma > b.Time + 1e-7) break;
            double t = window > 0 ? (sigma - (b.Time - window)) / window : sigma >= cutAt - 1e-7 ? 1 : 0;
            if (t <= Epsilon)
                Emit(plan, v, PlannedKind.Real, aId, aId, 0f, a.Time);
            else if (t >= 1 - Epsilon)
                Emit(plan, v, PlannedKind.Real, bId, bId, 0f, b.Time);
            else
                Emit(plan, v, PlannedKind.Interpolated, aId, bId, (float)t, sigma);
        }
        _nextSlot = v;

        // Approach the target delay gradually: a jump would be visible as a time warp. One percent slower or faster is not.
        double step = Math.Max(0.02 * outputPeriod, 0.01 * Math.Min(gap, maxWindow));
        Delay += Math.Clamp(_delayTarget - Delay, -step, step);
    }

    /// <summary>Refreshes from one output frame to the next; a manual target need not be a whole number.</summary>
    private double SlotSpacing() => _mode.ManualTargetFps.HasValue
        ? 1.0 / PacingPolicy.OutputRate(_mode, _clock.Period) / _clock.Period : _mode.RefreshesPerFrame;

    private int NextSlotSpacing(double spacing)
    {
        if (!_mode.ManualTargetFps.HasValue) return _mode.RefreshesPerFrame;

        // Carry only the fractional part so the long-run rate matches the request even when the display
        // cannot show all the output frames at equal intervals. At the display limit spacing is one.
        double withRemainder = spacing + _manualSlotRemainder;
        int whole = Math.Max(1, (int)Math.Floor(withRemainder + 1e-9));
        _manualSlotRemainder = withRemainder - whole;
        return whole;
    }

    private void Emit(List<PlannedFrame> plan, long refresh, PlannedKind kind, long a, long b, float t, double contentTime)
    {
        if (refresh <= _lastPlanned) return;        // after a slip two frames may want the same slot: keep the first
        plan.Add(new PlannedFrame(refresh, kind, a, b, t, contentTime));
        _lastPlanned = refresh;
        _lastContent = contentTime;
        _lastShownReal = kind == PlannedKind.Real ? a : -1;
    }

    private long _lastShownReal = -1;       // id of the real frame planned last, or -1 when the last one is generated

    /// <summary>
    /// The source has gone quiet (a paused video, a stalled stream). The last picture that was planned may be an
    /// in-between frame, or a real frame older than the newest; this plans the newest real frame for the next
    /// free refresh so that what stays on screen is what the window itself shows. Returns false when that is
    /// already the case.
    /// </summary>
    public bool Flush(double now, out PlannedFrame frame)
    {
        frame = default;
        if (!_anchored || _lastShownReal == _prevId) return false;
        long refresh = Math.Max(_lastPlanned + 1, _clock.FirstAtOrAfter(now + Lead + Guard) + 1);
        frame = new PlannedFrame(refresh, PlannedKind.Real, _prevId, _prevId, 0f, _prev.Time);
        _lastPlanned = refresh;
        _lastContent = _prev.Time;
        _lastShownReal = _prevId;
        return true;
    }

    // ------------------------------------------------------------------ feedback

    /// <summary>A planned frame finished rendering at <paramref name="readyTime"/>.</summary>
    public void OnFrameReady(long refresh, double readyTime) => _slack.AddSlack(readyTime, Deadline(refresh) - readyTime);

    /// <summary>The presenter had a slot with a plan but the frame was not ready.</summary>
    public void OnMiss(double now) => _slack.AddMiss(now);

    /// <summary>Call a few times per second. Returns the slip applied in refreshes (0, +1 or -1).</summary>
    public int Control(double now)
    {
        if (!_anchored) return 0;
        if (_slack.MissesInShortWindow(now) >= 2 || _slack.MinSlack(now, SlackController.ShortWindow) < Guard)
        {
            // The delay asked for last time is not there yet: what is late now says nothing about it.
            if (_mode.Kind == PacingKind.Continuous && _delayTarget - Delay > 0.5 * _clock.Period) return 0;
            // More delay stops helping at some point (and the frames waiting for their refresh have to be kept
            // somewhere): beyond the limit, late frames are simply late.
            if (Delay + _clock.Period > MaxDelay) return 0;
            // Delay that was given back and is needed again within a few calm periods: the spare slack was only
            // spare between two hiccups. Wait twice as long before trying that again - every slip is a visible
            // hitch, a refresh of extra delay is not.
            if (_lastSlip < 0 && now - _lastSlipTime < 4 * CalmPeriod) CalmPeriod = Math.Min(2 * CalmPeriod, MaxCalmPeriod);
            return Slip(+1, now);
        }
        if (_slack.HistorySeconds(now) >= CalmPeriod && _slack.MinSlackSinceClear > Guard + _clock.Period + 0.001)
            return Slip(-1, now);
        // Far more delay than needed, typically after a restart that followed a stall. Continuous pacing glides the
        // delay instead of stepping it, so it can be given back sooner: the picture otherwise lags the sound by that
        // much for minutes. Some refreshes of slack stay, so this stops well above the delay that is needed.
        if (_mode.Kind == PacingKind.Continuous && _slack.HistorySeconds(now) >= SurplusPeriod
            && _slack.MinSlackSinceClear > Guard + SurplusRefreshes * _clock.Period + 0.001)
            return Slip(-1, now);
        return 0;
    }

    /// <summary>Seconds of uninterrupted spare slack required before a refresh of delay is given back. Long enough
    /// to have seen the GPU in both of its moods: at light load it clocks down after some ten seconds and the
    /// same inference then takes twice as long.</summary>
    public double CalmPeriod { get; private set; } = InitialCalmPeriod;

    public const double InitialCalmPeriod = 30;

    public const double MaxCalmPeriod = 320;

    /// <summary>Seconds of slack, and refreshes of it beyond the guard, after which surplus delay is given back.</summary>
    public const double SurplusPeriod = 3;
    public const int SurplusRefreshes = 3;

    /// <summary>The slack controller never pushes the playback delay beyond this many seconds.</summary>
    public double MaxDelay { get; set; } = 0.125;

    private int _lastSlip;
    private double _lastSlipTime = double.NegativeInfinity;

    private int Slip(int refreshes, double now)
    {
        _delayTarget += refreshes * _clock.Period;          // whole refreshes keep the slots aligned with the frames
        if (_mode.Kind == PacingKind.Stepped) _pendingShift += refreshes;
        _slack.Clear();
        _lastSlip = refreshes;
        _lastSlipTime = now;
        SlipCount++;
        return refreshes;
    }

    /// <summary>The measured present-to-display lag changed (e.g. composed flip to independent flip).</summary>
    public void OnLagChanged(int newLag)
    {
        int delta = newLag - Lag;
        if (delta == 0) return;
        Lag = newLag;
        if (_anchored && _mode.Kind == PacingKind.Stepped)
        {
            _slot0 += delta;                                // keep present times, move visibility
            _delayTarget += delta * _clock.Period;
        }
        _slack.Clear();
    }
}
