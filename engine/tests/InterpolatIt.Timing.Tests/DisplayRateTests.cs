using InterpolatIt.Timing;

namespace InterpolatIt.Timing.Tests;

/// <summary>"Match display": an output frame on every refresh (or every n-th), whatever the source's rate.</summary>
public class DisplayRateTests
{
    private static Sim.Run Follow(double fps, double displayHz, int seconds = 6, Func<int, int>? spacingAt = null)
    {
        var captures = Sim.Captures(fps, displayHz, (int)(fps * seconds));
        return Sim.Schedule(captures, displayHz, factor: 2,
            beforeFrame: (scheduler, n, _) => scheduler.FixedSpacing = spacingAt?.Invoke(n) ?? 1);
    }

    private static IEnumerable<long> Gaps(IReadOnlyList<PlannedFrame> plan, long fromRefresh)
    {
        var tail = plan.Where(frame => frame.Refresh >= fromRefresh).ToList();
        for (int i = 1; i < tail.Count; i++) yield return tail[i].Refresh - tail[i - 1].Refresh;
    }

    [Theory]
    [InlineData(24, 144)]
    [InlineData(24, 240)]
    [InlineData(23.976, 165)]
    [InlineData(25, 200)]
    [InlineData(30, 144)]
    [InlineData(60, 200)]
    [InlineData(60, 165)]
    public void Every_refresh_gets_a_frame(double fps, double displayHz)
    {
        var run = Follow(fps, displayHz);
        long settled = run.Plan[^1].Refresh - (long)(3 * displayHz);
        Assert.All(Gaps(run.Plan, settled), gap => Assert.Equal(1, gap));
        Assert.Equal(displayHz, PacingPolicy.OutputRate(run.Scheduler.Mode, run.Clock.Period), 6);
        Assert.Null(run.Scheduler.Mode.ManualTargetFps);
    }

    [Theory]
    [InlineData(24, 144, 6)]
    [InlineData(24, 240, 10)]
    [InlineData(30, 120, 4)]
    public void A_source_that_divides_the_display_rate_gets_exact_timesteps(double fps, double displayHz, int factor)
    {
        var run = Follow(fps, displayHz);
        Assert.Equal(PacingKind.Stepped, run.Scheduler.Mode.Kind);
        Assert.Equal(factor, run.Scheduler.Mode.Factor);
        // (Once the cadence is known: the frames on the way from the free plan to the exact one are spread differently.)
        long locked = run.Frames.Last(frame => frame.Stamp.Discontinuity).Id;
        var steps = run.Plan.Where(frame => frame.Kind == PlannedKind.Interpolated && frame.FrameB > locked).Select(frame => Math.Round(frame.T * factor, 4)).Distinct();
        Assert.All(steps, k => Assert.Equal(Math.Round(k), k));
    }

    [Fact]
    public void Lowering_to_every_second_refresh_halves_the_rate_evenly()
    {
        const double hz = 144;
        var run = Follow(24, hz, seconds: 8, spacingAt: n => n < 96 ? 1 : 2);
        Assert.Equal(2, run.Scheduler.Mode.RefreshesPerFrame);
        Assert.Equal(72, PacingPolicy.OutputRate(run.Scheduler.Mode, run.Clock.Period), 6);
        long settled = run.Plan[^1].Refresh - (long)(3 * hz);
        Assert.All(Gaps(run.Plan, settled), gap => Assert.Equal(2, gap));
    }

    [Fact]
    public void A_manual_target_wins_over_the_fixed_spacing()
    {
        var clock = new VBlankClock(1.0 / 144);
        var scheduler = new FrameScheduler(clock, 2, manualTargetFps: 72) { FixedSpacing = 1 };
        var plan = new List<PlannedFrame>();
        scheduler.OnSourceFrame(0, new SourceStamp(0, 0, CadenceMode.Free, double.NaN, true), false, 0.004, 0.006, 1 / 24.0, plan);
        Assert.Equal(72, scheduler.Mode.ManualTargetFps);
    }

    [Theory]
    [InlineData(0, 144, 24, 1.4, false)]       // RTX 5080 at 144 Hz: plenty of room
    [InlineData(4, 144, 24, 1.4, false)]       // a few late frames are not a reason
    [InlineData(29, 144, 24, 1.4, true)]       // one in twenty missed over four seconds
    [InlineData(0, 240, 24, 4.0, true)]        // 216 inferences of 4 ms each second: 86%
    [InlineData(0, 200, 60, 3.0, false)]       // 140 of 3 ms: 42%
    public void The_card_is_judged_by_misses_and_by_inference_time(long missed, double target, double source, double inferenceMs, bool strained)
        => Assert.Equal(strained, PacingPolicy.DisplayRateStrained(missed, 4, target, source, inferenceMs));
}
