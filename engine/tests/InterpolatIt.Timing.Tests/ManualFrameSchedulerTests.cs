using InterpolatIt.Timing;

namespace InterpolatIt.Timing.Tests;

public class ManualFrameSchedulerTests
{
    [Theory]
    [InlineData(120, 48)]
    [InlineData(120, 50)]
    [InlineData(144, 60)]
    [InlineData(120, 72)]
    [InlineData(144, 96)]
    [InlineData(144, 100)]
    [InlineData(120, 120)]
    [InlineData(240, 144)]
    [InlineData(240, 192)]
    [InlineData(240, 200)]
    [InlineData(119.88, 50)]
    public void The_fixed_target_uses_the_nearest_vblank_for_each_output(double displayHz, int targetFps)
    {
        var (scheduler, clock, plan) = Schedule(displayHz, targetFps);

        Assert.Equal(PacingKind.Continuous, scheduler.Mode.Kind);
        Assert.Equal(targetFps, scheduler.Mode.ManualTargetFps);
        Assert.Equal(targetFps, PacingPolicy.OutputRate(scheduler.Mode, clock.Period), 7);
        Assert.False(PacingPolicy.IsManualTargetLimited(targetFps, clock.Period));

        double spacing = displayHz / targetFps;
        long first = plan[0].Refresh;
        for (int i = 1; i < plan.Count; i++)
        {
            long delta = plan[i].Refresh - plan[i - 1].Refresh;
            Assert.InRange(delta, (long)Math.Floor(spacing), (long)Math.Ceiling(spacing));
            Assert.InRange(plan[i].Refresh - first - i * spacing, -0.50001, 0.50001);
        }
        Assert.InRange((plan.Count - 1) * displayHz / (plan[^1].Refresh - first), targetFps - 0.03, targetFps + 0.03);
    }

    [Theory]
    [InlineData(59.94, 60)]
    [InlineData(119.88, 144)]
    [InlineData(144, 200)]
    public void The_effective_rate_is_limited_to_the_measured_display_rate(double displayHz, int targetFps)
    {
        var (scheduler, clock, plan) = Schedule(displayHz, targetFps);

        Assert.True(PacingPolicy.IsManualTargetLimited(targetFps, clock.Period));
        Assert.Equal(displayHz, PacingPolicy.OutputRate(scheduler.Mode, clock.Period), 7);
        for (int i = 1; i < plan.Count; i++)
            Assert.Equal(1, plan[i].Refresh - plan[i - 1].Refresh);
    }

    [Fact]
    public void The_fixed_target_ignores_the_source_multiplier_and_respects_scene_cuts()
    {
        var (_, _, original) = Schedule(120, 50, factor: 2);
        var (_, _, changed) = Schedule(120, 50, factor: 4, cutBefore: 50);
        Assert.Equal(original.Select(frame => frame.Refresh), changed.Select(frame => frame.Refresh));
        Assert.Contains(original, frame => frame.Kind == PlannedKind.Interpolated && frame.FrameB == 50);
        Assert.DoesNotContain(changed, frame => frame.Kind == PlannedKind.Interpolated && frame.FrameB == 50);
    }

    [Fact]
    public void The_display_placeholder_is_replaced_by_observed_vblank_intervals()
    {
        var clock = new VBlankClock(1.0 / 60);
        for (int refresh = 0; refresh < 30; refresh++)
            clock.Update(refresh, refresh / 200.0);
        Assert.False(clock.HasMeasuredPeriod);

        clock.Update(30, 30 / 200.0);
        Assert.True(clock.HasMeasuredPeriod);
        Assert.Equal(1.0 / 200, clock.Period, 9);

        clock.Reset(1.0 / 120);
        Assert.False(clock.HasMeasuredPeriod);
    }

    [Fact]
    public void Surplus_delay_after_a_late_restart_is_given_back_within_a_minute()
    {
        const double period = 1.0 / 24, display = 1.0 / 200;
        var clock = new VBlankClock(display);
        clock.Update(0, 0);
        var scheduler = new FrameScheduler(clock, 2, manualTargetFps: 200);
        var plan = new List<PlannedFrame>();
        // The first frame comes in 80 ms late, as after a stall, which sets a high delay.
        scheduler.OnSourceFrame(0, new SourceStamp(0, 0, CadenceMode.Locked, period, true), false, 0.080, 0.006, period, plan);
        double start = scheduler.Delay;
        for (int id = 1; id <= 24 * 90; id++)
        {
            double time = id * period, now = time + 0.004;
            plan.Clear();
            scheduler.OnSourceFrame(id, new SourceStamp(time, id, CadenceMode.Locked, period, false), false, now, 0.006, period, plan);
            foreach (var frame in plan) scheduler.OnFrameReady(frame.Refresh, now + 0.006);
            scheduler.Control(now);
        }
        // The least delay is one source period (41.7 ms) plus capture, generation and the present lead, about 62 ms.
        Assert.True(start > 0.090, $"start {start}");
        Assert.InRange(scheduler.Delay, 0.055, 0.075);
    }

    private static (FrameScheduler Scheduler, VBlankClock Clock, List<PlannedFrame> Plan) Schedule(
        double displayHz, int targetFps, int factor = 2, int cutBefore = -1)
    {
        const int sourceFps = 24;
        const double sourcePeriod = 1.0 / sourceFps;
        var clock = new VBlankClock(1.0 / displayHz);
        clock.Update(0, 0);
        var scheduler = new FrameScheduler(clock, factor, manualTargetFps: targetFps);
        var plan = new List<PlannedFrame>();
        for (int id = 0; id <= 24 * sourceFps; id++)
        {
            double time = id * sourcePeriod;
            var stamp = new SourceStamp(time, id, CadenceMode.Locked, sourcePeriod, id == 0);
            scheduler.OnSourceFrame(id, stamp, id == cutBefore, time + 0.004, 0.006, sourcePeriod, plan);
        }
        return (scheduler, clock, plan);
    }
}
