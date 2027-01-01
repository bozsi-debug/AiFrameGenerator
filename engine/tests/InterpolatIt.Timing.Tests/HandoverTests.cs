using InterpolatIt.Timing;

namespace InterpolatIt.Timing.Tests;

/// <summary>The output goes on without a break when only what is known about the source's rhythm changes.</summary>
public class HandoverTests
{
    private sealed record Shown(SortedDictionary<long, PlannedFrame> Frames, FrameScheduler Scheduler, CadenceEstimator Estimator, double LongestDelay);

    /// <summary>
    /// A film as a browser shows it: now and then a frame is a refresh or two late. Frames take time to make, one that is not
    /// ready in time is shown late, and the delay is controlled as in the presenter.
    /// </summary>
    private static Shown Play(double fps, double hz, int? target, double seconds, double late, int seed = 1, int factor = 2, bool followDisplay = false)
    {
        var random = new Random(seed);
        double p = 1 / hz;
        var clock = new VBlankClock(p);
        clock.Update(0, 0);
        var estimator = new CadenceEstimator(p);
        var scheduler = new FrameScheduler(clock, factor, manualTargetFps: target) { FixedSpacing = followDisplay ? 1 : 0 };
        var plan = new List<PlannedFrame>();
        var shown = new SortedDictionary<long, PlannedFrame>();
        double longest = 0, last = -1;
        bool started = false;
        for (int n = 0; n < fps * seconds; n++)
        {
            double captured = Math.Ceiling((0.0003 + n / fps) / p - 1e-9) * p;
            if (random.NextDouble() < late) captured += p * (random.NextDouble() < 0.3 ? 2 : 1);
            if (captured <= last) continue;
            last = captured;
            var stamp = estimator.Accept(captured);
            double now = captured + 0.004, ready = now + 0.003;
            if (!started && stamp.Mode != CadenceMode.Locked && n < 24) continue;
            started = true;
            plan.Clear();
            scheduler.OnSourceFrame(n, stamp, false, now, 0.008, estimator.MedianInterval, plan);
            foreach (var frame in plan)
            {
                if (frame.Kind == PlannedKind.Interpolated) ready += Math.Min(0.002, 0.6 * p);
                long at = frame.Refresh;
                while (ready > scheduler.Deadline(at)) at++;
                shown[at] = frame;
                if (at > frame.Refresh) scheduler.OnMiss(now);
                else scheduler.OnFrameReady(at, ready);
            }
            if (n % 12 == 0) scheduler.Control(now);
            if (captured > 5) longest = Math.Max(longest, scheduler.Delay);
        }
        return new Shown(shown, scheduler, estimator, longest);
    }

    /// <summary>Fewest pictures in any second, leaving out the first five seconds.</summary>
    private static int FewestInASecond(Shown run, double hz)
    {
        long[] at = [.. run.Frames.Keys.Where(v => v > run.Frames.Keys.First() + 5 * hz)];
        int fewest = int.MaxValue, from = 0;
        for (int i = 0; i < at.Length; i++)
        {
            while (at[i] - at[from] >= hz) from++;
            if (at[i] - at[0] >= hz) fewest = Math.Min(fewest, i - from + 1);
        }
        return fewest;
    }

    [Theory]
    [InlineData(144, 48)]           // before: 46 of 48, 58 of 60 and 115 of 120 in the worst second
    [InlineData(120, 48)]
    [InlineData(120, 60)]
    [InlineData(240, 120)]
    public void Losing_and_finding_the_cadence_costs_no_pictures(double hz, int target)
    {
        long handovers = 0;
        for (int seed = 1; seed <= 4; seed++)
        {
            var run = Play(24000 / 1001.0, hz, target, 120, late: 0.05, seed);
            Assert.True(FewestInASecond(run, hz) >= target - 1, $"{FewestInASecond(run, hz)} of {target} with seed {seed}");
            Assert.Equal(1, run.Scheduler.ReanchorCount);
            handovers += run.Scheduler.HandoverCount;
        }
        Assert.True(handovers > 4, $"{handovers} handovers: the source was too regular for this test");
    }

    [Theory]
    [InlineData(24000 / 1001.0, 120)]
    [InlineData(24000 / 1001.0, 144)]
    [InlineData(30000 / 1001.0, 120)]
    [InlineData(60000 / 1001.0, 240)]
    public void A_source_a_little_slower_than_the_display_still_fills_every_refresh(double fps, double hz)
    {
        // 23.976 x5 is 119.88: about every eight seconds one more picture is needed.
        var run = Play(fps, hz, null, 60, late: 0, followDisplay: true);
        Assert.Equal(PacingKind.Stepped, run.Scheduler.Mode.Kind);
        Assert.True(FewestInASecond(run, hz) >= (int)hz - 1, $"{FewestInASecond(run, hz)} of {hz}");
    }

    [Theory]
    [InlineData(24, 119.88)]
    [InlineData(30, 59.94)]
    [InlineData(30, 119.88)]
    [InlineData(60, 239.76)]
    public void A_source_a_little_faster_than_the_display_does_not_push_the_delay_up(double fps, double hz)
    {
        // The picture fell behind the sound by 240 to 300 ms within four minutes.
        var run = Play(fps, hz, null, 240, late: 0, followDisplay: true);
        Assert.Equal(PacingKind.Stepped, run.Scheduler.Mode.Kind);
        Assert.True(run.LongestDelay < 0.100, $"{run.LongestDelay * 1000:F0} ms");
    }

    [Theory]
    [InlineData(48)]
    [InlineData(null)]
    public void Content_never_runs_backwards_through_a_handover(int? target)
    {
        long handovers = 0;
        for (int seed = 1; seed <= 4; seed++)
        {
            var run = Play(24000 / 1001.0, 120, target, 120, late: 0.08, seed, followDisplay: target is null);
            handovers += run.Scheduler.HandoverCount;
            double before = double.NegativeInfinity;
            foreach (var frame in run.Frames.Values)
            {
                Assert.True(frame.ContentTime >= before - 0.006, $"{(before - frame.ContentTime) * 1000:F1} ms back at refresh {frame.Refresh}");
                if (frame.Kind == PlannedKind.Interpolated) Assert.InRange(frame.T, 0.01f, 0.99f);
                before = frame.ContentTime;
            }
        }
        Assert.True(handovers > 4, $"{handovers} handovers: the source was too regular for this test");
    }

    [Fact]
    public void A_pause_still_starts_the_plan_afresh()
    {
        var clock = new VBlankClock(1 / 120.0);
        clock.Update(0, 0);
        var estimator = new CadenceEstimator(1 / 120.0);
        var scheduler = new FrameScheduler(clock, 2, manualTargetFps: 48);
        var plan = new List<PlannedFrame>();
        double[] film = Sim.Captures(24, 120, 100);
        long before = 0;
        for (int n = 0; n < film.Length; n++)
        {
            double time = film[n] + (n >= 50 ? 2 : 0);
            var stamp = estimator.Accept(time);
            if (n == 50)
            {
                plan.Clear();
                before = scheduler.ReanchorCount;
            }
            scheduler.OnSourceFrame(n, stamp, false, time + 0.004, 0.006, estimator.MedianInterval, plan);
            if (n != 50) continue;
            Assert.Equal(before + 1, scheduler.ReanchorCount);
            Assert.DoesNotContain(plan, frame => frame.Kind == PlannedKind.Interpolated);
        }
    }

    [Fact]
    public void A_hole_in_the_film_is_not_taken_for_its_rhythm()
    {
        const double period = 1 / 24.0, p = 1 / 200.0;
        var clock = new VBlankClock(p);
        clock.Update(0, 0);
        var estimator = new CadenceEstimator(p);
        var scheduler = new FrameScheduler(clock, 2, manualTargetFps: 200);
        var plan = new List<PlannedFrame>();
        double known = double.NaN, longest = 0, usual = 0, time = 0;
        for (int n = 0; n < 300; n++)
        {
            time += n == 150 ? 4.9 * period : period;       // four frames missing, and the rest is off the old grid
            double captured = Math.Ceiling(time / p - 1e-9) * p;
            var stamp = estimator.Accept(captured);
            double now = estimator.PeriodFor(stamp, known);
            if (!(now > 0)) continue;
            known = now;
            scheduler.OnSourceFrame(n, stamp, false, captured + 0.004, 0.006, known, plan);
            if (n == 149) usual = scheduler.Delay;
            if (n > 150) longest = Math.Max(longest, scheduler.Delay);
        }
        Assert.InRange(longest, usual - 0.02, usual + 0.02);
    }

    [Fact]
    public void A_frame_left_out_of_the_plan_is_not_bridged()
    {
        var clock = new VBlankClock(1 / 120.0);
        clock.Update(0, 0);
        var scheduler = new FrameScheduler(clock, 2, manualTargetFps: 120);
        var plan = new List<PlannedFrame>();
        const double period = 1 / 24.0;
        for (int n = 0; n < 40; n++)
        {
            if (n == 20)
            {
                scheduler.Interrupt();
                continue;
            }
            scheduler.OnSourceFrame(n, new SourceStamp(n * period, n, CadenceMode.Locked, period, n == 0), false, n * period + 0.004, 0.006, period, plan);
        }
        Assert.DoesNotContain(plan, frame => frame.Kind == PlannedKind.Interpolated && frame.FrameA == 19);
        Assert.Contains(plan, frame => frame.Kind == PlannedKind.Interpolated && frame.FrameA == 21 && frame.FrameB == 22);
        for (int i = 1; i < plan.Count; i++) Assert.True(plan[i].Refresh > plan[i - 1].Refresh);
    }

    [Fact]
    public void A_cut_leaves_no_slot_empty_with_exact_timesteps()
    {
        var run = Sim.Schedule(Sim.Captures(24, 120, 200), 120, 5, cutBefore: n => n == 100);
        Assert.Equal(new PacingMode(PacingKind.Stepped, 5, 1), run.Scheduler.Mode);
        var around = run.Plan.Where(frame => frame.Refresh > run.Plan[^1].Refresh - 5 * 110).ToList();
        for (int i = 1; i < around.Count; i++) Assert.Equal(1, around[i].Refresh - around[i - 1].Refresh);
        // Nothing is made of the two shots: the last picture of the old one stays, then the new one begins.
        long first = run.Plan.First(frame => frame.FrameB == 100).Refresh;
        Assert.Equal([99, 99, 99, 100, 100, 100], run.Plan.Where(frame => frame.Refresh >= first - 3 && frame.Refresh < first + 3).Select(frame => frame.FrameA));
        Assert.DoesNotContain(run.Plan, frame => frame.Kind == PlannedKind.Interpolated && frame.FrameB == 100);
    }
}
