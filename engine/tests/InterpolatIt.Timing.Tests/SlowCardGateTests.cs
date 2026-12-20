namespace InterpolatIt.Timing.Tests;

public sealed class SlowCardGateTests
{
    private const double Step = 1.0 / 24;

    /// <summary>Feeds the same readings for <paramref name="seconds"/>, one per source frame.</summary>
    private static double Run(SlowCardGate gate, double from, double seconds, double inferenceMs, double sourceFps, double shownFps,
        bool measuring = true)
    {
        double time = from;
        for (; time < from + seconds; time += Step) gate.Update(time, measuring, inferenceMs, sourceFps, shownFps);
        return time;
    }

    [Fact]
    public void Intel_uhd_graphics_steps_aside_after_a_few_seconds()
    {
        // The shared benchmark: 50.4 ms per in-between frame, 22.1 of 72 FPS shown from a 24 FPS film.
        var gate = new SlowCardGate();
        double time = Run(gate, 0, SlowCardGate.Confirm - 0.2, 50.4, 24, 22.1);
        Assert.False(gate.Aside);
        Run(gate, time, 0.5, 50.4, 24, 22.1);
        Assert.True(gate.Aside);
        Assert.Equal(50.4, gate.AsideInferenceMs);
    }

    [Theory]
    [InlineData(5.2, 24, 72)]       // RTX 3050 Laptop with TensorRT
    [InlineData(9.1, 24, 72)]       // the same with DirectML
    [InlineData(38, 24, 47)]        // nearly at its limit, but 2x is still reached
    [InlineData(50.4, 24, 22.1, false)]     // too slow, but TensorRT is still being prepared
    public void Cards_that_still_gain_keep_generating(double inferenceMs, double sourceFps, double shownFps, bool measuring = true)
    {
        var gate = new SlowCardGate();
        Run(gate, 0, 30, inferenceMs, sourceFps, shownFps, measuring);
        Assert.False(gate.Aside);
    }

    [Fact]
    public void A_moment_of_strain_does_not_count()
    {
        var gate = new SlowCardGate();
        double time = 0;
        for (int i = 0; i < 10; i++)
        {
            time = Run(gate, time, SlowCardGate.Confirm - 1, 50, 24, 20);
            time = Run(gate, time, 0.5, 8, 24, 72);
        }
        Assert.False(gate.Aside);
    }

    [Fact]
    public void A_slower_source_brings_frame_generation_back()
    {
        // 20 ms is too slow for a 60 FPS video, and fast enough for a 24 FPS one.
        var gate = new SlowCardGate();
        double time = Run(gate, 0, SlowCardGate.Confirm + 1, 20, 60, 55);
        Assert.True(gate.Aside);
        Run(gate, time, 1, 20, 24, 0);
        Assert.False(gate.Aside);
    }

    [Fact]
    public void It_tries_once_more_after_a_minute_and_then_stays_aside()
    {
        var gate = new SlowCardGate();
        double time = Run(gate, 0, SlowCardGate.Confirm + 1, 50, 24, 22);
        Assert.True(gate.Aside);
        time = Run(gate, time, SlowCardGate.RetryAfter - 2, 50, 24, 0);
        Assert.True(gate.Aside);
        time = Run(gate, time, 3, 50, 24, 0);
        Assert.False(gate.Aside);                   // the try
        time = Run(gate, time, SlowCardGate.Confirm + 1, 50, 24, 22);
        Assert.True(gate.Aside);                    // failed at once
        time = Run(gate, time, 5 * SlowCardGate.RetryAfter, 50, 24, 0);
        Assert.True(gate.Aside);                    // no more tries

        gate.Reset();                               // switched off and on
        Assert.False(gate.Aside);
        Run(gate, time, 1, 50, 24, 22);
        Assert.False(gate.Aside);
    }

    [Fact]
    public void A_retry_that_works_keeps_generating()
    {
        // The load came from another application: after the minute the card keeps up again.
        var gate = new SlowCardGate();
        double time = Run(gate, 0, SlowCardGate.Confirm + 1, 50, 24, 22);
        time = Run(gate, time, SlowCardGate.RetryAfter + 1, 50, 24, 0);
        Assert.False(gate.Aside);
        Run(gate, time, 30, 6, 24, 72);
        Assert.False(gate.Aside);
    }
}
