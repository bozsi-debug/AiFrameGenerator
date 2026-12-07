using InterpolatIt.Timing;

namespace InterpolatIt.Timing.Tests;

public class RepeatFilterTests
{
    /// <summary>Feeds frames and follows the pipeline: the period is the median spacing of the frames used lately.</summary>
    private static List<bool> Used(IEnumerable<(double Time, float Share, bool Identical)> frames)
    {
        var filter = new RepeatFilter();
        var used = new List<bool>();
        var times = new List<double>();
        foreach (var f in frames)
        {
            var gaps = times.Zip(times.Skip(1), (a, b) => b - a).TakeLast(9).Order().ToArray();
            double period = gaps.Length == 0 ? 0 : gaps[gaps.Length / 2];
            bool use = filter.Check(f.Share, f.Identical, f.Time, period) == RepeatKind.None;
            if (use) { filter.Use(f.Share, f.Time); times.Add(f.Time); }
            used.Add(use);
        }
        return used;
    }

    /// <summary>Film frames as a 200 Hz display shows them: 40 and 45 ms apart.</summary>
    private static double FilmTime(int i) => Math.Round(i / 24.0 * 200) / 200;

    [Fact]
    public void Every_film_frame_is_kept_when_a_busy_scene_turns_calm()
    {
        var random = new Random(5);
        var film = Enumerable.Range(0, 2400).Select(i =>
        {
            // Four seconds of action, then four of somebody standing still, over and over.
            bool calm = i / 96 % 2 == 1;
            return (FilmTime(i), calm ? 0.012f * random.NextSingle() : 0.15f + 0.3f * random.NextSingle(), false);
        });
        Assert.DoesNotContain(false, Used(film));
    }

    [Fact]
    public void Film_frames_that_change_little_now_and_then_are_kept()
    {
        var random = new Random(7);
        var film = Enumerable.Range(0, 5000).Select(i => (FilmTime(i), random.NextDouble() < 0.3 ? 0.002f : 0.2f, false));
        int dropped = Used(film).Count(use => !use);
        Assert.True(dropped <= 25, $"{dropped} of 5000 film frames dropped");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_30_fps_game_in_a_60_fps_stream_loses_its_copies(bool identical)
    {
        var used = Used(Enumerable.Range(0, 600).Select(i => (i / 60.0, i % 2 == 0 ? 0.2f : identical ? 0f : 0.004f, identical && i % 2 == 1)));
        Assert.All(Enumerable.Range(40, 560), i => Assert.Equal(i % 2 == 0, used[i]));
    }

    [Fact]
    public void Film_shown_with_2_3_pulldown_in_a_60_fps_stream_loses_its_copies()
    {
        int[] fresh = [0, 2];
        var used = Used(Enumerable.Range(0, 600).Select(i => (i / 60.0, fresh.Contains(i % 5) ? 0.2f : 0.004f, false)));
        Assert.All(Enumerable.Range(60, 540), i => Assert.Equal(fresh.Contains(i % 5), used[i]));
    }

    [Fact]
    public void A_toolbar_that_fades_between_film_frames_is_left_out()
    {
        var frames = Enumerable.Range(0, 200).SelectMany(i => i is > 100 and < 120
            ? new[] { (FilmTime(i), 0.2f, false), (FilmTime(i) + 0.015, 0.003f, false), (FilmTime(i) + 0.025, 0.003f, false) }
            : [(FilmTime(i), 0.2f, false)]).ToList();
        var used = Used(frames);
        for (int i = 0; i < frames.Count; i++) Assert.Equal(frames[i].Item2 > 0.1f, used[i]);
    }

    [Fact]
    public void A_paused_source_goes_quiet()
    {
        var used = Used(Enumerable.Range(0, 200).Select(i => (FilmTime(i), i < 100 ? 0.2f : 0f, i >= 100)));
        Assert.DoesNotContain(false, used.Take(105));
        Assert.DoesNotContain(true, used.Skip(115));
    }
}
