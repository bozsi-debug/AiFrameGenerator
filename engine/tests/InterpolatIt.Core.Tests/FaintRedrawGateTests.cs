using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Pipeline;

namespace InterpolatIt.Core.Tests;

public class FaintRedrawGateTests
{
    private const int Tiles = 1000;

    // Measured on a YouTube film in Comet: film frames change about 65 % of the tiles, clearly; the ambient
    // glow redraws between them change up to 6 % by about two levels.
    private static readonly FrameStats Film = new(true, 0.74f, 650, 400, Tiles, 0.99f);
    private static readonly FrameStats Glow = new(true, 0.008f, 58, 0, Tiles, 1f);
    private static readonly FrameStats Still = new(true, 0.01f, 30, 0, Tiles, 1f);        // a film frame of a still scene
    private static readonly FrameStats Fade = new(true, 0.03f, 900, 0, Tiles, 0.99f);     // broad, soft: a fade

    [Fact]
    public void A_glow_redraw_is_faint_and_a_film_frame_or_a_fade_is_not()
    {
        Assert.True(FaintRedrawGate.IsFaint(Glow));
        Assert.False(FaintRedrawGate.IsFaint(Film));
        Assert.False(FaintRedrawGate.IsFaint(Fade));
        Assert.False(FaintRedrawGate.IsFaint(Glow with { HasPrevious = false }));
    }

    [Fact]
    public void Glow_redraws_between_playing_film_frames_are_dropped()
    {
        var gate = new FaintRedrawGate();
        double t = 0;
        int dropped = 0, kept = 0;
        for (int i = 0; i < 48; i++)            // two seconds: 24 film frames and 15 glow redraws a second
        {
            t += 1 / 24.0;
            gate.Accepted(Film, t);
            if (i % 8 < 5)
            {
                if (gate.ShouldDrop(Glow, t + 0.02)) dropped++;
                else kept++;
            }
        }
        Assert.True(kept <= FaintRedrawGate.MotionFrames, $"{kept} glow redraws kept");      // only at the start
        Assert.True(dropped >= 25);
    }

    [Fact]
    public void Nothing_is_dropped_before_motion_was_seen()
    {
        var gate = new FaintRedrawGate();
        Assert.False(gate.ShouldDrop(Glow, 0.1));
        gate.Accepted(Film, 0.1);
        gate.Accepted(Film, 0.14);
        Assert.False(gate.ShouldDrop(Glow, 0.15));
    }

    [Fact]
    public void A_still_scene_keeps_its_frames_once_the_motion_stops()
    {
        var gate = new FaintRedrawGate();
        double t = 0;
        for (int i = 0; i < 10; i++) gate.Accepted(Film, t += 1 / 24.0);
        Assert.True(gate.ShouldDrop(Still, t + 0.04));               // could be a redraw right after motion
        double later = t + FaintRedrawGate.MotionHold + 0.01;
        Assert.False(gate.ShouldDrop(Still, later));                 // the scene has become still: keep its frames
    }

    [Fact]
    public void A_fade_stops_the_gate_at_once()
    {
        var gate = new FaintRedrawGate();
        double t = 0;
        for (int i = 0; i < 10; i++) gate.Accepted(Film, t += 1 / 24.0);
        gate.Accepted(Fade, t += 1 / 24.0);
        Assert.False(gate.ShouldDrop(Glow, t + 0.01));
    }

    [Fact]
    public void Reset_forgets_the_motion()
    {
        var gate = new FaintRedrawGate();
        double t = 0;
        for (int i = 0; i < 10; i++) gate.Accepted(Film, t += 1 / 24.0);
        gate.Reset();
        Assert.False(gate.ShouldDrop(Glow, t + 0.01));
    }

    // Measured on YouTube Shorts in Comet: the Short's frames change about 25 % of the window's tiles; the progress
    // bar under it redraws 0.1 % of them clearly, about four times a second.
    private static readonly FrameStats Short = new(true, 0.7f, 250, 150, Tiles, 0.99f);
    private static readonly FrameStats ProgressBar = new(true, 0.4f, 1, 1, Tiles, 1f);
    private static readonly FrameStats QuietShot = new(true, 0.2f, 60, 20, Tiles, 1f);   // a film frame with little motion

    [Fact]
    public void A_small_clear_redraw_is_minor_once_the_film_frames_are_known()
    {
        var gate = new FaintRedrawGate();
        Assert.False(gate.IsMinor(ProgressBar));                // nothing known about the film yet
        for (int i = 0; i < 8; i++) gate.Accepted(Short, i / 30.0);
        Assert.True(gate.IsMinor(ProgressBar));
        Assert.True(gate.ShouldDrop(ProgressBar, 8 / 30.0));
        Assert.False(gate.IsMinor(QuietShot));                  // a quarter of what the film changes is still film
        Assert.False(gate.IsMinor(Short));
    }

    [Fact]
    public void A_small_redraw_is_kept_when_nothing_else_moves()
    {
        var gate = new FaintRedrawGate();
        for (int i = 0; i < 8; i++) gate.Accepted(Short, i / 30.0);
        Assert.False(gate.ShouldDrop(ProgressBar, 8 / 30.0 + FaintRedrawGate.MotionHold + 0.05));
    }

    [Fact]
    public void Reset_forgets_the_size_of_the_film_frames()
    {
        var gate = new FaintRedrawGate();
        for (int i = 0; i < 8; i++) gate.Accepted(Short, i / 30.0);
        gate.Reset();
        Assert.False(gate.IsMinor(ProgressBar));
    }

    [Fact]
    public void A_frame_as_large_as_the_film_frames_looks_like_film_even_when_it_is_small()
    {
        // Measured on a Short whose moving part covers 11% of the window: its frames, a refresh late now and then.
        var small = new FrameStats(true, 0.48f, 110, 60, Tiles, 0.99f);
        var gate = new FaintRedrawGate();
        Assert.False(gate.LooksLikeFilm(small));                // nothing known yet
        for (int i = 0; i < 8; i++) gate.Accepted(small, i / 30.0);
        Assert.True(gate.LooksLikeFilm(small));
        Assert.False(gate.LooksLikeFilm(ProgressBar));
        Assert.False(gate.LooksLikeFilm(Glow));
        var subtitle = new FrameStats(true, 0.9f, 50, 40, Tiles, 0.99f);   // a subtitle line over a film of 65%
        for (int i = 0; i < 8; i++) gate.Accepted(Film, 1 + i / 24.0);
        Assert.False(gate.LooksLikeFilm(subtitle));
    }
}
