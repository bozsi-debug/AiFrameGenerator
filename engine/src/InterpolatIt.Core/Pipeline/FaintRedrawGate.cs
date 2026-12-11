using InterpolatIt.Core.Gpu;

namespace InterpolatIt.Core.Pipeline;

/// <summary>
/// Recognises faint redraws between film frames: YouTube's ambient mode repaints a blurred glow around the player
/// about 15 times a second, and a page can animate something just as softly. Such a frame changes a small part of
/// the picture by a level or two and nothing clearly. Taken for a film frame, it makes a 24 FPS film look like
/// 33 to 40 FPS of uneven frames, and the cadence never locks (measured on a YouTube film in Comet: 24 film
/// frames and 15 glow redraws per second).
///
/// While the cadence is locked the off-grid gate drops these anyway. Before it locks they are dropped here, but
/// only while the window's own frames clearly change (motion that is playing): in a still scene the film frames
/// are faint themselves and must be kept, so the gate stands aside as soon as clear changes stop.
/// </summary>
public sealed class FaintRedrawGate
{
    /// <summary>A faint frame changes less of the picture than this, and no part of it clearly.</summary>
    public const float MaxChangedFraction = 0.15f;

    /// <summary>The window's clear changes count as playing motion for this long after the last one.</summary>
    public const double MotionHold = 0.25;

    /// <summary>Clear changes in a row before faint frames are dropped.</summary>
    public const int MotionFrames = 4;

    private int _clearInRow;
    private double _lastClear = double.NegativeInfinity;

    /// <summary>A frame that changes a small part of the picture by no more than re-compression noise.</summary>
    public static bool IsFaint(in FrameStats stats) =>
        stats.HasPrevious && stats.StrongTiles == 0 && stats.ChangedFraction < MaxChangedFraction;

    /// <summary>Before the cadence is locked: should this frame be dropped as a faint redraw?</summary>
    public bool ShouldDrop(in FrameStats stats, double time) =>
        IsFaint(stats) && _clearInRow >= MotionFrames && time - _lastClear <= MotionHold;

    /// <summary>Notes a frame that was accepted as a film frame.</summary>
    public void Accepted(in FrameStats stats, double time)
    {
        if (!stats.HasPrevious || IsFaint(stats)) return;      // faint frames say nothing about the motion
        if (stats.StrongTiles > 0)
        {
            _clearInRow = Math.Min(_clearInRow + 1, MotionFrames);
            _lastClear = time;
        }
        else _clearInRow = 0;                                   // a broad but soft change: a fade, keep everything
    }

    public void Reset()
    {
        _clearInRow = 0;
        _lastClear = double.NegativeInfinity;
    }
}
