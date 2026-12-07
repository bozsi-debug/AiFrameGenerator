namespace InterpolatIt.Timing;

public enum RepeatKind { None, Identical, NearCopy }

/// <summary>
/// Finds captured frames that repeat the picture before them, without taking quiet film frames for repeats.
/// <para>
/// Why: a window does not only present its content. A 30 fps game sent as a 60 fps stream arrives with every picture
/// twice (the copies differ by a little compression noise), a toolbar fades, a caret blinks. Taken as content these
/// raise the apparent frame rate, and interpolating between a picture and its copy makes motion stop and go.
/// </para>
/// <para>
/// How little changed is not enough to tell. In a film an actor stands still and real frames change as little as a
/// copy does. Leaving one out tears a hole of a whole film frame into the schedule, which is worse than any copy. So a
/// frame with little change is only a repeat if it also comes at the wrong time, which is well before the next frame
/// is due, or as part of a regular pattern in which every single new picture is followed by copies.
/// </para>
/// </summary>
public sealed class RepeatFilter
{
    /// <summary>Largest share of strongly changed picture tiles in a near-copy.</summary>
    private const float NearCopyShare = 0.02f;

    /// <summary>... which must also be below this part of what is usual for the source.</summary>
    private const float NearCopyRelative = 0.25f;

    /// <summary>A frame this early, in source periods after the last one used, is between two content frames.</summary>
    private const double Early = 0.75;

    /// <summary>A picture that has not changed at all for this long is a paused source.</summary>
    private const double Still = 0.4;

    private const int HistorySize = 16, MinHistory = 8, GroupsToLearn = 4, LongestRun = 4;

    private readonly float[] _history = new float[HistorySize], _sorted = new float[HistorySize];
    private int _count, _next;
    private int _run, _lastRun, _groups;            // copies since the last new picture, in the group before, regular groups
    private double _lastUsed = double.NaN, _lastChange = double.NaN;

    /// <summary>Classifies the next captured frame. Call <see cref="Use"/> for each frame that is then used.</summary>
    /// <param name="strongShare">Share of the picture that changed strongly since the captured frame before.</param>
    /// <param name="identical">Nothing changed at all.</param>
    /// <param name="time">Capture time in seconds.</param>
    /// <param name="period">Source period in seconds, or NaN or 0 while unknown.</param>
    public RepeatKind Check(float strongShare, bool identical, double time, double period)
    {
        if (!identical || double.IsNaN(_lastChange)) _lastChange = time;
        if (!identical && (_count < MinHistory || strongShare >= NearCopyShare || strongShare >= NearCopyRelative * Typical()))
        {
            // A new picture. The group before it was regular if it had copies, and about as many as the one before that.
            bool regular = _run is > 0 and <= LongestRun && (_groups == 0 || Math.Abs(_run - _lastRun) <= 1);
            _groups = regular ? _groups + 1 : 0;
            if (_run > 0) _lastRun = _run;
            _run = 0;
            return RepeatKind.None;
        }

        _run++;
        bool early = period > 0 && time - _lastUsed < Early * period;
        bool pattern = _groups >= GroupsToLearn && _run <= _lastRun + 1;
        bool paused = identical && time - _lastChange > Still;
        return !early && !pattern && !paused ? RepeatKind.None : identical ? RepeatKind.Identical : RepeatKind.NearCopy;
    }

    /// <summary>Records a frame that is used.</summary>
    public void Use(float strongShare, double time)
    {
        _lastUsed = time;
        _history[_next] = strongShare;
        _next = (_next + 1) % HistorySize;
        if (_count < HistorySize) _count++;
    }

    /// <summary>Starts over with a frame of a new scene: how much moved before says nothing about it.</summary>
    public void Restart(double time)
    {
        Clear();
        _lastUsed = _lastChange = time;
    }

    public void Clear()
    {
        _count = _next = _run = _lastRun = _groups = 0;
        _lastUsed = _lastChange = double.NaN;
    }

    /// <summary>Upper quartile of the change in the frames used lately.</summary>
    private float Typical()
    {
        if (_count == 0) return 0f;
        Array.Copy(_history, _sorted, _count);
        Array.Sort(_sorted, 0, _count);
        return _sorted[Math.Min(_count - 1, _count * 3 / 4)];
    }
}
