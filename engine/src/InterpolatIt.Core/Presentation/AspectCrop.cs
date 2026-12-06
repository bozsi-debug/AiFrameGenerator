namespace InterpolatIt.Core.Presentation;

/// <summary>Optional centered presentation crop for fullscreen playback.</summary>
public enum AspectCropMode
{
    Off,
    Ultrawide21By9,
    Cinema235,
    Cinema239,
}

internal readonly record struct PictureArea(int X, int Y, int Width, int Height)
{
    public PictureArea Crop(AspectCropMode mode)
    {
        double aspect = mode switch
        {
            AspectCropMode.Ultrawide21By9 => 21.0 / 9,
            AspectCropMode.Cinema235 => 2.35,
            AspectCropMode.Cinema239 => 2.39,
            _ => 0,
        };
        if (aspect == 0) return this;

        int width = Math.Clamp((int)Math.Round(Height * aspect), 1, Width);
        int height = Math.Clamp((int)Math.Round(Width / aspect), 1, Height);
        if (Width - width <= 1 && Height - height <= 1) return this;
        return new PictureArea(X + (Width - width) / 2, Y + (Height - height) / 2, width, height);
    }
}

internal readonly record struct BarInsets(int Sides, int TopBottom)
{
    public PictureArea Apply(int width, int height)
        => new(Sides, TopBottom, width - 2 * Sides, height - 2 * TopBottom);
}

internal sealed class BlackBarDetection
{
    private const int MinimumObservations = 6;
    private const double ConfirmSeconds = 0.6;
    private const double ExpireSeconds = 0.4;
    private const double ReturnSeconds = 8;
    private const int InsetTolerance = 2;

    private BarInsets _observed;
    private int _observations;
    private double _first, _last;
    private double _confirm = ConfirmSeconds;

    public BarInsets Active { get; private set; }

    // Sample the outer 30% from each edge. Anything deeper is ambiguous and can be part of the picture.
    public static int ScanDepth(int length) => length * 3 / 10;

    public static BarInsets Find(ReadOnlySpan<uint> rows, ReadOnlySpan<uint> columns)
        => new(FindAxis(columns, rows.Length), FindAxis(rows, columns.Length));

    private static int FindAxis(ReadOnlySpan<uint> lines, int lineWidth)
    {
        int depth = ScanDepth(lines.Length);
        int first = Edge(lines, depth, lineWidth, false);
        int last = Edge(lines, depth, lineWidth, true);
        int minimum = Math.Max(4, lines.Length / 40);
        if (first < minimum || last < minimum || Math.Abs(first - last) > Math.Max(2, lines.Length / 360))
            return 0;
        return Math.Min(first, last) - 2;
    }

    private static int Edge(ReadOnlySpan<uint> lines, int depth, int lineWidth, bool reversed)
    {
        for (int offset = 0; offset < depth; offset++)
        {
            int position = reversed ? lines.Length - 1 - offset : offset;
            if (lines[position] == 0) continue;

            // A real bar ends at a broad picture edge. An isolated speck, caption or control inside it
            // invalidates that edge. Inspect a few adjacent lines so an antialiased edge can still qualify.
            for (int step = 0; step < 4 && offset + step < depth; step++)
            {
                int adjacent = reversed ? position - step : position + step;
                if (lines[adjacent] >= (uint)Math.Max(1, lineWidth / 6))
                    return offset;
            }
            return 0;
        }
        return 0;
    }

    /// <summary>Keeps the active bars while they are empty, also in a dark scene that shows no picture edge.</summary>
    public bool Confirm(ReadOnlySpan<uint> rows, ReadOnlySpan<uint> columns, double time)
    {
        if (Active == default) return false;
        if (rows[..Active.TopBottom].ContainsAnyExcept(0u) || rows[^Active.TopBottom..].ContainsAnyExcept(0u)
            || columns[..Active.Sides].ContainsAnyExcept(0u) || columns[^Active.Sides..].ContainsAnyExcept(0u))
        {
            // Subtitles or player controls in a bar. Stay out for a while instead of zooming with every line of dialogue.
            _confirm = ReturnSeconds;
            return false;
        }
        _last = time;
        return true;
    }

    public void Observe(BarInsets bars, double time)
    {
        if (time - _last > ExpireSeconds || bars == default)
            Reset();
        if (bars == default) return;

        if (_observations == 0 || !Matches(_observed, bars))
        {
            _observed = bars;
            _observations = 0;
            _first = time;
            Active = default;
        }
        if (bars.Sides < Active.Sides || bars.TopBottom < Active.TopBottom)
            Active = default;

        _observed = new BarInsets(Math.Min(_observed.Sides, bars.Sides), Math.Min(_observed.TopBottom, bars.TopBottom));
        _last = time;
        _observations++;
        if (_observations >= MinimumObservations && time - _first >= _confirm)
            Active = _observed;
    }

    public void Expire(double now)
    {
        if (now - _last > ExpireSeconds) Reset();
    }

    public void Reset()
    {
        Active = default;
        _observations = 0;
    }

    private static bool Matches(BarInsets a, BarInsets b)
        => (a.Sides == 0) == (b.Sides == 0) && (a.TopBottom == 0) == (b.TopBottom == 0)
            && Math.Abs(a.Sides - b.Sides) <= InsetTolerance && Math.Abs(a.TopBottom - b.TopBottom) <= InsetTolerance;
}
