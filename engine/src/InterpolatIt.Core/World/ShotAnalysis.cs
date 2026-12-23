namespace InterpolatIt.Core.World;

/// <summary>A rectangle of the window's picture, in pixels.</summary>
public readonly record struct PixelArea(int X, int Y, int Width, int Height);

/// <summary>What one small picture says compared with the one before it.</summary>
public readonly record struct ShotStep(double Time, double Difference, double ColourChange);

/// <summary>
/// The arithmetic behind <see cref="ShotHistory"/>, free of any graphics: how much a picture moved, where a shot
/// began, and which part of a window is the film.
/// </summary>
public static class ShotAnalysis
{
    /// <summary>A pixel has changed when a colour differs by more than this. A window's own parts do not differ at all.</summary>
    public const int Noise = 3;

    private const int HueBins = 16, ValueBins = 16;

    /// <summary>Mean difference (0 to 255) of two BGRA pictures of the same size; also marks where they differ.</summary>
    public static double Compare(ReadOnlySpan<byte> now, ReadOnlySpan<byte> before, Span<bool> changed)
    {
        long sum = 0;
        for (int i = 0, p = 0; p + 3 < now.Length; i++, p += 4)
        {
            int b = Math.Abs(now[p] - before[p]), g = Math.Abs(now[p + 1] - before[p + 1]), r = Math.Abs(now[p + 2] - before[p + 2]);
            sum += b + g + g + r;
            changed[i] = Math.Max(b, Math.Max(g, r)) > Noise;
        }
        return now.Length == 0 ? 0 : sum / (double)now.Length;          // four parts per pixel, as many as bytes
    }

    /// <summary>How sharp a picture is: the mean step between neighbours. A blurred frame of the same scene has less.</summary>
    public static double Sharpness(ReadOnlySpan<byte> bgra, int width, int height)
    {
        long sum = 0;
        for (int y = 1; y < height; y++)
            for (int x = 1, p = (y * width + 1) * 4; x < width; x++, p += 4)
            {
                int dx = bgra[p + 1] - bgra[p - 3], dy = bgra[p + 1] - bgra[p + 1 - width * 4];
                sum += dx * dx + dy * dy;
            }
        return width * height == 0 ? 0 : sum / (double)(width * height);
    }

    /// <summary>Share of the pixels in every bin of hue and brightness.</summary>
    public static float[] Histogram(ReadOnlySpan<byte> bgra)
    {
        var bins = new float[HueBins * ValueBins];
        int n = bgra.Length / 4;
        for (int p = 0; p + 3 < bgra.Length; p += 4)
        {
            int b = bgra[p], g = bgra[p + 1], r = bgra[p + 2], max = Math.Max(b, Math.Max(g, r)), min = Math.Min(b, Math.Min(g, r)), d = max - min;
            float hue = d == 0 ? 0 : max == r ? (g - b) / (float)d : max == g ? 2 + (b - r) / (float)d : 4 + (r - g) / (float)d;
            if (hue < 0) hue += 6;
            bins[Math.Min((int)(hue / 6 * HueBins), HueBins - 1) * ValueBins + max * ValueBins / 256]++;
        }
        for (int i = 0; i < bins.Length; i++) bins[i] /= Math.Max(n, 1);
        return bins;
    }

    public static double Distance(float[] a, float[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += Math.Abs(a[i] - b[i]);
        return sum;
    }

    /// <summary>
    /// Time of the first picture of the shot that the last step belongs to: the last jump that stands out from the
    /// movement around it, or negative infinity when there was none.
    /// </summary>
    public static double ShotStart(IReadOnlyList<ShotStep> steps)
    {
        for (int i = steps.Count - 1; i >= 0; i--)
            if (IsCut(steps, i)) return steps[i].Time;
        return double.NegativeInfinity;
    }

    /// <summary>The shot around a moment: times of its first picture and of the first picture that no longer belongs to it.</summary>
    public static (double Start, double End) ShotAround(IReadOnlyList<ShotStep> steps, double time)
    {
        double start = double.NegativeInfinity;
        for (int i = 0; i < steps.Count; i++)
        {
            if (!IsCut(steps, i)) continue;
            if (steps[i].Time > time) return (start, steps[i].Time);
            start = steps[i].Time;
        }
        return (start, double.PositiveInfinity);
    }

    private static bool IsCut(IReadOnlyList<ShotStep> steps, int i)
    {
        var step = steps[i];
        if (step.Difference <= 6 || step.ColourChange <= .25) return false;
        var near = new List<double>();
        for (int k = Math.Max(0, i - 6); k <= Math.Min(steps.Count - 1, i + 6); k++)
            if (k != i) near.Add(steps[k].Difference);
        near.Sort();
        double usual = near.Count == 0 ? 0 : near[near.Count / 2];
        return step.Difference > 2.5 * usual + 2;
    }

    /// <summary>
    /// Rows that hold one thin level line through at least half of the area, such as a player's progress bar. Such
    /// lines also occur in films; <see cref="WithoutControls"/> tells the two apart.
    /// </summary>
    public static int[] LevelLines(ReadOnlySpan<byte> bgra, int width, PixelArea area)
    {
        int away = Math.Max(3, area.Height / 180) + 2;
        var rows = new List<int>();
        for (int y = area.Y + away; y < area.Y + area.Height - away; y++)
        {
            int on = 0;
            for (int x = area.X + 1, p = (y * width + area.X + 1) * 4 + 1; x < area.X + area.Width; x++, p += 4)
            {
                int here = bgra[p], up = here - bgra[p - away * width * 4], down = here - bgra[p + away * width * 4];
                if (Math.Abs(here - bgra[p - 4]) < 10 && ((up > 12 && down > 12) || (up < -12 && down < -12))) on++;
            }
            if (on > area.Width * .5) rows.Add(y);
        }
        return [.. rows];
    }

    /// <summary>
    /// The picture nearest to the chosen one that shows no controls of the player: a level line that most pictures of
    /// the shot do not have at that height belongs to the controls, one that they all have belongs to the film.
    /// </summary>
    public static int WithoutControls(IReadOnlyList<(double Time, int[] Lines)> pictures, int chosen, double within = 2.5)
    {
        var others = Enumerable.Range(0, pictures.Count).Where(i => i != chosen).ToArray();
        var added = Added(pictures, chosen);
        if (added.Length == 0) return chosen;
        foreach (int i in others.OrderBy(i => Math.Abs(pictures[i].Time - pictures[chosen].Time)))
        {
            if (Math.Abs(pictures[i].Time - pictures[chosen].Time) > within) break;
            if (!added.Any(row => Has(pictures[i], row))) return i;
        }
        return chosen;
    }

    /// <summary>
    /// Whether a picture still shows what the player drew over the film while it was paused: its buttons, its bar, a
    /// shade. plain: the film's last picture before the pause, paused: the same moment with everything the player added.
    /// </summary>
    public static bool ShowsControls(ReadOnlySpan<byte> picture, ReadOnlySpan<byte> plain, ReadOnlySpan<byte> paused, int width, PixelArea area)
    {
        const int Drawn = 14, Same = 10;
        static int Apart(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, int p) => Math.Max(Math.Abs(a[p] - b[p]), Math.Max(Math.Abs(a[p + 1] - b[p + 1]), Math.Abs(a[p + 2] - b[p + 2])));
        int drawn = 0, there = 0;
        for (int y = area.Y; y < area.Y + area.Height; y += 2)
            for (int x = area.X, p = (y * width + area.X) * 4; x < area.X + area.Width; x += 2, p += 8)
            {
                if (Apart(paused, plain, p) <= Drawn) continue;
                drawn++;
                if (Apart(picture, paused, p) <= Same) there++;
            }
        return drawn > area.Width * area.Height / 4000 && there > drawn / 2;                // more than a mouse pointer
    }

    /// <summary>
    /// The pictures that show no controls of the player. All of them when that would leave less than half: then the
    /// lines belong to the film and move with the camera.
    /// </summary>
    public static IReadOnlyList<int> Clean(IReadOnlyList<(double Time, int[] Lines)> pictures)
    {
        int[] clean = [.. Enumerable.Range(0, pictures.Count).Where(i => Added(pictures, i).Length == 0)];
        return clean.Length * 2 >= pictures.Count ? clean : [.. Enumerable.Range(0, pictures.Count)];
    }

    private static bool Has((double Time, int[] Lines) picture, int row) => picture.Lines.Any(other => Math.Abs(other - row) <= 2);

    /// <summary>The level lines of a picture that most of the others do not have.</summary>
    private static int[] Added(IReadOnlyList<(double Time, int[] Lines)> pictures, int which)
        => pictures.Count < 2 ? [] : [.. pictures[which].Lines.Where(row => pictures.Where((_, i) => i != which).Count(other => Has(other, row)) < .6 * (pictures.Count - 1))];

    /// <summary>Cuts black borders that are part of the video itself (old series in a wide player) off the area.</summary>
    public static PixelArea WithoutBlackEdges(ReadOnlySpan<byte> bgra, int width, PixelArea area)
    {
        const double Most = .2;
        int left = area.X, top = area.Y, right = area.X + area.Width, bottom = area.Y + area.Height;
        while (left < area.X + area.Width * Most && Black(bgra, width, left, top, 1, bottom - top)) left++;
        while (right > area.X + area.Width * (1 - Most) && Black(bgra, width, right - 1, top, 1, bottom - top)) right--;
        while (top < area.Y + area.Height * Most && Black(bgra, width, left, top, right - left, 1)) top++;
        while (bottom > area.Y + area.Height * (1 - Most) && Black(bgra, width, left, bottom - 1, right - left, 1)) bottom--;
        int trim = left > area.X || right < area.X + area.Width ? 2 : 0, cut = top > area.Y || bottom < area.Y + area.Height ? 2 : 0;      // the soft edge
        return new PixelArea(left + (left > area.X ? trim : 0), top + (top > area.Y ? cut : 0),
            right - left - (left > area.X ? trim : 0) - (right < area.X + area.Width ? trim : 0),
            bottom - top - (top > area.Y ? cut : 0) - (bottom < area.Y + area.Height ? cut : 0));
    }

    private static bool Black(ReadOnlySpan<byte> bgra, int width, int x, int y, int columns, int rows)
    {
        int bright = 0;
        for (int v = y; v < y + rows; v++)
            for (int u = x, p = (v * width + x) * 4; u < x + columns; u++, p += 4)
                if (Math.Max(bgra[p], Math.Max(bgra[p + 1], bgra[p + 2])) > 24) bright++;
        return bright <= columns * rows / 50;
    }

    /// <summary>
    /// The film inside a window: the block of rows and columns where pictures of different moments differ. Title bars,
    /// a page around the player and black bars never do. Null when too little moves to tell.
    /// </summary>
    public static PixelArea? FilmArea(ReadOnlySpan<bool> changed, int width, int height)
    {
        var rows = new int[height];
        for (int y = 0; y < height; y++)
            for (int x = 0, p = y * width; x < width; x++, p++)
                if (changed[p]) rows[y]++;
        if (!Block(rows, out int top, out int bottom)) return null;
        var columns = new int[width];
        for (int y = top; y <= bottom; y++)
            for (int x = 0, p = y * width; x < width; x++, p++)
                if (changed[p]) columns[x]++;
        if (!Block(columns, out int left, out int right)) return null;
        var area = new PixelArea(left, top, right - left + 1, bottom - top + 1);
        return area.Width >= width / 5 && area.Height >= height / 5 ? area : null;
    }

    /// <summary>The longest stretch that is busy throughout; short quiet gaps (a dark or still part of the film) do not end it.</summary>
    private static bool Block(int[] counts, out int first, out int last)
    {
        first = last = -1;
        int peak = counts.Max();
        if (peak == 0) return false;
        double enough = Math.Max(2, peak * .06);
        int gap = Math.Max(4, counts.Length / 12), start = -1, end = -1;
        for (int i = 0; i <= counts.Length; i++)
        {
            bool busy = i < counts.Length && counts[i] >= enough;
            if (busy)
            {
                if (start < 0) start = i;
                end = i;
            }
            else if (start >= 0 && (i == counts.Length || i - end > gap))
            {
                if (first < 0 || end - start > last - first) (first, last) = (start, end);
                start = -1;
            }
        }
        return first >= 0;
    }

    /// <summary>
    /// Seconds that the film has stood still so far, after a picture with new movement has come at <paramref name="time"/>.
    /// <paramref name="moving"/>: film time (without pauses) of the movement before it, negative when there was none.
    /// </summary>
    public static double Stood(double stood, double time, double moving)
    {
        const double Pause = .5, Next = .04;
        double gap = time - stood - moving;
        return moving < 0 || gap <= Pause ? stood : stood + gap - Next;
    }

    /// <summary>
    /// Chooses up to <paramref name="near"/> pictures on one side of a moment. distances: seconds from the moment,
    /// nearest first. They are <paramref name="step"/> seconds apart where the shot is long enough; a short shot gives
    /// as many as it has, closer together.
    /// </summary>
    public static IReadOnlyList<int> Beside(IReadOnlyList<double> distances, int near, double step)
    {
        var chosen = new List<int>();
        double last = 0;
        for (int i = 0; i < distances.Count && chosen.Count < near; i++)
        {
            if (distances[i] - last < step * .75) continue;            // the sharpest pictures do not come at equal intervals
            chosen.Add(i);
            last = distances[i];
        }
        return chosen.Count == near ? chosen : Spread(distances.Count, near);
    }

    /// <summary>
    /// Chooses at most <paramref name="most"/> of the pictures, spread evenly over the shot; the last one is always kept.
    /// </summary>
    public static IReadOnlyList<int> Spread(int count, int most)
    {
        if (count <= most || most < 2) return [.. Enumerable.Range(Math.Max(0, count - most), Math.Min(count, most))];
        return [.. Enumerable.Range(0, most).Select(i => (int)Math.Round(i * (count - 1) / (double)(most - 1))).Distinct()];
    }
}
