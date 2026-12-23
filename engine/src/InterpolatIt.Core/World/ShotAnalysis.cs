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
        {
            var step = steps[i];
            if (step.Difference <= 6 || step.ColourChange <= .25) continue;
            var near = new List<double>();
            for (int k = Math.Max(0, i - 6); k <= Math.Min(steps.Count - 1, i + 6); k++)
                if (k != i) near.Add(steps[k].Difference);
            near.Sort();
            double usual = near.Count == 0 ? 0 : near[near.Count / 2];
            if (step.Difference > 2.5 * usual + 2) return step.Time;
        }
        return double.NegativeInfinity;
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
    /// Chooses at most <paramref name="most"/> of the pictures, spread evenly over the shot; the last one is always kept.
    /// </summary>
    public static IReadOnlyList<int> Spread(int count, int most)
    {
        if (count <= most) return [.. Enumerable.Range(0, count)];
        return [.. Enumerable.Range(0, most).Select(i => (int)Math.Round(i * (count - 1) / (double)(most - 1))).Distinct()];
    }
}
