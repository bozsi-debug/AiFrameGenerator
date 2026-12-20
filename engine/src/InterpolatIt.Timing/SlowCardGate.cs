namespace InterpolatIt.Timing;

/// <summary>
/// Whether the graphics card is too slow for frame generation. When the AI alone needs nearly all the time for one
/// in-between frame per source frame, even 2x cannot be reached, and the output gains little or falls below the
/// source's own rate (measured on Intel UHD Graphics: 50 ms per in-between frame, 22 FPS shown of a 24 FPS film).
/// The window itself then looks better than the overlay, so the overlay steps aside.
/// </summary>
public sealed class SlowCardGate
{
    /// <summary>Share of the time the AI would need for one in-between frame per source frame, above which it is too slow.</summary>
    public const double BusyLimit = 0.9;

    /// <summary>Below this share the card keeps up again (the source's rate went down, from 60 to 24 FPS say).</summary>
    public const double BusyReturn = 0.7;

    /// <summary>Shown frames per source frame below which frame generation gains too little.</summary>
    public const double GainLimit = 1.2;

    /// <summary>Seconds both must hold before the overlay steps aside.</summary>
    public const double Confirm = 4;

    /// <summary>Seconds aside after which frame generation is tried once more: the load may have come from another
    /// application. When that try fails as well, the overlay stays aside until something changes.</summary>
    public const double RetryAfter = 60;

    private double _slowSince = double.NaN, _asideAt, _retriedAt = double.NegativeInfinity;
    private bool _stay;

    /// <summary>The overlay has stepped aside, and the window shows itself.</summary>
    public bool Aside { get; private set; }

    /// <summary>AI time per in-between frame when the overlay stepped aside.</summary>
    public double AsideInferenceMs { get; private set; }

    /// <summary>Forgets the verdict: the card is judged afresh (switched off and on, another window size).</summary>
    public void Reset()
    {
        Aside = _stay = false;
        _slowSince = double.NaN;
        _retriedAt = double.NegativeInfinity;
    }

    /// <param name="now">Seconds.</param>
    /// <param name="measuring">Frame generation is on screen with its final network: not while TensorRT is being
    /// prepared, nor while the automatic profile can still try a smaller network.</param>
    /// <param name="inferenceMs">AI time per in-between frame, as last measured.</param>
    /// <param name="sourceFps">The source's frame rate.</param>
    /// <param name="shownFps">Frames per second the display shows.</param>
    /// <returns><see cref="Aside"/>.</returns>
    public bool Update(double now, bool measuring, double inferenceMs, double sourceFps, double shownFps)
    {
        double busy = inferenceMs / 1000 * sourceFps;
        if (Aside)
        {
            if ((sourceFps > 0 && busy < BusyReturn) || (!_stay && now - _asideAt >= RetryAfter))
            {
                Aside = false;
                _retriedAt = now;
                _slowSince = double.NaN;
            }
            return Aside;
        }
        bool slow = measuring && sourceFps > 0 && busy > BusyLimit && shownFps < GainLimit * sourceFps;
        if (!slow)
        {
            _slowSince = double.NaN;
            return false;
        }
        if (double.IsNaN(_slowSince)) _slowSince = now;
        if (now - _slowSince < Confirm) return false;
        if (now - _retriedAt < 2 * Confirm + 1) _stay = true;      // the retry failed at once
        Aside = true;
        _asideAt = now;
        AsideInferenceMs = inferenceMs;
        return true;
    }
}
