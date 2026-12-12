using System.Runtime.InteropServices;
using InterpolatIt.Core.Native;
using Vortice.DXGI;

namespace InterpolatIt.Core.Presentation;

/// <summary>
/// The display's frame tick. On Windows 11 that is the compositor clock (DWM's frame tick, aligned to the display's
/// vblank). Windows 10 has no compositor clock API (DCompositionWaitForCompositorClock arrived with Windows 11), so
/// there the tick is the vblank of the display the target window is on, from DXGI.
/// </summary>
public static class DisplayClock
{
    /// <summary>True when Windows has the compositor clock API (Windows 11 and later).</summary>
    public static bool HasCompositorClock { get; private set; } = ProbeCompositorClock();

    /// <summary>Uses the Windows 10 path even where the compositor clock exists (for testing it on Windows 11).</summary>
    public static void UseDisplayVBlank() => HasCompositorClock = false;

    /// <summary>What the tick is taken from, for the diagnostics.</summary>
    public static string Source => HasCompositorClock ? "compositor clock" : "display vblank (Windows 10)";

    private static readonly object Gate = new();
    private static IDXGIOutput? _output;      // the Windows 10 fallback: the display whose vblank is waited for
    private static nint _monitor = -1;
    private static double _lastVBlank;

    /// <summary>
    /// Takes the tick from the display that shows most of <paramref name="window"/>. Only the Windows 10 fallback needs
    /// this (the compositor clock is one clock for the whole desktop); cheap when the window stays on the same display.
    /// </summary>
    public static void Follow(nint window)
    {
        if (HasCompositorClock) return;
        nint monitor = window == 0 ? 0 : User32.MonitorFromWindow(window, User32.MONITOR_DEFAULTTONEAREST);
        lock (Gate)
        {
            if (monitor == _monitor && _output is not null) return;
            _output?.Dispose();
            _output = FindOutput(monitor);
            _monitor = monitor;
        }
    }

    /// <summary>
    /// Waits for the next tick. Returns false when the wait failed or timed out (display off, session locked), in which
    /// case callers should back off instead of spinning.
    /// </summary>
    public static bool WaitForTick(uint timeoutMs = 100)
        => HasCompositorClock
            ? DComp.DCompositionWaitForCompositorClock(0, 0, timeoutMs) == 0 /* WAIT_OBJECT_0 */
            : WaitForVBlank();

    private static bool WaitForVBlank()
    {
        lock (Gate)
        {
            if (_output is null)
            {
                if (_monitor == -1) _monitor = 0;   // nothing followed yet: the primary display
                _output = FindOutput(_monitor);
                if (_output is null) { Thread.Sleep(10); return false; }
            }
            bool ok;
            try { _output.WaitForVBlank(); ok = true; }
            catch (SharpGen.Runtime.SharpGenException) { ok = false; }
            double now = Qpc.Now, since = now - _lastVBlank;
            _lastVBlank = now;
            if (ok && since >= 0.0005) return true;
            // A display that is off (or gone) can return at once; treat that as a failed wait and look it up again.
            _output.Dispose();
            _output = null;
            return false;
        }
    }

    /// <summary>The DXGI output of <paramref name="monitor"/>, or of the primary display when it is 0 or not found.</summary>
    private static IDXGIOutput? FindOutput(nint monitor)
    {
        try
        {
            using var factory = DXGI.CreateDXGIFactory1<IDXGIFactory1>();
            IDXGIOutput? primary = null;
            for (uint a = 0; factory.EnumAdapters1(a, out IDXGIAdapter1? adapter).Success; a++)
            {
                using (adapter)
                {
                    for (uint o = 0; adapter.EnumOutputs(o, out IDXGIOutput? output).Success; o++)
                    {
                        var desc = output.Description;
                        if (monitor != 0 && desc.Monitor == monitor)
                        {
                            primary?.Dispose();
                            return output;
                        }
                        // The primary display is the one at the desktop's origin.
                        if (primary is null && desc.AttachedToDesktop
                            && desc.DesktopCoordinates.Left == 0 && desc.DesktopCoordinates.Top == 0)
                            primary = output;
                        else
                            output.Dispose();
                    }
                }
            }
            return primary;
        }
        catch (SharpGen.Runtime.SharpGenException) { return null; }
    }

    private static bool ProbeCompositorClock()
    {
        if (!NativeLibrary.TryLoad("dcomp.dll", out nint library)) return false;
        try { return NativeLibrary.TryGetExport(library, "DCompositionWaitForCompositorClock", out _); }
        finally { NativeLibrary.Free(library); }
    }

    /// <summary>Measures the refresh period from the spacing of ticks (about a third of a second).</summary>
    public static double MeasureRefreshPeriod(int ticks = 40) => MeasureRefreshPeriod(out _, ticks);

    /// <summary>Returns the estimated period and whether enough ticks were observed to measure it.</summary>
    public static double MeasureRefreshPeriod(out bool measured, int ticks = 40)
    {
        var times = new List<double>(ticks + 1);
        for (int i = 0; i <= ticks; i++)
        {
            if (!WaitForTick()) break;
            times.Add(Qpc.Now);
        }
        measured = times.Count >= 8;
        if (!measured) return 1.0 / 60;
        // Median of the tick spacings rejects the odd late wake-up; then refine with the long baseline.
        var deltas = new double[times.Count - 1];
        for (int i = 1; i < times.Count; i++) deltas[i - 1] = times[i] - times[i - 1];
        Array.Sort(deltas);
        double median = deltas[deltas.Length / 2];
        double span = times[^1] - times[0];
        int periods = (int)Math.Round(span / median);
        return periods > 0 ? span / periods : median;
    }
}
