using System.Runtime.InteropServices;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Native;
using InterpolatIt.Core.Recording;
using Vortice.Direct3D11;
using Vortice.DXGI;

namespace InterpolatIt.ScreenProbe;

internal static unsafe class AvProbe
{
    private const int Block = 160;
    private const int SampleRate = ProcessAudioCapture.SampleRate;
    private const double Tone = 1800;
    private const double MaxPairSeconds = 0.30;

    public static int Run(uint processId, int x, int y, double seconds)
    {
        using var audio = ProcessAudioCapture.Start(processId);
        using var gpu = GpuDevice.Create();
        using var dxgi = gpu.Device.QueryInterface<IDXGIDevice>();
        using var adapter = dxgi.GetAdapter();
        using var output = FindOutput(adapter, ref x, ref y);
        using var desktop = output.DuplicateOutput(gpu.Device);
        using var pixel = gpu.Device.CreateTexture2D(new Texture2DDescription(Format.B8G8R8A8_UNorm, 1, 1,
            1, 1, BindFlags.None, ResourceUsage.Staging, CpuAccessFlags.Read));
        var area = new Vortice.Mathematics.Box(x, y, 0, x + 1, y + 1, 1);
        var visuals = new List<double>();
        var tones = new List<double>();
        var cos = Enumerable.Range(0, Block).Select(i => Math.Cos(2 * Math.PI * Tone * i / SampleRate)).ToArray();
        var sin = Enumerable.Range(0, Block).Select(i => Math.Sin(2 * Math.PI * Tone * i / SampleRate)).ToArray();
        bool seenDark = false, previousVisual = false;
        double lastTone = double.NegativeInfinity;
        double end = Qpc.Now + seconds;
        while (Qpc.Now < end)
        {
            audio.Drain((data, frames, time, silent) =>
            {
                if (silent) return;
                ReadOnlySpan<short> samples = MemoryMarshal.Cast<byte, short>(data);
                for (int first = 0; first + Block <= frames; first += Block)
                {
                    double real = 0, imaginary = 0;
                    for (int i = 0; i < Block; i++)
                    {
                        double sample = samples[(first + i) * 2] / 32768.0;
                        real += sample * cos[i];
                        imaginary += sample * sin[i];
                    }
                    double amplitude = 2 * Math.Sqrt(real * real + imaginary * imaginary) / Block;
                    if (amplitude < 0.02) continue;
                    double current = time + (first + Block / 2.0) / SampleRate;
                    if (current - lastTone > 0.35) tones.Add(current);
                    lastTone = current;
                }
            });

            var result = desktop.AcquireNextFrame(6, out OutduplFrameInfo frame, out IDXGIResource? resource);
            if (result.Failure) continue;
            try
            {
                if (frame.LastPresentTime == 0) continue;
                using var image = resource!.QueryInterface<ID3D11Texture2D>();
                gpu.Context.CopySubresourceRegion(pixel, 0, 0, 0, 0, image, 0, area);
            }
            finally
            {
                resource?.Dispose();
                desktop.ReleaseFrame();
            }
            var mapped = gpu.Context.Map(pixel, 0, MapMode.Read);
            try
            {
                byte* rgb = (byte*)mapped.DataPointer;
                bool visual = rgb[0] > 230 && rgb[1] > 230 && rgb[2] > 230;
                if (seenDark && visual && !previousVisual) visuals.Add(Qpc.FromTicks(frame.LastPresentTime));
                if (rgb[0] < 30 && rgb[1] < 30 && rgb[2] < 30) seenDark = true;
                previousVisual = visual;
            }
            finally { gpu.Context.Unmap(pixel, 0); }
        }

        var offsets = new List<double>();
        foreach (double tone in tones)
        {
            double visual = visuals.OrderBy(time => Math.Abs(time - tone)).FirstOrDefault(double.NaN);
            if (Math.Abs(visual - tone) <= MaxPairSeconds)
                offsets.Add((visual - tone) * 1000);
        }
        offsets.Sort();
        Console.WriteLine($"A/V probe: {tones.Count} audio onsets, {visuals.Count} desktop video onsets, {offsets.Count} paired");
        if (offsets.Count < 2) return 1;
        Console.WriteLine($"Video minus audio (ms): {string.Join(", ", offsets.Select(offset => offset.ToString("F1")))}");
        Console.WriteLine($"Median {offsets[offsets.Count / 2]:F1} ms");
        return 0;
    }

    private static IDXGIOutput1 FindOutput(IDXGIAdapter adapter, ref int x, ref int y)
    {
        for (uint i = 0; adapter.EnumOutputs(i, out IDXGIOutput? output).Success; i++)
        {
            using (output)
            {
                var bounds = output!.Description.DesktopCoordinates;
                if (x < bounds.Left || x >= bounds.Right || y < bounds.Top || y >= bounds.Bottom) continue;
                x -= bounds.Left;
                y -= bounds.Top;
                return output.QueryInterface<IDXGIOutput1>();
            }
        }
        throw new InvalidOperationException("The selected marker is outside a desktop output.");
    }
}
