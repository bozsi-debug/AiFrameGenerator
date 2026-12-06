using System.Diagnostics;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Inference;
using InterpolatIt.Core.Util;

namespace InterpolatIt.Bench;

/// <summary>Runs the same moving picture through TensorRT and DirectML and compares the time and the flow.</summary>
internal static unsafe class TensorRtProbe
{
    public static int Run(GpuDevice gpu, string directory, ModelRegistry registry, string output, string[] models, int level, (int Width, int Height) size)
    {
        long luid = GpuDevice.LuidToInt64(gpu.Adapter.Luid);
        using var trt = TensorRtBackend.TryCreate(directory, output, luid, gpu.Adapter.Description, out string? reason, level);
        if (trt is null) { Console.WriteLine($"TensorRT unavailable: {reason}"); return 1; }
        var dml = EpCatalog.GetBackends().First(b => b.Kind == BackendKind.DirectML && b.AdapterLuid == luid);
        var (w, h) = size;
        using var a = Picture(w, h, 0);
        using var b = Picture(w, h, 6);
        bool same = true;
        foreach (string id in models is ["all"] ? registry.Ids : models)
        {
            var model = registry.Find(id, "fp16");
            bool cached = trt.IsCompiled(model, w, h);
            long t0 = Stopwatch.GetTimestamp();
            using IFlowEstimator fast = trt.CreateSession(model, w, h);
            double create = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            using IFlowEstimator plain = FlowSession.Create(dml, model, w, h);
            double trtMs = Measure(fast, a.Pointer, b.Pointer), dmlMs = Measure(plain, a.Pointer, b.Pointer);

            var f = new ReadOnlySpan<Half>((void*)fast.Flow, 4 * w * h);
            var g = new ReadOnlySpan<Half>((void*)plain.Flow, 4 * w * h);
            var differences = new float[f.Length];
            for (int i = 0; i < f.Length; i++) differences[i] = Math.Abs((float)f[i] - (float)g[i]);
            Array.Sort(differences);
            float p50 = differences[differences.Length / 2], p99 = differences[(int)(differences.Length * 0.99)];
            same &= p99 < 0.5f;
            Console.WriteLine($"{id} {w}x{h} level {level}: TensorRT {trtMs:F2} ms ({(cached ? "loaded" : "compiled")} in {create:F1} s), DirectML {dmlMs:F2} ms, " +
                              $"flow difference median {p50:F3} px, p99 {p99:F3} px, mean flow x {Mean(f[..(w * h)]):F2} / {Mean(g[..(w * h)]):F2}");
        }
        return same ? 0 : 1;
    }

    private static float Mean(ReadOnlySpan<Half> values)
    {
        double sum = 0;
        foreach (var v in values) sum += (float)v;
        return (float)(sum / values.Length);
    }

    private static double Measure(IFlowEstimator session, nint a, nint b)
    {
        var times = new List<double>();
        for (int i = 0; i < 120; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            session.SubmitFrame(i % 2 == 0 ? b : a);
            session.Run(0.5f);
            if (i >= 20) times.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        }
        session.SubmitFrame(a);
        session.SubmitFrame(b);
        session.Run(0.5f);
        times.Sort();
        return times[times.Count / 2];
    }

    /// <summary>Smooth blobs, shifted to the right by <paramref name="shift"/> pixels.</summary>
    private static NativeBuffer Picture(int width, int height, int shift)
    {
        var buffer = new NativeBuffer(3L * width * height * sizeof(ushort));
        var pixels = buffer.AsSpan<Half>();
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    double u = x - shift;
                    double v = 0.5 + 0.2 * Math.Sin(u / (17 + 3 * c)) * Math.Cos(y / 23.0) + 0.2 * Math.Sin((u + 2 * y) / 41) + 0.08 * Math.Sin(u / 5 + y / 7.0);
                    pixels[(c * height + y) * width + x] = (Half)v;
                }
        return buffer;
    }
}
