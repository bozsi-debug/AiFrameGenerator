using System.Diagnostics;
using System.Text.Json;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Inference;
using InterpolatIt.Core.Util;

namespace InterpolatIt.Bench;

/// <summary>
/// Loads every available model of the registry once and runs one inference on a picture that moves by six pixels.
/// The flow must be finite and point the right way.
/// </summary>
internal static unsafe class ModelSmoke
{
    private const int Shift = 6;

    private sealed record Result(string Model, string Engine, int Width, int Height, bool Compiled, double LoadMs, double InferenceMs, double MeanFlow, string? Problem);

    public static int Run(GpuDevice gpu, ModelRegistry registry, string? tensorRtDirectory, string cache, string output)
    {
        long luid = GpuDevice.LuidToInt64(gpu.Adapter.Luid);
        string? reason = null;
        using var trt = tensorRtDirectory is null ? null
            : TensorRtBackend.TryCreate(tensorRtDirectory, cache, luid, gpu.Adapter.Description, out reason);
        if (tensorRtDirectory is not null && trt is null) { Console.WriteLine($"TensorRT unavailable: {reason}"); return 1; }
        var dml = EpCatalog.GetBackends().First(b => b.Kind == BackendKind.DirectML && b.AdapterLuid == luid);
        var results = new List<Result>();
        foreach (var entry in ModelCatalog.Current.Models.Where(m => m.IsConverted))
        {
            string engine = trt is null ? "dml" : "tensorrt";
            int w = 0, h = 0;
            bool compiled = false;
            try
            {
                if (ModelCatalog.Problem(entry, registry.Directory) is string problem) throw new InvalidDataException(problem);
                var model = registry.Find(entry.Id, "fp16");
                (w, h) = InferenceSizing.ForCompiled(3440, 1440, 640 * 384, model.Multiple);
                if (trt is not null && !trt.IsCompiled(model, w, h))
                {
                    long c0 = Stopwatch.GetTimestamp();
                    trt.CreateSession(model, w, h).Dispose();
                    Console.WriteLine($"   {model.Id} compiled in {Stopwatch.GetElapsedTime(c0).TotalSeconds:F0} s");
                    compiled = true;
                }
                long t0 = Stopwatch.GetTimestamp();
                using IFlowEstimator session = trt is not null ? trt.CreateSession(model, w, h)
                    : FlowSession.Create(dml, model, w, h, new FlowSessionOptions { StrictGpu = true });
                double load = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                using var a = Picture(w, h, 0);
                using var b = Picture(w, h, Shift);
                session.SubmitFrame(a.Pointer);
                session.SubmitFrame(b.Pointer);
                t0 = Stopwatch.GetTimestamp();
                session.Run(0.5f);
                double inference = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                double sum = 0;
                foreach (var v in new ReadOnlySpan<Half>((void*)session.Flow, w * h)) sum += (float)v;
                double mean = sum / (w * h);
                bool right = double.IsFinite(mean) && Math.Abs(mean + Shift / 2.0) < 0.3;
                results.Add(new Result(model.Id, engine, w, h, compiled, load, inference, mean, right ? null : "unexpected motion"));
            }
            catch (Exception e) when (e is InvalidOperationException or IOException or Microsoft.ML.OnnxRuntime.OnnxRuntimeException or ArgumentException or KeyNotFoundException)
            {
                results.Add(new Result(entry.Id, engine, w, h, compiled, 0, 0, 0, e.Message));
            }
            var r = results[^1];
            Console.WriteLine($"{r.Model,-16} {r.Engine} {r.Width}x{r.Height}  load {r.LoadMs,6:F0} ms  one inference {r.InferenceMs,5:F1} ms  mean flow {r.MeanFlow,6:F2} px (ideal {-Shift / 2.0:F1})  {r.Problem ?? "ok"}");
        }
        Directory.CreateDirectory(output);
        File.WriteAllText(Path.Combine(output, "model-smoke.json"), JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
        return results.All(r => r.Problem is null) ? 0 : 1;
    }

    /// <summary>
    /// Random texture at four scales, shifted to the right. (Smooth waves do not do: RIFE 4.26 sees 4.2 instead of 3
    /// pixels in them, in the original PyTorch network as well.)
    /// </summary>
    private static NativeBuffer Picture(int width, int height, int shift)
    {
        var buffer = new NativeBuffer(3L * width * height * sizeof(ushort));
        var pixels = buffer.AsSpan<Half>();
        (int Cell, double Weight)[] scales = [(160, 0.45), (40, 0.25), (10, 0.18), (4, 0.12)];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    double value = 0;
                    foreach (var (cell, weight) in scales)
                    {
                        double u = (x - shift + 1000.0) / cell, v = (double)y / cell;
                        int i = (int)u, j = (int)v;
                        double fu = u - i, fv = v - j;
                        value += weight * ((1 - fv) * ((1 - fu) * Noise(i, j, c, cell) + fu * Noise(i + 1, j, c, cell))
                            + fv * ((1 - fu) * Noise(i, j + 1, c, cell) + fu * Noise(i + 1, j + 1, c, cell)));
                    }
                    pixels[(c * height + y) * width + x] = (Half)value;
                }
        return buffer;
    }

    private static double Noise(int x, int y, int channel, int cell)
    {
        uint n = (uint)(x * 374761393 + y * 668265263 + channel * 1274126177 + cell * 97);
        n = (n ^ (n >> 13)) * 1274126177;
        return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0;
    }
}
