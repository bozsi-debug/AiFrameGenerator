using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Native;
using SharpGen.Runtime;

namespace InterpolatIt.Core.Pipeline;

public sealed partial class InterpolationSession
{
    /// <summary>Applies driver-verified RTX VSR to accepted real frames before they are presented or interpolated.</summary>
    private sealed class UpscalePipeline(SessionContext context) : IDisposable
    {
        private VideoEnhancer? _enhancer;
        private (int Width, int Height) _checkedSize;

        private bool Wanted => context.Upscale && !context.Stop.IsCancellationRequested;

        /// <summary>Releases the video processor when the feature is switched off, including while capture is idle.</summary>
        public void Synchronize()
        {
            if (Wanted || _checkedSize == default) return;
            Dispose();
            _checkedSize = default;
            context.Stats.UpscaleProblem = null;
        }

        /// <summary>Replaces the accepted frame only after the driver has produced a larger, verified VSR image.</summary>
        public bool Process(GpuFrame frame)
        {
            Synchronize();
            if (!Wanted) return false;
            var size = (frame.Width, frame.Height);
            if (_checkedSize != size)
            {
                Dispose();
                _checkedSize = size;
                Prepare(size.Width, size.Height);
            }
            if (!Wanted || _enhancer is null) return false;

            try
            {
                double start = Qpc.Now;
                _enhancer.ProcessProjected(frame.Texture);
                var stats = context.Stats;
                double elapsed = (Qpc.Now - start) * 1000;
                stats.UpscaleMs = stats.UpscaleMs == 0 ? elapsed : 0.9 * stats.UpscaleMs + 0.1 * elapsed;
                stats.Upscaling = true;
                return true;
            }
            catch (SharpGenException error)
            {
                Unavailable($"the driver refused the upscaling conversion ({error.Message.Trim()})");
                return false;
            }
        }

        private void Prepare(int width, int height)
        {
            long pixels = (long)width * height;
            if (pixels is < VideoEnhancer.MinPixels or > VideoEnhancer.MaxPixels)
            {
                Unavailable("the input size is outside the tested NVIDIA VSR range (about 640x300 to 2560x1440)");
                return;
            }

            // Preserve the aspect ratio up to rounding and cap the working image to a 4K texture.
            int limitWidth = width >= height ? 3840 : 2160;
            int limitHeight = width >= height ? 2160 : 3840;
            double scale = Math.Min(1.5, Math.Min((double)limitWidth / width, (double)limitHeight / height));
            int outputWidth = (int)Math.Floor(width * scale);
            int outputHeight = (int)Math.Floor(height * scale);
            if (outputWidth <= width || outputHeight <= height)
            {
                Unavailable("the capture dimensions leave no room for enlargement within the 4K working limit");
                return;
            }

            _enhancer = VideoEnhancer.TryCreate(context.Gpu, out string? reason);
            if (_enhancer is null)
            {
                Unavailable(reason ?? "the NVIDIA video processor could not be created");
                return;
            }
            try
            {
                _enhancer.Configure(width, height, outputWidth, outputHeight, projectToSource: true);
                var check = _enhancer.Check();
                if (context.Options.TraceEvents)
                    Console.Error.WriteLine(FormattableString.Invariant(
                        $"RTX VSR {width}x{height} -> {outputWidth}x{outputHeight} -> {width}x{height}: {check.ChangedShare:P1} changed at working size, {check.ProjectedChangedShare:P1} at window size, {check.Milliseconds:F1} ms"));
                if (!check.Engaged)
                {
                    Unavailable("RTX Video Super Resolution produced no verified image change on this driver. " +
                                "If enabled in the NVIDIA app, the selected capture size or current driver settings may be unsupported.");
                    return;
                }
                var stats = context.Stats;
                stats.UpscaleInputWidth = width;
                stats.UpscaleInputHeight = height;
                stats.UpscaleWidth = outputWidth;
                stats.UpscaleHeight = outputHeight;
                stats.UpscaleProblem = null;
            }
            catch (SharpGenException error)
            {
                Unavailable($"the driver refused the NVIDIA VSR configuration ({error.Message.Trim()})");
            }
        }

        private void Unavailable(string reason)
        {
            Dispose();
            context.Stats.UpscaleProblem = reason;
        }

        public void Dispose()
        {
            _enhancer?.Dispose();
            _enhancer = null;
            var stats = context.Stats;
            stats.Upscaling = false;
            stats.UpscaleMs = 0;
            stats.UpscaleInputWidth = stats.UpscaleInputHeight = 0;
            stats.UpscaleWidth = stats.UpscaleHeight = 0;
        }
    }
}
