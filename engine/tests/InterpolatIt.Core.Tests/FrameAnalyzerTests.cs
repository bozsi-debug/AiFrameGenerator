using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Util;

namespace InterpolatIt.Core.Tests;

/// <summary>The analysis of a captured frame, on the graphics card with the engine's own shader.</summary>
public sealed unsafe class FrameAnalyzerTests
{
    private const int Size = 128;

    private static GpuFrame Noise(GpuDevice gpu, int seed)
    {
        var pixels = new byte[Size * Size * 4];
        new Random(seed).NextBytes(pixels);
        var frame = new GpuFrame(gpu, Size, Size);
        using (gpu.UseContext()) gpu.Context.UpdateSubresource(pixels, frame.Texture, 0, Size * 4, 0);
        return frame;
    }

    /// <summary>The pipeline reads the statistics of every frame, and the network's input only of those it keeps.</summary>
    [Fact]
    public void The_input_of_a_kept_frame_is_the_same_when_it_is_copied_later()
    {
        using var gpu = GpuDevice.Create();
        using var first = Noise(gpu, 1);
        using var dropped = Noise(gpu, 2);
        using var kept = Noise(gpu, 3);
        using var together = new FrameAnalyzer(gpu);
        using var apart = new FrameAnalyzer(gpu);
        together.Configure(Size, Size);
        apart.Configure(Size, Size);
        using var expected = new NativeBuffer(together.TensorBytes);
        using var actual = new NativeBuffer(apart.TensorBytes);
        var bytes = (int)together.TensorBytes;
        new Span<byte>((void*)actual.Pointer, bytes).Clear();
        foreach (GpuFrame frame in new[] { first, dropped, kept })
        {
            FrameStats whole = together.Analyze(frame.View, Size, Size, Size, Size, expected.Pointer);
            FrameStats statistics = apart.Analyze(frame.View, Size, Size, Size, Size, 0);
            Assert.Equal(whole, statistics);
        }
        Assert.False(new Span<byte>((void*)actual.Pointer, bytes).ContainsAnyExcept((byte)0));     // nothing copied so far
        apart.CopyTensor(actual.Pointer);
        Assert.True(new Span<byte>((void*)expected.Pointer, bytes).ContainsAnyExcept((byte)0));
        Assert.True(new Span<byte>((void*)expected.Pointer, bytes).SequenceEqual(new Span<byte>((void*)actual.Pointer, bytes)));
    }
}
