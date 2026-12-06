using System.Numerics;
using System.Runtime.InteropServices;
using InterpolatIt.Core.Gpu;
using Vortice.Direct3D;
using Vortice.Direct3D11;

namespace InterpolatIt.Core.Presentation;

internal sealed unsafe class CropPresenter : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Mapping
    {
        public Vector4 Destination, Source;

        public Mapping(PictureArea picture, int width, int height)
        {
            float scale = FitScale(picture, width, height);
            float w = scale * picture.Width, h = scale * picture.Height;
            Destination = new Vector4((width - w) / 2, (height - h) / 2, w, h);
            Source = new Vector4(picture.X, picture.Y, picture.Width, picture.Height);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Parameters
    {
        public Mapping Preferred, Fallback;
        public Vector2 InvSize;
        public uint GuardEnabled, Padding;
    }

    private readonly GpuDevice _gpu;
    private readonly AspectCropMode _mode;
    private readonly BlackBarProbe? _probe;
    private readonly ID3D11VertexShader _vertex;
    private readonly ID3D11PixelShader _pixel;
    private readonly ID3D11SamplerState _linearClamp;
    private readonly ID3D11Buffer _parameters;
    private (PictureArea, PictureArea, BarInsets) _layout;

    public string Status { get; private set; } = "Crop waiting for presentation";

    public CropPresenter(GpuDevice gpu, AspectCropMode mode, bool removeBlackBars)
    {
        _gpu = gpu;
        _mode = mode;
        var vertex = ShaderLibrary.Compile("Fullscreen.hlsl", "main", "vs_5_0");
        var pixel = ShaderLibrary.Compile("PresentCrop.hlsl", "main", "ps_5_0");
        // A chosen aspect applies to the film. On a wide display the window has side bars around it that must be found first.
        _probe = removeBlackBars || mode != AspectCropMode.Off ? new BlackBarProbe(gpu) : null;
        _vertex = gpu.Device.CreateVertexShader(vertex);
        _pixel = gpu.Device.CreatePixelShader(pixel);
        _linearClamp = gpu.Device.CreateSamplerState(SamplerDescription.LinearClamp);
        _parameters = gpu.Device.CreateBuffer((uint)sizeof(Parameters), BindFlags.ConstantBuffer);
    }

    public void Draw(WindowSwapChain chain, GpuFrame frame, bool fullscreen, double now)
    {
        var ctx = _gpu.Context;
        if (!fullscreen)
        {
            Reset("Crop waits for fullscreen playback");
            ctx.CopyResource(chain.BackBuffer, frame.Texture);
            return;
        }

        int width = frame.Width, height = frame.Height;
        var whole = new PictureArea(0, 0, width, height);
        _probe?.ReadLatest(width, height, now);
        BarInsets bars = _probe?.Active ?? default;
        PictureArea fallback = whole.Crop(_mode);
        PictureArea preferred = bars.Apply(width, height).Crop(_mode);
        // If the picture already filled one axis, it cannot grow on that display without losing content.
        bool useDetected = FitScale(preferred, width, height) > FitScale(fallback, width, height) + 0.0001f;
        UpdateStatus(whole, useDetected ? preferred : fallback, bars, useDetected);

        if (!useDetected && fallback == whole)
        {
            ctx.CopyResource(chain.BackBuffer, frame.Texture);
            return;
        }

        if (useDetected) _probe!.CheckGuard(frame, bars);
        var args = new Parameters
        {
            Preferred = new Mapping(useDetected ? preferred : fallback, width, height),
            Fallback = new Mapping(fallback, width, height),
            InvSize = new Vector2(1f / width, 1f / height),
            GuardEnabled = useDetected ? 1u : 0u,
        };
        ctx.UpdateSubresource(in args, _parameters);
        ctx.OMSetRenderTargets(chain.BackBufferTarget);
        ctx.RSSetViewport(0, 0, width, height);
        ctx.IASetInputLayout(null);
        ctx.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
        ctx.VSSetShader(_vertex);
        ctx.PSSetShader(_pixel);
        ctx.PSSetConstantBuffer(0, _parameters);
        ctx.PSSetSampler(0, _linearClamp);
        ctx.PSSetShaderResource(0, frame.View);
        if (useDetected) ctx.PSSetShaderResource(1, _probe!.GuardView);
        ctx.Draw(3, 0);
        ctx.PSUnsetShaderResources(0, 2);
        ctx.OMSetRenderTargets(0, [], null!);
    }

    public void Sample(GpuFrame frame, long frameId, double now) => _probe?.Sample(frame, frameId, now);

    public void Reset(string status)
    {
        _probe?.Reset();
        _layout = default;
        Status = status;
    }

    private void UpdateStatus(PictureArea whole, PictureArea picture, BarInsets bars, bool guarded)
    {
        if (_layout == (whole, picture, bars)) return;
        _layout = (whole, picture, bars);
        string applied = picture != whole
            ? $"Crop {picture.Width}×{picture.Height} ({(double)picture.Width / picture.Height:F2}:1)"
            : "Source aspect";
        Status = guarded ? $"{applied}, automatic bar guard active"
            : bars != default ? $"{applied}, bars retained by aspect fit"
            : _probe is not null ? $"{applied}, looking for stable black bars"
            : applied;
    }

    private static float FitScale(PictureArea picture, int width, int height)
        => Math.Min((float)width / picture.Width, (float)height / picture.Height);

    public void Dispose()
    {
        _parameters.Dispose();
        _linearClamp.Dispose();
        _pixel.Dispose();
        _vertex.Dispose();
        _probe?.Dispose();
    }
}
