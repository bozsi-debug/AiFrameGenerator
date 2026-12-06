using System.Runtime.InteropServices;
using InterpolatIt.Core.Gpu;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace InterpolatIt.Core.Presentation;

/// <summary>Asynchronous layout discovery plus a same-frame GPU check of the actual pixels being discarded.</summary>
internal sealed unsafe class BlackBarProbe : IDisposable
{
    private const double SampleInterval = 0.125;

    [StructLayout(LayoutKind.Sequential)]
    private struct Parameters
    {
        public uint Width, Height, RowDepth, ColumnDepth;
        public uint SideInset, TopInset, RowTiles, RowTileCount;
        public uint GuardTileCount, GuardDispatchWidth, Padding0, Padding1;
    }

    private readonly GpuDevice _gpu;
    private readonly ID3D11ComputeShader _measure, _guard;
    private readonly ID3D11Buffer _parameters;
    private readonly ID3D11Texture2D _occupied;
    private readonly ID3D11UnorderedAccessView _occupiedTarget;
    private readonly BlackBarDetection _detection = new();
    private ID3D11Texture2D? _measurement, _staging;
    private ID3D11UnorderedAccessView? _measurementTarget;
    private int _width, _height;
    private bool _pending;
    private long _lastFrameId = -1;
    private double _sampledAt, _nextSample;

    public ID3D11ShaderResourceView GuardView { get; }
    public BarInsets Active => _detection.Active;

    public BlackBarProbe(GpuDevice gpu)
    {
        _gpu = gpu;
        var measure = ShaderLibrary.Compile("CropBarProbe.hlsl", "Measure", "cs_5_0");
        var guard = ShaderLibrary.Compile("CropBarProbe.hlsl", "Guard", "cs_5_0");
        _measure = gpu.Device.CreateComputeShader(measure);
        _guard = gpu.Device.CreateComputeShader(guard);
        _parameters = gpu.Device.CreateBuffer((uint)sizeof(Parameters), BindFlags.ConstantBuffer);
        var desc = new Texture2DDescription(Format.R32_UInt, 1, 1, 1, 1,
            BindFlags.UnorderedAccess | BindFlags.ShaderResource);
        _occupied = gpu.Device.CreateTexture2D(desc);
        _occupiedTarget = gpu.Device.CreateUnorderedAccessView(_occupied);
        GuardView = gpu.Device.CreateShaderResourceView(_occupied);
    }

    public void ReadLatest(int width, int height, double now)
    {
        if (width != _width || height != _height)
        {
            ReleaseMeasurement();
            Reset();
            _width = width;
            _height = height;
        }

        if (_pending)
        {
            var ctx = _gpu.Context;
            var result = ctx.Map(_staging!, 0, MapMode.Read, Vortice.Direct3D11.MapFlags.DoNotWait, out var map);
            if (result != Vortice.DXGI.ResultCode.WasStillDrawing)
            {
                result.CheckError();
                _pending = false;
                try
                {
                    var rows = new ReadOnlySpan<uint>((void*)map.DataPointer, height);
                    var columns = new ReadOnlySpan<uint>((byte*)map.DataPointer + map.RowPitch, width);
                    if (!_detection.Confirm(rows, columns, _sampledAt))
                        _detection.Observe(BlackBarDetection.Find(rows, columns), _sampledAt);
                }
                finally
                {
                    ctx.Unmap(_staging!, 0);
                }
            }
        }
        _detection.Expire(now);
    }

    public void Sample(GpuFrame frame, long frameId, double now)
    {
        if (_pending || now < _nextSample || frameId == _lastFrameId) return;
        if (_measurement is null)
        {
            var desc = new Texture2DDescription(Format.R32_UInt, (uint)Math.Max(_width, _height), 2,
                1, 1, BindFlags.UnorderedAccess);
            _measurement = _gpu.Device.CreateTexture2D(desc);
            _measurementTarget = _gpu.Device.CreateUnorderedAccessView(_measurement);
            desc.BindFlags = BindFlags.None;
            desc.Usage = ResourceUsage.Staging;
            desc.CPUAccessFlags = CpuAccessFlags.Read;
            _staging = _gpu.Device.CreateTexture2D(desc);
        }

        var args = new Parameters
        {
            Width = (uint)_width,
            Height = (uint)_height,
            RowDepth = (uint)BlackBarDetection.ScanDepth(_height),
            ColumnDepth = (uint)BlackBarDetection.ScanDepth(_width),
        };
        Submit(frame, in args, _measure, _measurementTarget!, 2 * Math.Max(args.RowDepth, args.ColumnDepth), 2);
        _gpu.Context.CopyResource(_staging!, _measurement);
        _pending = true;
        _lastFrameId = frameId;
        _sampledAt = now;
        _nextSample = now + SampleInterval;
    }

    public void CheckGuard(GpuFrame frame, BarInsets bars)
    {
        var ctx = _gpu.Context;
        ctx.ClearUnorderedAccessView(_occupiedTarget, new Int4(0, 0, 0, 0));

        // The shader processes a 32x16 tile per group. Fold opposite bars into the same dispatch so tiles
        // never read the center picture. Widths above the one-dimensional dispatch limit use more rows.
        uint rowTiles = (uint)((_width + 31) / 32);
        uint rowTileCount = rowTiles * (uint)((2 * bars.TopBottom + 15) / 16);
        uint columnTileCount = (uint)(((2 * bars.Sides + 31) / 32) * ((_height - 2 * bars.TopBottom + 15) / 16));
        uint tileCount = rowTileCount + columnTileCount;
        uint dispatchWidth = Math.Min(tileCount, 4096u);
        var args = new Parameters
        {
            Width = (uint)_width,
            Height = (uint)_height,
            SideInset = (uint)bars.Sides,
            TopInset = (uint)bars.TopBottom,
            RowTiles = rowTiles,
            RowTileCount = rowTileCount,
            GuardTileCount = tileCount,
            GuardDispatchWidth = dispatchWidth,
        };
        Submit(frame, in args, _guard, _occupiedTarget, dispatchWidth, (tileCount + dispatchWidth - 1) / dispatchWidth);
    }

    private void Submit(GpuFrame frame, in Parameters args, ID3D11ComputeShader shader,
        ID3D11UnorderedAccessView target, uint x, uint y)
    {
        var ctx = _gpu.Context;
        ctx.UpdateSubresource(in args, _parameters);
        ctx.CSSetShader(shader);
        ctx.CSSetConstantBuffer(0, _parameters);
        ctx.CSSetShaderResource(0, frame.View);
        ctx.CSSetUnorderedAccessView(0, target);
        ctx.Dispatch(x, y, 1);
        ctx.CSUnsetUnorderedAccessView(0);
        ctx.CSUnsetShaderResources(0, 1);
    }

    public void Reset()
    {
        _pending = false;
        _nextSample = 0;
        _lastFrameId = -1;
        _detection.Reset();
    }

    private void ReleaseMeasurement()
    {
        _measurementTarget?.Dispose();
        _measurement?.Dispose();
        _staging?.Dispose();
        _measurementTarget = null;
        _measurement = null;
        _staging = null;
    }

    public void Dispose()
    {
        ReleaseMeasurement();
        GuardView.Dispose();
        _occupiedTarget.Dispose();
        _occupied.Dispose();
        _parameters.Dispose();
        _guard.Dispose();
        _measure.Dispose();
    }
}
