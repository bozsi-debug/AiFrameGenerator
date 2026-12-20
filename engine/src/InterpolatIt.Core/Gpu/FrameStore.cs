using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Util;
using Vortice.Direct3D11;
using Vortice.DXGI;

namespace InterpolatIt.Core.Gpu;

/// <summary>A frame-sized texture that can be sampled and rendered to: 8-bit sRGB (BGRA), or for HDR video 10 bits in
/// the HDR frame format (see <see cref="HdrEncoding"/>).</summary>
public sealed class GpuFrame : IDisposable
{
    public ID3D11Texture2D Texture { get; }
    public ID3D11ShaderResourceView View { get; }
    public ID3D11RenderTargetView Target { get; }
    public int Width { get; }
    public int Height { get; }

    /// <summary>The content is in the HDR frame format.</summary>
    public bool Hdr { get; }

    /// <summary>Identity of the content currently held (a source frame id, or -1).</summary>
    public long Id { get; set; } = -1;

    /// <summary>Capture time of a source frame, seconds on the QPC clock.</summary>
    public double Time { get; set; }

    /// <summary>The content is no longer what was captured: the driver's clean-up has been applied to it.</summary>
    public bool Enhanced { get; set; }

    private readonly GpuDevice _gpu;

    public GpuFrame(GpuDevice gpu, int width, int height, bool hdr = false)
    {
        _gpu = gpu;
        Width = width;
        Height = height;
        Hdr = hdr;
        var desc = new Texture2DDescription(hdr ? Format.R10G10B10A2_UNorm : Format.B8G8R8A8_UNorm, (uint)width, (uint)height, 1, 1,
            BindFlags.ShaderResource | BindFlags.RenderTarget);
        Texture = gpu.Device.CreateTexture2D(in desc);
        View = gpu.Device.CreateShaderResourceView(Texture);
        Target = gpu.Device.CreateRenderTargetView(Texture);
    }

    private readonly UseCount _users = new();

    /// <summary>
    /// Keeps the textures alive while another thread works with them: the pipeline may free a frame that the presenter
    /// has just taken from the queue (a resize, or the end of the session). False when the frame is freed already.
    /// Each true must be matched by <see cref="Unpin"/>.
    /// </summary>
    public bool TryPin() => _users.TryEnter();

    public void Unpin()
    {
        if (_users.Leave()) Free();
    }

    /// <summary>Unpins a frame (if any) when disposed, for <c>using</c>.</summary>
    public readonly struct Pinned(GpuFrame? frame) : IDisposable
    {
        public void Dispose() => frame?.Unpin();
    }

    /// <summary>Frees the textures now, or when the last <see cref="TryPin"/> ends.</summary>
    public void Dispose()
    {
        if (_users.RequestFree()) Free();
    }

    /// <summary>Under the context lock, like the rest of the device's work: the last unpin happens on the presenter
    /// thread while the pipeline and Media Foundation may be using the context.</summary>
    private void Free()
    {
        using (_gpu.UseContext())
        {
            Target.Dispose();
            View.Dispose();
            Texture.Dispose();
        }
    }
}

/// <summary>
/// Our own copies of the captured (real) frames and a pool of targets for generated frames, all at window
/// resolution. Captured textures belong to the capture pool and must be released at once, so every accepted
/// frame is copied here (a GPU-side copy) and addressed by its id afterwards.
/// </summary>
public sealed class FrameStore : IDisposable
{
    private readonly GpuDevice _gpu;
    private readonly int _realCapacity, _generatedCapacity;
    private GpuFrame[] _real = [], _generated = [];
    private readonly Queue<GpuFrame> _retired = new();
    private int _nextReal, _nextGenerated;
    private HdrConverter? _hdr;

    /// <summary>Factor applied to 16-bit (HDR) captures to bring the window's white to 1.0; see
    /// <see cref="DisplayColor.CaptureScale"/>. 8-bit captures are copied as they are.</summary>
    public float CaptureScale { get; set; } = 1f;

    /// <summary>The window shows HDR video: 16-bit captures are kept in the HDR frame format instead of being brought to
    /// 8 bits. Frames stored before a change stay as they are until their texture is used again.</summary>
    public bool HdrVideo { get; set; }

    /// <summary>Measure the HDR content of 16-bit captures against this SDR white level in nits; 0 = do not.</summary>
    public double MeasureHdrAgainst { get; set; }

    private HdrContent? _content;

    /// <summary>The latest measurement of HDR content that has arrived, once.</summary>
    public HdrContent? TakeHdrContent()
    {
        var content = _content;
        _content = null;
        return content;
    }

    public int Width { get; private set; }
    public int Height { get; private set; }

    public FrameStore(GpuDevice gpu, int realCapacity = 6, int generatedCapacity = 12)
    {
        _gpu = gpu;
        _realCapacity = realCapacity;
        _generatedCapacity = generatedCapacity;
    }

    /// <summary>(Re)allocates all textures for a window size. Existing content is lost.</summary>
    public void Configure(int width, int height)
    {
        if (width == Width && height == Height && _real.Length > 0) return;
        Release();
        Width = width;
        Height = height;
        _real = new GpuFrame[_realCapacity];
        for (int i = 0; i < _real.Length; i++) _real[i] = new GpuFrame(_gpu, width, height);
        _generated = new GpuFrame[_generatedCapacity];
        for (int i = 0; i < _generated.Length; i++) _generated[i] = new GpuFrame(_gpu, width, height);
        _nextReal = _nextGenerated = 0;
    }

    /// <summary>Copies a captured frame into the next slot of the ring (overwriting the oldest real frame).</summary>
    public GpuFrame StoreReal(CapturedFrame captured, long id)
    {
        bool sixteenBit = captured.Texture.Description.Format == Format.R16G16B16A16_Float;
        var slot = InFormat(ref _real[_nextReal], HdrVideo && sixteenBit);
        _nextReal = (_nextReal + 1) % _real.Length;
        int w = Math.Min(captured.ContentWidth, Width), h = Math.Min(captured.ContentHeight, Height);
        if (sixteenBit)
        {
            _hdr ??= new HdrConverter(_gpu);
            if (slot.Hdr) _hdr.Keep(captured.Texture, w, h, slot.Target);
            else _hdr.Convert(captured.Texture, w, h, slot.Target, CaptureScale);
            if (MeasureHdrAgainst > 0) _content = _hdr.MeasureContent(w, h, MeasureHdrAgainst) ?? _content;
        }
        else
        {
            using (_gpu.UseContext())
            {
                _gpu.Context.CopySubresourceRegion(slot.Texture, 0, 0, 0, 0, captured.Texture, 0,
                    new Vortice.Mathematics.Box(0, 0, 0, w, h, 1));
            }
        }
        slot.Id = id;
        slot.Time = captured.Time;
        slot.Enhanced = false;
        return slot;
    }

    /// <summary>The stored real frame with this id, or null when it has been overwritten already.</summary>
    public GpuFrame? FindReal(long id)
    {
        foreach (var f in _real)
            if (f.Id == id) return f;
        return null;
    }

    /// <summary>The slot's texture, replaced when it has the other format. (A slot that is due to be used again is no
    /// longer queued, so one at a time they change over without disturbing what is on the screen. The presenter may
    /// just be drawing the last of them: the textures taken out go a few frames later.)</summary>
    private GpuFrame InFormat(ref GpuFrame slot, bool hdr)
    {
        if (slot.Hdr == hdr) return slot;
        _retired.Enqueue(slot);
        if (_retired.Count > 3)
            using (_gpu.UseContext()) _retired.Dequeue().Dispose();
        return slot = new GpuFrame(_gpu, Width, Height, hdr);
    }

    /// <summary>Next render target for a generated frame (round robin; sized so that queued frames survive), in the
    /// format of the two frames it is made from.</summary>
    public GpuFrame NextGenerated(bool hdr = false)
    {
        var slot = InFormat(ref _generated[_nextGenerated], hdr);
        _nextGenerated = (_nextGenerated + 1) % _generated.Length;
        return slot;
    }

    private void Release()
    {
        foreach (var f in _real) f.Dispose();
        foreach (var f in _generated) f.Dispose();
        while (_retired.TryDequeue(out GpuFrame? f)) f.Dispose();
        _real = [];
        _generated = [];
    }

    public void Dispose()
    {
        Release();
        _hdr?.Dispose();
    }
}
