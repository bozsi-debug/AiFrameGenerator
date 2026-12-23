using InterpolatIt.Core.Capture;
using InterpolatIt.Core.Gpu;
using InterpolatIt.Core.Util;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;

namespace InterpolatIt.Core.World;

/// <summary>What <see cref="ShotHistory.Save"/> has written.</summary>
public sealed record SavedShot(int Before, int After, PixelArea Film, bool WholeWindow, bool ControlsAvoided)
{
    public int Pictures => Before + After + 1;
}

/// <summary>
/// Remembers the last seconds of one window, so that a scene can be rebuilt from the whole shot around a moment that
/// the user chooses while the film plays (or after pausing it): the sharpest picture of every <see cref="Slot"/>
/// seconds. After <see cref="Choose"/> it goes on until the pictures that follow are there too.
/// <para>It has its own small Direct3D device and one thread, and does nothing while the window shows nothing new.</para>
/// </summary>
public sealed class ShotHistory : IDisposable
{
    /// <summary>
    /// Seconds that are remembered, how often a picture is kept, and how far apart the chosen ones shall be. Only the
    /// last <see cref="Dense"/> seconds hold all of them: they are needed when a shot is short.
    /// </summary>
    public const double Seconds = 30, Slot = .2, Step = .4, Dense = 8;

    /// <summary>Pictures wanted directly before and after the chosen one. A longer shot adds a few earlier ones.</summary>
    public const int Near = 10, Earlier = 3;

    /// <summary>File numbers from here on are pictures after the chosen one, the latest first. The chosen one is the last file.</summary>
    public const int AfterNumber = 50, ChosenNumber = 99;

    /// <summary>Milliseconds between two looks: no film has more than some 30 pictures a second, a window on a fast display has.</summary>
    private const int Pause = 25;

    /// <summary>Pictures that are unpacked at the same time.</summary>
    private const int AtOnce = 4;

    /// <summary>Pictures are compared at about this width.</summary>
    private const int SmallWidth = 480;

    private sealed record Kept(double Time, byte[] Jpeg, int Width, int Height, double Sharpness);

    private readonly Lock _gate = new();
    private readonly CancellationTokenSource _stop = new();
    private readonly Thread _thread;
    private readonly GpuDevice _gpu;
    private readonly WgcCapture _capture;
    private readonly List<Kept> _kept = [];
    private readonly List<ShotStep> _steps = [];

    private int _width, _height, _smallWidth, _smallHeight;
    private uint _smallLevel;
    private ID3D11Texture2D? _latest, _best, _moving, _older, _oldest, _smallStaging;
    private ID3D11ShaderResourceView? _latestView;
    private byte[] _small = [], _smallBefore = [];
    private bool[] _changed = [];
    private float[] _activity = [], _histogram = [];
    private double _frameTime = -1, _stood, _latestTime = -1, _movingTime = -1, _slotStart = -1, _bestTime = -1, _bestSharpness, _olderTime = -1;
    private bool _hasOlder, _hasOldest;
    private long _movedAt = long.MinValue / 2;
    private byte[]? _chosen, _plain, _paused;
    private double _chosenTime;
    private int _closed;

    public nint Window { get; }

    /// <summary>Why the capture ended, or null while it runs.</summary>
    public string? Problem { get; private set; }

    /// <summary>Seconds of the film that are remembered.</summary>
    public double Remembered { get { lock (_gate) return _kept.Count == 0 ? 0 : Math.Max(0, _movingTime - _kept[0].Time); } }

    /// <summary>The film has moved for a moment, so it is known where in the window it is.</summary>
    public bool HasShot { get { lock (_gate) return _hasOlder && _kept.Count > 0 && _movingTime - _kept[0].Time >= 1; } }

    public ShotHistory(nint window, long? adapterLuid = null)
    {
        Window = window;
        _gpu = GpuDevice.Create(adapterLuid);
        try { _capture = new WgcCapture(_gpu, window); }
        catch { _gpu.Dispose(); throw; }
        _thread = new Thread(Run) { IsBackground = true, Name = "Shot history", Priority = ThreadPriority.BelowNormal };
        _thread.Start();
    }

    private void Run()
    {
        try
        {
            while (!_stop.IsCancellationRequested && !_capture.IsClosed)
            {
                if (!_capture.FrameSignal.WaitOne(250)) continue;
                CapturedFrame? newest = null;
                while (_capture.TryAcquire(out var frame)) { newest?.Dispose(); newest = frame; }
                if (newest is null) continue;
                using (newest) lock (_gate) Take(newest);
                _stop.Token.WaitHandle.WaitOne(Pause);
            }
        }
        catch (Exception error) when (error is SharpGen.Runtime.SharpGenException or System.Runtime.InteropServices.COMException
                                          or ObjectDisposedException or InvalidOperationException) { Problem = error.Message; }
    }

    private void Take(CapturedFrame frame)
    {
        int width = frame.ContentWidth, height = frame.ContentHeight;
        var texture = frame.Texture.Description;
        width = Math.Min(width, (int)texture.Width);
        height = Math.Min(height, (int)texture.Height);
        if (width < 64 || height < 64 || frame.Time <= _frameTime) return;
        if (width != _width || height != _height) Resize(width, height);

        using (_gpu.UseContext())
        {
            _gpu.Context.CopySubresourceRegion(_latest!, 0, 0, 0, 0, frame.Texture, 0, new Vortice.Mathematics.Box(0, 0, 0, width, height, 1));
            _gpu.Context.GenerateMips(_latestView!);
            _gpu.Context.CopySubresourceRegion(_smallStaging!, 0, 0, 0, 0, _latest!, _smallLevel);
        }
        _frameTime = frame.Time;
        _gpu.WaitForGpu();
        (_small, _smallBefore) = (_smallBefore, _small);
        ReadSmall(_small);
        var histogram = ShotAnalysis.Histogram(_small);
        bool first = _histogram.Length == 0;
        double difference = first ? 0 : ShotAnalysis.Compare(_small, _smallBefore, _changed);
        double colour = first ? 0 : ShotAnalysis.Distance(histogram, _histogram);
        _histogram = histogram;
        if (!first && !Moved()) return;                                   // paused: only a button or a cursor changed

        // All times below are the film's: a pause, however long, does not count.
        _stood = ShotAnalysis.Stood(_stood, frame.Time, _movingTime);
        _latestTime = frame.Time - _stood;
        _movingTime = _latestTime;
        _movedAt = Environment.TickCount64;
        Copy(_moving!);
        _steps.Add(new ShotStep(_latestTime, difference, colour));
        if (_olderTime < 0 || _latestTime - _olderTime > 1.2)             // two older pictures show where the film moves
        {
            if (_olderTime >= 0)
            {
                (_older, _oldest) = (_oldest, _older);
                _hasOldest = _hasOlder;
            }
            Copy(_older!);
            _hasOlder = true;
            _olderTime = _latestTime;
        }

        if (_slotStart >= 0 && _latestTime - _slotStart >= Slot) EndSlot();
        double sharpness = ShotAnalysis.Sharpness(_small, _smallWidth, _smallHeight);
        if (_slotStart < 0) { _slotStart = _latestTime; _bestSharpness = -1; }
        if (sharpness > _bestSharpness)
        {
            _bestSharpness = sharpness;
            _bestTime = _latestTime;
            Copy(_best!);
        }
        _kept.RemoveAll(picture => picture.Time < _latestTime - Seconds);
        for (int i = 1; i < _kept.Count && _kept[i].Time < _latestTime - Dense; i++)
            if (_kept[i].Time - _kept[i - 1].Time < Step * .75) _kept.RemoveAt(i--);
        _steps.RemoveAll(step => step.Time < _latestTime - Seconds - 1);
    }

    /// <summary>The film went on: a good part of what usually moves has changed. A button that appears does not count.</summary>
    private bool Moved()
    {
        int usual = 0, now = 0, all = 0;
        for (int i = 0; i < _changed.Length; i++)
        {
            bool busy = _activity[i] > .15f;
            if (busy) usual++;
            if (_changed[i]) { all++; if (busy) now++; }
        }
        bool known = usual > _changed.Length / 25;
        bool moved = known ? now > usual * .2 : all > _changed.Length / 25;
        if (moved || !known)
            for (int i = 0; i < _changed.Length; i++) _activity[i] = Math.Max(_activity[i] * .985f, _changed[i] ? 1f : 0f);
        return moved;
    }

    private void EndSlot()
    {
        if (_bestTime >= 0) _kept.Add(new Kept(_bestTime, Encode(_gpu.ReadBack(_best!, _width, _height), _width, _height, png: false), _width, _height, _bestSharpness));
        _slotStart = -1;
        _bestTime = -1;
    }

    private void Copy(ID3D11Texture2D target)
    {
        using (_gpu.UseContext())
            _gpu.Context.CopySubresourceRegion(target, 0, 0, 0, 0, _latest!, 0);
    }

    private unsafe void ReadSmall(byte[] target)
    {
        using (_gpu.UseContext())
        {
            var map = _gpu.Context.Map(_smallStaging!, 0, MapMode.Read);
            try
            {
                fixed (byte* to = target)
                    for (int y = 0; y < _smallHeight; y++)
                        System.Buffer.MemoryCopy((byte*)map.DataPointer + (long)y * map.RowPitch, to + (long)y * _smallWidth * 4, _smallWidth * 4, _smallWidth * 4);
            }
            finally { _gpu.Context.Unmap(_smallStaging!, 0); }
        }
    }

    private void Resize(int width, int height)
    {
        Release();
        (_width, _height) = (width, height);
        (_smallWidth, _smallHeight, _smallLevel) = (width, height, 0);
        while (_smallWidth > SmallWidth * 1.4 && _smallHeight > 1)
        {
            _smallWidth = Math.Max(1, _smallWidth / 2);
            _smallHeight = Math.Max(1, _smallHeight / 2);
            _smallLevel++;
        }
        _latest = _gpu.Device.CreateTexture2D(new Texture2DDescription(Format.B8G8R8A8_UNorm, (uint)width, (uint)height, 1, 0,
            BindFlags.ShaderResource | BindFlags.RenderTarget, ResourceUsage.Default, CpuAccessFlags.None, 1, 0, ResourceOptionFlags.GenerateMips));
        _latestView = _gpu.Device.CreateShaderResourceView(_latest);
        ID3D11Texture2D Plain() => _gpu.Device.CreateTexture2D(new Texture2DDescription(Format.B8G8R8A8_UNorm, (uint)width, (uint)height, 1, 1, BindFlags.ShaderResource));
        (_best, _moving, _older, _oldest) = (Plain(), Plain(), Plain(), Plain());
        _smallStaging = _gpu.Device.CreateTexture2D(new Texture2DDescription(Format.B8G8R8A8_UNorm, (uint)_smallWidth, (uint)_smallHeight, 1, 1,
            BindFlags.None, ResourceUsage.Staging, CpuAccessFlags.Read));
        _small = new byte[_smallWidth * _smallHeight * 4];
        _smallBefore = new byte[_small.Length];
        _changed = new bool[_smallWidth * _smallHeight];
        _activity = new float[_changed.Length];
        _histogram = [];
        _kept.Clear();                                                   // pictures of another size do not fit together
        _steps.Clear();
        (_slotStart, _bestTime, _movingTime, _olderTime, _hasOlder, _hasOldest) = (-1, -1, -1, -1, false, false);
        if (_chosen is not null) Problem ??= "The window changed its size.";
    }

    /// <summary>Seconds since the film last moved.</summary>
    public double Still { get { lock (_gate) return (Environment.TickCount64 - _movedAt) / 1000.0; } }

    /// <summary>
    /// Takes this moment: the picture the film shows now, or the sharpest of the last third of a second while it plays.
    /// </summary>
    public bool Choose()
    {
        lock (_gate)
        {
            if (_movingTime < 0 || _moving is null) return false;
            bool playing = Environment.TickCount64 - _movedAt < 400;
            bool sharpest = playing && _bestTime >= 0 && _movingTime - _bestTime < .35 && _bestTime >= ShotAnalysis.ShotStart(_steps);
            var before = playing && _kept.Count > 0 ? _kept[^1] : null;
            if (before is not null && _movingTime - before.Time < .35 && before.Time >= ShotAnalysis.ShotStart(_steps) && (!sharpest || before.Sharpness > _bestSharpness))
                (_chosen, _chosenTime) = (Decode(before.Jpeg), before.Time);
            else
                (_chosen, _chosenTime) = (_gpu.ReadBack(sharpest ? _best! : _moving, _width, _height), sharpest ? _bestTime : _movingTime);
            // While the film stands still, all that is new in the window was drawn by the player.
            (_plain, _paused) = playing ? (null, null) : (_chosen, _gpu.ReadBack(_latest!, _width, _height));
            if (_slotStart >= 0) EndSlot();
            return true;
        }
    }

    /// <summary>How many pictures after the chosen one are there, and whether no more will come because the shot has ended.</summary>
    public (int Pictures, bool Ended) Following()
    {
        lock (_gate)
        {
            double end = ShotAnalysis.ShotAround(_steps, _chosenTime).End;
            bool ended = !double.IsPositiveInfinity(end) || Problem is not null;
            double[] after = [.. _kept.Where(picture => picture.Time > _chosenTime + .05 && picture.Time < end).Select(picture => picture.Time - _chosenTime)];
            return (ended ? Math.Min(after.Length, Near) : after.Length == 0 ? 0 : Math.Min(Near, Math.Max(1, (int)(after[^1] / Step + .25))), ended);
        }
    }

    /// <summary>
    /// Writes the pictures of the chosen moment's shot into a folder, all cut to the film: 00.jpg and on before it,
    /// 50.jpg and on after it (the latest first), and the chosen one as 99.png. The capture goes on.
    /// </summary>
    public SavedShot Save(string folder)
    {
        byte[] older, oldest, chosen;
        byte[]? plain, paused;
        Kept[] kept;
        double time, start, end;
        int width, height;
        lock (_gate)
        {
            if (_chosen is null && !Choose()) throw new InvalidOperationException("The window has not shown a film yet.");
            if (_slotStart >= 0) EndSlot();
            (width, height, chosen, time, plain, paused) = (_width, _height, _chosen!, _chosenTime, _plain, _paused);
            if (chosen.Length != width * height * 4) throw new InvalidOperationException(Problem ?? "The window changed its size.");
            older = _hasOlder ? _gpu.ReadBack(_older!, width, height) : [];
            oldest = _hasOldest ? _gpu.ReadBack(_oldest!, width, height) : [];
            kept = [.. _kept];
            (start, end) = ShotAnalysis.ShotAround(_steps, time);
        }

        var changed = new bool[width * height];
        var one = new bool[changed.Length];
        foreach (var other in new[] { older, oldest })
        {
            if (other.Length == 0) continue;
            ShotAnalysis.Compare(chosen, other, one);
            for (int i = 0; i < changed.Length; i++) changed[i] |= one[i];
        }
        PixelArea? found = ShotAnalysis.FilmArea(changed, width, height);
        var film = found ?? new PixelArea(0, 0, width, height);

        var shot = kept.Where(picture => picture.Time >= start && picture.Time < end && Math.Abs(picture.Time - time) > .05 && picture.Width == width && picture.Height == height).ToArray();
        // Who reaches for the pause button calls up the player's controls. They must not become part of the world.
        // Only a few are unpacked at a time: one picture of a large window has 20 MB and more.
        if (plain is not null && paused is not null && paused.Length == plain.Length)
            shot = [.. shot.AsParallel().AsOrdered().WithDegreeOfParallelism(AtOnce).Where(picture => picture.Time < time || !ShotAnalysis.ShowsControls(Decode(picture.Jpeg), plain, paused, width, film))];
        var lines = shot.AsParallel().AsOrdered().WithDegreeOfParallelism(AtOnce).Select(picture => (picture.Time, ShotAnalysis.LevelLines(Decode(picture.Jpeg), width, film)))
            .Append((time, ShotAnalysis.LevelLines(chosen, width, film))).ToArray();
        int best = ShotAnalysis.WithoutControls(lines, lines.Length - 1);
        bool avoided = best < shot.Length;
        if (avoided) (time, chosen) = (shot[best].Time, Decode(shot[best].Jpeg));
        shot = [.. ShotAnalysis.Clean(lines).Where(i => i < shot.Length).Select(i => shot[i])];
        film = ShotAnalysis.WithoutBlackEdges(chosen, width, film);
        film = film with { Width = film.Width & ~1, Height = film.Height & ~1 };

        Kept[] Beside(IEnumerable<Kept> side)                              // the latest first
        {
            var all = side.OrderBy(picture => Math.Abs(picture.Time - time)).ToArray();
            return [.. ShotAnalysis.Beside([.. all.Select(picture => Math.Abs(picture.Time - time))], Near, Step).Select(i => all[i]).OrderByDescending(picture => picture.Time)];
        }
        var after = Beside(shot.Where(picture => picture.Time > time + .05));
        var before = Beside(shot.Where(picture => picture.Time < time - .05)).Reverse().ToArray();
        var early = before.Length < Near ? [] : shot.Where(picture => picture.Time < before[0].Time - Step * .75).ToArray();
        before = [.. ShotAnalysis.Spread(early.Length, Math.Min(early.Length, Earlier)).Select(i => early[i]), .. before];
        Directory.CreateDirectory(folder);
        void Write(byte[] pixels, int number, bool png) => File.WriteAllBytes(Path.Combine(folder, $"{number:00}.{(png ? "png" : "jpg")}"), Encode(Cut(pixels, width, film), film.Width, film.Height, png));
        var few = new ParallelOptions { MaxDegreeOfParallelism = AtOnce };
        Parallel.For(0, before.Length, few, i => Write(Decode(before[i].Jpeg), i, png: false));
        Parallel.For(0, after.Length, few, i => Write(Decode(after[i].Jpeg), AfterNumber + i, png: false));
        Write(chosen, ChosenNumber, png: true);
        return new SavedShot(before.Length, after.Length, film, found is null, avoided);
    }

    private static byte[] Cut(byte[] bgra, int width, PixelArea area)
    {
        var part = new byte[area.Width * area.Height * 4];
        for (int y = 0; y < area.Height; y++)
            System.Buffer.BlockCopy(bgra, ((area.Y + y) * width + area.X) * 4, part, y * area.Width * 4, area.Width * 4);
        for (int i = 3; i < part.Length; i += 4) part[i] = 255;
        return part;
    }

    private static byte[] Encode(byte[] bgra, int width, int height, bool png)
    {
        using var stream = new InMemoryRandomAccessStream();
        var options = new BitmapPropertySet();
        if (!png) options.Add("ImageQuality", new BitmapTypedValue(.97, Windows.Foundation.PropertyType.Single));
        var encoder = (png ? BitmapEncoder.CreateAsync(BitmapEncoder.PngEncoderId, stream) : BitmapEncoder.CreateAsync(BitmapEncoder.JpegEncoderId, stream, options)).AsTask().GetAwaiter().GetResult();
        encoder.SetPixelData(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore, (uint)width, (uint)height, 96, 96, bgra);
        encoder.FlushAsync().AsTask().GetAwaiter().GetResult();
        return Bytes(stream);
    }

    private static byte[] Decode(byte[] jpeg)
    {
        using var source = new InMemoryRandomAccessStream();
        source.AsStreamForWrite().Write(jpeg);
        source.Seek(0);
        var decoder = BitmapDecoder.CreateAsync(source).AsTask().GetAwaiter().GetResult();
        return decoder.GetPixelDataAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore, new BitmapTransform(), ExifOrientationMode.IgnoreExifOrientation, ColorManagementMode.DoNotColorManage)
            .AsTask().GetAwaiter().GetResult().DetachPixelData();
    }

    private static byte[] Bytes(InMemoryRandomAccessStream stream)
    {
        stream.Seek(0);
        using var copy = new MemoryStream();
        stream.AsStreamForRead().CopyTo(copy);
        return copy.ToArray();
    }

    private void Release()
    {
        _latestView?.Dispose();
        foreach (var texture in new[] { _latest, _best, _moving, _older, _oldest, _smallStaging }) texture?.Dispose();
        (_latestView, _latest, _best, _moving, _older, _oldest, _smallStaging) = (null, null, null, null, null, null, null);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _closed, 1) != 0) return;
        _stop.Cancel();
        _thread.Join(2000);
        _capture.Dispose();
        lock (_gate) Release();
        _gpu.Dispose();
        _stop.Dispose();
    }
}
