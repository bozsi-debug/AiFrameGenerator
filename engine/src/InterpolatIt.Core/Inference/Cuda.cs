using System.Runtime.InteropServices;

namespace InterpolatIt.Core.Inference;

/// <summary>The few CUDA driver calls TensorRT needs around it. nvcuda.dll is part of the NVIDIA display driver.</summary>
internal static unsafe partial class Cuda
{
    private const string Library = "nvcuda.dll";

    [LibraryImport(Library)] private static partial int cuInit(uint flags);
    [LibraryImport(Library)] private static partial int cuDeviceGetCount(out int count);
    [LibraryImport(Library)] private static partial int cuDeviceGet(out int device, int ordinal);
    [LibraryImport(Library)] private static partial int cuDeviceGetLuid(byte* luid, out uint nodeMask, int device);
    [LibraryImport(Library)] private static partial int cuDeviceGetAttribute(out int value, int attribute, int device);
    [LibraryImport(Library)] private static partial int cuDevicePrimaryCtxSetFlags_v2(int device, uint flags);
    [LibraryImport(Library)] private static partial int cuDevicePrimaryCtxRetain(out nint context, int device);
    [LibraryImport(Library)] private static partial int cuDevicePrimaryCtxRelease_v2(int device);
    [LibraryImport(Library)] private static partial int cuCtxSetCurrent(nint context);
    [LibraryImport(Library)] private static partial int cuStreamCreate(out nint stream, uint flags);
    [LibraryImport(Library)] private static partial int cuStreamDestroy_v2(nint stream);
    [LibraryImport(Library)] private static partial int cuStreamSynchronize(nint stream);
    [LibraryImport(Library)] private static partial int cuMemAlloc_v2(out ulong memory, nuint bytes);
    [LibraryImport(Library)] private static partial int cuMemFree_v2(ulong memory);
    [LibraryImport(Library)] private static partial int cuMemHostAlloc(out nint memory, nuint bytes, uint flags);
    [LibraryImport(Library)] private static partial int cuMemFreeHost(nint memory);
    [LibraryImport(Library)] private static partial int cuMemcpyHtoDAsync_v2(ulong to, nint from, nuint bytes, nint stream);
    [LibraryImport(Library)] private static partial int cuMemcpyDtoHAsync_v2(nint to, ulong from, nuint bytes, nint stream);

    internal static void Check(int result, string operation)
    {
        if (result != 0) throw new InvalidOperationException($"CUDA {operation} failed with error {result}.");
    }

    /// <summary>The CUDA device behind a Direct3D adapter and its compute capability, such as 75 for Turing.</summary>
    internal static (int Device, int Capability)? FindDevice(long adapterLuid)
    {
        try
        {
            if (cuInit(0) != 0 || cuDeviceGetCount(out int count) != 0) return null;
            for (int i = 0; i < count; i++)
            {
                long luid = 0;
                if (cuDeviceGet(out int device, i) != 0 || cuDeviceGetLuid((byte*)&luid, out _, device) != 0 || luid != adapterLuid) continue;
                Check(cuDeviceGetAttribute(out int major, 75, device), "capability query");
                Check(cuDeviceGetAttribute(out int minor, 76, device), "capability query");
                return (device, 10 * major + minor);
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException) { }
        return null;
    }

    /// <summary>The device's primary context, retained until disposed. Make it current on each thread that uses it.</summary>
    internal sealed class Context : IDisposable
    {
        private readonly int _device;
        private nint _context;

        public Context(int device)
        {
            _device = device;
            cuDevicePrimaryCtxSetFlags_v2(device, 4);       // sleep instead of spinning while the GPU works
            Check(cuDevicePrimaryCtxRetain(out _context, device), "context creation");
        }

        public void MakeCurrent() => Check(cuCtxSetCurrent(_context), "context switch");

        public void Dispose()
        {
            if (_context == 0) return;
            _context = 0;
            cuCtxSetCurrent(0);
            cuDevicePrimaryCtxRelease_v2(_device);
        }
    }

    internal sealed class Stream : IDisposable
    {
        public nint Handle { get; private set; }

        public Stream() { Check(cuStreamCreate(out nint handle, 0), "stream creation"); Handle = handle; }
        public void Synchronize() => Check(cuStreamSynchronize(Handle), "execution");

        public void Dispose()
        {
            if (Handle != 0) cuStreamDestroy_v2(Handle);
            Handle = 0;
        }
    }

    /// <summary>Device memory with a page-locked host copy for fast transfers.</summary>
    internal sealed class Tensor : IDisposable
    {
        public ulong Device { get; private set; }
        public nint Host { get; private set; }
        public nuint Bytes { get; }

        public Tensor(long bytes)
        {
            Bytes = (nuint)bytes;
            Check(cuMemAlloc_v2(out ulong device, Bytes), "memory allocation");
            Device = device;
            int result = cuMemHostAlloc(out nint host, Bytes, 0);
            if (result != 0) { Dispose(); Check(result, "host allocation"); }
            Host = host;
            NativeMemory.Clear((void*)Host, Bytes);
        }

        public void Upload(Stream stream) => Check(cuMemcpyHtoDAsync_v2(Device, Host, Bytes, stream.Handle), "upload");
        public void Download(Stream stream) => Check(cuMemcpyDtoHAsync_v2(Host, Device, Bytes, stream.Handle), "download");

        public void Dispose()
        {
            if (Device != 0) cuMemFree_v2(Device);
            if (Host != 0) cuMemFreeHost(Host);
            Device = 0;
            Host = 0;
        }
    }
}
