using System;
using System.Runtime.InteropServices;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]

namespace AIVideoFrameGeneration
{
    internal sealed class GpuTelemetry : IDisposable
    {
        private bool initialized;
        private IntPtr device;

        public GpuTelemetry()
        {
            try
            {
                initialized = nvmlInit_v2() == 0;
                if (initialized && nvmlDeviceGetHandleByIndex_v2(0, out device) != 0)
                    device = IntPtr.Zero;
            }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
        }

        public string Usage { get; private set; } = "—";
        public string Temperature { get; private set; } = "—";
        public string Memory { get; private set; } = "—";

        public void Refresh()
        {
            Usage = Temperature = Memory = "—";
            if (device == IntPtr.Zero) return;
            Utilization utilization;
            if (nvmlDeviceGetUtilizationRates(device, out utilization) == 0)
                Usage = utilization.Gpu + "%";
            uint degrees;
            if (nvmlDeviceGetTemperature(device, 0, out degrees) == 0)
                Temperature = degrees + " °C";
            MemoryInfo memory;
            if (nvmlDeviceGetMemoryInfo(device, out memory) == 0)
                Memory = String.Format("{0:N0} / {1:N0} MiB",
                    memory.Used / 1048576, memory.Total / 1048576);
        }

        public void Dispose()
        {
            if (initialized) nvmlShutdown();
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Utilization { public uint Gpu, Memory; }
        [StructLayout(LayoutKind.Sequential)]
        private struct MemoryInfo { public ulong Total, Free, Used; }

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlInit_v2();
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlShutdown();
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetHandleByIndex_v2(uint index, out IntPtr device);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetUtilizationRates(IntPtr device, out Utilization utilization);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetTemperature(IntPtr device, uint sensor, out uint degrees);
        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetMemoryInfo(IntPtr device, out MemoryInfo memory);
    }
}
