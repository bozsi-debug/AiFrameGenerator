"""Real free video memory. On Windows torch.cuda.mem_get_info() leaves out what other programs use, so the driver (NVML) is asked."""
import ctypes, os
_n = [None, None]
def _nvml():
    if _n[0] is None:
        try:
            lib = ctypes.CDLL('nvml.dll' if os.name == 'nt' else 'libnvidia-ml.so.1'); assert lib.nvmlInit_v2() == 0; _n[0] = lib
        except Exception: _n[0] = False
    return _n[0]

def handle():
    """The NVML handle of the card PyTorch uses, found by its bus address."""
    import torch; lib = _nvml()
    if not lib: return None
    if _n[1] is None:
        p = torch.cuda.get_device_properties(0); h = ctypes.c_void_p(); bus = f"{getattr(p, 'pci_domain_id', 0):08x}:{getattr(p, 'pci_bus_id', 0):02x}:{getattr(p, 'pci_device_id', 0):02x}.0".encode()
        ok = hasattr(p, 'pci_bus_id') and lib.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(h)) == 0
        if not ok and lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)): return None
        _n[1] = h
    return _n[1]

_torch = []
def free():
    """Bytes free on the card right now (the smaller of what the driver and PyTorch say)."""
    import torch; own = (_torch[0] if _torch else torch.cuda.mem_get_info)()[0]; h = handle()
    if h is None: return own
    class M(ctypes.Structure): _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]
    m = M(); return min(own, m.free) if _nvml().nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0 else own

def honest():
    """From now on torch.cuda.mem_get_info() tells the real free memory everywhere in this program."""
    import torch
    if not _torch and torch.cuda.is_available(): real = torch.cuda.mem_get_info; _torch.append(real); torch.cuda.mem_get_info = lambda *a: (free(), real()[1])

ways = []                              # what can be asked to make room: functions that move something large out of video memory
def patient(f, tries=5):
    """Somebody opens a film or a game while a scene is being made: a step that finds the card full makes room, waits a moment and tries again instead of ending the whole work."""
    import functools
    @functools.wraps(f)
    def run(*a, **k):
        import gc, time, torch
        for n in range(tries):
            try: return f(*a, **k)
            except torch.OutOfMemoryError:
                if n == tries - 1: raise
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.is_available() and torch.cuda.set_per_process_memory_fraction(1.)
            for w in list(ways): w()
            gc.collect(); torch.cuda.empty_cache(); print(f'  kevés a videomemória ({f.__name__}), helyet csinál és újra próbálja', flush=True); time.sleep(1 + 4 * n)
    return run

if __name__ == '__main__':
    import torch; torch.zeros(1).cuda(); print(f'driver {free() / 2**30:.2f} GB free, PyTorch says {torch.cuda.mem_get_info()[0] / 2**30:.2f} GB')
