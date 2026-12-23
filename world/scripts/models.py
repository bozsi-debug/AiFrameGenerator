"""One place that owns the models. They wait in main memory and take turns on the graphics card; a card with enough memory keeps them all."""
import os; os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')      # drawing bars into a log file cost ten seconds
import gc, time, torch, vram
vram.honest()
def spare():
    """GB that Windows (or another system) can still promise to programs."""
    try:
        import ctypes
        class S(ctypes.Structure): _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ('tp', 'ap', 'tc', 'ac', 'tv', 'av', 'x')]
        m = S(); m.n = ctypes.sizeof(S); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return min(m.ap * 1.5, m.ac) / 2**30
    except Exception:
        import psutil; return psutil.virtual_memory().available / 2**30

class Pool:
    def __init__(self, card): self.card, self.have, self.on, self.loading = card, {}, set(), 0.
    def _make(self, name):
        if name == 'da3':
            from da3 import load; return load('da3-base')
        if name == 'finder':
            from people import Finder; return Finder()
        if name == 'flux':
            from flux import Flux; return Flux(self.card.weights)
        if name == 'eye':
            from eye import Eye; return Eye()
        if name == 'kinds':
            from kinds import Kinds; return Kinds().to(self.card.dev)
        if name == 'ages':
            from ages import Ages; return Ages().to(self.card.dev)
        if name == 'joints':
            from bones import Joints; return Joints().to(self.card.dev)
        if name == 'shaper':
            from shape import Shaper; return Shaper()
    def _move(self, name, dev):
        m = self.have[name]
        if name == 'finder': m.det.to(dev); m.sam.to(dev)
        elif name == 'flux': m.pipe.to(dev)
        elif name == 'shaper': m.pipe.to('cpu' if m.stage else dev); m.away = False
        else: m.to(dev)
    def rest(self, but=None):
        for n in list(self.on):
            if n != but and not self.card.keep:
                self.on.discard(n)
                if spare() < 17 and n in ('flux', 'shaper'): del self.have[n]      # too little main memory to park it: load it again later
                else: self._move(n, 'cpu')
        gc.collect(); torch.cuda.empty_cache()
    def drop(self, name): self.on.discard(name); self.have.pop(name, None); gc.collect(); torch.cuda.empty_cache()
    def waiting(self, name):
        """A model in main memory, loaded again if it had to make room; the caller moves the parts it needs."""
        if name not in self.have: self.have[name] = self._make(name); self._move(name, 'cpu')
        return self.have[name]
    def beside(self, name):
        """A small helper that may stay on the card next to a large model."""
        if name not in self.have: self.have[name] = self._make(name)
        self._move(name, self.card.dev); self.on.add(name); return self.have[name]
    def get(self, name):
        if name in self.on: return self.have[name]
        self.rest(but=name); t = time.perf_counter()
        if name not in self.have:
            for n in [n for n in self.have if n not in self.on]:      # what waits in main memory goes when the new one could not fit beside it
                if spare() < 10: del self.have[n]; gc.collect()
            self.have[name] = self._make(name); self.loading += time.perf_counter() - t
        else: self._move(name, self.card.dev)
        self.on.add(name); return self.have[name]
