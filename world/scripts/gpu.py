"""Looks at whatever graphics card is there, picks the quality it can carry and says how long a scene will take."""
import json, os, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
# Seconds of the parts of a scene, measured on an RTX 2080 SUPER at the level it uses; `speed` is its result in `bench`.
REF = dict(speed=103.6, start=30., place=50., view=9., body=12., thing=28., refine=4.5, join=45.)
STORE = ROOT / 'out' / 'speed.json'

# name, free video memory needed (GB), painted view size, generator weights, body steps, body detail (octree), faces, refined sides, panorama width
import vram; vram.honest()            # what the driver calls free, not what PyTorch believes on Windows
LEVELS = [('Takarékos', 3.6, 640, 'Q4_K_M', 16, 8, 30000, 1, 8192),
          ('Szép', 4.6, 768, 'Q5_K_M', 20, 8, 60000, 2, 8192),
          ('Nagyon szép', 9.5, 1024, 'Q8_0', 28, 9, 100000, 4, 12288),
          ('Kiváló', 14.5, 1280, 'F16', 40, 9, 160000, 4, 16384),
          ('Csúcs', 21., 1536, 'F16', 50, 9, 250000, 6, 16384)]

def bench(dev, half, seconds=1.):
    """Speed on a small network of the kind that does the real work: wide layers and attention over 4096 patches. In passes per second."""
    import torch.nn.functional as F
    t = torch.float16 if half else torch.float32; n = 4096 if dev == 'cuda' else 1024; d = 1536; sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None); W = [torch.randn(d, 4 * d, device=dev, dtype=t) * .01, torch.randn(4 * d, d, device=dev, dtype=t) * .01, torch.randn(d, 3 * d, device=dev, dtype=t) * .01]
    with torch.inference_mode():
        x = torch.randn(1, n, d, device=dev, dtype=t)
        def go():
            q, k, v = (x @ W[2]).view(1, n, 3, 12, d // 12).permute(2, 0, 3, 1, 4); return F.scaled_dot_product_attention(q, k, v).sum() + (F.gelu(x @ W[0]) @ W[1]).sum()
        go(); sync(); k, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds: go(); sync(); k += 1
        r = k / (time.perf_counter() - t0)
    # A processor gets a smaller test; attention grows with the square of the patches, the layers in step with them.
    return r if dev == 'cuda' else r / 6

def pretend(gb):
    """Behaves like a card with only this much memory: for testing smaller cards."""
    real, total = torch.cuda.mem_get_info, torch.cuda.mem_get_info()[1]; top = int(gb * 2**30); torch.cuda.mem_get_info = lambda *a: (max(0, min(real()[0], top - torch.cuda.memory_reserved())), top); limit = torch.cuda.set_per_process_memory_fraction; torch.cuda.set_per_process_memory_fraction = lambda f, *a: limit(min(1., f) * top / total); limit(top / total)

class Card:
    def __init__(self, level=None):
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            p = torch.cuda.get_device_properties(0); free, total = torch.cuda.mem_get_info(); self.name, self.total, self.free = p.name, total / 2**30, free / 2**30; self.half = True; self.dev = 'cuda'
        else: self.name, self.total, self.free, self.half, self.dev = 'nincs CUDA-s kártya, a processzor dolgozik', 0, 0, False, 'cpu'
        self.speed = bench(self.dev, self.half); fit = [i for i, l in enumerate(LEVELS) if l[1] <= self.free]; self.level = level if level is not None else (fit[-1] if fit else 0)
        self.label, self.need, self.view, self.weights, self.steps, self.depth, self.faces, self.sides, self.pano = LEVELS[self.level]; self.things = (2, 3, 4, 5, 6)[self.level]; self.tries = (1, 1, 2, 4, 6)[self.level]; self.keep = self.free > 24          # room for every model at once

    def estimate(self, people=2, things=2, views=9):
        """Seconds for a scene: measured parts scaled by the work of this level and the speed of this card. Loading and joining depend on disk and processor. A finished run corrects the estimate for this computer."""
        r = REF; k = r['speed'] / self.speed; w = (self.view / 768) ** 2.4; n = views + (2 if self.level > 1 else 0) + 2 * (self.tries - 1); s = self.steps / 20 * (1.8 if self.depth == 9 else 1)
        t = r['start'] + r['join'] + k * (r['place'] * w ** .6 + n * r['view'] * w + people * r['body'] * s + things * r['thing'] * self.steps / 20 + (people + things) * self.sides * r['refine'] * w); own = json.loads(STORE.read_text()) if STORE.exists() else {}; return t * own.get(f'{self.name}/{self.level}', 1.)

    def estimate4(self, people=2, things=2, views=6):
        """Fourth trial: `views` strips of wall are painted; every person and thing is cut out, shaped, fitted and painted. On the RTX 2080 SUPER at "Szép" it says 408 s for a lobby that took 390, 521 for a palace (470), 495 for a warehouse (538) and 573 for a museum with a large statue (about 680)."""
        k = REF['speed'] / self.speed; w = (self.view / 768) ** 2.2; t = 20 + k * (90 + 17 * w * views + 60 * people + 60 * things)
        own = json.loads(STORE.read_text()) if STORE.exists() else {}; return t * own.get(f'{self.name}/{self.level}/4', 1.)

    def learn(self, seconds, **k):
        own = json.loads(STORE.read_text()) if STORE.exists() else {}; key = f'{self.name}/{self.level}'; old = own.get(key, 1.); own[key] = round(old * .4 + .6 * old * seconds / self.estimate(**k), 3) if key in own else round(seconds / self.estimate(**k), 3); STORE.write_text(json.dumps(own))

    def text(self, **k):
        t = self.estimate(**k); m = f'{t:.0f} másodperc' if t < 90 else f'{t / 60:.0f} perc' if t > 600 else f'{t / 60:.1f} perc'.replace('.', ',')
        return f'{self.name}: {self.free:.1f} GB szabad a {self.total:.1f} GB-ból, sebesség {self.speed:.0f} → „{self.label}” minőség, becsült idő kb. {m}'

if __name__ == '__main__':
    import sys; sys.stdout.reconfigure(encoding='utf-8'); c = Card(); print(c.text())
    for i, l in enumerate(LEVELS): d = Card.__new__(Card); d.__dict__.update(c.__dict__); d.level = i; d.label, d.need, d.view, d.weights, d.steps, d.depth, d.faces, d.sides, d.pano = l; print(f'   {l[0]}: legalább {l[1]} GB szabad memória, ezen a kártyán kb. {d.estimate() / 60:.1f} perc')
    print(f'   processzor sebessége: {bench("cpu", False):.2f}')
