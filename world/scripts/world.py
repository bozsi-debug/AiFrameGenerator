"""One command from the frames of a paused shot to a world to walk in; this is what the program starts.
python world.py check                      -> one line of JSON: can this computer do it, how long will a scene take
python world.py make NAME [--title=TEXT]   -> clips/NAME/NN.png (the last one is the paused picture) becomes viewer/levels/NAME.js
While it works every line on standard output that starts with '{' is JSON: step (look, place, people, pack), share 0..1, left (seconds). Everything else is only for reading along.
--progress=FILE writes the same lines into a file as well (a program without a console has no standard output to read).
At the end {"done": true, "file": ...} or {"error": code, "text": ...}. It leaves nothing but the finished world, unless --keep is given."""
import json, os, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; T0 = time.time()
out = sys.stdout or open(os.devnull, 'w'); out.reconfigure(encoding='utf-8', line_buffering=True); lock = threading.Lock()
said = next((open(x[11:], 'a', encoding='utf-8', buffering=1) for x in sys.argv if x.startswith('--progress=')), None)
os.chdir(ROOT); [(ROOT / d).mkdir(parents=True, exist_ok=True) for d in ('out', 'sheets', 'clips', 'viewer/levels')]      # a freshly installed folder has none of them
def tell(**k):
    with lock: [(f.write(json.dumps(k, ensure_ascii=False) + '\n'), f.flush()) for f in (out, said) if f]

NEED = dict(video=7.5, ram=15.)      # GB: an RTX card with 8 GB, a computer with 16 GB
def expected(card, people=2, things=2, outside=False):
    """Seconds of the parts, measured on the RTX 2080 SUPER and scaled to this card and its quality; what this computer needed before corrects them."""
    from gpu import REF, STORE
    own = json.loads(STORE.read_text()) if STORE.exists() else {}; k = REF['speed'] / card.speed * (card.view / 768) ** 1.1 * own.get(f'{card.name}/{card.level}/scene', 1.); return {n: s * k for n, s in dict(look=65., place=500. if outside else 150., people=20 + 60 * min(people, 7) + 45 * min(things, 5), pack=12.).items()}

def check():
    """What this computer can do. A card without RTX units (or one from another maker) is told so instead of being kept busy for hours."""
    import torch, psutil; ram = psutil.virtual_memory().total / 2**30
    if not torch.cuda.is_available(): return dict(ok=False, reason='no_rtx', card='', ram=round(ram, 1))
    p = torch.cuda.get_device_properties(0); total = p.total_memory / 2**30; r = dict(card=p.name, video=round(total, 1), ram=round(ram, 1))
    if p.major < 7 or 'RTX' not in p.name.upper(): return dict(r, ok=False, reason='no_rtx')
    if total < NEED['video']: return dict(r, ok=False, reason='video_memory')
    if ram < NEED['ram']: return dict(r, ok=False, reason='memory')
    from gpu import Card; c = Card(); return dict(r, ok=True, free=round(c.free, 1), level=c.level, label=c.label, seconds=round(sum(expected(c).values())), longest=round(sum(expected(c, 3, 2, True).values())))

class Progress:
    """Says every second where the work stands: measured times of the parts, scaled to this card, corrected by what this computer needed before."""
    def __init__(self, card):
        from gpu import REF, STORE
        self.store, self.key = STORE, f'{card.name}/{card.level}/scene'; a, b = expected(card), expected(card, 3, 2, True); self.card = card; self.want = {n: (a[n] + b[n]) / 2 for n in a}; self.step, self.t, self.done, self.stop, self.word = 'look', time.time(), 0., False, ''; self.first = None; threading.Thread(target=self.run, daemon=True).start()
    def go(self, step): self.done += self.want[self.step]; self.step, self.t = step, time.time()
    def known(self, people, things, outside):
        """The first look has told what there is to build."""
        e = expected(self.card, people, things, outside); self.first = sum(e.values()); self.want.update(place=e['place'], people=e['people'])
    def run(self):
        while not self.stop:
            names = list(self.want); here, spent = self.want[self.step], time.time() - self.t; part = here * (1 - 2.718 ** (-1.6 * spent / here)) / (1 - 2.718 ** -1.6) if spent < here else here; rest = sum(self.want[n] for n in names[names.index(self.step) + 1:]); total = self.done + here + rest; left = max(here - spent, .04 * here) + rest
            tell(step=self.step, share=round(min(.99, (self.done + min(part, .97 * here)) / total), 3), left=round(left), text=self.word); time.sleep(1.)
    def learn(self):
        self.stop = True; took = time.time() - T0; own = json.loads(self.store.read_text()) if self.store.exists() else {}; old = own.get(self.key, 1.); own[self.key] = round(old * (.5 + .5 * took / max(self.first or took, 1.)), 3); self.store.write_text(json.dumps(own)); return took

def make(name, title, keep):
    import pickle, cv2, numpy as np
    from gpu import Card; card = Card(); bar = Progress(card)
    class Tee:                                                 # the scripts' own lines: the newest is shown, all are kept in a log
        def __init__(self, f): self.f = f; self.rest = ''
        def write(self, s):
            self.f.write(s); self.rest += s
            while '\n' in self.rest: line, self.rest = self.rest.split('\n', 1); bar.word = line.strip()[:160] or bar.word
            return len(s)
        def flush(self): self.f.flush()
        def reconfigure(self, **k): pass
        def isatty(self): return False
        def fileno(self): return self.f.fileno()
    log = open(ROOT / f'out/world_{name}.log', 'w', encoding='utf-8', buffering=1); sys.stdout = sys.stderr = Tee(log)
    import begin, make as indoor; from models import Pool; pool = Pool(card); indoor.TITLES[name] = title or name
    tidy(name); r = begin.start(name, pool); people, things = len(r['people']), len(r['things']); bar.known(people, things, bool(r['open'])); bar.go('place')
    import figures; build = figures.build
    def bodies(*a, **k): bar.go('people'); q = build(*a, **k); bar.go('pack'); return q
    figures.build = bodies
    if not r['open']:
        try: indoor.go(name, pool, False, False, strict=True)
        except indoor.NoRoom as e:                             # half indoors, half outdoors: neither way gives a good place, so say it after a minute and not after a quarter of an hour
            bar.stop = True; print(f'  nem zárt helyiség: {e}', flush=True); raise Unfit('no closed room: ' + str(e))
    else: import openair; openair.go(name, pool)
    took = bar.learn(); f = ROOT / f'viewer/levels/{name}.js'; log.flush()
    if not keep: tidy(name)
    tell(done=True, file=str(f), seconds=round(took), open=bool(r['open']), people=people, things=things)

class Unfit(Exception): """This picture cannot become a good world."""

def tidy(name):
    """Removes the working files of one scene; the finished world and its log stay. Before a scene is made nothing of an older one with the same name may be left."""
    import shutil
    for f in (ROOT / 'out').glob(f'*_{name}.*'):
        if f.name != f'world_{name}.log' and f.suffix != '.progress':
            try: f.unlink(missing_ok=True)
            except OSError: pass                               # somebody is reading it
    shutil.rmtree(ROOT / f'out/v4_{name}', ignore_errors=True); [f.unlink(missing_ok=True) for f in (ROOT / 'sheets').glob(f'*_{name}.jpg')]

if __name__ == '__main__':
    os.chdir(ROOT); a = [x for x in sys.argv[1:] if not x.startswith('--')]; title = next((x[8:] for x in sys.argv if x.startswith('--title=')), '')
    try:
        if a[0] == 'check': tell(**check())
        elif a[0] == 'make' and a[1].replace('_', '').replace('-', '').isalnum(): make(a[1], title, '--keep' in sys.argv)
        else: raise SystemExit(__doc__)
    except SystemExit: raise
    except BaseException as e:
        import traceback; t = traceback.format_exc(); (ROOT / 'out/world_error.txt').write_text(t, 'utf-8'); code = 'unfit' if isinstance(e, Unfit) else 'video_memory' if 'CUDA out of memory' in t or 'OutOfMemoryError' in t else 'memory' if any(w in t for w in ('MemoryError', '1455', 'PyObject pointer is null', 'not enough memory')) else 'failed'; tell(error=code, text=f'{type(e).__name__}: {e}'[:300]); out.flush(); os._exit(1)
    out.flush(); os._exit(0)
