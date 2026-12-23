"""One program at a time on the graphics card: `with turns.card():` waits until the card is free. Several helpers work on this computer at once.
Those who wait are served in order; `with turns.card(quick=True):` (or TURN=quick) is for jobs of some seconds, which go first."""
import contextlib, os, time
from pathlib import Path
LOCK = Path(__file__).resolve().parent.parent / 'out' / 'card.lock'; LINE = LOCK.parent / 'line'

def first(me):
    """Am I the first of those who still wait? A ticket nobody has touched for 15 s belongs to a program that has ended."""
    now = time.time(); alive = []
    for f in LINE.glob('*.ticket'):
        try:
            if now - f.stat().st_mtime < 15: alive.append(f.name)
            elif f.name != me.name: f.unlink()
        except OSError: pass
    return not alive or min(alive) == me.name

@contextlib.contextmanager
def card(wait=3600, quick=False):
    import msvcrt
    LINE.mkdir(parents=True, exist_ok=True); f = open(LOCK, 'a+'); t = time.time(); told = False; me = LINE / f"{0 if quick or os.environ.get('TURN') == 'quick' else 1}_{t:.3f}_{os.getpid()}.ticket"
    try:
        while True:
            me.touch()
            if first(me):
                try: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError: pass
            if not told: print('waiting for the graphics card ...', flush=True); told = True
            if time.time() - t > wait: raise TimeoutError('card busy')
            time.sleep(1)
    finally: me.unlink(missing_ok=True)
    try: yield
    finally: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1); f.close()
