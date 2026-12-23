"""The graphics card for this part: waits in the common line of turns.py, and goes back to its end when another program still keeps too much video memory.
quick=True only for work of some seconds (outlines, depth of one picture)."""
import contextlib, time, gc
import turns
@contextlib.contextmanager
def card(gb=1., wait=3600, quick=False):
    import torch
    t = time.time(); told = False
    while True:
        k = turns.card(wait, quick=quick); k.__enter__(); free = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30
        if free >= gb: break
        k.__exit__(None, None, None)
        if not told: print(f'only {free:.1f} GB of video memory free, {gb:.1f} wanted: waiting ...', flush=True); told = True
        if time.time() - t > wait: raise TimeoutError('no video memory')
        time.sleep(4)
    try: yield
    finally: gc.collect(); torch.cuda.empty_cache(); k.__exit__(None, None, None)
