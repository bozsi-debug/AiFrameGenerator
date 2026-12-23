"""Only the last step of open-air places once more, on the processor: python restage.py NAME... (from out/stage_NAME.pt; bodies as they are)."""
import sys, time, pickle, json; sys.stdout.reconfigure(encoding='utf-8')
import openair, pack, pieces, room; from gpu import ROOT; from make import TITLES
for n in [a for a in sys.argv[1:] if not a.startswith('--')]:
    t0 = time.time(); say = lambda s: print(f'  [{time.time() - t0:4.0f} mp] {s}', flush=True); r = openair.load(n); q, m = openair.film(r, None, lambda s: None); p = openair.again(r, m, None, say); (ROOT / f'out/place_{n}.pkl').write_bytes(pickle.dumps(p, 4))
    import psutil; w = psutil.Process().memory_info(); say(f'legtöbb memória: {getattr(w, "peak_pagefile", w.rss) / 2**30:.1f} GB')
    if '--place' in sys.argv: continue
    b = ROOT / f'out/figures_{n}.pkl'; bodies = []
    if b.exists() and '--nobody' not in sys.argv: import figures; bodies = openair.chosen(pickle.loads(b.read_bytes()), r, m, p)
    f = ROOT / f'out/took_{n}.json'; mb = pack.open_air(ROOT / f'viewer/levels/{n}.js', n, TITLES.get(n, n), *room.shown(r, m['level']), p, bodies, dict(frames=r['frames'], people=sum(x['kind'] == 'person' for x in bodies), things=sum(x['kind'] != 'person' for x in bodies), level='próba', card='', total=round(sum(json.loads(f.read_text()).values())) if f.exists() else 0)); say(f'{n} kész, {mb:.0f} MB, {len(bodies)} test')
