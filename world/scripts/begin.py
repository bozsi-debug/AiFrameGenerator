"""First stage for new scenes: room or open air, bare place, cut-outs, camera; stored as out/saved_NAME.pkl. python begin.py NAME ..."""
import cv2, pickle, sys, time, turns
from gpu import Card, ROOT
from room import build, frames
from models import Pool
import ages, bones, kinds, names

def start(n, pool):
    t = time.time(); d = ROOT / 'out' / f'v4_{n}'; d.mkdir(exist_ok=True, parents=True); say = lambda s: print(f'  [{time.time() - t:4.0f}] {s}', flush=True)
    with turns.card():
        f = frames(n); net = pool.get('kinds'); c = net.classes(cv2.imread(str(f[-1]))[..., ::-1].copy()); out = kinds.outside(c, net.names)[0] > .6; shown = kinds.floor_share(c, net.names); say('szabadban' if out else 'teremben'); r = build(n, f, pool, d, say, out, False, world=False); r['open'], r['floor_shown'] = out, shown; say(f'padló a filmképen: {shown:.1%}'); young = ages.look(n, r, pool.get('ages')) if r['people'] else []; say(f'{len(young)} gyerek' if young else 'gyerek nincs'); r['bones'] = bones.look(n, r, pool.get('joints')) if r['people'] else []; names.look(n, r, pool.get('kinds')) if r['things'] else (ROOT / f'out/names_{n}.json').unlink(missing_ok=True); r['persons'] = pool.get('kinds')(r['full'])[0] == kinds.ORDER.index('person'); pool.drop('joints'); pool.rest()
    (ROOT / f'out/saved_{n}.pkl').write_bytes(pickle.dumps(dict(room=r, cuts=[]), 4)); print(n, 'ready', round(time.time() - t), 's', len(r['people']), 'people', len(r['things']), 'things', flush=True); return r

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); pool = Pool(Card())
    for n in sys.argv[1:]: start(n, pool)
