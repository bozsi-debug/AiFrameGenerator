"""Enter World, 4th version, all in one: python make.py NAME [--keep] [--nobody]. Bare place -> true sizes -> exact room -> painted surfaces -> bodies -> file for the viewer."""
import faulthandler, json, pickle, sys, time, cv2, numpy as np, torch, turns
faulthandler.enable()
from PIL import Image
sys.stdout.reconfigure(encoding='utf-8')
from gpu import Card, ROOT
from models import Pool
import finish, flush, level, measure, mirror, pack, room, upright
from sharp import sharpen
import carry, crisp, ground, light
from paint import WEAK, crown, ribs, round_off, settle
from surfaces import Room, dense, DEV
TITLES = dict(elocsarnok='Előcsarnok', muzeum='Múzeum', iroda='Palota', terem='Raktár', nappali='Nappali', utca='Romok', kertvaros='Kertváros', varos='Utcakép', foldut='Földút', sator='Kemping', foter='Füstölgő tér')

def bare(r, pool, say):
    """The bare picture once more, clean and sharp at the film's own size; kept beside the saved scene."""
    f = ROOT / f"out/bare_{r['name']}.png"
    if not f.exists():
        import plate
        with turns.card(): p, take, _ = plate.again(pool.get('flux'), r, say=say); cv2.imwrite(str(f), p[..., ::-1]); pool.rest(); say(f'üres kép kitisztítva ({take.mean():.0%} új)')
    r['bare'] = cv2.imread(str(f))[..., ::-1].copy()

def drawn(r, m, d, pool, told=lambda *a: None):
    """The floor plan for the lens the scene has now."""
    c = level.points(d, r['bare'].shape[:2], r['K'], m); say = lambda *a: None; L = level.tidy(level.close(level.plan(c, m['height'], outdoor=r['outdoor'], log=say), back=12. if r['outdoor'] else None)); go_ = (r['bare'], r['K'], m['level']); L = L if r['outdoor'] else level.lift(level.straighten(level.corners(level.notch(level.snap(L, *go_), told), *go_, told), *go_), *go_); L = L if r['outdoor'] else level.jog(L, r['K'], told); L['outdoor'] = r['outdoor']; return L

def panels(L, r, m):
    """Width by depth of the panels of a suspended ceiling, or None. They are square; if they come out oblong, the lens is wrong by just that much."""
    if r['outdoor'] or not L.get('ceiling_seen', True): return None
    M = Room(dict(L, density=120)); M.lay(r['bare'], r['K'], m['level'], np.zeros(3)); s = M.W + 1; spot = ground.patch(M, r['K'], m['level'], s=s, fine=.045)
    if spot is None: return None
    q, ok, (a, b, _, _), _ = spot; F_ = ground.comb(q, ok, M.ppm[s] * q.shape[1] / (b - a)); return None if any(x is None or x[3] < .26 or x[4] < 1.7 for x in F_) or max(x[3] for x in F_) < .45 else (F_[0][1], F_[1][1])      # the joints across the view are always the fainter ones

class NoRoom(Exception):
    """The picture does not show a room with walls around it, for example a view through wide open doors; the open-air way can build it."""

def plan_of(r, pool, say=print):
    """True sizes and the clean floor plan of a bare place."""
    f = ROOT / f"out/cloud6_{r['name']}.npz"; r['K'] = level.square_lens(r['K']); r['outdoor'] = bool(r['open']) if 'open' in r else level.sky(r['full']) > .12
    with turns.card():
        if not f.exists(): np.savez(f, d=pool.get('da3').inference([r['bare']], process_res=1008).depth[0].astype(np.float32)); pool.rest()
        d, same = upright.like(np.load(f)['d'], r['D'], r['bare'], r['full']); r['bare_depth'] = d; first = r['K'][0, 0]
        for q in range(4):                                   # every round measures tilt, sizes and plan for the lens it has
            heard = []; m = upright.shift(r, measure.CHILDREN.get(r['name'], ()), say=heard.append); k_ = measure.wall_behind(r, m, d) if measure.floorless(r) else 1.
            if k_ > 1.03: d = d * k_; r['bare_depth'] = d; heard.append(f'  az ember mögötti fal hátrébb került: {k_:.2f}-szer olyan messze')
            L = drawn(r, m, d, pool); c = panels(L, r, m)
            if q == 3 or c is None or not .85 < c[0] / c[1] < 1.25 or abs(c[0] / c[1] - 1) < .02: break
            r['K'][0, 0] = r['K'][1, 1] = r['K'][0, 0] * c[0] / c[1]; seen = c
    for t in heard: say(t)
    r['misfit'] = level.misfit(L, d, r['bare'].shape[:2], r['K'], m); r.pop('fake', None)
    if measure.floorless(r) and r['people']:                  # the clean picture ends in a floor that the film never showed, at a wrong distance: it is no picture of the wall behind it
        c = level.points(d, r['bare'].shape[:2], r['K'], m); f = ((c['N'][..., 1] < -.75) & (c['P'][..., 1] > .1)).astype(np.uint8); f = cv2.dilate(cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((11, 11), np.uint8)); r['fake'] = cv2.resize(f, r['bare'].shape[1::-1]) > 0; say(f"  a filmen nem látszik padló: a kitalált rész ({r['fake'].mean():.0%}) kimarad, az emberek adják a méreteket")
    if not r['outdoor']: flush.sort_out(r, L['corners'], m['height'], m['level'], say); r['bare'] = flush.give_back(r, r['bare'])
    if abs(r['K'][0, 0] / first - 1) > .005: c = c or seen; say(f"  lencse az álmennyezet négyzetes lapjaiból: {first:.0f} -> {r['K'][0, 0]:.0f} képpont ({c[0] * 100:.0f} x {c[1] * 100:.0f} cm)")
    g = ROOT / f"out/saved_{r['name']}.pkl"; q = pickle.loads(g.read_bytes()); [q['room'].pop(k, None) for k in ('use_lines', 'lines_up')]; q['room'].update({k: r[k] for k in ('K', 'use_lines', 'lines_up', 'bare_depth', 'joined', 'fixed', 'unseen', 'laid', 'things', 'things_found') if k in r}); g.write_bytes(pickle.dumps(q, 4))      # kept for the bodies
    L['density'] = dense(L, (16e6, 24e6, 36e6, 48e6, 64e6)[pool.card.level]); return m, L

def unspill(M, p, q, t):
    """Takes the picture of the wall from p to q, whose upper edge is seen at height `t`, off the ceiling. Returns the area in square metres."""
    s = M.W + 1; X, _ = M.points(s); a = torch.tensor(np.asarray(p), device=X.device, dtype=X.dtype); e = torch.tensor(np.asarray(q) - np.asarray(p), device=X.device, dtype=X.dtype); x, z = X[..., 0], X[..., 2]; n = e[1] * x - e[0] * z; f = (e[1] * a[0] - e[0] * a[1]) / torch.where(n.abs() < 1e-6, torch.full_like(n, 1e-6), n); at = ((x * f - a[0]) * e[0] + (z * f - a[1]) * e[1]) / (e @ e); m = (f > .97) & (f < t / M.top * 1.015) & (at > -.08) & (at < 1.08) & (M.conf[s] > 0); M.conf[s][m] = 0; M.tex[s][:, m] = 0; return float(m.sum()) / M.ppm[s] ** 2

def paint_room(r, m, L, pool, say, sheet=None):
    M = Room(L); true_ = None if r.get('fake') is None else (~r['fake']).astype(np.float32); lay = lambda M, x: M.lay(x, r['K'], m['level'], np.zeros(3), weight=true_); lay(M, r['bare']); wet = 0. if L.get('outdoor') else mirror.streaks(M); matt, shine = mirror.unmirror(M, r['bare'], r['K'], m['level'], say); gloss = shine['gloss']; M = Room(L); big = sharpen(matt); M.lay(big, level.shrink(r['K'], 2, 2), m['level'], np.zeros(3), gain=.5, weight=true_)
    seen = ground.patch(M, r['K'], m['level']) if not L.get('outdoor') else None; spot = seen if gloss > .1 else None
    if gloss <= .1 and wet: shine = {**mirror.polish(wet, .009), 'rest': True}; M.wet = True; say(f'  a padló a képen kívüli fényeket tükrözi: a festett rész {wet:.2f} erővel tükröz')
    M.polished = gloss > .1; settle(M, gloss > .1, r['K'][1, 1]); round_off(M)                                     # a mirroring floor is painted anew without its reflections; the viewer mirrors the room in it
    if not L.get('outdoor') and (n := crisp.edgewise(M, r['K'][0, 0])): say(f'  éppen élről látott fal: {n}, nem a film képéből lesz')
    for i, t in level.higher(L, r['bare'], r['K'], m['level']): say(f'  fal {i} képe a mennyezet fölé ér ({-t:.2f} m), ott a mennyezet folytatódik: {unspill(M, L['corners'][i], L['corners'][(i + 1) % len(L['corners'])], t):.1f} m²')
    if not L.get('outdoor') and (n := ribs(M)): say(f'  bordás fal folytatva: {n:.1f} m')
    if not L.get('outdoor') and (n := carry.ribs_on(M)): say(f'  bordás fal oldalra folytatva: {n:.1f} m')
    if not L.get('outdoor') and (t := carry.ceiling(M, r['K'], m['level'])): say(f'  álmennyezet a film saját rácsával: {t[0] * 100:.0f} x {t[1] * 100:.0f} cm'); M.panels = True
    if not L.get('outdoor'): carry.plain(M)
    M.film = [c > WEAK for c in M.conf]                                     # what the film itself shows
    H, W = matt.shape[:2]; ref = Image.fromarray(r['bare']).resize((768, round(768 * H / W / 16) * 16), Image.LANCZOS)
    def ask(base, mask, size, seed, kind): return pool.get('flux')(kind, [ref], size, seed=seed, base=base, mask=mask)
    if spot and (t := ground.tiled(M, spot)): shine['wave'] = .6; say(f'  padló a film saját lapjaiból: {t[0] * 100:.0f} cm széles sávok, {t[1]:.1f} fok')
    floor = (M.tex[M.W].clone().cpu(), M.conf[M.W].clone().cpu()) if seen and gloss <= .1 else None
    def eye(img, hole):
        """Needed only for a moment, so it does not stay beside the painter."""
        q = pool.beside('eye')(img, hole); pool._move('eye', 'cpu'); pool.on.discard('eye'); return q
    depth = lambda img: pool.beside('da3').inference([img], process_res=504).depth[0].astype(np.float32); c = pool.card; done = finish.paint_all(M, ask, say, eye, depth, style='spot_outside' if L.get('outdoor') else None, size=(c.view * 4 // 3 // 32 * 32, c.view), most=(6, 12, 14, 16, 18)[c.level], tries=(1, 2, 2, 3, 3)[c.level], shown=None if L.get('outdoor') else room_kind(r, pool, say))
    if floor:
        def alike(a, b): return pool.beside('eye').alike(a, b)
        t = ground.judge(M, seen, tuple(x.to(M.tex[0].device) for x in floor), alike); pool._move('eye', 'cpu') if 'eye' in pool.on else None; pool.on.discard('eye'); say(f'  padló: {t}') if t else None
    if not L.get('outdoor') and (n := crisp.walls(M, pool.get('flux'), float(r['K'][1, 1]), finish.grade, finish.sharp_, say)): say(f'  lapos szögből látott falak élesen: {n:.0f} m²')
    if not L.get('outdoor') and (n := carry.frieze(M)): say(f'  párkány a film fölött: {n:.1f} m')
    crown(M, M.film); carry.rough(M, M.film)
    say('  fény a film szélein túl: ' + ', '.join(f'{x:.0%}' for x in light.even(M, M.film)))
    if sheet: s = [np.hstack([cv2.resize(np.asarray(x), (400, 300), interpolation=cv2.INTER_AREA) for x in d]) for d in done]; s += [np.zeros_like(s[0])] * (len(s) % 2); cv2.imwrite(str(sheet), np.vstack([np.hstack(s[i:i + 2]) for i in range(0, len(s), 2)])[..., ::-1], [1, 88])
    return M, shine

def room_kind(r, pool, say):
    """What the film picture says about the kind of room; a kitchen that looks as deep as a hall is still a kitchen."""
    import rooms; k = rooms.kind(pool.beside('ages'), [r['full'], r['bare']]); say('  helyiség a film képe szerint: ' + ', '.join(f'{n[5:]} {v:.0%}' for n, v in sorted(k.items(), key=lambda q: -q[1])[:3])); pool._move('ages', 'cpu'); pool.on.discard('ages'); return k

def go(name, pool, keep, nobody, bodies_only=False, strict=False):
    t0 = time.time(); say = lambda s: print(f'  [{time.time() - t0:4.0f} mp] {s}', flush=True); d = ROOT / 'out' / f'v4_{name}'; d.mkdir(exist_ok=True); r = pickle.loads((ROOT / f'out/saved_{name}.pkl').read_bytes())['room']; r['name'] = name; bare(r, pool, say); m, L = plan_of(r, pool, say); say(f"kamera {m['height']:.2f} m magasan, {len(L['corners'])} sarok, {len(L['columns'])} oszlop, belmagasság {m['height'] - L['top']:.1f} m, az alaprajz eltérése {r['misfit'][0]:.0%}, nagyon más {r['misfit'][1]:.0%}"); f = d / 'room.pt'; took, fresh = ROOT / f'out/took_{name}.json', {}
    if strict and not r['outdoor'] and (r['misfit'][0] > .19 or r['misfit'][1] > .2): raise NoRoom('misfit %.2f %.2f' % r['misfit'])
    with turns.card():
        if keep and f.exists(): q = torch.load(f, weights_only=False); M = Room(q['L']); M.tex, M.conf, gloss = [x.to(DEV).float() for x in q['tex']], [x.to(DEV).float() for x in q['conf']], q['gloss'] if isinstance(q['gloss'], dict) else mirror.polish(q['gloss'])
        else:
            if L['columns'] and not L.get('outdoor'): import columns; L = columns.measure(pool.get('finder'), r['bare'], L, r['K'], m['level'], say); pool.rest()
            M, gloss = paint_room(r, m, L, pool, say, ROOT / f'sheets/full_{name}.jpg'); gloss = mirror.polish() if L.get('outdoor') else gloss; torch.save(dict(tex=[x.clamp(0, 255).byte().cpu() for x in M.tex], conf=[x.half().cpu() for x in M.conf], L=L, gloss=gloss), f); say('terem kifestve')
            fresh['room'] = time.time() - t0
        pool.rest(); M.park('cpu')
    t1 = time.time()
    bodies = []; b = ROOT / f'out/figures_{name}.pkl'
    if not nobody and (keep or bodies_only) and b.exists(): bodies = pickle.loads(b.read_bytes()); bodies = bodies['bodies'] if isinstance(bodies, dict) else bodies
    elif not nobody:                                          # people and things: whole, true size, on the floor, lying on their film picture (figures.py)
        import figures; a_ = np.radians(float(L.get('main', 0.))); m['along'] = (np.sin(a_), np.cos(a_)); bodies = figures.build(r, m, pool, say, name, ROOT / f'out/fig_stage_{name}.pkl'); b.write_bytes(pickle.dumps(bodies, 4)); pool.rest(); fresh['bodies'] = time.time() - t1
    bodies = [x for x in bodies if x['kind'] == 'person' or x['report'].get('stands_on') is not None or x['i'] >= 200 or x['report']['iou'] >= .7]      # nothing that does not match the film
    if not r['outdoor']:                                      # steps and podiums of the empty room, by their measured height
        import risen, figures
        with turns.card(quick=True): bodies = [x for x in bodies if not 400 <= x['i'] < 500] + figures.extra(lambda: risen.build(r, m, L['corners'], say=say), [], 'lépcsők, dobogók', say)
    if any('unseen' not in x for x in bodies):
        import figures
        with turns.card(quick=True):
            for x in bodies: x['unseen'] = x['unseen'] if 'unseen' in x else figures.unseen(x, r, m)
    old = json.loads(took.read_text()) if took.exists() else {}; old.update(fresh); took.write_text(json.dumps(old)); total = sum(old.values()) if old else time.time() - t0      # what was kept from an earlier run took its time too
    info = dict(frames=r['frames'], people=sum(x['kind'] == 'person' for x in bodies), things=sum(x['kind'] != 'person' for x in bodies), level=pool.card.label, card=pool.card.name, total=round(total)); mb = pack.write(ROOT / f'viewer/levels/{name}.js', name, TITLES.get(name, name), *room.shown(r, m['level']), M, bodies, info, gloss=gloss); say(f'{name} kész, {mb:.0f} MB, {len(bodies)} test')

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; card = Card(); print(card.text().split(', becsült')[0] + f', becsült idő kb. {card.estimate4() / 60:.0f} perc', flush=True); pool = Pool(card)
    for n in a:
        if not (ROOT / f'out/saved_{n}.pkl').exists():           # a new scene: bare place and cut-outs first
            import subprocess; subprocess.run([sys.executable, str(ROOT / 'scripts/begin.py'), n], check=True)
        t = time.time(); go(n, pool, '--keep' in sys.argv, '--nobody' in sys.argv, '--bodies' in sys.argv); print(f'{n}: {time.time() - t:.0f} mp összesen', flush=True)
