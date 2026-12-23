"""Places under the open sky: ground, upright pieces (houses, trees, fences) and a far picture all around. Level frame: x right, y down, z away, metres, film camera at 0.
Step 1 (`film`): what the clean film picture shows and how far it is."""
import pickle, sys, time, cv2, numpy as np
from scipy import ndimage as ndi
from gpu import ROOT
import kinds, level, measure, pieces, room, soil, upright
G = {n: i for i, n in enumerate(kinds.ORDER)}
LAND = 38.                              # metres: in open country the far picture begins here already

def rays(size, K, L, f=1):
    """Directions of the pixels in the level frame, length along the view axis 1; f: every f-th pixel."""
    H, W = size; v, u = np.meshgrid(np.arange(0, H, f, dtype=np.float32), np.arange(0, W, f, dtype=np.float32), indexing='ij'); return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ np.asarray(L, np.float32).T

def film(r, pool, say=print):
    """Groups of the pixels, their distances and the camera, kept in out/open_NAME.pkl."""
    f = ROOT / f"out/open_{r['name']}.pkl"
    q = pickle.loads(f.read_bytes()) if f.exists() else {}; have = q.get('own_bodies') or []
    if have and 'whole_of' not in r: r['whole_of'] = {}; [(r['whole_of'].update({len(r['things']): pic}), r['things'].append(s)) for s, pic in have]      # structures that become bodies of their own
    if 'soil' not in q:
        import leftover; net = pool.get('kinds'); group, share, names, c = net(r['bare']); g2, s2, _, _ = net(r['full']); d0 = pool.get('da3').inference([r['bare']], process_res=1008).depth[0]; hole = leftover.find(r, group, g2, d0); say(f'  maradék az üres képen: {hole.mean():.2%}')
        if hole.mean() > 2e-4: r['bare'] = leftover.wipe(r, hole, pool, group, say); net = pool.get('kinds'); group, share, names, c = net(r['bare'])
        q = dict(bare=r['bare'], whole=r.get('unseen', []), soil=soil.shares(c, names), group=group, share=share.astype(np.float16), names=names, group_film=g2, share_film=s2.astype(np.float16)); d = pool.get('da3').inference([r['bare']], process_res=1008).depth[0].astype(np.float32); q['depth'] = d; f.write_bytes(pickle.dumps(q, 4))
    if 'bare' in q: r['bare'] = q['bare']; r['unseen'] = sorted({*r.get('unseen', []), *q['whole']})
    r['K'] = level.square_lens(r['K']); r['outdoor'] = True; r['bare_depth'], same = upright.like(q['depth'], r['D'], r['bare'], r['full']); heard = []; m = upright.shift(r, measure.CHILDREN.get(r['name'], ()), say=heard.append); [say(t) for t in heard]
    if pool is not None and 'own_bodies' not in q:
        q['own_bodies'] = [(s, r['bare'].copy()) for s in structures(q, r, m, say)]
        if q['own_bodies']:
            import leftover; q['bare'] = r['bare'] = leftover.without(r, np.any([s for s, _ in q['own_bodies']], 0), pool, say); net = pool.get('kinds'); q['group'], share, names, c = net(r['bare']); q.update(share=share.astype(np.float16), names=names, soil=soil.shares(c, names), depth=pool.get('da3').inference([r['bare']], process_res=1008).depth[0].astype(np.float32)); f.write_bytes(pickle.dumps(q, 4)); return film(r, pool, say)
        f.write_bytes(pickle.dumps(q, 4))
    return q, m

def sky_above(away, much=.004):
    """Only what hangs together with the sky above, or is large: a bright gap between leaves is not a hole in the house behind the tree."""
    wide = np.hstack([away, away[:, :away.shape[1] // 2]]); lab, n = ndi.label(wide); size = np.bincount(lab.ravel(), minlength=n + 1); keep = size > much * away.size; keep[np.unique(lab[:max(2, away.shape[0] // 12)])] = True; keep[0] = False; return keep[lab][:, :away.shape[1]] | np.hstack([keep[lab][:, away.shape[1]:], np.zeros((away.shape[0], away.shape[1] - away.shape[1] // 2), bool)])

def structures(q, r, m, say=lambda s: None, wide=9., tall=4.5, most=2):
    """A tent, a booth, a caravan, a statue: what stands free on the ground, is seen from end to end and is not much larger than a car gets a body of its own, closed on all sides. As a flat piece of the surroundings it would have no back. Masks as large as the picture."""
    H, W = r['bare'].shape[:2]; big = lambda x, how=cv2.INTER_NEAREST: cv2.resize(x, (W, H), interpolation=how); g = big(q['group'].astype(np.uint8)); d = big(r['bare_depth'].astype(np.float32), cv2.INTER_LINEAR) * m['scale']; K = r['K']; on = ndi.binary_opening(np.isin(g, (G['build'], G['thing'])), iterations=max(2, W // 500)); lab, n = ndi.label(on); out = []; size = np.bincount(lab.ravel(), minlength=n + 1); e = max(4, W // 200)
    for i in np.argsort(-size[1:])[:6] + 1:
        s = lab == i
        if size[i] < .012 * H * W or not (g[s] == G['thing']).mean() + (g[s] == G['build']).mean() > .9: continue
        s = ndi.binary_fill_holes(s); ys, xs = np.where(s); edge = xs.min() < e or xs.max() > W - e or ys.min() < e or ys.max() > H - e; near = float(np.median(d[s])); w_, h_ = np.ptp(xs) / K[0, 0] * near, np.ptp(ys) / K[1, 1] * near
        ring = cv2.dilate(s.astype(np.uint8), np.ones((2 * e + 1,) * 2)) > 0; ring &= ~s; ring &= cv2.dilate(s.astype(np.uint8), np.ones((e, e))) == 0; c = np.where(s.any(0))[0]; low = H - 1 - s[::-1].argmax(0)[c]; stands = float((g[np.minimum(low + e, H - 1), c] == G['ground']).mean()); i_ = ndi.distance_transform_edt(~s, return_distances=False, return_indices=True); mine = d[tuple(i_)]; mid = np.arange(H)[:, None] < np.percentile(low, 20); free = float(((d > 1.1 * mine) | np.isin(g, (G['sky'], G['ground'])))[ring & mid].mean()) if (ring & mid).any() else 0.; full = size[i] / max(1, np.ptp(xs) * np.ptp(ys))
        good = not edge and w_ < wide and h_ < tall and stands > .6 and free > .75 and full > .35; say(f'  építmény? {xs.min()}..{xs.max()} x {ys.min()}..{ys.max()}: {w_:.1f} x {h_:.1f} m, {near:.1f} m-re, földön {stands:.0%}, szabadon {free:.0%}, kitöltés {full:.0%}' + (', a kép szélén' if edge else '') + (' -> külön test' if good else ''))
        if good: out.append(s)
    return out[:most]

def wild(q):
    """A landscape without houses: then none may be painted around it either."""
    return float((q['group'] == G['build']).mean()) < .015

def open_sky(q, least=.01):
    """Is there a real piece of sky, not only bits of it between leaves?"""
    m = q['group'] == G['sky']; return cv2.erode(m.astype(np.uint8), np.ones((2 * max(3, m.shape[1] // 100) + 1,) * 2)).mean() > least

def sky(q, r):
    """Does the film show a sky with a colour or clouds of its own? If not, it becomes an even overcast one."""
    m = q['group'] == G['sky']
    if m.mean() < .015 or not open_sky(q): return False
    img = cv2.resize(r['bare'], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32); c = img[ndi.binary_erosion(m, iterations=2)]; return len(c) > 50 and (float(np.median(np.ptp(c, axis=1) / np.maximum(c.max(1), 1))) > .14 or float(c.mean(1).std()) > 24)

def clouds(q, r):
    """Does the film's sky have clouds? A blue sky without any is as easy to make even as a grey one."""
    m = q['group'] == G['sky']
    if m.mean() < .015 or not open_sky(q): return False
    img = cv2.medianBlur(cv2.resize(r['bare'], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA), 9).astype(np.float32).mean(-1); ys, xs = np.where(ndi.binary_erosion(m, iterations=4)); 
    if len(ys) < 300: return False
    y, x = ys / m.shape[0] - .5, xs / m.shape[1] - .5; X = np.stack([np.ones_like(x), x, y, x * y, y * y, x * x], -1); c = img[ys, xs]; w = np.ones(len(c))
    for _ in range(8): a = np.linalg.lstsq(X * w[:, None], c * w, rcond=None)[0]; e = np.abs(X @ a - c); w = 1 / (1 + (e / 8) ** 2)
    return float(np.percentile(e, 80)) > 24

def load(name):
    """A stored scene; its bare picture is the first stage's own: in the open air the second cleaning invents houses."""
    r = pickle.loads((ROOT / f'out/saved_{name}.pkl').read_bytes())['room']; r['name'] = name; r['bare'] = r['plate'].copy(); return r

def reach(d, group, K, R, size, h, curve, cars=None):
    """The distances of one picture, the far ones drawn out as its cars (or else the film's cars and people) show it. group: (9, h, w); cars: share of the class car."""
    import measure; (W, H), (a, b) = size, d.shape; g = cv2.resize(group.argmax(0).astype(np.uint8), (b, a), interpolation=cv2.INTER_NEAREST); x, y = np.meshgrid((np.arange(b) + .5) * W / b, (np.arange(a) + .5) * H / a); up = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1) @ np.asarray(R)[1]; plane = h / np.maximum(up, 1e-4); q = (g == G['ground']) & (plane > 2.5 * h) & (plane < 8 * h)
    if q.sum() < 400: return d
    s = float(np.median(plane[q] / d[q]))
    if cars is not None:
        c = cv2.resize(cars.astype(np.float32), (b, a)) > .5; lab, n = ndi.label(c); found = []
        for i, box in enumerate(ndi.find_objects(lab)):
            t = lab[box] == i + 1; tall, long_ = np.percentile(t.sum(0), 92), t.shape[1]
            if box[1].start < 3 or box[1].stop > b - 3 or box[0].stop > a - 3 or tall < .025 * b or not 1.05 < long_ / tall < 3.6 or t.sum() < .55 * tall * long_: continue
            found.append((float(np.median(d[box][t])) * s, 1.55 * K[1, 1] * a / H / tall))
        if found: curve = measure.far_curve(found, h)
    return measure.stretched(d * s, curve) if curve[1] > 1 else d

def survey(M, B, pool, floor, say=print, only=None, looks=None):
    """Looks all around on the ball: what is there and how far. Adds it to the map (only: where; else everywhere the film is silent)."""
    from surfaces import look, lens; import torch; size = (1008, 756); K = lens(*size, 80.); looks = looks or [(y, 0.) for y in (0, 45, -45, 90, -90, 135, -135, 180)] + [(y, -47.) for y in (0, 60, -60, 120, -120, 180)]; seen = []
    for yaw, pitch in looks:
        R = look(yaw, pitch); img, know = B.look(K, R, size)
        if float((know > .3).float().mean()) < .35: continue
        if only is not None and pieces.onto_look(M, only, K, R, size).mean() < .002: continue
        seen.append((yaw, pitch, K, R, img.cpu().numpy().clip(0, 255).astype(np.uint8), know.cpu().numpy()))
    net = pool.get('kinds'); got = []
    for q in seen: _, g, names, c = net(q[4], sizes=(512, 756)); got.append((g, soil.shares(c, names), c[[k for k, v in names.items() if v.split(',')[0] == 'car'][0]].float().cpu().numpy()))
    eye = pool.get('da3')
    for q, (g, so, car) in zip(seen, got):
        yaw, pitch, K, R, img, know = q; floor_ = floor if abs(yaw) <= 45 else max(floor, 1.25)      # the painter always imagines eyes at a man's height: from a camera near the ground its houses would come out as toys
        d = eye.inference([img], process_res=1008).depth[0].astype(np.float32); d = reach(d, g, K, R, size, floor_, getattr(M, 'curve', (4., 1.)), car); g = g * cv2.resize((know > .3).astype(np.float32), (g.shape[2], g.shape[1])); pieces.add(M, g, d, K, R, size, floor=floor_, only=only if only is not None else (M.film < .5).astype(np.float32), soil=so, quiet=pitch < -30)
    return M

def start(r, q, m):
    M = pieces.Map(); M.curve = m['curve']; H, W = r['bare'].shape[:2]; pieces.add(M, q['share'].astype(np.float32), reach(q['depth'], q['share'].astype(np.float32), r['K'], m['level'], (W, H), m['height'], m['curve']), r['K'], m['level'], (W, H), power=4., floor=m['height'], soil=q['soil']); M.film = (M.sure > .02).astype(np.float32); return M

def clean(B, pool, M, mask, say=print, up='above_town_grey', park=False):
    """The ball without the pieces under `mask` (on the map): what stood in front is painted away."""
    from ball import Ball; from surfaces import look, lens, T; from place import lama; from sharp import sharpen; from PIL import Image; import torch, horizon
    N = Ball.__new__(Ball); N.W, N.H, N.tex, N.know = B.W, B.H, B.tex.clone(), B.know.clone(); hole_ = cv2.resize(ndi.binary_dilation(mask, iterations=5).astype(np.float32), (B.W // 2, B.H // 2)); hole_t = torch.from_numpy(cv2.resize(hole_, (B.W, B.H))).to(B.tex.device); N.know = torch.where(hole_t > .3, torch.zeros_like(N.know), N.know); del hole_t; dev = B.tex.device; B.tex = B.tex.cpu(); torch.cuda.empty_cache(); size = (1024, 768); flux = pool.get('flux'); looks = [(y, p, 70.) for p in (0., -42.) for y in (0, 40, -40, 80, -80, 120, -120, 160, -160)]
    ring = ndi.binary_dilation(mask, iterations=16) & ~mask & (M.group() != G['ground']); walls = ring & (M.group() == G['build'])
    for n, (yaw, pitch, fov) in enumerate(looks):
        K, R = lens(*size, fov), look(yaw, pitch); img, know = N.look(K, R, size); was = B.look(K, R, size, tex=B.know[None])[1]; open_ = ((know < .3) & (was > .3)).cpu().numpy()
        if open_.mean() < .004: continue
        img = img.cpu().numpy(); hole = cv2.dilate(open_.astype(np.uint8), np.ones((9, 9))) > 0; dark = (was < .3).cpu().numpy(); base = lama(img.clip(0, 255).astype(np.uint8), hole | dark); part = lambda q: pieces.onto_look(M, q, K, R, size).sum(); all_ = max(part(ring), 1); kind = up if pitch < -20 else 'gone_park' if park else 'gone_wall' if part(walls) > .5 * all_ else 'gone_out'; plain = open_.mean() < .035 or part(ring & (M.group() == G['sky'])) > .8 * all_ or pitch < -20 and part(walls) < .15 * all_; new = base if plain else np.asarray(flux(kind, [], size, seed=11 + n, base=Image.fromarray(base), mask=Image.fromarray(((hole | dark) * 255).astype(np.uint8)))); new = horizon.fit(new, img, hole); keep = cv2.GaussianBlur(open_.astype(np.float32), (0, 0), 2); N.lay(sharpen(new, strength=.8), lens(2 * size[0], 2 * size[1], fov), R, weight=cv2.resize(keep, (2 * size[0], 2 * size[1]))); say(f'  mögötte {yaw:.0f}/{pitch:.0f} fok: {open_.mean():.0%}')
    B.tex = B.tex.to(dev); return N

def build(r, m, q, B, pool, say=print, name=None):
    """All surfaces of the place. Returns a dictionary for `pack.open_air`."""
    import cards, horizon; from PIL import Image; h = m['height']; film_px = 2 * np.pi * r['K'][1, 1] / 2048; M = survey(start(r, q, m), B, pool, h, say); told = horizon.grade(B, M); say(f'  színek a filmhez igazítva: {len(told)} féle'); g, t = M.group(), M.dist_log(); g = pieces.tidy_kinds(np.where(M.sure < .02, 255, g)); Y, info = pieces.terrain(M, g, t, h); y = Y - h; say(f"  terep: {-y.max():+.2f} … {-y.min():+.2f} m, eltérés {info['off']:.2f} m")
    pieces.further(M, pieces.meet(Y, info, M.D), LAND if wild(q) else pieces.FAR); t = M.dist_log(); lab, kind = pieces.apart(g, t, M.sure, flat=np.log(np.maximum(np.cos(M.el), .05))[:, None]); front = np.zeros(lab.shape, bool); n = lab.max()
    for i in range(1, n + 1):
        mk = lab == i; far = float(np.exp(np.median(t[mk]))); front |= mk & (np.isin(np.median(kind[mk]), (2, 3, 4)) & (far < 32) & ~M.away)
    c_ = np.cos(M.el)[:, None]; green, built = (float(((g == G[k]) * c_).sum()) for k in ('plant', 'build')); park = not wild(q) and green > 2.5 * built; say(f'  növény {green / c_.sum() / M.W:.0%}, épület {built / c_.sum() / M.W:.0%}' + (', parkos hely' if park else ''))
    N = clean(B, pool, M, front, say, 'above_roof' if roofed(M)[1].mean() > .7 else ('above_wild' if wild(q) or park else 'above_town') + ('' if sky(q, r) else '_grey'), park); M2 = pieces.Map(); M2.curve = M.curve; keep = ~ndi.binary_dilation(front, iterations=5)
    for k in ('share', 'log', 'sure', 'logw', 'soil'): setattr(M2, k, getattr(M, k) * keep)
    M2.film = M.film; survey(M2, N, pool, h, say, only=(~keep).astype(np.float32)); ref = Image.fromarray(r['bare']).resize((768, round(768 * r['bare'].shape[0] / r['bare'].shape[1] / 16) * 16), Image.LANCZOS)
    r['tiles'] = soil.tiles(pool.get('flux'), ref, ground_seen(M2)[2])
    import torch; torch.save(dict(tiles=r['tiles'], tex=N.tex.clamp(0, 255).byte().cpu(), know=N.know.half().cpu(), first=B.tex.clamp(0, 255).byte().cpu(), M={k: getattr(M, k) for k in KEEP}, M2={k: getattr(M2, k) for k in KEEP}, Y=Y, info=info, front=front), ROOT / f"out/stage_{r['name']}.pt")
    from models import spare; pool.rest(); say(f'  szabad memória: {spare():.0f} GB')      # nothing here needs the networks: the card is free for the large pictures
    if spare() > 15: return beside(r['name'])                 # enough main memory (this part takes up to 9.3 GB, and the people grow meanwhile): the processor goes on by itself while the graphics card makes the people
    return finish(r, m, M, M2, B, N, Y, info, lab, kind, front, film_px, ref, pool, say)

def beside(name):
    """The last part of the place in a program of its own, on the processor. It ends with this one: a child belongs to the job of its parent."""
    import os, subprocess; log = open(ROOT / f'out/place_{name}.log', 'w', encoding='utf-8'); return subprocess.Popen([sys.executable, '-E', '-s', '-X', 'utf8', '-W', 'ignore', str(ROOT / 'scripts/restage.py'), name, '--place'], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'), stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

def ground_seen(M2):
    """Where the ground itself is seen, the shares of its kinds, and the kinds that matter."""
    g2 = np.where(M2.sure < .02, 255, M2.group()); know = ndi.binary_erosion(g2 == pieces.G['ground'], iterations=1).astype(np.float32); so = M2.soil / np.maximum(M2.soil.sum(0), 1e-6); return know, so, [k for k, s in zip(soil.KINDS, so) if (s * (know > 0)).sum() > .06 * (know > 0).sum()] or ['earth']

KEEP = ('share', 'log', 'sure', 'logw', 'soil', 'film')
def again(r, m, pool, say=print):
    """Only the last part once more, from the stored stage."""
    import torch; from ball import Ball; from PIL import Image; x = torch.load(ROOT / f"out/stage_{r['name']}.pt", weights_only=False); maps = []
    for q in (x['M'], x['M2']): M = pieces.Map(); [setattr(M, k, v) for k, v in q.items()]; maps.append(M)
    balls = []
    for t in (x['first'], x['tex']): B = Ball.__new__(Ball); B.tex, B.know = (q.to('cuda' if torch.cuda.is_available() else 'cpu').float() for q in (t, x['know'])); B.H, B.W = B.tex.shape[1:]; balls.append(B)
    f = ROOT / f"out/place_{r['name']}.pkl"; r['tiles'] = x.get('tiles') or (pickle.loads(f.read_bytes()).get('tiles') if f.exists() else None)
    M, M2 = maps; g, t = pieces.tidy_kinds(np.where(M.sure < .02, 255, M.group())), M.dist_log(); lab, kind = pieces.apart(g, t, M.sure, flat=np.log(np.maximum(np.cos(M.el), .05))[:, None]); ref = Image.fromarray(r['bare']).resize((768, round(768 * r['bare'].shape[0] / r['bare'].shape[1] / 16) * 16), Image.LANCZOS); return finish(r, m, M, M2, *balls, x['Y'], x['info'], lab, kind, x['front'], 2 * np.pi * r['K'][1, 1] / 2048, ref, pool, say)

def finish(r, m, M, M2, B, N, Y, info, lab, kind, front, film_px, ref, pool, say):
    import cards, torch, horizon; h = m['height']; one, two = cards.Look(B, r['bare'], r['K'], m['level']), cards.Look(N, r['bare'], r['K'], m['level'], hole=ndi.binary_dilation(front, iterations=5)); D = M.D; meet = pieces.meet(Y, info, D); land = country(r); FAR = LAND if land else pieces.FAR
    M2.film = M.film * ~ndi.binary_dilation(front, iterations=5)      # what was painted behind a pillar was never filmed
    for Q in (M, M2): pieces.further(Q, meet, FAR)
    beyond = sky_above(M.away) & ~ndi.binary_dilation(front, iterations=3); M2.away |= beyond      # a far tower stays far, also where the picture behind the near things joins it to a roof or a wall
    sky_tex, stats = far_picture(N, M2, not sky_own(r), FAR); hind = np.where(ndi.binary_dilation(front, iterations=2), M.dist_log(), -9.) + .06      # what was painted behind a thing stays behind it
    sky = lambda az, el: cards.grab(np.concatenate([sky_tex[:, -4:], sky_tex, sky_tex[:, :4]], 1), ((az / np.pi + 1) / 2 * sky_tex.shape[1] - .5) % sky_tex.shape[1] + 4, (pieces.UP - np.degrees(el)) / (pieces.UP + pieces.DOWN) * sky_tex.shape[0] - .5)
    def push(T, part):
        """How much further away (log) a painted piece has to be so that it stays behind what was taken away in front of it."""
        q = (hind - T)[part & (hind > -5) & np.isfinite(T)]; return float(np.clip(np.percentile(q, 85), 0, .7)) if len(q) > max(30, .2 * part.sum()) else 0.
    holes, clear = {}, [two]; lost = []; none = lambda why, part, far: lost.append((int(part.sum()), f"{why} ({np.degrees(np.median(D[..., 0][part] * 0 + np.arctan2(D[..., 0], D[..., 2])[part])):.0f} fok, {far:.0f} m, {part.sum()} pont)"))      # kept for the log: what is left out, and why
    def piece(job):
        """One upright piece: feet onto the ground, true shape, picture and outline."""
        n, layer, Q, look_, t, g, part, k = job; post = k == 30; k = 3 if post else k; rng = np.random.default_rng(n); fix, feet = cards.feet(Q, part, t, g, meet) if k in (1, 3) and not post else (None, 0)
        if fix is None: k_, feet = cards.settle_on(Q, part, t, g, meet); T = t + k_
        else: T = t + fix[None]; k_ = float(np.median(fix[part.any(0)]))
        if layer and k != 1: T = T + push(T, part)
        far = float(np.exp(np.median(T[part]))); px = film_px if (M.film[part] > .5).mean() > .25 else 4.4
        if far > FAR or land and k == 3 and part.any(0).sum() * 2 * np.pi / 2048 > .1: none('messze' if far > FAR else 'drót', part, far); return None      # in the country a wide fence is wire: what is seen through it is not on it
        if k == 1:                                             # walls and roofs are flat; beside other pieces they go on a little, so that no gap opens
            _, deep, fold = cards.go_down(part, T, t, g, el=Q.el, h=h); grown = part | deep | (ndi.binary_dilation(part, np.ones((3, 3)), iterations=2) & (g != pieces.G['sky']) & (g != 255)); grown |= holes.get(n, False); look_ = clear[0] if layer else look_; i_ = ndi.distance_transform_edt(~part, return_distances=False, return_indices=True); pl, l = pieces.facets(D, T, part, pieces.normals(D * np.exp(T)[..., None]), rng, h=h); l = np.where(part, l, -1)[tuple(i_)]; T = np.where(part, T, T[tuple(i_)])
            if layer: back = [push(pieces.on_plane(D, x), part & (l == i)) for i, x in enumerate(pl)]; pl = [(v, o * np.exp(b)) for (v, o), b in zip(pl, back)]
            meant = T; near_ = lambda x: np.clip(x, meant - 1.2, meant + 1.2); T = np.where(grown, near_(pieces.welded(pieces.on_facets(D, pl, np.where(grown, l, -1), T), meant, pl, np.where(grown, l, -1), grown)), T); done = []
            if hangs(Q, part | deep, T, t, g, Y, info): none('lóg', part, far); return None
            for sec in pieces.sectors(grown): c = cards.card(Q, look_, sec, T, k, sky=sky, film_px=px, facet=l, fold=fold); c['sides'] = cards.around_corner(Q, pl, np.where(part, l, -1), T, g, t, look_, c, sec.any(0)); c['more'] = []; done.append(c)
            for i, (v, o) in enumerate(pl):                    # a wall partly hidden by a nearer wall or fence of the same piece goes on down behind it
                own = part & (l == i)
                if own.sum() < 80 or abs(v[1]) > .5 and own.any(0).sum() * 2 * np.pi / Q.W * np.exp(np.median(T[own])) < 1.: continue
                if abs(v[1]) > .5 and v[1] * (D[own] @ np.asarray(v)).mean() < 0: continue      # a ceiling, seen from below: nothing hangs from it
                T_ = np.where(np.isfinite(T), T, 20.); down, deep, fold = cards.go_down(own, T_, T_, g, el=Q.el, h=h, near=.1); new = deep & ~own
                if new.sum() < 60: continue
                strip = (new | ndi.binary_dilation(new, np.ones((5, 1)), iterations=2) & own); d = np.where(strip, down if abs(v[1]) > .5 else near_(pieces.on_facets(D, pl, np.where(strip, i, -1), T)), T); done[0]['more'] += [cards.card(Q, look_, sec, d, k, film_px=min(px, 4.4), fold=fold) for sec in pieces.sectors(strip)]
            for c in done: c.update(layer=layer, feet=feet, shift=k_)
            return done
        else:
            if layer and k == 3 and (hind > -5)[part].mean() > .6 and np.ptp(np.where(part.any(1))[0]) > 1.5 * part.any(0).sum(): none('oszlop mögé festett oszlop', part, far); return None
            if post and (Q.film[part] > .5).mean() < .3 and cards.stump(part): none('oszlop töredéke', part, far); return None
            if k == 2 and (layer == 0 and adrift(Q, part, T, Y, info, g, t) or flat_on(Q, part, T, Y, info)): none('lebeg vagy lapul', part, far); return None
            flat = np.log(np.maximum(np.cos(Q.el), .05))[:, None]; T = np.median((T + flat)[part]) - np.repeat(flat, Q.W, 1) if post else cards.curtain(Q, part, T, k) if k in (2, 3) else T; T, part, fold = cards.go_down(part, T, t, g, el=Q.el, h=h, trunk=True) if k == 2 else (T, part, None); up_ = cards.stilt(part, T, Q.el, h) if post or k == 3 and part.any(0).sum() < .6 * part.any(1).sum() else None
            if up_ is not None and (Q.film[part] > .5).mean() < .3: none('lebegő oszlop', part, far); return None
            if up_ is not None: part, fold = up_; T = np.where(part, np.median((T + flat)[part & np.isfinite(T)]) - np.repeat(flat, Q.W, 1), T)
            wide_foot = feet / max(part.any(0).sum(), 1); c = cards.card(Q, look_, part, T, k, sky=sky, film_px=px, fold=fold, post=post, leafy=None if far > 45 else 'hedge' if wide_foot > .35 or part.any(0).sum() * 2 * np.pi / 2048 * far > 14 else 'tree')
        c.update(layer=layer, feet=feet, shift=k_); return [c]
    jobs = []
    for layer, (Q, look_) in enumerate(((M, one), (M2, two))):
        t = Q.dist_log(); g = pieces.tidy_kinds(np.where(Q.sure < .02, 255, Q.group()), layer == 1, t); g = np.where(beyond, pieces.G['sky'], g) if layer else g; L, kd = (lab, kind) if layer == 0 else pieces.apart(g, t, Q.sure, flat=np.log(np.maximum(np.cos(Q.el), .05))[:, None])
        if layer: L, t, n = pieces.mend(L, kd, t, g, meet); say(f'  {n} lebegő házdarab a mögötte álló falhoz igazítva')
        for i in range(1, L.max() + 1):
            mk = L == i; k = int(np.median(kd[mk])) if mk.any() else 0
            if mk.sum() < 40 or (layer == 0 and not (mk & front).any()) or (mk & (Q.away | Q.loose)).sum() > .5 * mk.sum(): continue
            if k == 3:
                stand, mk = cards.posts(Q, mk, t); jobs += [(len(jobs) + j, layer, Q, look_, t, g, q, 30) for j, q in enumerate(stand)]
                if mk.sum() < 40: continue
            for part in ([mk] if k == 1 else pieces.sectors(mk)): jobs.append((len(jobs), layer, Q, look_, t, g, part, k))
    from concurrent.futures import ThreadPoolExecutor
    holes = {j[0]: cards.gaps(j[6], j[4], j[4], j[5]) for j in jobs if j[1] and j[7] == 1}; holes = {n: q for n, q in holes.items() if q.any()}; clear[0] = two
    if holes: clear[0], n_ = cards.wiped(two, np.any(list(holes.values()), 0), jobs[-1][5]); say(f'  {len(holes)} fal folytatva az előtte álló növények mögött ({n_} képrészlet)'); clear[0].wide = np.concatenate([clear[0].ball[:, -8:], clear[0].ball, clear[0].ball[:, :8]], 1)
    one.wide, two.wide = (np.concatenate([x.ball[:, -8:], x.ball, x.ball[:, :8]], 1) for x in (one, two))
    from models import spare
    with ThreadPoolExecutor(int(np.clip(spare() / 3, 1, 4))) as crew: out = [c for q in crew.map(piece, jobs) if q for c in q]
    lost = sorted(lost)[::-1]; say(f'  {len(lost)} darab kimaradt: ' + '; '.join(s for _, s in lost[:9])) if lost else None
    out += [dict(x, layer=c['layer'], feet=0, shift=0.) for c in list(out) for x in c.pop('more', [])]
    out += [dict(c.pop('plain'), layer=c['layer'], feet=0, shift=0.) for c in list(out) if c.get('plain')]
    say(f'  {free_bits(out, M, Y, info, hidden=M2)} lebegő darabka elhagyva'); sides = sum(c.get('sides', 0) for c in out); top = lid(M2, two); out += [top] if top else []
    say(f'  {sides} takart oldalfal pótolva'); say(f'  {len(out)} álló darab: ' + ', '.join(f"{n} {sum(c['kind'] == j for c in out)}" for j, n in ((1, 'épület'), (2, 'növény'), (3, 'oszlop, kerítés'), (4, 'tárgy'))))
    know, so, used = ground_seen(M2); had = r.get('tiles') or {}; tile = {k: had[k] for k in used} if set(used) <= set(had) else soil.tiles(pool.get('flux'), ref, used); say('  talaj: ' + ', '.join(used)); R1 = 15.; G1, _ = soil.bake(two, so, Y, info, tile, R1, 3072, h, know); rough = soil.bake.rough; G2, kinds_ = soil.bake(two, so, Y, info, tile, info['reach'], 2048, h, know)
    say(f'  a talaj szemcséssége {rough:.1f} %'); return dict(cards=out, ground=Y, info=info, near=G1, wide=G2, seen=soil.seen(Y, info, info['reach'], 1024, know), near_reach=R1, grass=soil.lawn(kinds_, G2) if 'grass' in used else None, dome=sky_tex, height=h, tiles=tile, area=area(out, h))

def adrift(Q, part, T, Y, info, g, t, most=9.):
    """A small bush that hangs in the air, and that the film does not show: the picture behind it is there without it."""
    if (Q.film[part] > .5).mean() > .3: return False
    c = np.where(part.any(0))[0]; low = Q.H - 1 - part[::-1].argmax(0)[c]; under = np.minimum(low + 3, Q.H - 1); hid = np.isin(g[under, c], [G[k] for k in ('build', 'thin', 'thing', 'plant')]) & (t[under, c] < T[low, c] - .05)
    if hid.mean() > .4: return False      # its foot stands behind a wall, a fence or a bush
    d = Q.D[part]; r = np.exp(T[part]); P = d * r[:, None]; gap = np.percentile(pieces.ground_at(Y, info, P[:, 0], P[:, 2]) - P[:, 1], 4); size = float((r ** 2 * np.hypot(d[:, 0], d[:, 2])).sum() * (2 * np.pi / Q.W) ** 2); return gap > .45 and size < most

def hangs(Q, part, T, t, g, Y, info, most=45.):
    """A strip of a roof whose walls nobody has seen: from a few steps away it floats behind the wall in front. Only what the film itself does not show."""
    if (Q.film[part] > .5).mean() > .3: return False
    d = Q.D[part]; r = np.exp(T[part]); P = d * r[:, None]; gap = np.percentile(pieces.ground_at(Y, info, P[:, 0], P[:, 2]) - P[:, 1], 3); size = float((r ** 2 * np.hypot(d[:, 0], d[:, 2])).sum() * (2 * np.pi / Q.W) ** 2)
    if gap < 1. or size > most: return False
    rim = ndi.binary_dilation(part, np.ones((3, 3)), iterations=2) & ~part; i = ndi.distance_transform_edt(~part, return_distances=False, return_indices=True); held = rim & (g == G['build']) & (np.abs(t - T[tuple(i)]) < .12); return held.sum() < .12 * rim.sum()

def roofed(M):
    """Where the map ends overhead: which directions show a roof there (row, columns)."""
    row = int(np.abs(M.el - np.radians(pieces.UP) + .05).argmin()); return row, (M.group()[row] == pieces.G['build']) & (M.sure[row] > .02)

def lid(M, look_, n=512):
    """Under a roof that goes all around, the small round hole right overhead, which no look reaches, is closed as well."""
    top = np.radians(pieces.UP) - .05; row, on = roofed(M)
    if on.mean() < .7: return None
    high = float(np.median(-(M.D[row, :, 1] * np.exp(M.dist_log()[row]))[on])); R = high / np.tan(top) * 1.25
    if not 1. < high < 40.: return None
    a = ((np.arange(n) + .5) / n * 2 - 1) * R; x, z = np.meshgrid(a, a); el = np.arctan2(high, np.hypot(x, z)); img = look_(np.arctan2(x, z).astype(np.float32), np.minimum(el, top).astype(np.float32)).clip(0, 255).astype(np.uint8); img = cv2.inpaint(img, (el > top).astype(np.uint8), 5, cv2.INPAINT_TELEA); y = -high - .02
    return dict(plain=None, axis=None, tufts=None, V=np.float32([[-R, y, -R], [R, y, -R], [R, y, R], [-R, y, R]]), uv=np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), tri=np.uint32([[0, 1, 2], [0, 2, 3]]), image=img, alpha=np.full((n, n), 255, np.uint8), kind=1, far=high, frame=(0, 0, 0, 1, 1), layer=1, feet=0, shift=0.)

def free_bits(out, M, Y, info, most=45., gap=1., near=.35, hidden=None):
    """What `hangs` is for whole pieces, for the parts a piece came apart into: a strip of roof or a stump of a pole in the air that touches nothing and that the film does not show goes. Returns how many."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree; parts = []; gone = 0
    for j, c in enumerate(out):
        if c['kind'] not in (1, 3) or not len(c['tri']): continue
        V, F = np.asarray(c['V'], np.float64), np.asarray(c['tri']); n = len(V); _, first, same = np.unique(np.round(V, 3), axis=0, return_index=True, return_inverse=True); same = same.ravel(); E = same[np.concatenate([F[:, :2], F[:, 1:]])]; _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(first), len(first))), directed=False); lab = lab[same]; tl = lab[F[:, 0]]; A = np.bincount(tl, .5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1), minlength=lab.max() + 1)
        high = pieces.ground_at(Y, info, V[:, 0], V[:, 2]) - V[:, 1]; used = np.unique(F)
        S = same[F]; e = np.sort(np.concatenate([S[:, [0, 1]], S[:, [1, 2]], S[:, [2, 0]]]), 1); ue, ne = np.unique(e, axis=0, return_counts=True); edge = np.unique(ue[ne == 1])      # its outline, where it could touch something
        for i in np.flatnonzero(A > 0): v = used[lab[used] == i]; parts.append([j, tl == i, V[v], float(A[i]), float(np.percentile(high[v], 3)), V[first[edge]][lab[first[edge]] == i]])
    for _ in range(3):                                       # what was held only by something that has gone goes with it
        left = [p for p in parts if p]; bad = []
        for a, (j, tris, v, size, low, out_) in enumerate(left):
            if low < gap or size > most: continue
            r = np.linalg.norm(v, axis=1); x = ((np.arctan2(v[:, 0], v[:, 2]) / np.pi + 1) / 2 * M.W).astype(int) % M.W; y = np.abs(M.el[:, None] - np.arcsin(-v[None, ::7, 1] / r[None, ::7])).argmin(0)
            if ((M if out[j]['layer'] == 0 or hidden is None else hidden).film[y, x[::7]] > .5).mean() > .3: continue
            lo, hi = v.min(0) - near, v.max(0) + near; other = [w[((w > lo) & (w < hi)).all(1)] for b, (_, _, w, _, l, _) in enumerate(left) if b != a]; other = np.concatenate(other) if other else np.zeros((0, 3))
            if len(other) and len(out_) and (cKDTree(other).query(out_, distance_upper_bound=near)[0] < near).mean() > .12: continue
            bad.append(a)
        if not bad: break
        for a in bad: j, tris = left[a][:2]; out[j].setdefault('drop', np.zeros(len(tris), bool)); out[j]['drop'] |= tris
        gone += len(bad); parts = [p for a, p in enumerate(left) if a not in set(bad)]
    for c in out:
        if 'drop' in c: c['tri'] = c['tri'][~c.pop('drop')]
    out[:] = [c for c in out if len(c['tri'])]; return gone

def flat_on(Q, part, T, Y, info, most=.2):
    """The dark edge of a lawn or a strip of low leaves: no plant that stands, but part of the ground."""
    d = Q.D[part]; r = np.exp(T[part]); P = d * r[:, None]; high = pieces.ground_at(Y, info, P[:, 0], P[:, 2]) - P[:, 1]; return float(np.percentile(high, 95)) < most

def sky_own(r):
    f = ROOT / f"out/open_{r['name']}.pkl"; q = pickle.loads(f.read_bytes()); return sky(q, r) and clouds(q, r)

def country(r):
    f = ROOT / f"out/open_{r['name']}.pkl"; return wild(pickle.loads(f.read_bytes()))

def big_specks(x): return cv2.GaussianBlur(cv2.dilate(x.astype(np.float32), np.ones((5, 5))), (0, 0), .8)

def wires(img, deep=14.):
    """Long thin lines in the sky (wires, ropes); crumbs of clouds and leaves are not."""
    H, W = img.shape[:2]; on = np.zeros((H, W), np.uint8)
    for a in range(0, H, 256): y0, y1 = max(0, a - 40), min(H, a + 296); part = img[y0:y1].astype(np.float32); on[a:a + 256] = (np.abs(cv2.GaussianBlur(part, (0, 0), 1.2) - pieces.soft(part, deep)).max(-1) > 11)[a - y0:a - y0 + min(256, H - a)]
    n, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8); long = np.hypot(st[:, 2], st[:, 3]); keep = (long > .02 * W) & (st[:, 4] < .1 * long ** 2) & (st[:, 4] < 24 * long * W / 8192); keep[0] = False
    return cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3)))

def even(img, g, wide=26, film=None, filled=None):
    """An overcast sky without the seams between the painted pictures: what differs little from the colours all around it takes them."""
    m = g == pieces.G['sky']; m = m if filled is None or (m & ~filled).mean() < .02 else m & ~filled      # filled: places of things taken away, whose smeared colours are no sky
    H, W = g.shape; m = ndi.binary_erosion(m, iterations=2).astype(np.float32); pad = 4 * wide; lo = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32); q = lambda x: np.concatenate([x[:, -pad:], x, x[:, :pad]], 1); w = q(m); c = q(lo * m[..., None]); out = np.zeros_like(c); left = np.ones_like(w)
    for s in (wide, 3 * wide): a = pieces.soft(w, s); f = np.clip(a * 6, 0, 1) * left; out += pieces.soft(c, s) / np.maximum(a, 1e-4)[..., None] * f[..., None]; left -= f
    base = out[:, pad:-pad]; E = np.broadcast_to(np.radians(pieces.UP - (np.arange(H) + .5) / H * (pieces.UP + pieces.DOWN))[:, None], g.shape); ys, xs = np.where(m > 0); E = np.maximum(E, np.percentile(E[ys, xs], 4) if len(ys) else 0.); A = np.broadcast_to(((np.arange(W) + .5) / W * 2 - 1)[None] * np.pi, g.shape); c_ = np.cos(E); X = np.stack([np.ones_like(E), np.sin(E), np.sin(E) ** 2, np.cos(A) * c_, np.sin(A) * c_], -1); v = np.ones(len(ys)); k = c_[ys, xs]      # one even sky: light changes with the height and a little from side to side
    if len(ys) > 5000:
        pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 60000), replace=False); a, b, v, k = X[ys[pick], xs[pick]], lo[ys[pick], xs[pick]], v[pick], k[pick]
        if film is not None:                                # the film's own sky counts as much as all that was painted around it
            own = (film > .5)[ys[pick], xs[pick]]; k = k * np.where(own, max(1., k[~own].sum() / k[own].sum()), 1.) if own.sum() > 300 else k
        def fitted(v, first):                              # `first` rounds lean towards the brighter samples: twigs in front of the sky only darken it
            for i in range(12 + first): q_ = (v * k)[:, None]; C = np.linalg.solve(a.T @ (a * q_) + np.diag([0, 1, 1, 1, 1]) * 40., a.T @ (b * q_)); e = b - a @ C; v = np.where(e.mean(1) > 0, 1., .12) if i < first else 1 / (1 + (np.abs(e).max(1) / 9) ** 2)
            return C, float((k * (np.abs(e).max(1) < 10)).sum() / k.sum())
        (C, n0), (C1, n1) = fitted(v, 0), fitted(v, 10); C = C1 if n1 > .5 * n0 else C; base = (X @ C).astype(np.float32)
    big = lambda x: cv2.resize(x.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR); up = np.arange(H)[:, None] < (pieces.UP + 1.) / (pieces.UP + pieces.DOWN) * H; s_ = (g == pieces.G['sky']) & up; small, n = ndi.label(~s_ & up); size = np.bincount(small.ravel()); touch = np.unique(small[ndi.binary_dilation(~up | ((g == pieces.G['ground']) & (np.arange(H)[:, None] > (pieces.UP - 3.5) / (pieces.UP + pieces.DOWN) * H)), iterations=3)]); box = ndi.find_objects(small); wide_ = np.zeros(len(size)); wide_[1:] = [max(b[0].stop - b[0].start, b[1].stop - b[1].start) if b else 0 for b in box]; specks = (small > 0) & (size[small] < 400) & (wide_[small] < 40) & ~np.isin(small, touch); low_ = np.array([0] + [b[0].stop if b else 0 for b in box]); share = lambda x: np.bincount(small.ravel(), x.ravel().astype(np.float64), minlength=len(size)) / np.maximum(size, 1); hang = (low_ < (pieces.UP - 5.) / (pieces.UP + pieces.DOWN) * H) & (share(g == pieces.G['plant']) > .8) & (share(film > .5 if film is not None else np.zeros_like(s_)) < .3); deg = H / (pieces.UP + pieces.DOWN); high_ = np.array([0] + [b[0].start if b else 0 for b in box]); hang |= (low_ < (pieces.UP - 3.5) * deg) & (low_ - high_ < 12 * deg) & (share(np.isin(g, (pieces.G['ground'], pieces.G['far']))) > .8) & (share(film > .5 if film is not None else np.zeros_like(s_)) < .3); hang[0] = False; hang[touch] = False; specks |= hang[small]      # and branches whose tree is not there, strips of hills and patches of ground that hang in the air
    hanging = hang[small]; veil = twigs(lo, base, np.where(hanging, pieces.G['sky'], g), up & ~hanging, filled) if even.keep else None; deep = ndi.binary_erosion(s_ | specks, iterations=3); odd = big_specks(specks); out = img.copy(); f = img.shape[0] / H; wire = wires(img) if film is None else wires(img) & (cv2.resize(film.astype(np.float32), img.shape[1::-1]) > .5); wood_ = (up & (g == pieces.G['plant'])).astype(np.float32); sky_, all_ = (up & (g != pieces.G['ground'])).astype(np.float32), cv2.GaussianBlur(deep.astype(np.float32), (0, 0), 1.)
    for a in range(0, H, 128):                                 # in strips, for the picture is large
        b = min(H, a + 128); a0, b0 = max(0, a - 4), min(H, b + 4); y0, y1 = round(a0 * f), round(b0 * f); part = img[y0:y1].astype(np.float32); size_ = (img.shape[1], y1 - y0); big = lambda x: cv2.resize(x[a0:b0].astype(np.float32), size_, interpolation=cv2.INTER_LINEAR); q = big(base); fine = cv2.GaussianBlur(part, (0, 0), 1.2); d = np.abs(fine - q).max(-1); lines = wire[y0:y1].astype(np.float32) * (1 - big(odd)); k = np.maximum(np.clip((40 - d) / 16, 0, 1) * big(sky_), big(all_) * (1 - lines)); gap = np.clip((fine.mean(-1) - q.mean(-1) + 22) / 16, 0, 1) * np.clip((60 - np.ptp(fine, axis=-1)) / 20, 0, 1) * big(wood_) * (1 - lines); k = np.maximum(k, gap)[..., None];      # between the twigs of a far tree the sky is the same sky; wires stay, twigs without a tree go
        new = part * (1 - k) + q * k
        if veil is not None:                                 # around far trees the light is evened and every twig stays
            z = big(veil[1])[..., None]; new = new * (1 - z) + np.minimum(part * np.dstack([big(veil[0][..., i]) for i in range(3)]), q + 5) * z if z.max() > 0 else new      # nothing is brighter than the overcast sky itself
        r0, r1 = round(a * f), round(b * f); out[r0:r1] = new.clip(0, 255)[r0 - y0:r1 - y0]
    return out

even.keep = True

def twigs(lo, base, g, up, taken=None, reach=9):
    """Where far trees stand against an overcast sky: the factor that brings the sky between their branches to the one even sky, and how much it counts at each place. Replacing the sky itself wiped out all thin twigs."""
    air = up & np.isin(g, (pieces.G['sky'], pieces.G['plant'])); air = air if taken is None else air & ~ndi.binary_dilation(taken, iterations=2); wood = air & (g == pieces.G['plant'])
    if wood.sum() < 200: return None                          # (a dense wood has no sky of its own: only what is nearly as bright as the sky around counts)
    lum = np.where(air, lo.mean(-1), 0).astype(np.float32); top = np.maximum(cv2.dilate(lum, np.ones((9, 9))), cv2.blur(cv2.dilate(lum, np.ones((31, 31))), (31, 31)) - 20); w = (np.clip((lum - top + 16) / 10, 0, 1) * air).astype(np.float32); a = pieces.soft(w, 4.); S = pieces.soft(lo * w[..., None], 4.) / np.maximum(a, 1e-4)[..., None]; near = np.abs(S.mean(-1) - base.mean(-1)); sure = np.clip((55 - near) / 20, 0, 1) * np.clip(a * 12, 0, 1)
    zone = cv2.dilate(wood.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)).astype(np.float32) * air; zone = pieces.soft(zone, 3.) * ndi.binary_erosion(air, iterations=1); gain = np.clip(base / np.maximum(S, 1), .7, 1.45); return gain * sure[..., None] + 1 - sure[..., None], np.clip(zone * 1.6 - .3, 0, 1).astype(np.float32)

def trunks(img, g, el, least=2.):
    """A trunk in the far picture that ends in the air (what stood in front of its foot was taken away) goes on straight down to the ground. Changes both in place; returns how many."""
    H, W = g.shape; f = img.shape[1] / W; p = g == pieces.G['plant']; end = p & ~np.vstack([p[1:], np.zeros((1, W), bool)]) & (el[:, None] > np.radians(least)); lab, n = ndi.label(cv2.dilate(end.astype(np.uint8), np.ones((5, 3)))); done = 0; far = int(np.abs(el + np.radians(1.)).argmin())
    for i, s in enumerate(ndi.find_objects(lab), 1):
        x0, x1 = s[1].start + 1, s[1].stop - 1; w = x1 - x0; rows = np.where((lab[s] == i) & end[s])[0]
        if not 4 <= w <= 34 or x0 < w or x1 > W - w or not len(rows): continue
        y = s[0].start + int(np.median(rows)); tall = int(2.5 * w); up = p[max(0, y - tall):y - 1, x0 - w // 2:x1 + w // 2]
        if len(up) < tall - 2 or up[:, w // 2:-(w // 2)].mean() < .8 or up.sum(1).mean() > 1.7 * w: continue      # above it: a trunk with air on both sides, not the lower edge of a crown
        look = img[round(max(0, y - tall) * f):round((y - 1) * f), round(max(0, x0 - 2 * w) * f):round(min(W, x1 + 2 * w) * f)].astype(np.float32).mean(-1); inner = look[:, round(min(x0, 2 * w) * f):][:, :round(w * f)]
        if inner.size and (inner < .74 * np.percentile(look, 88)).mean() < .62: continue      # sky shines through: twigs, whose mirror image is a strange pattern
        below = np.where(np.isin(g[y + 2:, x0:x1], (pieces.G['ground'], pieces.G['plant'])).mean(1) > .5)[0]; stop = min(y + 2 + (below[0] if len(below) else H), far)
        if stop - y < 3: continue
        a, b, c, d = round((y - 1) * f), round(stop * f), round((x0 - 1) * f), round((x1 + 1) * f); deep = max(8, round(1.5 * w * f)); k = np.arange(1, b - a + 1); k = np.minimum((k - 1) % (2 * deep), 2 * deep - 1 - (k - 1) % (2 * deep)); part = p[np.clip(((a - 1 - np.arange(deep)) / f).astype(int), 0, H - 1)][:, np.clip((np.arange(c, d) / f).astype(int), 0, W - 1)]; on = cv2.GaussianBlur(part[k].astype(np.float32), (0, 0), .6 * f)[..., None]; img[a:b, c:d] = (img[a - 1 - k, c:d] * on + img[a:b, c:d] * (1 - on)).astype(np.uint8); g[y:stop, x0:x1] = pieces.G['plant']; done += 1
    return done

def far_picture(N, M2, plain=False, FAR=pieces.FAR):
    """Sky and far landscape alone; behind everything that stands nearer the sky goes on down to the horizon."""
    import horizon, torch; g = M2.group(); t = M2.dist_log(); near = np.isin(g, [pieces.G[k] for k in ('plant', 'build', 'thin', 'thing', 'person')]) & ~M2.away; near = ndi.binary_dilation(near | (M2.sure < .02), iterations=3); W, H = N.W, N.H; hole = cv2.resize(near.astype(np.float32), (N.W, N.H)); keep = N.know.clone(); N.know = torch.where(torch.from_numpy(hole).to(keep.device) > .2, torch.zeros_like(keep), keep); s = horizon.smear(N); k = torch.nn.functional.avg_pool2d((N.know > .3).float()[None, None], 9, 1, 4)[0]; tex = N.tex * k + s * (1 - k); N.know = keep; img = cv2.resize(tex.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(), (W, H), interpolation=cv2.INTER_AREA); g_ = np.where(near, pieces.G['sky'], g); trunks(img, g_, M2.el); return even(img, g_, film=M2.film, filled=near) if plain else img, near.mean()

def area(cards_, h, most=26., n=72):
    """How far one can walk in every direction: a closed line around the film camera."""
    a = np.linspace(-np.pi, np.pi, n, endpoint=False); return [[float(np.sin(x) * most), float(np.cos(x) * most)] for x in a]

def upon(bodies, p):
    """Bodies were made for a level ground; each is moved along the film's lines of sight until its feet meet the real ground, so that it keeps covering its film picture."""
    out = []
    for b in bodies:
        V = b['V']; foot = V[V[:, 1] < V[:, 1].min() + .06].mean(0) * [1, -1, -1]; foot[1] = p['height']; D = (foot / np.linalg.norm(foot))[None].astype(np.float32); k = float(pieces.meet(p['ground'], p['info'], D)[0] / np.linalg.norm(foot)); k = k if .75 < k < 1.3 else 1.; q = dict(b, V=(V * k).astype(np.float32), on=k)
        if k != 1. and 'sides' in b: pics, maps, w = b['sides']; q['sides'] = (pics, [np.concatenate([np.asarray(m, float).reshape(-1, 4)[:, :3] / k, np.asarray(m, float).reshape(-1, 4)[:, 3:]], 1) for m in maps], w)
        out.append(q)
    return out

def chosen(bodies, r, m, p):
    """Bodies that match the film, standing on the real ground."""
    import figures; bodies = bodies['bodies'] if isinstance(bodies, dict) else bodies; bodies = [x for x in bodies if x['kind'] == 'person' or x['report'].get('stands_on') is not None or x['i'] >= 200 or x['report']['iou'] >= .7]
    for x in bodies: x['unseen'] = x['unseen'] if 'unseen' in x else figures.unseen(x, r, m)
    return upon(bodies, p)

def sorted_out(r, m, say, seen=None, most=5, least=.003):
    """Which things become bodies out of doors. What the film shows high above the ground lies on something: luggage on the roof of a car is built together with the car, and what hangs on nothing is left out. Then the largest few, because each takes most of a minute."""
    import flush, measure, names; T = dict(flush.things(r)); L, h, K = m['level'], m['height'], r['K']; joined = {k: list(v) for k, v in r.get('joined', {}).items()}; gone = set(r.get('unseen', [])); H, W = r['full'].shape[:2]; near = lambda q, n: cv2.dilate(q.astype(np.uint8), np.ones((2 * n + 1,) * 2)) > 0
    for i in sorted(T, key=lambda i: int(T[i].sum())):
        q = T[i]; ys, xs = np.where(q); y1 = np.percentile(ys, 99); u = L @ np.array([(np.median(xs) - K[0, 2]) / K[0, 0], (y1 - K[1, 2]) / K[1, 1], 1.]); floor = h / (u[1] / np.hypot(u[0], u[2])) if u[1] > 1e-3 else 1e9; far = measure.far_of(r, m, q)
        if floor < 1.7 * far or y1 > H - 8: continue
        edge = near(q, 12) & ~q & (np.arange(H)[:, None] > np.median(ys)); on = max(((j, int((edge & T[j]).any(0).sum())) for j in T if j != i and j not in gone and T[j].sum() > .7 * q.sum()), key=lambda x: x[1], default=(None, 0))
        if on[1] > .3 * np.ptp(xs): j = on[0]; joined[j] = joined.get(j, []) + [i] + joined.pop(i, []); T[j] = T[j] | q; gone.add(i); say(f'tárgy {50 + i}: a(z) {50 + j}. tárgyon van, vele együtt készül')
        else: gone.add(i); say(f'tárgy {50 + i}: a levegőben lógna ({far:.1f} m-re van, a talaj ott {floor:.0f} m-re látszik), kimarad')
    for i in T:
        if i not in gone and names.share(r, i, names.GROUND) > .5: gone.add(i); say(f'tárgy {50 + i}: csak egy folt a talajon, kimarad')
    left = sorted((i for i in T if i not in gone), key=lambda i: -int(T[i].sum()))
    for n, i in enumerate(left):
        if n >= most or T[i].sum() < least * H * W: gone.add(i); say(f'tárgy {50 + i}: túl kicsi a filmen ({T[i].mean():.2%}), kimarad')
    r['joined'] = joined; r['unseen'] = sorted(gone)
    if seen is not None: g = cv2.resize(seen["group_film"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST); r['persons'] = g == G['person']; r['solid'] = [i for i in left if (g[T[i]] == G['thing']).mean() > .5]      # vehicles and furniture are never heaps

def go(name, pool, keep=(), nobody=False):
    """The whole way from the stored scene to the viewer's file."""
    import json, torch, turns, horizon, pack, figures; from ball import Ball; from sharp import sharpen; from make import TITLES
    t0 = time.time(); say = lambda s: print(f'  [{time.time() - t0:4.0f} mp] {s}', flush=True); r = load(name); q, m = film(r, pool, say); say(f"kamera {m['height']:.2f} m magasan"); H, W = r['bare'].shape[:2]; f, g, b = (ROOT / f'out/{x}_{name}.{e}' for x, e in (('ball', 'pt'), ('place', 'pkl'), ('figures', 'pkl'))); took, fresh = ROOT / f'out/took_{name}.json', {}
    with turns.card():
        if 'place' in keep and g.exists(): p = pickle.loads(g.read_bytes())
        elif 'stage' in keep and (ROOT / f'out/stage_{name}.pt').exists(): p = again(r, m, pool, say); g.write_bytes(pickle.dumps(p, 4))
        else:
            if 'ball' in keep and f.exists(): x = torch.load(f); B = Ball.__new__(Ball); B.tex, B.know = x['tex'].cuda().float(), x['know'].cuda().float(); B.H, B.W = B.tex.shape[1:]
            else: B = Ball(); B.lay(sharpen(r['bare']), level.shrink(r['K'], 2, 2), m['level'], value=1., ramp=24); horizon.paint(B, pool.get('flux'), np.degrees(np.arctan(W / 2 / r['K'][0, 0])), pool.beside('kinds'), say, wild=wild(q), sky=sky(q, r)); torch.save(dict(tex=B.tex.clamp(0, 255).byte().cpu(), know=B.know.half().cpu()), f); cv2.imwrite(str(ROOT / f'sheets/ball_{name}.jpg'), B.image(1920)[..., ::-1], [1, 90]); fresh['ball'] = time.time() - t0
            t1 = time.time(); p = build(r, m, q, B, pool, say); fresh['place'] = time.time() - t1; del B
            if isinstance(p, dict): g.write_bytes(pickle.dumps(p, 4))
        pool.rest(); torch.cuda.empty_cache()
    t1 = time.time(); bodies = []
    def ready(p):
        if isinstance(p, dict): return p
        t = time.time(); bad = p.wait(); say(f'  a helyszín külön programban készült el, várakozás rá {time.time() - t:.0f} mp' + (f', hiba: {bad}' if bad else '')); p = again(r, m, pool, say) if bad else pickle.loads(g.read_bytes())
        if bad: g.write_bytes(pickle.dumps(p, 4))
        return p
    if not nobody:
        if 'bodies' in keep and b.exists(): bodies = pickle.loads(b.read_bytes()); bodies = bodies['bodies'] if isinstance(bodies, dict) else bodies
        else: m['along'] = (0., 1.); sorted_out(r, m, say, q); bodies = figures.build(r, m, pool, say, name, ROOT / f'out/fig_stage_{name}.pkl'); b.write_bytes(pickle.dumps(bodies, 4)); fresh['bodies'] = time.time() - t1
        p = ready(p); bodies = chosen(bodies, r, m, p)
    p = ready(p); old = json.loads(took.read_text()) if took.exists() else {}; old.update(fresh); took.write_text(json.dumps(old)); info = dict(frames=r['frames'], people=sum(x['kind'] == 'person' for x in bodies), things=sum(x['kind'] != 'person' for x in bodies) + sum(c['kind'] != 1 for c in p['cards']), level=pool.card.label, card=pool.card.name, total=round(sum(old.values()))); mb = pack.open_air(ROOT / f'viewer/levels/{name}.js', name, TITLES.get(name, name), *room.shown(r, m['level']), p, bodies, info); say(f'{name} kész, {mb:.0f} MB, {len(bodies)} test')

if __name__ == '__main__':
    from models import Pool; from gpu import Card
    sys.stdout.reconfigure(encoding='utf-8'); pool = Pool(Card()); a = [x for x in sys.argv[1:] if not x.startswith('--')]; keep = [x[7:] for x in sys.argv[1:] if x.startswith('--keep=')]
    for n in a: go(n, pool, keep, '--nobody' in sys.argv)
