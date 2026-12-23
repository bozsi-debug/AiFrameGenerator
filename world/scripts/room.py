"""Stage 1: the paused frame becomes a bare, complete place; people and furniture are taken out and kept as cut-outs."""
import time
from place import *
from build import floor_plane
from sharp import sharpen
from align import relief
from scipy import ndimage as ndi

def small_size(W, H, view): s = min(1, (1.55 * view) / W); return mult(W * s), mult(H * s)
def big(img, W, H): return cv2.resize(sharpen(img) if img.shape[1] < .8 * W else img, (W, H), interpolation=cv2.INTER_AREA if img.shape[1] * 2 > W else cv2.INTER_CUBIC)

STYLES = ('inside_modern', 'inside_classic', 'inside_rustic')
def surround(S, pool, up_R, outdoor, fov, film, say, hues):
    """Paints the rest of the turn. The missing part is first smeared in from its surroundings, which gives the right colours, and then painted properly."""
    v = pool.card.view; size = (v, v); tilt = np.degrees(np.arcsin(up_R[1, 2])); plan = [(0, tilt, f) for f in (fov * 1.35,) if f < 80] + ([(0, 0), (0, 68), (0, -68), (58, 0), (-58, 0), (116, 0), (-116, 0), (180, 0), (180, -68), (180, 68)] if pool.card.level > 1 else [(0, 0), (0, 68), (0, -68), (84, 0), (-84, 0), (180, 0), (180, -68), (180, 68)])
    style = None
    for n, (yaw, pitch, *f) in enumerate(plan):
        K = lens(size, f[0] if f else 96); R = up_R.T @ rot(yaw, pitch); img, know = S.look(R, K, size); hole = know < .5
        if hole.mean() < .003: continue
        hole = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9))) > 0; new = lama(img, hole)
        if hole.mean() > .14:
            base, mk = Image.fromarray(new), Image.fromarray((hole * 255).astype(np.uint8)); kind = 'outside' if outdoor else 'inside_down' if pitch > 45 else 'inside_up' if pitch < -45 else style; picks = []
            # The first view decides what the whole place looks like: paint it in several styles and keep the one that belongs best to the film.
            options = [(k_, q) for q in range(pool.card.tries) for k_ in STYLES] if kind is None else [(kind, q) for q in range(pool.card.tries if n < 2 else 1)]
            for k_, q in options: o = np.asarray(pool.get('flux')(k_, [], size, seed=3 + 11 * q, base=base, mask=mk)); picks.append((pool.beside('eye')(o, hole) if len(options) > 1 else 0, k_, o))
            top = max(picks, key=lambda x: x[0]); new = top[2]; style = style or (top[1] if kind is None else None)
            if len(picks) > 1 and not (pool.card.tries > 1 and n < 1): pool.rest(but='flux')
            if len(picks) > 1: say('hasonlóság a filmhez: ' + ', '.join(f'{x[1].split("_")[-1]} {x[0]:.3f}' for x in picks))
        new = grade(new, hole, hues); now = palette(new, hole)
        k = np.clip((film[0] + 6) / (now[0] + 6), .4, 1.5) ** .75; new = np.where(hole[..., None], new * k, new).clip(0, 255).astype(np.uint8)      # stay near the brightness of the film
        new = match(new, img, know); S.paste(sharpen(new, strength=.8), R, lens((2 * v, 2 * v), f[0] if f else 96), ramp=v // 6); say(f'környezet {n + 1}/{len(plan)}')

def solids(img, bare, D, K, lv, fl, finder, da3, most):
    """Outlines of the large things that stand in the place, cleaned with SAM 2.1; the shiny floor below them is cut off by its direction."""
    H, W = img.shape[:2]; da, db = (cv2.resize(da3.inference([x], process_res=1008).depth[0], (W, H), interpolation=cv2.INTER_LINEAR) for x in (img, bare)); change = cv2.GaussianBlur(np.abs(np.log((img.astype(np.float32) + 8) / (bare + 8.))).mean(-1), (0, 0), 2); ratio = db / da; ratio /= np.median(ratio[change < np.percentile(change, 45)])
    flat = (relief(cv2.GaussianBlur(da, (0, 0), 2), K) @ lv.T)[..., 1] < -.82; R = grid((W, H), K); y = (R @ lv.T)[..., 1]; out = ((ratio > 1.06) & (change > .14)).astype(np.uint8); out = cv2.morphologyEx(cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(((ratio > 1.12) & (change > .1)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13)))); wipe = out.copy(); found = []; taken = np.zeros((H, W), bool)
    for i in np.argsort(-st[:, 4]):
        if i == 0 or st[i, 4] < .0035 * H * W or len(found) >= most: continue
        c = lab == i; inner = ndi.distance_transform_edt(c); ys, xs = np.where(inner > max(4, .35 * inner.max())); pick = np.random.default_rng(0).choice(len(xs), min(8, len(xs)), replace=False); yy, xx = np.where(c); box = [float(np.percentile(xx, .5)) - 6, float(np.percentile(yy, .2)) - 6, float(np.percentile(xx, 99.5)) + 6, float(np.percentile(yy, 99.8)) + 6]
        with torch.inference_mode():
            inp = finder.proc(images=Image.fromarray(img), input_boxes=[[box]], input_points=[[[[float(xs[j]), float(ys[j])] for j in pick]]], input_labels=[[[1] * len(pick)]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); M = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy()[0] > 0
        like = [(q & c).sum() / (q | c).sum() for q in M]; mask = M[int(np.argmax(like))] | (cv2.erode(c.astype(np.uint8), np.ones((5, 5))) > 0); mask &= cv2.dilate(c.astype(np.uint8), np.ones((61, 61))) > 0
        # The floor in front of a thing faces up and reaches the lower end of the outline.
        rows = np.where(mask.any(1))[0]; low = np.zeros((H, W), bool); low[int(rows[0] + .72 * np.ptp(rows)):] = True; ground = flat & low & mask; gl, gk = ndi.label(ground); keep_out = np.zeros_like(mask)
        for j in range(1, gk + 1):
            q = gl == j
            if q.sum() > 60 and (np.where(q.any(1))[0][-1] >= rows[-1] - .06 * np.ptp(rows)): keep_out |= q
        mask &= ~cv2.dilate(keep_out.astype(np.uint8), np.ones((3, 3))).astype(bool); core = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 25))); l3, k3 = ndi.label(core)
        if k3:
            s3 = np.bincount(l3.ravel()); s3[0] = 0; names = [j for j in range(1, k3 + 1) if s3[j] > .02 * s3.max()]; near = np.argmin([cv2.distanceTransform((l3 != j).astype(np.uint8), cv2.DIST_L2, 5) for j in names], 0); x0 = np.where((l3 == int(s3.argmax())).any(0))[0]; mask &= np.isin(near, [q for q, j in enumerate(names) if np.mean([x0[0] <= x <= x0[-1] for x in np.where((l3 == j).any(0))[0]]) > .7])
        mask = ndi.binary_fill_holes(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))); l2, k2 = ndi.label(mask)
        if not k2: continue
        s2 = np.bincount(l2.ravel()); s2[0] = 0; g = int(s2.argmax()); cols = np.where((l2 == g).any(0))[0]
        for j in range(1, k2 + 1):
            if j != g:
                q = np.where((l2 == j).any(0))[0]
                if s2[j] < .01 * s2[g] or np.mean((q >= cols[0]) & (q <= cols[-1])) < .8: mask[l2 == j] = False
        far = float(np.median(ratio[mask])) if mask.any() else 0
        if far < 1.12 or (mask & taken).sum() > .3 * mask.sum() or mask.sum() < .003 * H * W: continue
        taken |= mask; wipe |= mask.astype(np.uint8); found.append(dict(mask=mask, stand=far))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wipe)
    for i in range(1, n):                                   # doors, pictures and shadows that hardly stand out stay on the wall
        c = lab == i
        if st[i, 4] < 200 or (np.median(ratio[c]) < 1.1 and not (c & taken).any()): wipe[c] = 0
    return found, wipe, da

def look_around(files, F, pool, say):
    """What the pictures before and after the chosen one add (around.py). Files are in this order: before it, after it backwards (their numbers start at 50), the chosen one."""
    import around
    if len(files) < 3: return None
    pics = [np.asarray(Image.open(f).convert('RGB')) for f in files]; H, W = pics[-1].shape[:2]
    if any(p.shape != pics[-1].shape for p in pics): return None
    after = sum(f.stem.isdigit() and int(f.stem) >= 50 for f in files[:-1]); found = [F(Image.fromarray(p), wanted=None, score=.4) for p in pics]; busy = [around.people_of(q, (H, W)) for q in found]; ways = around.moves(pics, busy, after); turn = around.turned(ways, W, H); say(f'{len(files) - 1 - after} kép előtte, {after} utána; {sum(h is not None for h, _ in ways)} illeszkedik, a kamera elfordulása a kép {turn:.0%}-a'); busy = around.drives(found, busy, ways, W, H); wide = None
    if turn > .05:
        m = pool.get('da3'); fs = []
        for p in [pics[-1]] + pics[:-1][::-1][:4]: q = m.inference([p], process_res=504); h, w = q.depth[0].shape; k = q.intrinsics[0]; fs.append(float(np.sqrt(k[0, 0] * W / w * k[1, 1] * H / h)))
        f0 = float(np.median([f for f in fs if abs(f / fs[0] - 1) < .15])); from build import fill
        wide = around.widen(pics, busy, ways, f0, fill, say)
        if wide: wide.update(own=pics[-1], f0=f0); ways = wide['ways']
    return dict(frames=pics[:-1], busy=busy[:-1], ways=ways, wide=wide)

def shown(r, level):
    """The chosen film picture itself with its lens and direction: the walk starts there, also when the place was built from a wider picture. Returns (picture, lens, camera to level frame)."""
    q = r.get('shown')
    if not q: return r['full'], r['K'], level
    H, W = q['film'].shape[:2]; z = r['K'][1, 1] / q['fw']; return q['film'], np.array([[q['f'] * z, 0, (W - 1) / 2], [0, q['f'] * z, (H - 1) / 2], [0, 0, 1.]]), np.asarray(level) @ q['R']

def build(name, files, pool, d, say, outdoor=False, child=False, world=True):
    T = {}; tick = time.perf_counter(); lap = lambda k: (T.__setitem__(k, T.get(k, 0) + time.perf_counter() - tick), )
    im = Image.open(files[-1]).convert('RGB'); full = np.asarray(im); H, W = full.shape[:2]; F = pool.get('finder'); shot = look_around(files, F, pool, say)
    if shot and shot['wide']: q = shot['wide']; full = q['full']; im = Image.fromarray(full); H, W = full.shape[:2]; im.save(d / 'wide.png'); files, count = [d / 'wide.png'], len(files)
    else: count = len(files)
    F = pool.get('finder'); found = F(im, wanted=None, score=.5); ps = whole([f for f in found if f['score'] > .6 or f['name'] != 'person']); most = 9; pickf = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, min(most, len(files))).round().astype(int))]; masks = []
    for f in pickf[:-1]: g = whole(F(Image.open(f).convert('RGB'), wanted=('person', 'backpack', 'handbag', 'tie'), score=.4)); masks.append(np.any([p['mask'] for p in g], 0) if g else np.zeros((H, W), bool))
    masks.append(np.any([p['mask'] for p in ps], 0) if ps else np.zeros((H, W), bool)); say('szereplők megkeresve')
    small = small_size(W, H, pool.card.view); out = big(np.asarray(pool.get('flux')('empty', [im.resize(small, Image.LANCZOS)], small)), W, H).copy(); change = cv2.GaussianBlur(np.abs(out.astype(np.float32) - full).mean(-1), (0, 0), 4); gone = []
    for p in ps:
        y0, y1, x0, x1 = p['box'][1], p['box'][3], p['box'][0], p['box'][2]; m = p['mask'][y0:y1, x0:x1]; g = [cv2.GaussianBlur(cv2.cvtColor(q[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)[m] for q in (full, out)]
        if np.corrcoef(*g)[0, 1] <= .8: gone.append(p)      # else a statue: it stays with the place
    hide = np.any([p['mask'] for p in gone], 0) if gone else np.zeros((H, W), bool); near = cv2.dilate(hide.astype(np.uint8), np.ones((3, 3)), iterations=int(.05 * H)); a = cv2.GaussianBlur(np.maximum(cv2.dilate(hide.astype(np.uint8), np.ones((25, 25))), ((change > 22) & (near > 0)).astype(np.uint8)).astype(np.float32), (0, 0), 5)[..., None]
    known = 1 - cv2.dilate(masks[-1].astype(np.uint8), np.ones((41, 41))).astype(np.float32); out = match(out, full, known)
    if shot and hide.any(): import around; real_, sure_ = around.behind(shot['frames'], shot['busy'], shot['ways'], full, a[..., 0] > .02, say); out = out * (1 - sure_[..., None]) + real_ * sure_[..., None]      # what stands behind the people, where another picture of the shot shows it
    loose = np.any([f['mask'] for f in found if f['name'] == 'umbrella'] or [np.zeros((H, W), bool)], 0) & ~hide      # an umbrella whose handle is not seen would stay in the air when its owner is taken out
    if gone and loose.any(): from build import fill; loose = cv2.dilate(loose.astype(np.uint8), np.ones((2 * max(4, W // 150) + 1,) * 2)) > 0; q = cv2.GaussianBlur(loose.astype(np.float32), (0, 0), 2)[..., None]; out = out * (1 - q) + np.asarray(fill((full * (1 - a) + out * a).clip(0, 255).astype(np.uint8), loose)) * q; a = np.maximum(a, q)
    furnished = (full * (1 - a) + out * a).clip(0, 255).astype(np.uint8); say('üres háttér kész')
    bare = big(np.asarray(pool.get('flux')('bare_out' if outdoor and not world else 'bare', [Image.fromarray(furnished).resize(small, Image.LANCZOS)], small)), W, H); m = pool.get('da3'); m0 = m.inference([bare], process_res=1008); k0 = m0.intrinsics[0]; h0, w0 = m0.depth[0].shape; K0 = k0.copy(); K0[0] *= W / w0; K0[1] *= H / h0; K0[0, 0] = K0[1, 1] = np.sqrt(K0[0, 0] * K0[1, 1]); fl0 = floor_plane(grid((w0, h0), k0) * m0.depth[0][..., None], np.random.default_rng(1)); up0 = np.asarray(fl0[0]) if fl0 and fl0[0][1] < -.8 else np.array([0, -1., 0])
    F2 = pool.waiting('finder'); F2.sam.cuda(); things, wipe, near_depth = solids(furnished, bare, None, K0, level(up0), None, F2, m, pool.card.things) if world else (lambda o: o.furniture(furnished, bare, m, F2, wheels=o.vehicles(F2, furnished) if outdoor else ()))(__import__('objects')); F2.sam.cpu(); torch.cuda.empty_cache()
    a = cv2.GaussianBlur(cv2.dilate(wipe, np.ones((19, 19))).astype(np.float32), (0, 0), 4)[..., None]; plate = (furnished * (1 - a) + match(bare, furnished, 1 - cv2.dilate(wipe, np.ones((31, 31))).astype(np.float32)) * a).clip(0, 255).astype(np.uint8); Image.fromarray(furnished).save(d / 'furnished.png'); Image.fromarray(plate).save(d / 'plate.png'); say(f'{len(gone)} szereplő és {len(things)} tárgy külön véve')
    # The camera from the bare picture alone, and together with the other pictures of the shot. When the two disagree about where up is, the others mislead (a soft old series, a zoom): then the bare picture alone counts.
    def seen_from(p): D, k = p.depth[-1], p.intrinsics[-1]; dh, dw = D.shape; fl = floor_plane(grid((dw, dh), k) * D[..., None], np.random.default_rng(1)); return D, k, fl, np.asarray(fl[0]) if fl and fl[0][1] < -.8 else np.array([0, -1., 0])
    p, _, _ = run(m, [d / 'plate.png'], 1008); D, k, fl, up = seen_from(p); rel = Ks = None
    if len(pickf) > 1:
        q, _, _ = run(m, pickf[:-1] + [d / 'plate.png'], 504); D2, k2, fl2, up2 = seen_from(q); off = float(np.degrees(np.arccos(np.clip(up @ up2 / np.linalg.norm(up) / np.linalg.norm(up2), -1, 1)))); say(f'a kamera állása {len(pickf)} képből {off:.1f} fokkal tér el attól, amit a kép maga mutat' + (', a kép maga számít' if off > 4 else ''))
        if off <= 4: D, k, fl, up, p = D2, k2, fl2, up2, q; E = np.tile(np.eye(4), (len(pickf), 1, 1)); E[:, :3, :4] = p.extrinsics[:, :3, :4]; rel, Ks = E @ np.linalg.inv(E[-1]), p.intrinsics
    dh, dw = D.shape; k = k.copy(); floor = float(fl[1]) if fl else 0
    K = k.copy(); K[0] *= W / dw; K[1] *= H / dh; K[0, 2] += (W / dw - 1) / 2; K[1, 2] += (H / dh - 1) / 2; one = m.inference([full], process_res=1008); true_f = lambda q, w, h: float(np.sqrt(q[0, 0] * W / w * q[1, 1] * H / h)); near504 = [m.inference([x], process_res=504) for x in [full] + [np.asarray(Image.open(f).convert('RGB')) for f in pickf[:-1][::-1][:4]]]; fs = [true_f(q.intrinsics[0], q.depth[0].shape[1], q.depth[0].shape[0]) for q in near504]; fs = [f for f in fs if abs(f / fs[0] - 1) < .15]; fs = [shot['wide']['f']] if shot and shot['wide'] else fs;      # only untouched film pictures: painted ones give a lens up to a fifth too short
    say('lencse ' + ', '.join(f'{f:.0f}' for f in fs) + ' képpont'); K[0, 0] = K[1, 1] = float(np.median(fs)); k[0, 0] = K[1, 1] * dw / W; k[1, 1] = K[1, 1] * dh / H; full_d = one.depth[0]; far = cv2.resize(D.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); on = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR); calm = ~cv2.dilate((hide | (wipe > 0)).astype(np.uint8), np.ones((31, 31))).astype(bool); calm = calm if calm.mean() > .1 else ~hide
    fd, nd = on(full_d) * float(np.median((far / on(full_d))[calm])), near_depth * float(np.median((far / near_depth)[calm]))
    S = real = None
    if world:                                                # only the older ways of building need the panorama
        S = Sphere(pool.card.pano, pool.card.pano // 2); S.paste(plate, np.eye(3), K, only_new=False); extra = real_surroundings(S, pickf, p.depth, Ks, rel, masks, p.conf, up, floor) if rel is not None else 0; real = cv2.resize(S.know, (2048, 1024), interpolation=cv2.INTER_AREA)
    if world: surround(S, pool, level(up), outdoor, 2 * np.degrees(np.arctan(W / 2 / K[0, 0])), palette(plate), say, tones(plate))
    return dict(full=full, furnished=furnished, plate=plate, sphere=S, K=K, Kd=k, D=D, up=up, floor=floor, people=[p['mask'] for p in gone], things=[t['mask'] for t in things], depth_people=fd, depth_things=nd, real=real, child=child, frames=count, **(dict(shown=dict(film=shot['wide']['own'], f=shot['wide']['f0'], fw=shot['wide']['f'], R=shot['wide']['R'])) if shot and shot['wide'] else {}))
