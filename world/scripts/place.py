"""Stage 1 of a world: camera, empty place and a complete turn of pictures around the paused camera."""
import json, sys, time, gc
from da3 import *
from pano import *
from body import whole
from skin import raster
from build import fill as lama
OUTDOOR = {'villa', 'plaza'}

def free(): gc.collect(); torch.cuda.empty_cache()
def frames(name):
    d = ROOT / 'clips' / name; return sorted([*d.glob('*.png'), *d.glob('*.jpg')]) if d.exists() else [ROOT / 'stills' / f'{name}.png']
def mult(v, m=16): return int(round(v / m) * m)

def measure(name, files, people, res=504):
    """Camera and depth of every frame; people are ignored for the camera because they move."""
    m = load('da3-base'); p, t, mem = run(m, files, res if len(files) > 1 else 1008); del m; free()
    E = np.tile(np.eye(4), (len(files), 1, 1)); E[:, :3, :4] = p.extrinsics[:, :3, :4]; return p.depth, p.intrinsics, E @ np.linalg.inv(E[-1]), p.conf, t

def real_surroundings(S, files, D, K, rel, masks, conf, up, floor):
    """Film pixels that earlier frames saw outside the paused picture, moved to where the paused camera would see them."""
    q = 2; w, h = S.w // q, S.h // q; got = np.zeros((h, w, 3), np.uint8); near = np.full((h, w), np.inf, np.float32); before = S.know.mean()
    for i in np.unique(np.linspace(0, len(files) - 2, min(6, len(files) - 1)).round().astype(int)):
        d = cv2.medianBlur(D[i].astype(np.float32), 5); dh, dw = d.shape; P = (grid((dw, dh), K[i]) * d[..., None]).reshape(-1, 3); inv = np.linalg.inv(rel[i]); P = P @ inv[:3, :3].T + inv[:3, 3]
        u, v = to_pano(P, w, h); r = np.linalg.norm(P, axis=1); bad = cv2.dilate(cv2.resize(masks[i].astype(np.uint8), (dw, dh)), np.ones((23, 23))).ravel() > 0; ok = ~bad & (conf[i].ravel() > np.percentile(conf[i], 10))
        I = np.arange(dw * dh).reshape(dh, dw); a, b, c, e = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, 1:].ravel(); F = np.vstack([np.stack([a, b, c], 1), np.stack([c, b, e], 1)])
        rf, uf = r[F], u[F]; F = F[ok[F].all(1) & (rf.max(1) < rf.min(1) * 1.06) & (np.ptp(uf, axis=1) < w / 4)]
        z, who, bc = raster(np.stack([u, v, r], 1), F, (h, w)); m = (who >= 0) & (z < near * .98)
        if not m.any(): continue
        im = cv2.imread(str(files[i]))[..., ::-1]; fy, fx = im.shape[0] / dh, im.shape[1] / dw; T = F[who[m]]; g = (np.stack([T % dw, T // dw], -1) * bc[m][..., None]).sum(1); mu, mv = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32); mu[m], mv[m] = (g[:, 0] + .5) * fx - .5, (g[:, 1] + .5) * fy - .5
        s = cv2.remap(im, mu, mv, cv2.INTER_AREA); fresh = m & ~np.isfinite(near); got[fresh] = s[fresh]; near[m] = np.minimum(near[m], z[m])
    y = dirs(w, h) @ -up.astype(np.float32); near = np.where((y > .12) & (near * y < .88 * floor), np.inf, near) if floor else near
    k = np.isfinite(near).astype(np.uint8); k = cv2.morphologyEx(cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((25, 25)))
    k = cv2.GaussianBlur(cv2.erode(k, np.ones((25, 25))).astype(np.float32), (0, 0), 11); big = cv2.resize(got, (S.w, S.h), interpolation=cv2.INTER_CUBIC); a = np.clip(cv2.resize(k, (S.w, S.h)) * 2 - 1, 0, 1) * (1 - S.know)
    both = cv2.resize(cv2.erode(k, np.ones((5, 5))), (S.w, S.h)) * S.know; big = match(big, S.rgb, both, True)      # the light changes a little during a shot
    S.rgb = (S.rgb * (1 - a[..., None]) + big * a[..., None]).astype(np.uint8); S.know = np.maximum(S.know, a); return float(S.know.mean() - before)

MAGENTA = np.array([255, 0, 255], np.uint8)
def turn_around(S, flux, up_R, kind, log, film_fov, colours):
    """Fills the rest of the sphere view by view; every new view sees its finished neighbours."""
    size = (768, 768); tilt = np.degrees(np.arcsin(-up_R[1, 2])); start = [(0, tilt if f < 90 else 0, f) for f in (film_fov * 1.3, film_fov * 1.75) if f < 86]      # widen step by step, or a long lens looks like a picture in a small room
    plan = start + [(0, 0), (0, -70), (0, 70), (58, 0), (-58, 0), (116, 0), (-116, 0), (180, 0), (180, -70), (180, 70)]
    for yaw, pitch, *fov in plan:
        K = lens(size, fov[0] if fov else 96); R = up_R.T @ rot(yaw, pitch); img, know = S.look(R, K, size); hole = know < .5
        if hole.mean() < .004: continue
        hole = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5))) > 0; q = img.copy(); q[hole] = MAGENTA; prompt = 'fill_down' if pitch < -45 else 'fill_up' if pitch > 45 and kind == 'fill' else kind
        t = time.perf_counter(); new = lama(img, hole) if hole.mean() < .1 else np.asarray(flux(prompt, [Image.fromarray(q)], size, seed=3)); left = (np.abs(new.astype(int) - MAGENTA).sum(-1) < 90).mean()
        new = match(anchor(new, hole, colours), img, know); S.paste(new, R, K, ramp=70); log.append((yaw, pitch, f'{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB', round(float(hole.mean()), 2), round(float(left), 3), round(time.perf_counter() - t, 1))); print(name_of(kind), log[-1], flush=True)
name_of = lambda k: f'  {k}'

def clear_out(name, d, img, flux, finder):
    """Takes the furniture out too: returns the bare place, and every large thing with its outline and distance (relative to the bare place)."""
    H, W = img.shape[:2]; s = min(1, 1344 / W); small = (mult(W * s), mult(H * s)); bare = np.asarray(flux('bare', [Image.fromarray(img).resize(small, Image.LANCZOS)], small)); bare = cv2.resize(bare, (W, H), interpolation=cv2.INTER_CUBIC); flux.to('cpu')
    m = load('da3-base'); ds = []
    for x in (img, bare): ds.append(cv2.resize(m.inference([x], process_res=1008).depth[0], (W, H), interpolation=cv2.INTER_LINEAR))
    del m; free(); change = cv2.GaussianBlur(np.abs(np.log((img.astype(np.float32) + 8) / (bare + 8.))).mean(-1), (0, 0), 3); calm = change < np.percentile(change, 50); ratio = ds[1] / ds[0]; ratio /= np.median(ratio[calm])
    out = ((ratio > 1.06) & (change > .16)).astype(np.uint8); out = cv2.morphologyEx(cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((21, 21))); n, lab, st, _ = cv2.connectedComponentsWithStats(out); wipe = np.zeros((H, W), np.uint8); things = []; finder.sam.cuda()
    for i in np.argsort(-st[:, 4]):
        if i == 0 or st[i, 4] < 250: continue
        c = lab == i
        if st[i, 4] > .004 * H * W and len(things) < 4:
            mask, like = finder.outline(Image.fromarray(img), c); mask = whole([dict(name='person', mask=mask if like > .55 else c)])[0]['mask']; over = max([(mask & t['mask']).sum() / mask.sum() for t in things], default=0)
            print(f'  {name}: thing of {mask.sum()} px, outline agrees {like:.2f}, stands out {np.median(ratio[c]):.2f}', flush=True)
            if like < .6 and np.median(ratio[c]) < 1.13: continue      # a door or a shadow stays on the wall
            if over < .4: things.append(dict(mask=mask, near=float(np.median((ds[0] / ds[1])[mask & c])) if (mask & c).any() else 1.)); wipe |= mask.astype(np.uint8)
        wipe |= c.astype(np.uint8)
    finder.sam.cpu(); free(); flux.to('cuda'); a = cv2.GaussianBlur(cv2.dilate(wipe, np.ones((19, 19))).astype(np.float32), (0, 0), 4)[..., None]; bare = match(bare, img, 1 - cv2.dilate(wipe, np.ones((31, 31))).astype(np.float32))
    return (img * (1 - a) + bare * a).clip(0, 255).astype(np.uint8), things

def make(name, finder, flux):
    d = ROOT / 'out' / f'world_{name}'; d.mkdir(exist_ok=True); T = {}; t0 = time.perf_counter(); finder.det.cuda(); finder.sam.cuda(); files = frames(name); im = Image.open(files[-1]).convert('RGB'); full = np.asarray(im)
    found = finder(im, wanted=None, score=.5); ps = whole([f for f in found if f['score'] > .6 or f['name'] != 'person']); masks = []
    for f in files: g = whole(finder(Image.open(f).convert('RGB'), wanted=('person', 'backpack', 'handbag', 'tie'), score=.5)); masks.append(np.any([p['mask'] for p in g], 0) if g else np.zeros(full.shape[:2], bool))
    finder.det.cpu(); finder.sam.cpu(); free(); T['people'] = time.perf_counter() - t0
    # The place without people. Only what was behind them is painted; every other pixel stays film.
    t = time.perf_counter(); flux.to('cuda'); H, WW = full.shape[:2]; s = min(1, 1344 / WW); small = (mult(WW * s), mult(H * s)); out = np.asarray(flux('empty', [im.resize(small, Image.LANCZOS)], small)); out = cv2.resize(out, (WW, H), interpolation=cv2.INTER_CUBIC)
    change = cv2.GaussianBlur(np.abs(out.astype(np.float32) - full).mean(-1), (0, 0), 4); people = []
    for p in ps:          # A statue looks like a person to the finder, but the editor leaves it standing.
        y0, y1, x0, x1 = p['box'][1], p['box'][3], p['box'][0], p['box'][2]; m = p['mask'][y0:y1, x0:x1]; g = [cv2.GaussianBlur(cv2.cvtColor(q[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)[m] for q in (full, out)]
        same = float(np.corrcoef(*g)[0, 1]); p['stays'] = same > .8; people.append(p); print(f"  {name}: person {p['mask'].sum()} px, likeness after editing {same:.2f}{' -> part of the place' if p['stays'] else ''}", flush=True)
    gone = [p for p in people if not p['stays']]; hide = np.any([p['mask'] for p in gone], 0) if gone else np.zeros((H, WW), bool)
    # Shadows and reflections of the removed people go too: follow the change outwards from the mask.
    grown = cv2.dilate(hide.astype(np.uint8), np.ones((25, 25))); near = cv2.dilate(hide.astype(np.uint8), np.ones((3, 3)), iterations=int(.05 * H)); a = cv2.GaussianBlur(np.maximum(grown, ((change > 22) & (near > 0)).astype(np.uint8)).astype(np.float32), (0, 0), 5)[..., None]
    out = match(out, full, 1 - cv2.dilate(masks[-1].astype(np.uint8), np.ones((41, 41))).astype(np.float32)); plate = (full * (1 - a) + out * a).clip(0, 255).astype(np.uint8); Image.fromarray(plate).save(d / 'furnished.png'); furnished = plate; plate, things = clear_out(name, d, furnished, flux, finder); Image.fromarray(plate).save(d / 'plate.png'); T['empty'] = time.perf_counter() - t
    t = time.perf_counter(); flux.to('cpu'); D, K, rel, conf, _ = measure(name, files[:-1] + [d / 'plate.png'], masks); T['camera'] = time.perf_counter() - t
    from build import floor_plane
    dh, dw = D[-1].shape; k = K[-1]; P = grid((dw, dh), k) * D[-1][..., None]; fl = floor_plane(P, np.random.default_rng(1)); up = np.asarray(fl[0]) if fl else np.array([0, -1., 0])
    if up[1] > -.8: up = np.array([0, -1., 0])
    KF = k.copy(); KF[0] *= WW / dw; KF[1] *= H / dh; KF[0, 2] += (WW / dw - 1) / 2; KF[1, 2] += (H / dh - 1) / 2
    t = time.perf_counter(); S = Sphere(); S.paste(plate, np.eye(3), KF, only_new=False); film = S.know.mean(); extra = real_surroundings(S, files, D, K, rel, masks, conf, up, float(fl[1]) if fl else 0) if len(files) > 1 else 0; T['earlier frames'] = time.perf_counter() - t; real = S.know.copy()
    t = time.perf_counter(); flux.to('cuda'); log = []; turn_around(S, flux, level(up), 'fill_out' if name.rstrip('2') in OUTDOOR else 'fill', log, 2 * np.degrees(np.arctan(WW / 2 / KF[0, 0])), palette(plate)); flux.to('cpu'); T['surroundings'] = time.perf_counter() - t
    cv2.imwrite(str(d / 'pano.jpg'), S.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
    np.savez(d / 'place.npz', K=KF, up=up, D=D[-1], Kd=k, rel=rel, real=(cv2.resize(real, (2048, 1024), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8), hide=hide, masks=np.array([p['mask'] for p in gone]) if gone else np.zeros((0, H, WW), bool), floor=np.array([fl[1] if fl else 0]), things=np.array([t['mask'] for t in things]) if things else np.zeros((0, H, WW), bool), near=np.array([t['near'] for t in things]))
    print(name, f'film {film:.1%}, earlier frames {extra:.1%}', {a: round(b, 1) for a, b in T.items()}, f'total {time.perf_counter() - t0:.1f} s', flush=True)

if __name__ == '__main__':
    from people import Finder; from flux import Flux
    F = Finder(); X = Flux()
    for n in sys.argv[1:]: make(n, F, X)
