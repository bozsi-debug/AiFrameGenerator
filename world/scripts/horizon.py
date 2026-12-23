"""Paints the rest of the turn around the film camera, in the open air: the film picture goes on to both sides until the two ends meet behind the camera."""
import cv2, numpy as np, torch
from PIL import Image
from ball import Ball, blur
from surfaces import look, lens, T
from sharp import sharpen

def smear(B, steps=6):
    """Fills the open part of the ball with soft colours from the nearest known ones at the same height: ground goes on as ground, sky as sky."""
    know = (B.know > .02).float(); k = max(1, B.W // 1024); t = torch.nn.functional.avg_pool2d((B.tex * know)[None], k)[0]; w = torch.nn.functional.avg_pool2d(know[None, None], k)[0]; out = torch.zeros_like(t); have = torch.zeros_like(w); H, W = w.shape[1:]
    for s in (3, 8, 20, 50, 120, 300):                          # wide to the sides, narrow in height
        x = torch.arange(-min(3 * s, W // 2), min(3 * s, W // 2) + 1, device=t.device, dtype=t.dtype); g = torch.exp(-.5 * (x / s) ** 2); r = len(x) // 2; f = lambda q: torch.nn.functional.conv2d(torch.nn.functional.pad(q[:, None], (r, r, 0, 0), mode='circular'), g[None, None, None])[:, 0]; a, b = f(t), f(w); v = max(1., s / 12); y = torch.arange(-int(3 * v), int(3 * v) + 1, device=t.device, dtype=t.dtype); h = torch.exp(-.5 * (y / v) ** 2); q = len(y) // 2; f2 = lambda z: torch.nn.functional.conv2d(torch.nn.functional.pad(z[:, None], (0, 0, q, q), mode='replicate'), h[None, None, :, None])[:, 0]; a, b = f2(a), f2(b); m = (have < 1) & (b > .02 * float(g.sum() * h.sum())); out = torch.where(m, a / b.clamp(min=1e-6), out); have = torch.where(m, torch.ones_like(have), have)
    # Rows no picture reaches take the colours of the nearest row that has some.
    for y in range(H // 2, -1, -1): m = have[0, y] < 1; out[:, y, m] = out[:, min(H - 1, y + 1), m]; have[0, y, m] = 1
    for y in range(H // 2, H): m = have[0, y] < 1; out[:, y, m] = out[:, y - 1, m]; have[0, y, m] = 1
    return torch.nn.functional.interpolate(blur(out, 3)[None], (B.H, B.W), mode='bilinear', align_corners=False)[0]

def order(half, fov=75., step=44.):
    """Looks to paint, right and left in turn, closing behind the camera. half: half the width of the film picture in degrees."""
    a = max(half + fov / 2 - 26, 30.); right = []
    while a < 180 - step / 2: right.append(a); a += step
    return [y for r in right for y in (r, -r)] + [180.]

def broken(net, img, hole, gap=7):
    """Longest piece of the seam (share of the picture's height) where a house stops against open sky: the painter built on something the film shows differently."""
    import kinds; h, w = 192, round(192 * img.shape[1] / img.shape[0]); g = cv2.resize(net(img, sizes=(512,))[0].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); q = cv2.resize(hole.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5; worst = 0; sky, house = kinds.ORDER.index('sky'), kinds.ORDER.index('build')
    for g, q in ((g, q), (g.T, q.T)):                          # upright seams, then level ones: a level one may bend, so it is followed from column to column
        s = q[:, 1:] != q[:, :-1]; off = np.zeros(len(g), bool)
        for y in range(len(g)):
            for x in np.where(s[y])[0]: a, b = g[y, max(0, x - gap // 2)], g[y, min(g.shape[1] - 1, x + 1 + gap // 2)]; off[y] |= {a, b} == {sky, house}
        run = 0
        for v in off: run = run + 1 if v else 0; worst = max(worst, run)
    return worst / h

def one(B, flux, yaw, pitch, fov, size, kind, seed, net=None, most=.028):
    """Paints what is still open in one look and lays it onto the ball. Returns the share that was open."""
    K, R = lens(*size, fov), look(yaw, pitch); img, know = B.look(K, R, size); hole = (know < .3).cpu().numpy()
    if hole.mean() < .01: return 0.
    soft, _ = B.look(K, R, size, tex=smear(B)); img, soft = img.cpu().numpy(), soft.cpu().numpy(); hole = cv2.dilate(hole.astype(np.uint8), np.ones((13, 13))) > 0; a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 5)[..., None]; base = np.where(hole[..., None], soft * a + img * (1 - a), img).clip(0, 255).astype(np.uint8)
    tries = []
    for n in range(3 if net is not None else 1):               # a roof that ends in the air at the seam: once more
        new = np.asarray(flux(kind, [], size, seed=seed + 100 * n, base=Image.fromarray(base), mask=Image.fromarray((hole * 255).astype(np.uint8)))); tries.append((broken(net, np.where(hole[..., None], new, base).astype(np.uint8), hole) if net is not None else 0., n, new))
        if tries[-1][0] <= most: break
    if len(tries) > 1: print(f'  a varratnál megszakadó ház, {len(tries)} próba: ' + ', '.join(f'{t[0]:.3f}' for t in tries), flush=True)
    new = min(tries, key=lambda t: t[:2])[2]; new = fit(new, img, hole); keep = cv2.GaussianBlur(cv2.erode(hole.astype(np.uint8), np.ones((5, 5))).astype(np.float32), (0, 0), 3); B.lay(sharpen(new, strength=.8), lens(2 * size[0], 2 * size[1], fov), R, weight=cv2.resize(keep, (2 * size[0], 2 * size[1])), ramp=30); return float(hole.mean())

def rim(B, net, yaw, pitch):
    """Which part of the border of what is known, in the direction of a look, cuts through a tree or a house. Wires, clouds and poles do not count: they may end there. And how much of it is house, and how much a ceiling."""
    import kinds; size = (1008, 756); img, know = B.look(lens(*size, 80.), look(yaw, pitch), size); know = (know > .3).cpu().numpy(); _, _, names, c = q = net(img.cpu().numpy().clip(0, 255).astype(np.uint8), sizes=(512,)); g = q[0]; h, w = g.shape; roof = np.asarray(c[[i for i, v in names.items() if v.split(',')[0] == 'ceiling'][0]].float().cpu()); k = cv2.resize(know.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); f = max(1, h // 126); inner = cv2.erode(k, np.ones((2 * f + 1, 2 * f + 1)), borderValue=1); edge = (k > 0) & (inner == 0); edge[int(.8 * h):] = False
    return (*(float((g == kinds.ORDER.index(k))[edge].mean()) for k in ('plant', 'build')), float(cv2.resize(roof.astype(np.float32), (w, h))[edge].mean())) if edge.sum() > 50 else (0., 0., 0.)

def paint(B, flux, half, net, say=print, view=768, seed=3, first=90., wild=False, sky=True):
    """Everything the film does not show is painted, always as a continuation of what is already there; no reference picture, for the painter would copy it again and again."""
    size = (view * 4 // 3 // 16 * 16, view); looks = [(0., 0., first)] + [(y, 0., 75.) for y in order(half)]
    for n, (yaw, pitch, fov) in enumerate(looks):
        q = one(B, flux, yaw, pitch, fov, size, 'turn_wild' if wild else 'turn_on', seed + n, net=None if wild else net)
        if q: say(f'  körbe {n + 1}/{len(looks)}: {yaw:.0f} fok, {q:.0%} új')
    up = (0., 60., -60., 120., -120., 180.); both = {y: rim(B, net, y, -20.) for y in up}; cut = {y: sum(v[:2]) for y, v in both.items()}; under = np.mean([v[2] for v in both.values()]) > .55; grey = '' if sky else '_grey'      # measured before anything is painted above: only what the ring itself cuts off goes on
    if under: say('  tető alatt vagyunk: fölfelé is az folytatódik')
    for n, yaw in enumerate(up):                                # trees and houses that the upper edge cuts off go on above it
        if cut[yaw] > .1: q = one(B, flux, yaw, -47., 75., size, 'above_roof' if under else ('above_wild' if wild or both[yaw][1] < .02 else 'above_town') + grey, seed + 40 + n); say(f'  fölfelé {yaw:.0f} fok: {q:.0%} új ({cut[yaw]:.2f})')
    if max(cut.values()) > .1 and not under:
        for n, yaw in enumerate(up):                            # beside them the branches come to their end and only sky follows
            w = sum(rim(B, net, yaw, -47.)[:2]) if cut[yaw] <= .1 else 0.
            if w > .05: q = one(B, flux, yaw, -47., 75., size, 'above_end' + grey, seed + 60 + n); say(f'  ágak vége {yaw:.0f} fok: {q:.0%} új ({w:.2f})')

def fit(new, old, hole, wide=14):
    """The painted part takes the colours of its neighbourhood: what differs between both sides of the seam runs out into the new part."""
    h = hole.astype(np.float32); k = 1 - h; b = lambda x, s: cv2.GaussianBlur(x, (0, 0), s); inner, outer = b(h, wide), b(k, wide); n_, o_ = b(new.astype(np.float32) * h[..., None], wide) / np.maximum(inner, 1e-3)[..., None], b(old.astype(np.float32) * k[..., None], wide) / np.maximum(outer, 1e-3)[..., None]; ring = ((inner > .3) & (outer > .3)).astype(np.float32); d = np.clip(o_ - n_, -45, 45) * ring[..., None]
    if ring.sum() < 50: return np.where(hole[..., None], new, old).clip(0, 255).astype(np.uint8)
    out = np.zeros_like(d); left = np.ones_like(ring); r = cv2.resize(ring, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); dd = cv2.resize(d, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    for s in (3, 9, 27, 80): a = b(r, s); g = b(dd, s) / np.maximum(a, 1e-5)[..., None]; a, g = (cv2.resize(q, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_LINEAR) for q in (a, g)); f = np.clip(a * 4, 0, 1) * left; out += g * f[..., None]; left = left - f
    away = np.exp(-(cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5) / 420.) ** 2); return np.where(hole[..., None], new + out * away[..., None], old).clip(0, 255).astype(np.uint8)

def grade(B, M, much=.75):
    """Painted sky, ground, plants and walls get the brightness, contrast and tint of the same kind of thing in the film. M: the map of the kinds (pieces.Map)."""
    H, W = B.H // 2, B.W // 2; tex = B.tex.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(); lab = cv2.cvtColor(cv2.resize(tex, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2LAB); know = cv2.resize(B.know.cpu().numpy(), (W, H), interpolation=cv2.INTER_AREA); S = M.share / np.maximum(M.share.sum(0), 1e-6); shift, told = np.zeros_like(lab), []; film, new = know > .97, (know > .3) & (know < .9); gain = np.zeros((H, W), np.float32); tot = np.zeros((H, W), np.float32); add = np.zeros_like(lab)
    for c in range(len(S)):
        s = cv2.resize(S[c], (W, H), interpolation=cv2.INTER_LINEAR); a, b = film & (s > .7), new & (s > .7)
        if a.sum() < .006 * film.sum() or a.sum() < 3000 or b.sum() < 3000: g, t = np.ones(3), np.zeros(3)
        else: ma, mb, sa, sb = lab[a].mean(0), lab[b].mean(0), lab[a].std(0) + 1.5, lab[b].std(0) + 1.5; g = np.clip(sa / sb, .55, 1.25); g = 1 + (g - 1) * much; t = (ma - mb) * much + mb * (1 - g); told.append((c, (ma - mb).round(1).tolist(), g.round(2).tolist()))
        add += s[..., None] * (lab * (g - 1) + t)
    big = cv2.resize(add * np.clip((1 - know) / .3, 0, 1)[..., None], (B.W, B.H), interpolation=cv2.INTER_LINEAR); full = cv2.cvtColor(tex.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) + cv2.GaussianBlur(big, (0, 0), 2); full[..., 0] = full[..., 0].clip(0, 100); B.tex = torch.from_numpy((cv2.cvtColor(full, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).astype(np.float32)).permute(2, 0, 1).to(B.tex.device); return told

if __name__ == '__main__':
    import sys, time, turns, openair, level; from gpu import Card, ROOT; from models import Pool
    sys.stdout.reconfigure(encoding='utf-8'); pool = Pool(Card())
    for n in sys.argv[1:]:
        t = time.time(); say = lambda s: print(f'  [{time.time() - t:4.0f}] {s}', flush=True); r = openair.load(n); q, m = openair.film(r, pool, say); H, W = r['bare'].shape[:2]
        with turns.card():
            B = Ball(); B.lay(sharpen(r['bare']), level.shrink(r['K'], 2, 2), m['level'], value=1., ramp=24); paint(B, pool.get('flux'), np.degrees(np.arctan(W / 2 / r['K'][0, 0])), pool.beside('kinds'), say, wild=openair.wild(q), sky=openair.sky(q, r)); torch.save(dict(tex=B.tex.clamp(0, 255).byte().cpu(), know=B.know.half().cpu()), ROOT / f'out/ball_{n}.pt'); cv2.imwrite(str(ROOT / f'sheets/ball_{n}.jpg'), B.image(1920)[..., ::-1], [1, 90]); say(f'{n} körbefestve')
