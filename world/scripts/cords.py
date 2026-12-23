"""Bodies for rope posts and other thin stands (found by ropes.py) and for the ropes or belts between them: exact round shapes in the colours of the film."""
import cv2, numpy as np
from ropes import find, upright_view

def centre(o, img, f):
    """Moves a stand's axis to the middle of its pole."""
    k = f / o['z']; w = max(2., o['width'] / 2 * k); t, b = int(o['top'] + .3 * (o['base'][0] - o['top'])), int(o['base'][0] - .08 * (o['base'][0] - o['top'])); n = int(3 * w) + 3; a = int(o['mid']) - n
    if a < 0 or a + 2 * n + 1 > img.shape[1]: return
    z = np.log(img[t:b, a:a + 2 * n + 1].astype(np.float32) + 10); e_ = max(2, n // 3); side = (z[:, :e_].mean(1, keepdims=True) + z[:, -e_:].mean(1, keepdims=True)) / 2; e = np.median(np.linalg.norm(z - side, axis=-1), 0); e = cv2.blur(e[None], (int(2 * w) | 1, 1))[0]; x = np.arange(len(e)) - n; e[np.abs(x) > 1.6 * w + 2] = 0; o['mid'] = float(int(o['mid']) + x[e.argmax()])

def head(o):
    """Half widths of the upper end (as shares of the pole's), from a clear outline."""
    if o['mask'] is None or not o.get('clear'): return None
    h = o['half']; n = len(h); return np.interp(np.linspace(0, .16, 12), np.arange(n) / n, h) / max(o['pole'], 1e-3)

def report(tall, far, z, faces): return dict(height=float(tall), distance=float(far), wanted=float(z), floor_gap=0., iou=1., iou_pose=1., iou_whole=1., moved=0., drop=0., turn=0., loose=0, painted=0., faces=faces, child=False, stands_on=None)

def rings(n, seg):
    """Faces between n rings of seg points."""
    i, j = np.meshgrid(np.arange(n - 1), np.arange(seg), indexing='ij'); q = lambda a, b: (a * seg + b % seg).ravel(); return np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i, j + 1)], 1), np.stack([q(i, j + 1), q(i + 1, j), q(i + 1, j + 1)], 1)]).astype(np.int32)

def body(o, cap, K2, img, height, number, seg=40):
    """A stand on the floor: pole, head and round foot. The side away from the camera mirrors the one the film shows."""
    from pose import outward; from skin import spread
    f, z, T = K2[0, 0], o['z'], o['tall']; ax = np.array([(o['mid'] - K2[0, 2]) / f * z, height, z]); r = o['width'] / 2; R = o['disc']; top = height - T; H = np.clip(np.r_[0., cap[1:]] if cap is not None else np.r_[0., .75, np.ones(10)], 0, 2.1); prof = [(top + .16 * T * i / 11, max(1e-4, r * v)) for i, v in enumerate(H)]; prof += [(top + T * q, r) for q in np.linspace(.2, .95, 14)] + [(height - .030, r), (height - .026, 1.5 * r), (height - .022, .45 * R), (height - .016, .93 * R), (height - .011, R), (height - .001, R), (height, .99 * R)]; prof = np.array(prof)
    t = np.arange(seg) / seg * 2 * np.pi; Y = np.stack([ax[0] + prof[:, 1:] * np.cos(t), np.repeat(prof[:, :1], seg, 1), ax[2] + prof[:, 1:] * np.sin(t)], -1).reshape(-1, 3); V = (Y * [1, -1, -1]).astype(np.float32); F = outward(V, rings(len(prof), seg))
    look = -np.array([ax[0], 0, ax[2]]) / np.hypot(ax[0], ax[2]); side = np.cross([0, 1., 0], look); d = Y - ax; rr = np.hypot(d[:, 0], d[:, 2]); phi = np.arctan2(d @ side, d @ look); phi = np.where(np.abs(phi) > np.pi / 2, np.sign(phi) * (np.pi - np.abs(phi)), phi); sx = 1 if side[0] > 0 else -1; u = o['mid'] + sx * np.sin(.8 * phi) * rr * f / z; v = Y[:, 1] / z * f + K2[1, 2]; front = np.minimum(Y[:, 2], ax[2] + .55 * R); v = np.where(rr > 1.6 * r + 1e-4, Y[:, 1] / front * f + K2[1, 2], v)
    m = 10; h2, w2 = img.shape[:2]; x0, x1 = max(0, int(o['mid'] - R * f / z) - m), min(w2, int(o['mid'] + R * f / z) + m + 1); y0, y1 = max(0, int(top / z * f + K2[1, 2]) - m), min(h2, int(height / (z - R) * f + K2[1, 2]) + m); crop = img[y0:y1, x0:x1]; S = np.zeros(crop.shape[:2], np.uint8); P = np.stack([u - x0, v - y0], 1)
    for tri in F: cv2.fillConvexPoly(S, np.round(P[tri]).astype(np.int32), 1)
    S = cv2.morphologyEx(S, cv2.MORPH_CLOSE, np.ones((3, 3))) > 0; crop = spread(crop, S, max(1, round(.28 * r * f / z))); uv = (P + .5) / [crop.shape[1], crop.shape[0]]; near = crop[np.clip(P[:, 1].astype(int), 0, crop.shape[0] - 1), np.clip(P[:, 0].astype(int), 0, crop.shape[1] - 1)]
    return dict(kind='thing', i=number, V=V, tri=F, film=crop, uv=uv.clip(0, 1).astype(np.float32), col=near.astype(np.float32), own=np.zeros(len(V), np.float32), sides=([], [], np.zeros((len(V), 0), np.uint8)), report=report(T, np.hypot(ax[0], ax[2]), z, len(F)))

def curve(a, b, sag, n=48):
    t = np.linspace(0, 1, n)[:, None]; p = a + (b - a) * t; p[:, 1] += sag * 4 * t[:, 0] * (1 - t[:, 0]); return p

def flat(P, K2): return np.stack([P[:, 0] / P[:, 2] * K2[0, 0] + K2[0, 2], P[:, 1] / P[:, 2] * K2[1, 1] + K2[1, 2]], 1)

def see(P, w, L, K2):
    """Along a curve in space: how much a stripe of half width w pixels differs from both sides, and its colour."""
    u = flat(P, K2); d = np.gradient(u, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6; n = np.stack([-d[:, 1], d[:, 0]], 1); q, n = u[4:-4], n[4:-4]; s = lambda e: cv2.remap(L, (q + e * n)[:, 0].astype(np.float32)[None], (q + e * n)[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]; c = (s(0) + s(.4 * w) + s(-.4 * w)) / 3; a, b = c - s(w + 4), c - s(-w - 4); na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1); return np.minimum(na, nb) * np.clip((a * b).sum(1) / np.maximum(na * nb, 1e-6), 0, 1), c

def rope(o, p, K2, L, L0, height):
    """The rope or belt between two stands: height of its ends and its sag, where the film shows a stripe along the whole curve that the bare room lacks."""
    f = K2[0, 0]; at = lambda o, h: np.array([(o['mid'] - K2[0, 2]) / f * o['z'], height - h, o['z']]); T = o['tall']; far = float(np.linalg.norm(at(o, 0) - at(p, 0))); best = None
    if not .5 < far < 4.2: return None
    for h in np.arange(.72, 1.0, .02):
        for sag in np.r_[0, np.arange(.02, min(.65, .5 * far), .02)]:
            P = curve(at(o, h * T), at(p, h * T), sag)
            for w in (.012, .02, .03):
                e, c = see(P, w * f / P[:, 2].mean(), L, K2); e = np.minimum(e, .5); full = float((e > .06).mean()); k = float(e.mean()) * full
                if full > .6 and (best is None or k > best['force']): best = dict(P=P, w=w, force=k, colour=np.exp(np.median(c, 0)) - 10, full=full, h=h, sag=sag)
    if best is None: return None
    lost = float(np.minimum(see(best['P'], best['w'] * f / best['P'][:, 2].mean(), L0, K2)[0], .5).mean()) / best['force']; return best if best['force'] > .07 and best['full'] > .72 and lost < .5 else None

def tube(P, w, colour, number, belt=False, seg=12):
    """A rope as a round tube (or a belt as a flat band) in its own colour, lighter above."""
    from pose import outward
    d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); s = np.cross(d, [0, 1., 0]); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9; n = np.cross(s, d); n *= np.sign(n[:, 1:2]) + (n[:, 1:2] == 0); t = np.arange(seg) / seg * 2 * np.pi; a, b = (.12 * w, w) if belt else (w, w); Y = P[:, None] + a * np.cos(t)[None, :, None] * s[:, None] + b * np.sin(t)[None, :, None] * n[:, None]; V = (Y.reshape(-1, 3) * [1, -1, -1]).astype(np.float32); F = outward(V, rings(len(P), seg)); lit = np.tile(1 - .28 * np.sin(t), len(P)); colour = np.asarray(colour, np.float32).clip(0, 255); tex = np.clip(colour[None, None] * np.linspace(.72, 1.28, 32)[:, None, None], 0, 255).astype(np.uint8).repeat(8, 1)
    return dict(kind='thing', i=number, V=V, tri=F, film=tex, uv=np.stack([np.full(len(V), .5), (lit - .72) / .56], 1).clip(.02, .98).astype(np.float32), col=np.clip(colour[None] * lit[:, None], 0, 255).astype(np.float32), own=np.zeros(len(V), np.float32), sides=([], [], np.zeros((len(V), 0), np.uint8)), report=report(np.ptp(P[:, 1]), np.hypot(*P.mean(0)[[0, 2]]), P[:, 2].mean(), len(F)))

def make(finder, room, measured, say=lambda *a: None, debug=False):
    """Everything of this kind in a scene: stands (numbers 200..) and ropes (240..), and the film pixels they cover."""
    P, (G, K2, img, bare, best) = find(finder, room, measured, say, debug); H, W = room['full'].shape[:2]; out = []; own = np.zeros(img.shape[:2], np.uint8)
    if not P: return out, np.zeros((H, W), bool)
    thin = [o.get('own', o['width']) for o in P if o.get('group') and o['mask'] is not None]; caps = [c for c in (head(o) for o in P) if c is not None]; cap = np.median(caps, 0) if caps else None
    for k, o in enumerate(P):
        if o.get('group') and thin: o['width'] = float(np.percentile(thin, 35))
        centre(o, img, K2[0, 0]); out.append(body(o, cap, K2, img, measured['height'], 200 + k)); say(f"állvány {200 + k}: magasság {o['tall']:.2f} m, vastagság {o['width'] * 100:.0f} cm, talp {200 * o['disc']:.0f} cm, távolság {o['z']:.1f} m"); r = int(o['width'] / 2 * K2[0, 0] / o['z']) + 2; cv2.rectangle(own, (int(o['mid']) - r, int(o['top'])), (int(o['mid']) + r, int(o['base'][0])), 1, -1)
    L, L0 = (cv2.GaussianBlur(np.log(x.astype(np.float32) + 10), (0, 0), 1.) for x in (img, bare)); pairs = [(q['force'], i, j, q) for i in range(len(P)) for j in range(i) if (q := rope(P[i], P[j], K2, L, L0, measured['height']))]; pairs.sort(key=lambda q: -q[0]); pairs = [q for q in pairs if q[3]['sag'] >= .06] if any(q[3]['sag'] >= .1 for q in pairs) else pairs; used = {}; n = 240
    for _, i, j, q in pairs:
        if used.get(i, 0) > 1 or used.get(j, 0) > 1: continue
        used[i], used[j] = used.get(i, 0) + 1, used.get(j, 0) + 1; belt = q['sag'] < .04; out.append(tube(q['P'], q['w'], q['colour'], n, belt)); n += 1; say(f"  {'szalag' if belt else 'kötél'} {200 + j} és {200 + i} között: belógás {q['sag'] * 100:.0f} cm, erősség {q['force']:.2f}"); cv2.polylines(own, [np.round(flat(q['P'], K2)).astype(np.int32)], False, 1, max(3, int(3 * q['w'] * K2[0, 0] / q['P'][:, 2].mean())))
    return out, cv2.warpPerspective(own, G, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0

if __name__ == '__main__':
    import sys; sys.path.insert(0, 'scripts'); sys.stdout.reconfigure(encoding='utf-8'); import pickle, level, measure, upright, turns; from people import Finder
    with turns.card(quick=True):
        F = Finder(); F.det.cpu()
        for n in [a for a in sys.argv[1:] if a[0] != '-']:
            r = pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']; r['K'] = level.square_lens(r['K']); r['bare'] = cv2.imread(f'out/bare_{n}.png')[..., ::-1].copy(); r['bare_depth'], _ = upright.like(np.load(f'out/cloud6_{n}.npz')['d'], r['D'], r['bare'], r['full']); m = upright.shift(r, measure.CHILDREN.get(n, ())); print('@', n); B, own = make(F, r, m, lambda t: print('@', t), '--all' in sys.argv); pickle.dump(B, open(f'out/tmp_stands_{n}.pkl', 'wb')); G, K2, (w2, h2) = upright_view(r, m); img = cv2.warpPerspective(r['furnished'], G, (w2, h2), flags=cv2.INTER_CUBIC); o = (255 * (img / 255.) ** .6).astype(np.uint8)[..., ::-1].copy()
            for b in B: u = np.round(flat(b['V'] * [1, -1, -1], K2)).astype(np.int32); [cv2.polylines(o, [u[t]], True, (0, 255, 0) if b['i'] < 240 else (255, 255, 0), 1) for t in b['tri'][::3]]
            y = int(K2[1, 2]); o = o[max(0, y - 420):y + 700]; cv2.imwrite(f'sheets/stands_{n}.jpg', np.vstack([o[:, :o.shape[1] // 2], o[:, o.shape[1] // 2:o.shape[1] // 2 * 2]]))
