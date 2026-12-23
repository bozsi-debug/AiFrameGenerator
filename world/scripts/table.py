"""A table with a cloth, found by its parts (flush.laid): top, frame, four legs and the hanging cloth in their measured places. The film sees it straight from the front, so a shape maker can only guess how deep it is."""
import numpy as np
from figbox import block

def cloth(parts, whole):
    """(left, right, lower edge) in pixels of what hangs from the table's top edge, or None. parts: masks of the pieces."""
    y = np.where(whole.any(1))[0]; x = np.where(whole.any(0))[0]; top, tall = y[0], np.ptp(y); have = []
    for p in parts:
        r, c = np.where(p.any(1))[0], np.where(p.any(0))[0]
        if len(r) and r[0] < top + .12 * tall and r[-1] < top + .85 * tall and np.ptp(c) > .08 * np.ptp(x): have.append((c[0], c[-1], float(np.median(np.where(p, np.arange(p.shape[0])[:, None], -1).max(0)[c]))))
    return (min(h[0] for h in have), max(h[1] for h in have), float(np.median([h[2] for h in have]))) if have else None

def plan(whole, hang, Kc, lv, height, along=None, deep=.45):
    """Measured frame of the table: the feet of the front legs stand on the floor where the film shows them. along: the room's long axis (unit x, z), taken over when the table stands nearly in line with it. Returns dict or None."""
    ray = lambda x, y: lv @ np.array([(x - Kc[0, 2]) / Kc[0, 0], (y - Kc[1, 2]) / Kc[1, 1], 1.]); cols = np.where(whole.any(0))[0]; a, b = cols[0], cols[-1]; w = b - a; rows = np.arange(whole.shape[0])[:, None]; low, high = np.where(whole, rows, -1).max(0), np.where(whole, rows, 1 << 20).min(0); L, R = np.median(low[a + int(.02 * w):a + int(.12 * w)]), np.median(low[b - int(.12 * w):b - int(.02 * w)]); P = []
    for x, y in ((a, L), (b, R)):
        q = ray(x, y)
        if q[1] < .02: return None
        P.append(q * height / q[1])
    d = (P[1] - P[0])[[0, 2]]; wide = float(np.hypot(*d)); u = d / wide; mid = .5 * (P[0] + P[1])[[0, 2]]; far = float(np.hypot(*mid)); s = np.array([-mid[1], mid[0]]) / far; s = s if s @ u > 0 else -s; best = [u, s]      # as seen, square to the line of sight, or in line with the room
    if along is not None:
        for k in (np.asarray(along, float), np.array([-along[1], along[0]], float)): k = k / np.hypot(*k); best.insert(0, k if k @ u > 0 else -k)
    turn = lambda k: np.degrees(np.arccos(np.clip(k @ u, -1, 1))); u = next((k for k in best if turn(k) < 14), u); n = np.array([-u[1], u[0]]); n = n if n @ mid > 0 else -n      # n: away from the camera
    on = lambda x, off=0.: (lambda q: q[[0, 2]] * ((mid @ n + off) / (q[[0, 2]] @ n)))(ray(x, float(L))); lo, hi = (on(x) - mid) @ u, 0; hi = (on(b) - mid) @ u if (lo := (on(a) - mid) @ u) is not None else hi; wide = hi - lo; depth = float(np.clip(deep * wide, .55, .95)); rim = float(np.median(high[a + int(.1 * w):b - int(.1 * w)])); q = ray((a + b) / 2, rim); back = q[[0, 2]] @ n; tall = height - q[1] * (mid @ n + depth) / back; tall = float(np.clip(tall, .4, 1.15)); out = dict(mid=mid, u=u, n=n, lo=lo, hi=hi, depth=depth, tall=tall, cloth=None)
    if hang: at = lambda x: float((on(x) - mid) @ u); q = ray((hang[0] + hang[1]) / 2, hang[2]); down = height - q[1] * (mid @ n) / (q[[0, 2]] @ n); out['cloth'] = (max(at(hang[0]), lo + .01), min(at(hang[1]), hi - .01), float(np.clip(down, .1, tall - .1)))
    return out

def make(t, height, thick=.035, leg=.06, sheet=.008):
    """Points (level metres, y down), faces, and per point: which piece (0 wood, 1 cloth in front, 2 cloth on top, 3 cloth behind)."""
    lo, hi, D, H = t['lo'], t['hi'], t['depth'], t['tall']; e = .02; B = [((lo - e, H - thick, -e), (hi + e, H, D + e), 48, 0)]; f = .09                             # x along, height above the floor, depth away
    B += [((lo + .03, H - thick - f, .02), (hi - .03, H - thick, .045), 32, 0), ((lo + .03, H - thick - f, D - .045), (hi - .03, H - thick, D - .02), 32, 0), ((lo + .02, H - thick - f, .03), (lo + .045, H - thick, D - .03), 16, 0), ((hi - .045, H - thick - f, .03), (hi - .02, H - thick, D - .03), 16, 0)]
    for x in (lo, hi - leg):
        for z in (0., D - leg): B.append(((x, 0., z), (x + leg, H - thick, z + leg), 24, 0))
    if t['cloth']: a, b, y = t['cloth']; B += [((a, y, -e - sheet), (b, H + sheet, -e), 40, 1), ((a, H, -e - sheet), (b, H + sheet, D + e + sheet), 40, 2), ((a, y, D + e), (b, H + sheet, D + e + sheet), 40, 3)]
    V, F, W = [], [], []; o = 0
    for lo_, hi_, n, k in B: v, f_, _ = block(np.array(lo_), np.array(hi_), n); V.append(v); F.append(f_ + o); W.append(np.full(len(v), k)); o += len(v)
    Q, F, W = np.vstack(V), np.vstack(F), np.concatenate(W); P = np.c_[t['mid'][0] + Q[:, 0] * t['u'][0] + Q[:, 2] * t['n'][0], height - Q[:, 1], t['mid'][1] + Q[:, 0] * t['u'][1] + Q[:, 2] * t['n'][1]]; X = (P * [1, -1, -1])[F]; mid = P[F].mean(1) * [1, -1, -1]; c = np.concatenate([np.repeat(((np.array(b[0]) + np.array(b[1])) / 2)[None], len(block(np.zeros(3), np.ones(3), b[2])[1]), 0) for b in B]); C = np.c_[t['mid'][0] + c[:, 0] * t['u'][0] + c[:, 2] * t['n'][0], c[:, 1] - height, -(t['mid'][1] + c[:, 0] * t['u'][1] + c[:, 2] * t['n'][1])]
    if (np.einsum('ij,ij->i', np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), mid - C) < 0).mean() > .5: F = F[:, ::-1]
    return P, F.astype(np.int32), W, Q

def body(c, parts, room, measured, Kc, shown, say):
    """The table as a body with the film on every side it shows; the cloth on top and behind goes on in the pattern of the front."""
    from pose import project; from figfit import silhouette, agree; from skin import normals, raster; from scipy import ndimage as ndi
    lv, height = measured['level'], measured['height']; hang = cloth(parts, c['mask']); t = plan(c['mask'], hang, Kc, lv, height, measured.get('along'))
    if t is None: return None
    P, F, W, Q = make(t, height); X = P @ lv; q = project(X, Kc); m, img = c['mask'], c['film']; h, w = m.shape; sil = silhouette(q, F, m.shape); hull = np.zeros(m.shape, np.uint8); import cv2; cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(sil)[:, ::-1].astype(np.int32)), 1); seen = agree(hull > 0, m, shown); V = (P * [1, -1, -1]).astype(np.float32)
    z = raster(q.astype(np.float32), F, (h, w))[0]; p = q[:, :2].round().astype(int); out = (p < 2).any(1) | (p[:, 0] >= w - 2) | (p[:, 1] >= h - 2); p = p.clip(0, [w - 1, h - 1]); N = (normals(V, F) * [1, -1, -1]) @ lv; face = -(N * X).sum(1) / np.linalg.norm(X, axis=1); free = q[:, 2] < ndi.maximum_filter(np.where(np.isfinite(z), z, -1e9), 3)[p[:, 1], p[:, 0]] + .03; good = free & ~out & (face > .25) & c['known'][p[:, 1], p[:, 0]]
    blur = lambda s: np.stack([ndi.gaussian_filter(img[..., k].astype(np.float32), s) for k in range(3)], -1); soft = blur(max(1., .004 * h)); at = lambda y, x: soft[np.clip(y, 0, h - 1).astype(int), np.clip(x, 0, w - 1).astype(int)]
    wood = good & (W == 0) & (Q[:, 1] > .1); C = at(p[wood, 1], p[wood, 0]); lum = C.mean(1); tone = np.median(C[lum < np.percentile(lum, 60)], 0) if wood.sum() > 20 else np.full(3, 50.); rng = np.random.default_rng(5); col = tone * np.exp(.10 * np.sin(9 * Q[:, 2] + 3 * np.sin(2.1 * Q[:, 0])) * (Q[:, 1] > t['tall'] - .05) + rng.normal(0, .02, len(Q)))[:, None]; own = np.ones(len(Q), np.float32); uv = q[:, :2].copy(); near = np.abs(at(p[:, 1], p[:, 0]) - tone).mean(1) < .7 * tone.mean() + 12; board = Q[:, 1] > t['tall'] - .13; own[(W == 0) & good & near & board] = 0.; hid = np.ones(len(Q), np.float32); hid[own == 0] = 0
    if t['cloth']:                                           # every place of the cloth has its place on the front
        a, b, y = t['cloth']; H = t['tall']; drop = H - y; along = np.where(W == 1, H - Q[:, 1], np.where(W == 2, -Q[:, 2], -(t['depth'] + H - Q[:, 1]))); s = np.abs(along); s = drop * .04 + (lambda r: np.where(r > 1, 2 - r, r))((s / (drop * .9)) % 2) * drop * .9; k = W > 0; s = np.where(W == 1, (H - Q[:, 1]).clip(.015 * drop, .96 * drop), s); x = Q[:, 0].clip(a + .012 * (b - a), b - .012 * (b - a)); G = np.c_[t['mid'][0] + x * t['u'][0] - .02 * t['n'][0], height - (H - s), t['mid'][1] + x * t['u'][1] - .02 * t['n'][1]] @ lv; g = project(G, Kc)[:, :2]; uv[k] = g[k]; own[k] = 0.; hid[k] = 0.; col[k] = at(g[k, 1], g[k, 0])
    pad = 6; box = sil | m; ys, xs = np.where(box); x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad), min(h, ys.max() + pad); uv = ((uv - [x0, y0] + .5) / [x1 - x0, y1 - y0]).clip(0, 1); D = float(np.hypot(*np.median(V, 0)[[0, 2]])); r = dict(height=t['tall'], distance=D, wanted=float(c['wanted']), floor_gap=0., iou=seen, iou_bent=seen, iou_pose=seen, iou_whole=seen, slip_film_px=0., moved=0., grown=0., turn=0., loose=0, painted=0., faces=len(F), child=False, box=True)
    say(f"tárgy {c['i']}: asztal, {t['hi'] - t['lo']:.2f} x {t['depth']:.2f} m, magasság {t['tall']:.2f} m, távolság {D:.1f} m, terítő: {'van' if t['cloth'] else 'nincs'}, egyezés {seen:.1%}")
    return dict(kind='thing', i=c['i'], V=V, tri=F, film=img[y0:y1, x0:x1], uv=uv.astype(np.float32), col=col.clip(0, 255).astype(np.float32), own=own, unseen=hid, sides=([], [], np.zeros((len(V), 0), np.uint8)), report=r, table=dict(mid=t['mid'] + t['n'] * t['depth'] / 2, n=t['n']))
