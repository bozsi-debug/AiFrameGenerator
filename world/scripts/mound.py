"""Heaps (scrap, sand, rubble, sacks): what lies on the floor as a hill is no single object with a back of its own. The measured distances give the slope the film shows; behind its ridge and beside the picture it falls to the floor at its own angle."""
import cv2, numpy as np
from scipy import ndimage as ndi

def points(m, room, measured, step=1):
    """Level points (x right, y down, z away, metres) of the film picture's distances, as a grid; and which belong to m."""
    H, W = room['full'].shape[:2]; K, lv = room['K'], measured['level']; D = room['depth_things']; D = D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H)); yy, xx = np.mgrid[0:H:step, 0:W:step]; d = D[::step, ::step] * measured['scale']; return np.stack([(xx - K[0, 2]) / K[0, 0] * d, (yy - K[1, 2]) / K[1, 1] * d, d], -1) @ lv.T, m[::step, ::step]

def hill(m, room, measured):
    """Is this a heap? Large, rough or round in plan, leaning back like something poured: returns its slope (tangent) or None."""
    H, W = m.shape
    if m.sum() < .04 * H * W: return None
    X, q = points(m, room, measured, 3); q = cv2.erode(q.astype(np.uint8), np.ones((5, 5))) > 0
    if q.sum() < 800: return None
    S = np.stack([ndi.gaussian_filter(X[..., k], 4) for k in range(3)], -1); n = np.cross(np.gradient(S, axis=1), np.gradient(S, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; n = n[q]; up = np.abs(n[:, 1]); P = X[q]; high = measured['height'] - P[:, 1]; lean = float(np.degrees(np.arccos(np.clip(np.median(up), 0, 1)))); flat = P[:, [0, 2]]; e = np.linalg.eigvalsh(np.cov(flat.T)); wide = 4 * np.sqrt(e)
    c = np.corrcoef(high, np.hypot(*flat.T))[0, 1]; inner = ndi.gaussian_filter((np.abs(up - np.median(up)) < .12).astype(float), 0).mean(); return dict(lean=lean, size=wide.round(2).tolist(), rises=float(c), same=float(inner), top=float(np.percentile(high, 98)), heap=bool(25 < lean < 64 and wide[0] > .7 and wide[1] > 1.4))

def quilt(img, ok, size=1536, part=112, over=30, tries=260, seed=0):
    """A larger piece of the same stuff: patches of the film picture laid side by side, each cut along the line where it differs least from its neighbours."""
    rng = np.random.default_rng(seed); src = img.astype(np.float32); H, W = ok.shape; free = cv2.erode(np.pad(ok, 1).astype(np.uint8), np.ones((part + 1,) * 2), anchor=(0, 0), borderValue=0)[1:-1, 1:-1] > 0; free[H - part:] = False; free[:, W - part:] = False; ys, xs = np.where(free)
    if len(ys) < 40: return None
    mean = np.median(src[ok], 0); low = cv2.GaussianBlur(src, (0, 0), part * .8); w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), part * .8)[..., None]; low = cv2.GaussianBlur(src * ok[..., None], (0, 0), part * .8) / np.maximum(w, .05); src = src * (np.clip(mean.mean() / np.maximum(low.mean(-1, keepdims=True), 4), .5, 2.2)); go = part - over; n = int(np.ceil((size - over) / go)); out = np.zeros((n * go + over,) * 2 + (3,), np.float32)      # one brightness everywhere: the sun is the room's
    def cut(e):                                              # cheapest line from top to bottom through the overlap
        h, w_ = e.shape; c = np.full((h, w_ + 2), 1e9); c[0, 1:-1] = e[0]
        for q in range(1, h): a = c[q - 1]; c[q, 1:-1] = e[q] + np.minimum(np.minimum(a[:-2], a[1:-1]), a[2:])
        m = np.zeros_like(e); j = int(c[-1].argmin())
        for q in range(h - 1, -1, -1):
            m[q, j - 1:] = 1
            if q: j = j - 1 + int(c[q - 1, j - 1:j + 2].argmin())
        return m
    gy, gx = (g.ravel() for g in np.mgrid[:part:3, :part:3]); left, high = gx < over, gy < over
    for r in range(n):
        for c in range(n):
            y, x = r * go, c * go; have = out[y:y + part, x:x + part]; near = (left if c else False) | (high if r else np.zeros_like(high)); k = rng.integers(len(ys), size=tries if r or c else 1); q = 0
            if r or c: by, bx = gy[near], gx[near]; q = int(((src[ys[k][:, None] + by, xs[k][:, None] + bx] - have[by, bx]) ** 2).sum((1, 2)).argmin())
            p = src[ys[k[q]]:ys[k[q]] + part, xs[k[q]]:xs[k[q]] + part]; m = np.ones((part, part), np.float32); d = ((p - have) ** 2).sum(-1)
            if c: m[:, :over] = np.minimum(m[:, :over], cut(d[:, :over]))
            if r: m[:over] = np.minimum(m[:over], cut(d[:over].T).T)
            m = cv2.GaussianBlur(m, (0, 0), .8)[..., None] if r or c else m[..., None]; out[y:y + part, x:x + part] = have * (1 - m) + p * m
    return out[:size, :size].clip(0, 255).astype(np.uint8)

def stuff(film, m, V, F, own, metre):
    """What the film does not show of a heap wears more of the same stuff, laid on from above and from the sides. `metre`: film pixels per metre on the heap."""
    from skin import normals
    size = 1536; lo = V.min(0) - .01; wide = min(float(np.ptp(V, 0).max()) + .02, max(2., size / metre)); k = size / wide / metre;      # beyond this it goes on mirrored (the viewer repeats side pictures so)
    img = cv2.resize(film, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); ok = cv2.resize(cv2.erode(m.astype(np.uint8), np.ones((9, 9))), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0; part = int(np.clip(.2 * np.sqrt(ok.sum()), 40, 128)); q = quilt(img, ok, size, part, max(10, part // 4))
    if q is None: return [], [], np.zeros((len(V), 0), np.uint8)
    n = np.abs(normals(V, F)) ** 8; n /= n.sum(1, keepdims=True); s = 1 / wide; row = lambda a, sign=1.: [*(sign * s * np.eye(3)[a]), -sign * s * lo[a] + (0 if sign > 0 else 1)]; maps = [np.array([row(0), row(2)]), np.array([row(0), row(1, -1.)]), np.array([row(2), row(1, -1.)])]; w = np.stack([n[:, 1], n[:, 2], n[:, 0]], 1); return [q, q[::-1].copy(), q[:, ::-1].copy()], [a.astype(np.float32) for a in maps], (255 * w).round().astype(np.uint8)

def build(m, others, room, measured, number, say=print, cell=.05, reach=3.2):
    """`others`: film pixels in front of the heap (people, things). Returns a body like all others."""
    from draw import draw; from pose import project; from skin import dress, normals
    H, W = m.shape; K, lv, height = room['K'], measured['level'], measured['height']; X, q = points(m, room, measured); q = cv2.erode(q.astype(np.uint8), np.ones((3, 3))) > 0; hi = np.log(np.maximum(X[..., 2], 1e-3)); leap = ndi.maximum_filter(hi, 3) - ndi.minimum_filter(hi, 3) > .06; P = X[q & ~leap]; lo, up = np.percentile(P[:, [0, 2]], .5, 0) - reach, np.percentile(P[:, [0, 2]], 99.5, 0) + reach; cell = max(cell, float((up - lo).max()) / 230); n = np.ceil((up - lo) / cell).astype(int) + 1
    # The film's slope seen from above: neighbouring pixels are joined, and the highest surface over every place of the floor counts.
    i = np.arange(H * W).reshape(H, W); s = 2; a, b, c, d = i[:-s:s, :-s:s], i[:-s:s, s::s], i[s::s, s::s], i[s::s, :-s:s]; h_, w_ = min(x.shape[0] for x in (a, b, c, d)), min(x.shape[1] for x in (a, b, c, d)); a, b, c, d = (x[:h_, :w_].ravel() for x in (a, b, c, d)); ok = (q & ~leap).ravel(); fine = ok[a] & ok[b] & ok[c] & ok[d]; F = np.vstack([np.c_[a, b, c][fine], np.c_[a, c, d][fine]]); Y = X.reshape(-1, 3); used, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); Q = np.c_[(Y[used, 0] - lo[0]) / cell, (Y[used, 2] - lo[1]) / cell, Y[used, 1]].astype(np.float32); z = draw(Q, F, (int(n[1]), int(n[0])))[0].cpu().numpy(); known = np.isfinite(z); h = np.where(known, height - np.where(known, z, 0), 0).clip(0); h = np.where(known, np.where(ndi.binary_erosion(known), ndi.median_filter(h, 3), h), 0)
    gy, gx = np.gradient(ndi.gaussian_filter(h, 2)); steep = np.hypot(gx, gy)[ndi.binary_erosion(known, iterations=4)] / cell; slope = float(np.clip(np.median(steep) if len(steep) > 50 else .8, .55, 1.3))
    edge = known & ~ndi.binary_erosion(known); ez, ex = np.where(edge); e = np.random.default_rng(0).permutation(len(ez))[:1400]; ez, ex, eh = ez[e], ex[e], ndi.maximum_filter(h, 3)[ez[e], ex[e]]; gz, gx = np.mgrid[:n[1], :n[0]]; far = np.zeros_like(h)
    for k in range(0, len(ez), 100): far = np.maximum(far, (eh[k:k + 100] - slope * cell * np.sqrt((gz[..., None] - ez[k:k + 100]) ** 2 + (gx[..., None] - ex[k:k + 100]) ** 2)).max(-1))
    # No part of it may stand where the film sees something else, nor in front of the slope the film measured; and nobody stands in it.
    wx, wz = lo[0] + gx * cell, lo[1] + gz * cell; D = room['depth_things']; D = (D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H))) * measured['scale']; ok = cv2.dilate((m | others).astype(np.uint8), np.ones((5, 5))) > 0; near = ndi.minimum_filter(D, 5); top = float(min(1.25 * h.max(), 6.)); steps = np.linspace(0, top, 60); limit = np.full(h.shape, top); done = np.zeros(h.shape, bool)
    for y in steps:
        c = np.stack([wx, np.full(h.shape, height - y), wz], -1) @ lv; z = c[..., 2]; u, v = c[..., 0] / np.maximum(z, .05) * K[0, 0] + K[0, 2], c[..., 1] / np.maximum(z, .05) * K[1, 1] + K[1, 2]; inside = (z > .05) & (u >= 0) & (u < W) & (v >= 0) & (v < H); i, j = v.clip(0, H - 1).astype(int), u.clip(0, W - 1).astype(int); bad = inside & (~ok[i, j] | (z < .97 * near[i, j] - .03)) & ~done; limit[bad] = max(0, y - top / 59); done |= bad
    stand = np.hypot(wx, wz) - .7
    for p in measured['people']:
        if p.get('D') and p.get('box') is not None: r = lv @ np.array([((p['box'][0] + p['box'][2]) / 2 - K[0, 2]) / K[0, 0], 0, 1.]); r = r[[0, 2]] / np.linalg.norm(r[[0, 2]]) * p['D']; stand = np.minimum(stand, np.hypot(wx - r[0], wz - r[1]) - .35)
    away = ndi.distance_transform_edt(limit > .02) * cell; limit = np.minimum(ndi.minimum_filter(limit, 3), 1.6 * slope * away)
    out = np.minimum(np.minimum(far, limit), 1.1 * slope * np.maximum(stand, 0))
    if known.sum() > 200: rough = (h - ndi.gaussian_filter(h, 3))[ndi.binary_erosion(known, iterations=6)]; rough = float(np.clip(rough.std(), 0, .06)) if len(rough) > 50 else .02; r = np.random.default_rng(number).normal(size=h.shape); r = ndi.gaussian_filter(r, 1.); out = out + rough * r / r.std() * np.clip(out / .3, 0, 1)
    h = np.where(known, np.minimum(h, 2.5 * np.maximum(stand, 0)), out).clip(0); mix = ndi.gaussian_filter(h, 1.); rim = ndi.binary_dilation(edge); h = np.where(rim, mix, h); on = h > .02; lab, k = ndi.label(ndi.binary_dilation(on)); size = np.bincount(lab.ravel())[1:]; on &= lab == size.argmax() + 1; keep = ndi.binary_dilation(on, np.ones((3, 3)), iterations=2); h = np.where(on, h, -.6 * slope * cell * ndi.distance_transform_edt(~on)); h = np.where(keep & (h < 3 * cell), ndi.gaussian_filter(h, 1.), h)      # it goes on a little below the floor, so its foot is a clean line
    ids = np.where(keep, np.cumsum(keep.ravel()).reshape(keep.shape) - 1, -1); a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]; g = (np.minimum(np.minimum(a, b), np.minimum(c, d)) >= 0).ravel(); a, b, c, d = (x.ravel()[g] for x in (a, b, c, d)); F = np.vstack([np.c_[a, c, b], np.c_[a, d, c]]); V = np.c_[wx[keep], height - h[keep], wz[keep]]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = F if fn[:, 1].sum() < 0 else F[:, ::-1]      # looks up
    C = V @ lv; Pj = project(C, K); seen_ = Pj[:, 2] > .2; Pj[~seen_] = [-1e3, -1e3, 50]; film, _, uv, col, own, _ = dress(room['furnished'], m, C * [1, -1, -1], F, (np.c_[Pj[:, :2].clip(-4000, 6000), Pj[:, 2] * K[1, 1] / np.median(Pj[seen_, 2])], 1.)); away = (Pj[:, 0] < 0) | (Pj[:, 0] > W - 1) | (Pj[:, 1] < 0) | (Pj[:, 1] > H - 1); n = normals(V, F); n = n if (n[:, 1] < 0).mean() > .5 else -n; face = -(n * V).sum(1) / np.linalg.norm(V, axis=1); inner = ndi.distance_transform_edt(np.pad(q, 1))[1:-1, 1:-1][Pj[:, 1].clip(0, H - 1).astype(int), Pj[:, 0].clip(0, W - 1).astype(int)]; hid = Pj[:, 2] > 1.04 * ndi.maximum_filter(np.where(q, D, 0), 5)[Pj[:, 1].clip(0, H - 1).astype(int), Pj[:, 0].clip(0, W - 1).astype(int)] + .15; own = np.where(away | hid, 1, 1 - np.clip((face - .12) / .2, 0, 1) * np.clip((inner - 2) / 8, 0, 1)).astype(np.float32); V = (V * [1, -1, -1]).astype(np.float32); unseen = (away | hid | (inner < 1)).astype(np.float32); metre = K[1, 1] / float(np.median(X[q][:, 2])); side = stuff(room['furnished'], q, V, F, own, metre); dist = float(np.hypot(*np.median(V, 0)[[0, 2]])); say(f'halom {number}: {np.ptp(V[:, 0]):.1f} x {np.ptp(V[:, 2]):.1f} m, magasság {np.ptp(V[:, 1]):.1f} m, lejtés {np.degrees(np.arctan(slope)):.0f}°, {len(F)} háromszög')
    return dict(kind='thing', i=number, V=V, tri=F.astype(np.int32), film=film, uv=uv.astype(np.float32), col=col, own=own, unseen=unseen, sides=side, report=dict(height=float(V[:, 1].max() + height), distance=dist, wanted=dist, floor_gap=0., iou=1., iou_bent=1., iou_pose=1., iou_whole=1., slip_film_px=0., moved=0., grown=0., turn=0., loose=0, painted=0., faces=len(F), child=False, heap=True))

def make(room, measured, say=print):
    """All heaps of a scene as bodies (numbers as the things have them)."""
    import flush, names
    T = flush.things(room); at = {i: float(np.median(room['depth_things'][q])) for i, q in T}; out = []
    for i, m in T:
        if i in room.get('solid', ()): continue
        if max(names.share(room, i, names.FURNITURE), names.share(room, i, names.VEHICLE)) > .5: continue      # a table under its cloth leans back like a heap, too
        h = hill(m, room, measured)
        if h is None or not h['heap']: continue
        others = np.any([q for j, q in T if j != i and at[j] < at[i]] or [np.zeros_like(m)], 0); out.append(build(m & ~others, others, room, measured, 50 + i, say))
    return out
