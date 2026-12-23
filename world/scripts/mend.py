"""Generated bodies have pinholes, slits and dents. `lining` puts a closed skin beneath the surface; `slab` gives a monument a straight base block."""
import numpy as np, torch, torch.nn.functional as F

def directions():
    d = [np.array([x, y, z], float) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]; d = [q / np.linalg.norm(q) for q in d]; out = []
    for q in d: a = np.cross(q, [0, 1, 0] if abs(q[1]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); out.append((a, np.cross(q, a), q))      # right, down, into the picture
    return out

@torch.inference_mode()
def filled(v, f, cells=256, pin=7):
    """A block of cells: True inside the body. pin: gaps up to this many cells are closed. Returns it with its corner and cell size."""
    from skin import raster
    lo, hi = v.min(0), v.max(0); pitch = float((hi - lo).max()) / cells; n = [int(x) + 9 for x in np.ceil((hi - lo) / pitch)]; org = lo - 4 * pitch; V = (v - org) / pitch; mid = np.array(n) / 2.; size = int(np.ceil(np.linalg.norm(n))) + 4; out = torch.zeros(n, dtype=torch.bool); g = [torch.arange(k).float() - float(m) for k, m in zip(n, mid)]
    for x, y, z in directions():
        if z[1] > .1: continue                              # a generated body is often open underneath: nobody looks in from the floor (y up)
        Q = V - mid; P = np.stack([Q @ x + size / 2, Q @ y + size / 2, Q @ z], 1).astype(np.float32); d, who, *_ = raster(P, f, (size, size)); d = np.where(who >= 0, d, float(size)).astype(np.float32); d = torch.from_numpy(d)[None, None]; k = pin | 1; near = -F.max_pool2d(-F.pad(d, (k // 2,) * 4, value=float(size)), k, 1); d = torch.minimum(d, F.max_pool2d(F.pad(near, (k // 2,) * 4, value=-float(size)), k, 1))[0, 0]
        at = lambda e: g[0][:, None, None] * float(e[0]) + g[1][None, :, None] * float(e[1]) + g[2][None, None] * float(e[2]); px = (at(x) + size / 2).round_().long().clamp_(0, size - 1); py = (at(y) + size / 2).round_().long().clamp_(0, size - 1); out |= at(z) < d[py, px] - .5
    return ~out, org, pitch

@torch.inference_mode()
def outwards(v, f):
    """Whether the faces look outwards (counter-clockwise from outside), judged only at the points that stick out most: open or double-walled bodies have no usable volume."""
    from scipy.spatial import ConvexHull
    v = np.asarray(v, np.float64); f = np.asarray(f); tip = np.zeros(len(v), bool); tip[ConvexHull(v).vertices] = True; g = f[tip[f].any(1)]; n = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]]); out = v[g].mean(1) - (v.max(0) + v.min(0)) / 2; return float(np.einsum('ij,ij->', n, out)) > 0

def lining(v, f, cells=200, pin=7, faces=20000):
    """A closed second skin just beneath the surface (y up): through a pinhole or a slit one sees the same material instead of the hollow inside. Returns the body with it."""
    from skimage import measure; import fast_simplification
    v = np.asarray(v, np.float32); M, org, pitch = filled(v, f, cells, pin); M = -F.max_pool3d(-M.float()[None, None], 7, 1, 3); b = torch.exp(-.5 * (torch.arange(-3, 4) / 1.2) ** 2); b = b / b.sum()
    if M.sum() < 500: return v, f
    for s in ((7, 1, 1), (1, 7, 1), (1, 1, 7)): M = F.conv3d(M, b.view(1, 1, *s), padding=tuple(q // 2 for q in s))
    a, g, _, _ = measure.marching_cubes(M[0, 0].numpy(), .5); a, g = fast_simplification.simplify(a.astype(np.float32), g.astype(np.int32), max(0., 1 - faces / max(len(g), 1))); a, g = np.asarray(a, np.float32) * pitch + org, np.asarray(g, np.int64); same = outwards(v, f) == outwards(a, g); return np.vstack([v, a]).astype(np.float32), np.vstack([f, (g if same else g[:, ::-1]) + len(v)]).astype(np.int64)

def pedestal(V, f, step=.07, rows=.02, debug=False):
    """V: level, y down, metres. The base of a monument, as far up as its plan is a rectangle, becomes a clean block with the measured mouldings: straight edges, right angles, closed top. Returns the new surface and the height of the base (0: this is no such monument)."""
    import cv2
    from scipy.ndimage import median_filter
    from scipy.spatial import ConvexHull
    y1, tall = V[:, 1].max(), np.ptp(V[:, 1]); E = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A, B = V[E[:, 0]], V[E[:, 1]]; ups = np.arange(.6 * rows, .7 * tall, rows); S = []
    for h in y1 - ups:                                       # the outline at every height
        s = (A[:, 1] - h) * (B[:, 1] - h) < 0; a, b = A[s], B[s]; S.append((a + (b - a) * ((h - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None])[:, [0, 2]].astype(np.float32))
    box = [cv2.minAreaRect(p) if len(p) > 20 else None for p in S]; first = [b[2] for b in box[:len(box) // 3] if b]
    if not first: return V, f, 0.
    lean = np.degrees(np.angle(np.exp(4j * np.radians(np.array(first))).mean())) / 4; r_ = np.radians(lean); R = np.array([[np.cos(r_), np.sin(r_)], [-np.sin(r_), np.cos(r_)]]); Q = [p @ R.T if len(p) > 20 else None for p in S]; square = np.zeros(len(S)); lo, hi = np.full((len(S), 2), np.nan), np.full((len(S), 2), np.nan)
    for k, p in enumerate(Q):
        if p is None: continue
        lo[k], hi[k] = p.min(0), p.max(0); square[k] = ConvexHull(p).volume / max(np.prod(hi[k] - lo[k]), 1e-6)
    k0 = next((k for k in range(min(len(S), int(.12 * tall / rows))) if square[k:k + 3].min() > .93), 0)
    for k in range(k0): lo[k], hi[k], square[k] = lo[k0], hi[k0], square[k0]      # a base that is flat already has no outline in its lowest centimetres
    good = median_filter(square, 7, mode='nearest') > .93; near = np.r_[True, good, False]; at = np.where(near)[0]
    for u, v in zip(at[:-1], at[1:]):                        # a moulding with a chipped corner between two square blocks
        if 1 < v - u <= .3 / rows and square[u:v - 1].min() > .87: good[u:v - 1] = True
    n = int(np.argmin(good)) if not good.all() else len(good)
    while n and np.isnan(lo[n - 1]).any(): n -= 1
    if debug: print('lean', lean, 'n', n, square.round(2).tolist())
    if n * rows < .15 * tall or n * rows < .5: return V, f, 0.
    lo, hi = lo[:n], hi[:n]; mid = np.median((lo + hi) / 2, 0); half = median_filter(np.maximum(hi - lo, 0) / 2, (5, 1), mode='nearest')      # the same on opposite sides
    for j in range(2):                                       # long nearly upright stretches are straight
        q = half[:, j]; k = 0
        while k < n:
            e = k + 1
            while e < n and abs(q[e] - q[e - 1]) < .012 and abs(q[e] - q[k]) < .05: e += 1
            if (e - k) * rows > .16: t = np.arange(k, e); c = np.polyfit(t, q[k:e], 1); q[k:e] = np.polyval(c if abs(c[0]) * (e - k) > .02 else [0, q[k:e].mean()], t)
            k = e
    ups = np.r_[0, ups[:n], ups[n - 1] + rows]; half = np.vstack([half[:1], half, half[-1:]]); top = y1 - ups[-1]; nx, nz = (max(2, int(2 * half[:, j].max() / step)) for j in range(2)); u, w = np.linspace(-1, 1, nx, endpoint=False), np.linspace(-1, 1, nz, endpoint=False); ring = np.vstack([np.c_[u, -np.ones(nx)], np.c_[np.ones(nz), w], np.c_[-u, np.ones(nx)], np.c_[-np.ones(nz), -w]]); m = len(ring)
    world = lambda q, y: np.c_[(q + mid) @ R, np.full(len(q), y)][:, [0, 2, 1]]; P = [world(ring * h, y1 - y) for y, h in zip(ups, half)]; i = np.arange(m); j = np.roll(i, -1); F = [np.r_[np.c_[i, j, j + m], np.c_[i, j + m, i + m]] + k * m for k in range(len(ups) - 1)]; at = m * len(ups)
    for s in np.linspace(1, 0, max(3, int(half[-1].max() / step)))[1:]:                     # the top, ring by ring to the middle
        P.append(world(ring * half[-1] * s, top)); F.append(np.r_[np.c_[i, j, j + m], np.c_[i, j + m, i + m]] + at - m); at += m
    P, F = np.vstack(P), np.vstack(F); c = np.array([P[:, 0].mean(), (top + y1) / 2, P[:, 2].mean()]); vol = lambda V, f: np.einsum('ij,ij->', V[f[:, 0]] - c, np.cross(V[f[:, 1]] - c, V[f[:, 2]] - c)); F = F if np.sign(vol(P, F)) == np.sign(vol(V, f)) else F[:, ::-1]
    keep = f[(V[f][:, :, 1] < top + .01).any(1)]; W = V.copy(); W[:, 1] = np.minimum(W[:, 1], top + .02); u_, i_ = np.unique(keep, return_inverse=True); return np.vstack([W[u_], P]).astype(np.float64), np.vstack([i_.reshape(-1, 3), F + len(u_)]).astype(np.int64), float(ups[-1])

def slab(V, f, part=.085, step=.05):
    """V: level, y down, metres. The lowest band becomes an upright block with a rectangular plan; the body above ends inside it."""
    import cv2
    tall = np.ptp(V[:, 1]); y1 = V[:, 1].max(); y0 = y1 - part * tall; low = V[:, 1] > y0; q = V[low][:, [0, 2]].astype(np.float32)
    if low.sum() < 50: return V, f
    (cx, cz), _, a = cv2.minAreaRect(q); r_ = np.radians(a); R = np.array([[np.cos(r_), np.sin(r_)], [-np.sin(r_), np.cos(r_)]]); p = (q - [cx, cz]) @ R.T; lo, hi = np.percentile(p, [2.5, 97.5], axis=0); keep = ~(low[f].all(1)); V = V.copy(); V[low, 1] = y0 + .004 * tall; f = f[keep]; u, i = np.unique(f, return_inverse=True); V, f = V[u], i.reshape(-1, 3); parts, faces, at = [V], [f], len(V)
    def sheet(o, a, b):
        nonlocal at
        na, nb = (max(2, int(np.linalg.norm(e) / step) + 1) for e in (a, b)); s, t = np.meshgrid(np.linspace(0, 1, na), np.linspace(0, 1, nb), indexing='ij'); P = np.asarray(o) + s[..., None] * np.asarray(a) + t[..., None] * np.asarray(b); k = np.arange(na * nb).reshape(na, nb); A, B, C, D = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel(); parts.append(P.reshape(-1, 3)); faces.append(np.r_[np.c_[A, B, C], np.c_[A, C, D]] + at); at += na * nb
    w, d = hi - lo; x0, z0 = lo; h = y1 - y0; world = lambda P: np.c_[P[:, [0, 2]] @ R + [cx, cz], P[:, 1]][:, [0, 2, 1]]
    n = len(parts); sheet((x0, y0, z0), (0, h, 0), (w, 0, 0)); sheet((x0, y0, z0 + d), (w, 0, 0), (0, h, 0)); sheet((x0, y0, z0), (0, 0, d), (0, h, 0)); sheet((x0 + w, y0, z0), (0, h, 0), (0, 0, d)); sheet((x0, y0, z0), (w, 0, 0), (0, 0, d)); parts[n:] = [world(P) for P in parts[n:]]
    # Every sheet looks outwards, the same way round as the body itself.
    c = np.array([cx, (y0 + y1) / 2, cz]); vol = lambda V, f: np.einsum('ij,ij->', V[f[:, 0]] - c, np.cross(V[f[:, 1]] - c, V[f[:, 2]] - c)); sign = np.sign(vol(V, f))
    for k in range(n, len(parts)): g = faces[k] - faces[k].min(); faces[k] = faces[k] if np.sign(vol(parts[k], g)) == sign else faces[k][:, ::-1]
    return np.vstack(parts).astype(np.float64), np.vstack(faces).astype(np.int64)
