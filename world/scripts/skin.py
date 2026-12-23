"""Colours a closed body: real film pixels in front, the colours seen along the outline on the back."""
import cv2, numpy as np
from scipy import ndimage as ndi

def raster(P, F, size, attr=None):
    """Small z-buffer renderer. P is (x, y in pixels, depth, smaller = nearer). Returns depth, face index and barycentrics."""
    h, w = size; T = P[F]; a, b, c = T[:, 0], T[:, 1], T[:, 2]
    z = np.full(h * w, np.inf, np.float32); who = np.full(h * w, -1, np.int32); bc = np.zeros((h * w, 3), np.float32)
    lo = np.floor(np.minimum(np.minimum(a, b), c)[:, :2]).astype(int); hi = np.ceil(np.maximum(np.maximum(a, b), c)[:, :2]).astype(int)
    lo = np.maximum(lo, 0); hi[:, 0] = np.minimum(hi[:, 0], w - 1); hi[:, 1] = np.minimum(hi[:, 1], h - 1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ext = hi - lo + 1; ok = (ext > 0).all(1) & (np.abs(area) > 1e-9) & np.isfinite(T).all((1, 2)); n = np.where(ok, ext.max(1), 0)
    for s0, s1 in ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 4096)):
        I = np.where((n >= s0) & (n <= s1))[0]
        if not len(I): continue
        k = int(n[I].max()); step = max(1, 4_000_000 // (k * k)); gy, gx = np.mgrid[0:k, 0:k]
        for q in range(0, len(I), step):
            i = I[q:q + step]; x = lo[i, 0, None] + gx.ravel(); y = lo[i, 1, None] + gy.ravel(); A, B, C, S = a[i], b[i], c[i], area[i]
            w0 = ((B[:, 0, None] - x) * (C[:, 1, None] - y) - (B[:, 1, None] - y) * (C[:, 0, None] - x)) / S[:, None]
            w1 = ((C[:, 0, None] - x) * (A[:, 1, None] - y) - (C[:, 1, None] - y) * (A[:, 0, None] - x)) / S[:, None]; w2 = 1 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (x <= hi[i, 0, None]) & (y <= hi[i, 1, None])
            r, m = np.where(inside); p = y[r, m] * w + x[r, m]; W = np.stack([w0[r, m], w1[r, m], w2[r, m]], 1); d = W[:, 0] * A[r, 2] + W[:, 1] * B[r, 2] + W[:, 2] * C[r, 2]
            o = np.lexsort((d, p)); p, d, W, f = p[o], d[o], W[o], i[r[o]]; first = np.r_[True, p[1:] != p[:-1]] if len(p) else np.zeros(0, bool)
            p, d, W, f = p[first], d[first], W[first], f[first]; near = d < z[p]; p = p[near]; z[p] = d[near]; who[p] = f[near]; bc[p] = W[near]
    return z.reshape(h, w), who.reshape(h, w), bc.reshape(h, w, 3)

def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); out = np.zeros_like(v)
    for k in range(3): np.add.at(out, f[:, k], n)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

def spread(img, mask, inset=2):
    """Copies the outermost good colours outwards so the edge never shows the background."""
    core = cv2.erode(mask.astype(np.uint8), np.ones((2 * inset + 1,) * 2)) > 0
    if not core.any(): core = mask
    i = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True); return img[tuple(i)]

def fit(v, f, mask):
    """Moves and scales the body so that its outline seen from the front covers the mask. Returns pixel coordinates per vertex and the scale."""
    ys, xs = np.where(mask); box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float); lo, hi = v.min(0), v.max(0)
    s = np.array([(box[2] - box[0]) / (hi[0] - lo[0]), (box[3] - box[1]) / (hi[1] - lo[1])]); best = None; h, w = mask.shape; q = max(1, (box[3] - box[1]) / 220)
    small = cv2.resize(mask.astype(np.uint8), (int(w / q), int(h / q)), interpolation=cv2.INTER_NEAREST) > 0
    def score(sx, sy, cx, cy):
        P = np.stack([(cx + (v[:, 0] - (lo[0] + hi[0]) / 2) * sx) / q, (cy - (v[:, 1] - (lo[1] + hi[1]) / 2) * sy) / q, -v[:, 2]], 1)
        m = raster(P, f, small.shape)[1] >= 0; return (m & small).sum() / max(1, (m | small).sum())
    cur = [s.mean() if s.max() / s.min() < 1.15 else s[1], 0, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2]; cur[1] = cur[0]
    if s.max() / s.min() < 1.15: cur[0], cur[1] = s
    val = score(*cur)
    for step in (.06, .03, .015, .007):
        moved = True; tries = 0
        while moved and tries < 6:
            moved = False; tries += 1
            for k, d in ((0, cur[0] * step), (1, cur[1] * step), (2, (box[2] - box[0]) * step), (3, (box[3] - box[1]) * step)):
                for sg in (1, -1):
                    t = list(cur); t[k] += sg * d; new = score(*t)
                    if new > val: cur, val, moved = t, new, True; break
    return cur, val, (lo + hi) / 2

def dress(img, mask, v, f, seen=None, even=False):
    """Returns the crop of the picture, pixel coordinates and depth per vertex (in picture pixels), texture coordinates, a colour per vertex and how much that colour replaces the picture."""
    from scipy.sparse import coo_matrix, diags, identity; from scipy.sparse.linalg import splu
    # `seen` gives the picture coordinates when the exact pose is known; otherwise the outline is fitted from the front.
    if seen is None: cur, quality, mid = fit(v, f, mask); sx, sy, cx, cy = cur; P = np.stack([cx + (v[:, 0] - mid[0]) * sx, cy - (v[:, 1] - mid[1]) * sy, -v[:, 2] * sy], 1).astype(np.float32)
    else: P, quality = seen[0].astype(np.float32), seen[1]
    N = normals(v, f); pad = 6; h, w = mask.shape
    x0, y0 = np.floor(np.minimum(P[:, :2].min(0), [np.where(mask.any(0))[0][0], np.where(mask.any(1))[0][0]])).astype(int) - pad
    x1, y1 = np.ceil(np.maximum(P[:, :2].max(0), [np.where(mask.any(0))[0][-1], np.where(mask.any(1))[0][-1]])).astype(int) + pad
    pd = [(max(0, -y0), max(0, y1 - h)), (max(0, -x0), max(0, x1 - w))]; I = np.pad(img, pd + [(0, 0)]); M = np.pad(mask, pd); oy, ox = pd[0][0], pd[1][0]
    I, M = I[y0 + oy:y1 + oy, x0 + ox:x1 + ox], M[y0 + oy:y1 + oy, x0 + ox:x1 + ox]; tall = float(np.ptp(P[:, 1])); F = spread(I, M, max(2, round(.004 * tall)))
    Q = P - [x0, y0, 0]; z, who, _ = raster(Q, f, M.shape); iu, iv = Q[:, 0].round().astype(int).clip(0, M.shape[1] - 1), Q[:, 1].round().astype(int).clip(0, M.shape[0] - 1)
    hidden = Q[:, 2] > ndi.maximum_filter(np.where(np.isfinite(z), z, -1e9), 3)[iv, iu] + .03 * tall      # behind an arm, for example
    inner = ndi.distance_transform_edt(np.pad(M, 1))[1:-1, 1:-1][iv, iu]
    blur = cv2.GaussianBlur(F, (0, 0), max(.8, .004 * tall)).astype(np.float32)[iv, iu]
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = len(v); g = v[e[:, 0]] - v[e[:, 1]]
    flow = 1 / (1 + (6 * np.abs(g[:, 1]) / (np.linalg.norm(g, axis=1) + 1e-9)) ** 2)      # around the body rather than along it: a jacket keeps its hem
    # Sheets that only touch (the sides of a block) hand their colours on where they are nearest to each other.
    from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree; G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); many, part = connected_components(G, False)
    if 1 < many < 400:
        a_, b_ = [], []
        for k in range(many):
            q, o = np.where(part == k)[0], np.where(part != k)[0]; d_, j_ = cKDTree(v[o]).query(v[q]); near = np.argsort(d_)[:max(3, len(q) // 12)]; near = near[d_[near] <= d_[near[0]] + .02 * float(np.ptp(v[:, 1]))]; a_.append(q[near]); b_.append(o[j_[near]])
        a_, b_ = np.concatenate(a_), np.concatenate(b_); e = np.vstack([e, np.c_[a_, b_]]); flow = np.r_[flow, np.full(len(a_), .5)]
    A = coo_matrix((flow, (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = A + A.T; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
    # Seeds are well seen, facing the camera and away from the outline with its rim light; everything else takes the colour that flows over the surface.
    seed = (N[:, 2] > .45) & ~hidden & (inner > .012 * tall)
    if seed.sum() < 200: seed = (N[:, 2] > .2) & ~hidden
    hy, ly = v[:, 1], blur.mean(1); wide = .07 * float(np.ptp(hy)); sun = np.zeros(n, bool)      # sunlit patches do not flow around the body: its far side has the colours it has in the shade
    for q in np.linspace(hy.min(), hy.max(), 17):
        b_ = seed & (np.abs(hy - q) < wide); r_ = np.abs(hy - q) < wide / 2
        if b_.sum() > 40: s_ = np.percentile(ly[b_], 40); hot = ly > 1.7 * s_ + 14; sun |= r_ & hot if hot[b_].mean() < .55 else False
    if (seed & ~sun).sum() > max(200, .3 * seed.sum()) and not even: seed &= ~sun      # `even`: a tent is bright cloth beside its dark inside, not a sunlit patch
    free = ~seed; L = (identity(n) - A).tocsr(); col = blur.copy(); lu = splu((L[free][:, free] + 1e-6 * identity(free.sum())).tocsc()); rhs = -(L[free][:, seed] @ blur[seed]); col[free] = np.stack([lu.solve(rhs[:, k]) for k in range(3)], 1)
    # What the film did not show is not in the sun: no brighter than what is well seen at the same height.
    h_ = v[:, 1]; band = np.linspace(h_.min(), h_.max(), 13); mid_ = (band[1:] + band[:-1]) / 2; lum = blur.mean(1); wide_ = .09 * float(np.ptp(h_)); cap = np.array([np.percentile(lum[seed & (np.abs(h_ - q) < wide_)], 55) if (seed & (np.abs(h_ - q) < wide_)).sum() > 30 else np.nan for q in mid_])
    if np.isfinite(cap).any() and not even: cap = np.interp(h_, mid_[np.isfinite(cap)], cap[np.isfinite(cap)]) * 1.08 + 2; l_ = col.mean(1); over = np.where(free, l_ / np.maximum(cap, 1), 0); col = np.where((over > 1)[:, None], col / np.maximum(over, 1)[:, None] ** .8, col)
    # Soft light from above keeps folds visible where there is no film detail.
    shade = .88 + .24 * np.clip(N[:, 1], -.6, 1) + .10 * np.abs(N[:, 2]); col = np.where(free[:, None], col * shade[:, None], col)
    own = 1 - np.clip((N[:, 2] - .15) / .3, 0, 1); own = np.where(hidden, 1, own); own = np.maximum(own, 1 - np.clip((inner - .004 * tall) / (.016 * tall), 0, 1))      # no rim light smeared along the side
    look = np.clip(N[:, 2] / .12, 0, 1) * ~hidden * np.clip((inner - .004 * tall) / (.016 * tall), 0, 1); col = col * (1 - look[:, None]) + blur * look[:, None]      # where the film sees the surface its own colour stays underneath, sunlit or not: a fold in between shows no dark stain
    for _ in range(3): own = .5 * own + .5 * (A @ own)
    return F, P, (Q[:, :2] + .5) / [M.shape[1], M.shape[0]], col.clip(0, 255).astype(np.float32), own.astype(np.float32), quality
