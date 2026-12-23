"""Steps, podiums and ledges: what rises from the floor in the empty room and is no wall. The plan only knows walls and a flat floor, so these would be printed flat on both."""
import cv2, numpy as np
from scipy import ndimage as ndi

def inside(C, x, z):
    """Signed distance (metres) of points to the walls of the plan: positive inside the room."""
    d = np.full(x.shape, 1e9); odd = np.zeros(x.shape, bool)
    for a, b in zip(C, np.roll(C, -1, 0)):
        e = b - a; t = np.clip(((x - a[0]) * e[0] + (z - a[1]) * e[1]) / (e @ e), 0, 1); d = np.minimum(d, np.hypot(x - a[0] - t * e[0], z - a[1] - t * e[1])); cross = (a[1] > z) != (b[1] > z); odd ^= cross & (x < (b[0] - a[0]) * (z - a[1]) / np.where(b[1] == a[1], 1e-9, b[1] - a[1]) + a[0])
    return np.where(odd, d, -d)

def find(room, measured, corners, say=lambda s: None, least=1., off=.35, tall=.2, most=1.3):
    """Masks in the film picture of everything that rises, each with its plan area in square metres."""
    H, W = room['full'].shape[:2]; K, lv = room['K'], measured['level']; D = room['bare_depth']; D = (D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H))) * measured['scale']; yy, xx = np.mgrid[0:H, 0:W]; X = np.stack([(xx - K[0, 2]) / K[0, 0] * D, (yy - K[1, 2]) / K[1, 1] * D, D], -1) @ lv.T; h = measured['height'] - X[..., 1]; far = inside(np.asarray(corners, float), X[..., 0], X[..., 2])
    step = np.stack([np.gradient(X, axis=1)[..., k] for k in (0, 2)], -1), np.stack([np.gradient(X, axis=0)[..., k] for k in (0, 2)], -1); area = np.abs(step[0][..., 0] * step[1][..., 1] - step[0][..., 1] * step[1][..., 0]); area = np.minimum(area, (3 * D / K[0, 0]) ** 2 * 8)      # floor area under one pixel
    S = np.stack([ndi.gaussian_filter(X[..., k], 2.5) for k in range(3)], -1); nr = np.cross(np.gradient(S, axis=1), np.gradient(S, axis=0)); up = np.abs(nr[..., 1]) / (np.linalg.norm(nr, axis=-1) + 1e-9)
    # Height counts from the floor as it was measured: the largest flat thing near height zero.
    A_ = np.c_[X[..., 0].ravel(), X[..., 2].ravel(), np.ones(H * W)]; q = ((up > .97) & (np.abs(h) < .5)).ravel(); q = np.where(q)[0][::7]
    if len(q) > 500:
        c = np.array([0., 0., np.median(h.ravel()[q])])
        for t in (.3, .15, .08, .05, .05):
            g = q[np.abs(h.ravel()[q] - A_[q] @ c) < t]
            if len(g) > 300: c = np.linalg.lstsq(A_[g], h.ravel()[g], rcond=None)[0]
        h = h - (A_ @ c).reshape(h.shape)
    on = (h > .09) & (h < most) & (far > .06) & (up > .6); on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))); lab, n = ndi.label(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((7, 7)))); out = []
    for k in range(1, n + 1):
        q = lab == k
        if q.sum() < 400: continue
        core = q & (h > tall) & (far > off); A = float(area[q].sum()); B = float(area[core].sum())
        if A >= least and B >= .25 * least: out.append(dict(mask=q, area=A, core=B, high=float(np.percentile(h[q], 97)), off=float(np.percentile(far[q], 97))))
    return out, h, far, up

def straight(lev, c, eye, dw, beside, who, long_=1., free=.3):
    """Treads get straight edges along the grid: every arm of a level is a strip whose two edges keep their place over its whole length unless they really turn. `eye`: the camera's cell, `dw`: metres to the nearest wall, `beside`: cells outside the film picture, `who`: cells where people stand on the floor."""
    out = np.zeros(lev.shape, int); n = max(3, round(long_ / c)); w = 2 * round(1. / c) + 1; ends = [np.where((lev > 0).any(1 - k))[0][[0, -1]] for k in (0, 1)] if (lev > 0).any() else None
    below = {}
    for k in range(1, lev.max() + 1):
        m = lev >= k; full = np.zeros(m.shape, bool)
        for ax in (0, 1):
            t = (lambda v: v) if ax == 0 else (lambda v: v.T); A = t(ndi.binary_opening(m, np.ones((n, 1) if ax == 0 else (1, n)))); lab, q = ndi.label(A); B = np.zeros(A.shape, bool); wall, off = t(dw), t(beside); e0 = eye[1 - ax]; people = [(p[0], p[1]) if ax == 0 else (p[1], p[0]) for p in who]
            for i in range(1, q + 1):
                one = lab == i; rows = np.where(one.any(1))[0]
                if one.sum() * c * c < .25: continue
                a = one[rows].argmax(1).astype(float); b = one.shape[1] - 1. - one[rows][:, ::-1].argmax(1)
                def line(v):
                    s = ndi.median_filter(v, min(w, 2 * (len(v) // 2) + 1), mode='nearest'); groups = [[0]]      # steps of the edge larger than `free` stay
                    for j in range(1, len(s)):
                        if abs(s[j] - np.median(s[groups[-1]])) * c > free: groups.append([])
                        groups[-1].append(j)
                    for g in groups: s[g] = np.median(s[g])
                    while len(groups) > 1 and min(map(len, groups)) * c < 1.7:      # a short jog in an edge is a measuring error, not architecture
                        k_ = int(np.argmin([len(g) for g in groups])); n_ = k_ - 1 if k_ and (k_ == len(groups) - 1 or len(groups[k_ - 1]) >= len(groups[k_ + 1])) else k_ + 1; s[groups[k_]] = s[groups[n_][0]]; lo_, hi_ = sorted((k_, n_)); groups[lo_:hi_ + 1] = [groups[lo_] + groups[hi_]]
                    return s
                a, b = line(a), line(b); front, back, away = (a, b, 1) if abs(np.median(a) - e0) < abs(np.median(b) - e0) else (b, a, -1)
                for r, x in people:                          # people stand on the floor in front of it, not in it
                    j = int(np.argmin(np.abs(rows - r)))
                    if abs(rows[j] - r) * c < .5 and min(a[j], b[j]) - .3 / c < x < max(a[j], b[j]): front[:] = np.maximum(front, x + .4 / c) if away > 0 else np.minimum(front, x - .4 / c)
                for j, y in enumerate(rows):                 # every tread stays deep enough for a foot
                    v = below.get((ax, away, k - 1, int(y)))
                    if v is not None and (front[j] - v) * away * c < .24: front[j] = v + away * .24 / c
                    below[(ax, away, k, int(y))] = front[j]
                j = len(rows) // 2; gap = wall[rows, np.clip(back, 0, A.shape[1] - 1).astype(int)]
                if np.median(gap) < 2.: back += away * 2. / c      # goes on up to the wall behind it (the room's outline cuts it)
                rows = rows.astype(int); lo, hi = rows[0], rows[-1]; x0, x1 = (int(round(v)) for v in sorted((np.median(front), np.median(back)))); x0, x1 = max(x0, 0), min(x1, A.shape[1] - 1)
                for y, u, v in zip(rows, front, back): u, v = sorted((u, v)); B[y, max(0, int(round(u))):max(0, int(round(v)) + 1)] = (v - u) * c > .12
                for last, step, lim, f_, b_ in ((lo, -1, ends[ax][0], front[0], back[0]), (hi, 1, ends[ax][1], front[-1], back[-1])):      # where only the picture ends, all steps end together
                    u, v = sorted((f_, b_)); u, v = max(0, int(round(u))), min(A.shape[1] - 1, int(round(v))); y = last + 3 * step
                    if 0 <= y < len(off) and v > u and off[y, u:v + 1].mean() > .6 and abs(lim - last) * c < 3.: B[min(last, lim):max(last, lim) + 1, u:v + 1] = True
            full |= t(B)
        out[full & ((out == k - 1) | (k == 1))] = k
    return out

def stone(img, shown, V, F, metre, seed, size=1536):
    """The hidden sides wear the same stone as the seen ones: its shade colour and its own fine pattern, from above and from the sides. `metre`: film pixels per metre."""
    from ground import even, grown, cloud; from skin import normals
    lum = img.astype(np.float32).mean(-1); lo, hi = np.percentile(lum[shown], [15, 60]); tone = np.median(img[shown & (lum >= lo) & (lum <= hi)], 0).astype(np.float32); ok = cv2.erode(shown.astype(np.uint8), np.ones((3, 3))) > 0; S = []
    for n in (64, 48, 32, 24):
        S = even(img, ok, n)
        if len(S) >= 2: break
    wide = 3.; ppm = size / wide; rng = np.random.default_rng(seed); g = grown(S, (size, size), ppm / metre, seed, .035) if len(S) >= 2 else np.zeros((size, size, 3), np.float32); g = g + (cloud((size, size), .5 * ppm, .015, rng) + cloud((size, size), .05 * ppm, .012, rng) + cloud((size, size), 1.5, .025, rng))[..., None]; q = ((tone + 6) * np.exp(g) - 6).clip(0, 255).astype(np.uint8); W = V * [1, -1, -1]; lo = W.min(0) - .01
    n = np.abs(normals(V, F)) ** 8; n /= n.sum(1, keepdims=True) + 1e-9; s = 1 / wide; row = lambda a: [*(s * np.eye(3)[a]), -s * lo[a]]; return [q, q[::-1].copy(), q[:, ::-1].copy()], [np.array(m, np.float32) for m in ([row(0), row(2)], [row(0), row(1)], [row(2), row(1)])], (255 * np.stack([n[:, 1], n[:, 2], n[:, 0]], 1)).round().astype(np.uint8)

def build(room, measured, corners, number=400, say=lambda s: None, cell=.04, rise=.165, reach=3.5):
    """Every such thing as a body of level treads and upright risers; its height field follows the measured slope, its edges follow the walls. Hidden and cut-off parts go on along the walls."""
    from draw import draw; from pose import project; from skin import dress, normals
    found, h, far, up_ = find(room, measured, corners, say); K, lv, height = room['K'], measured['level'], measured['height']; H, W = h.shape; C = np.asarray(corners, float); D = room['bare_depth']; D = (D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H))) * measured['scale']; yy, xx = np.mgrid[0:H, 0:W]; X = np.stack([(xx - K[0, 2]) / K[0, 0] * D, (yy - K[1, 2]) / K[1, 1] * D, D], -1) @ lv.T; out = []
    found = [f for f in found if f['high'] < height - .15]   # a tread above the camera cannot be seen from above
    for f in found:
        q = f['mask'] & (far > 0); P = X[q]; e = np.roll(C, -1, 0) - C; near = np.array([np.percentile(np.hypot(*(P[::20, [0, 2]] - a - np.clip((P[::20, [0, 2]] - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0, 1)[:, None] * (b - a)).T), 2) for a, b in zip(C, C + e)]); long_ = np.linalg.norm(e, axis=1) * (near < 1.5); a4 = np.arctan2(e[:, 1], e[:, 0]) * 4; t = np.arctan2((long_ * np.sin(a4)).sum(), (long_ * np.cos(a4)).sum()) / 4; R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])      # the direction most of the walls beside it have
        lo, up = (P[:, [0, 2]] @ R.T).min(0) - reach, (P[:, [0, 2]] @ R.T).max(0) + reach; c = max(cell, float((up - lo).max()) / 420); n = np.ceil((up - lo) / c).astype(int) + 1; s = 2; i = np.arange(H * W).reshape(H, W)
        lz = np.log(D); leap = ndi.maximum_filter(lz, 3) - ndi.minimum_filter(lz, 3) > .05; tread = (cv2.dilate(f['mask'].astype(np.uint8), np.ones((5, 5))) > 0) & (up_ > .5); ok = (((h < .09) | tread) & (h < f['high'] + .12) & (far > -.1) & ~leap).ravel(); a, b, d, g = (x.ravel() for x in (i[:-s:s, :-s:s], i[:-s:s, s::s], i[s::s, s::s], i[s::s, :-s:s])); fine = ok[a] & ok[b] & ok[d] & ok[g]; F = np.vstack([np.c_[a, b, d][fine], np.c_[a, d, g][fine]]); used, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); Y = X.reshape(-1, 3)[used]; y2 = Y[:, [0, 2]] @ R.T; z = draw(np.c_[(y2 - lo) / c, -h.ravel()[used]].astype(np.float32), F, (int(n[1]), int(n[0])))[0].cpu().numpy(); known = np.isfinite(z); hh = np.where(known, -z, 0.)
        gz, gx = np.mgrid[:n[1], :n[0]]; at = (np.stack([gx, gz], -1) * c + lo) @ R; wx, wz = at[..., 0], at[..., 1]; room_ = inside(C, wx, wz) > .01
        top = f['high']; k = max(1, round(top / rise)); r = top / k; lev = np.where(known, np.floor(hh / r + .5), 0).clip(0, k)
        # Hidden or beside the picture: what lies along the walls' direction goes on, the nearer known place wins.
        fill, dist = lev.copy(), np.where(known, 0., 1e9)
        for ax in (0, 1):
            for sign in (1, -1):
                L_, K_ = (np.flip(v, ax) if sign < 0 else v for v in (lev, known)); idx = np.where(K_, np.arange(K_.shape[ax]).reshape((-1, 1) if ax == 0 else (1, -1)), -1); idx = np.maximum.accumulate(idx, ax); gap = np.arange(K_.shape[ax]).reshape((-1, 1) if ax == 0 else (1, -1)) - idx; v = np.take_along_axis(L_, idx.clip(0), ax); gap = np.where(idx < 0, 1e9, gap * c); v, gap = (np.flip(x, ax) if sign < 0 else x for x in (v, gap)); better = gap < dist; fill = np.where(better, v, fill); dist = np.minimum(dist, gap)
        edge_ = np.where(known & (lev > 0)); m0 = int(.3 / c); near_ = np.zeros(lev.shape, bool); near_[max(0, edge_[0].min() - m0):edge_[0].max() + m0, max(0, edge_[1].min() - m0):edge_[1].max() + m0] = True      # it ends a little beside the picture, all steps together
        lev = np.where(room_ & near_ & (dist < reach), fill, 0); stand = np.hypot(wx, wz) - 1.
        who = []
        for p in measured['people']:
            if p.get('D') and p.get('box') is not None: v = lv @ np.array([((p['box'][0] + p['box'][2]) / 2 - K[0, 2]) / K[0, 0], 0, 1.]); v = v[[0, 2]] / np.linalg.norm(v[[0, 2]]) * p['D']; who.append(v)
        for w in (9, 9, 13): lev = ndi.median_filter(lev, w)
        cam_ = np.stack([wx, np.full(wx.shape, height), wz], -1) @ lv; u_ = cam_[..., 0] / np.maximum(cam_[..., 2], .05) * K[0, 0] + K[0, 2]; beside = (cam_[..., 2] < .05) | (u_ < 0) | (u_ > W - 1); cell_of = lambda x, z_: (int(np.hypot(wx - x, wz - z_).argmin() // wx.shape[1]), int(np.hypot(wx - x, wz - z_).argmin() % wx.shape[1])); eye = ((np.array([0., 0.]) - lo) / c)[::-1]
        lev = straight(lev.astype(int), c, eye, inside(C, wx, wz), beside, [cell_of(*v) for v in who])
        lev = np.where(room_ & (stand > 0), lev, 0).astype(int); lab, m_ = ndi.label(lev > 0)
        if not m_: continue
        size = np.bincount(lab.ravel())[1:]; lev = np.where(np.isin(lab, 1 + np.where(size * c * c > .5)[0]), lev, 0)
        if not (lev > 0).any(): continue
        lev = np.pad(lev, 1); lo_ = lo - c; ids = {}; V, T_ = [], []
        def v(key, x, y, z_):
            if key not in ids: ids[key] = len(V); V.append((x, y, z_))
            return ids[key]
        for z0, x0 in zip(*np.where(lev > 0)):
            l = lev[z0, x0]; y = l * r; q4 = [v(('t', l, x0 + a, z0 + b), x0 + a, y, z0 + b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]; T_ += [(q4[0], q4[2], q4[1]), (q4[0], q4[3], q4[2])]
            for side, (dx, dz, p0, p1) in enumerate(((1, 0, (1, 0), (1, 1)), (-1, 0, (0, 1), (0, 0)), (0, 1, (1, 1), (0, 1)), (0, -1, (0, 0), (1, 0)))):
                for s_ in range(lev[z0 + dz, x0 + dx], l):
                    for part in range(3):
                        y0, y1 = (s_ + part / 3) * r, (s_ + (part + 1) / 3) * r; q4 = [v((side, round(yy_ / r * 3), x0 + p[0], z0 + p[1]), x0 + p[0], yy_, z0 + p[1]) for p, yy_ in ((p0, y0), (p1, y0), (p1, y1), (p0, y1))]; T_ += [(q4[0], q4[2], q4[1]), (q4[0], q4[3], q4[2])]
        V, T_ = np.array(V, float), np.array(T_, np.int64); p2 = (np.c_[V[:, 0], V[:, 2]] * c + lo_ - c / 2) @ R; V = np.c_[p2[:, 0], height - V[:, 1], p2[:, 1]]
        fn = np.cross(V[T_[:, 1]] - V[T_[:, 0]], V[T_[:, 2]] - V[T_[:, 0]]); mid = np.abs(fn[:, 1]) > .9 * np.linalg.norm(fn, axis=1); T_ = T_ if fn[mid, 1].sum() < 0 else T_[:, ::-1]
        # The film's picture of the empty room lies on it wherever the camera saw it.
        cam = V @ lv; Pj = project(cam, K); front = Pj[:, 2] > .2; Pj[~front] = [-1e3, -1e3, 50]; N = normals(V, T_); view = -V / np.linalg.norm(V, axis=1, keepdims=True); face = (N * view).sum(1); face = face if (N[:, 1] < 0).mean() > .5 or True else -face
        big = Pj.copy(); big = big[:, :2].clip(-3000, 6000); dep, who, _ = draw(np.c_[big, Pj[:, 2]].astype(np.float32), T_, (H, W)); dep = dep.cpu().numpy(); shown = who.cpu().numpy() >= 0
        if shown.sum() < 300: continue
        film, _, uv, col, own, _ = dress(room['bare'], shown, cam * [1, -1, -1], T_, (np.c_[big, Pj[:, 2] * K[1, 1] / np.median(Pj[front, 2])], 1.)); x_, y_ = Pj[:, 0].clip(0, W - 1).astype(int), Pj[:, 1].clip(0, H - 1).astype(int); away = (Pj[:, 0] < 1) | (Pj[:, 0] > W - 2) | (Pj[:, 1] < 1) | (Pj[:, 1] > H - 2); hid = Pj[:, 2] > ndi.maximum_filter(np.where(shown, dep, 0), 5)[y_, x_] + .06; unseen = (away | hid | (face < .02)).astype(np.float32); broad = lev.max() * r > .45 and (lev == lev.max()).sum() * c * c > 1.; low = np.where(broad & (np.abs(N[:, 1]) > .8) & (height - V[:, 1] > (lev.max() - .5) * r), .22, .05); own = np.where(unseen > 0, 1, 1 - np.clip((face - low) / .12, 0, 1)).astype(np.float32)      # a table top seen at a flat angle would only show what stands on it as long stripes
        side = stone(room['bare'], shown, V, T_, K[1, 1] / float(np.median(dep[shown])), number + len(out)); W_ = (V * [1, -1, -1]).astype(np.float32); dist_ = float(np.hypot(*np.median(V, 0)[[0, 2]])); say(f'emelkedés {number + len(out)}: {(lev > 0).sum() * c * c:.1f} m², {lev.max()} fok, {r * 100:.0f} cm egy fok, {len(T_)} háromszög')
        out.append(dict(kind='thing', i=number + len(out), V=W_, tri=T_.astype(np.int32), film=film, uv=uv.astype(np.float32), col=col, own=own, unseen=unseen, sides=side, walk=True, report=dict(height=float(W_[:, 1].max() + height), distance=dist_, wanted=dist_, floor_gap=0., iou=1., iou_bent=1., iou_pose=1., iou_whole=1., slip_film_px=0., moved=0., grown=0., turn=0., loose=0, painted=0., faces=len(T_), child=False, heap=True)))
    return out
