"""The place as a clean floor plan: upright walls, a flat floor and a flat ceiling, in metres. Every later step (painting, walking, drawing) uses exactly this geometry."""
import cv2, numpy as np
from scipy import ndimage as ndi

def square_lens(K):
    """Film pixels are square: both answers of the depth model (asked with black bars, see da3.familiar) are the same lens."""
    K = np.array(K, float); K[0, 0] = K[1, 1] = np.sqrt(K[0, 0] * K[1, 1]); return K

def rays(K, W, H): u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)); return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
def shrink(K, a, b): k = np.array(K, float); k[0] *= a; k[1] *= b; k[0, 2] += (a - 1) / 2; k[1, 2] += (b - 1) / 2; return k

def cloud(plate, K, m, da3, coarse=None):
    """Measured points of the bare picture in the level frame (x right, y down, z away; metres, camera at 0) with their directions."""
    return points(da3.inference([plate], process_res=1008).depth[0].astype(np.float32), plate.shape[:2], K, m, coarse)

def points(d, size, K, m, coarse=None):
    K = square_lens(K); H, W = size; h, w = d.shape
    if coarse is not None: c = cv2.resize(coarse.astype(np.float32), (w, h)); d = d * float(np.median(c / d))
    k = shrink(K, w / W, h / H); R = rays(k, w, h) @ m['level'].T; import measure; scale = m.get('bare') if coarse is None and m.get('bare') else measure.floor_scale(d, K, (H, W), m['level'], m['height'], m['scale']); P = R * d[..., None] * scale; Q = cv2.GaussianBlur(P.astype(np.float32), (0, 0), 1.5); a = cv2.Sobel(Q, cv2.CV_32F, 1, 0, ksize=3); b = cv2.Sobel(Q, cv2.CV_32F, 0, 1, ksize=3); n = np.cross(b, a); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; n *= -np.sign((n * P).sum(-1, keepdims=True)); return dict(P=P, N=n, R=R, k=k, d=d)

def profile(c, h, top, n=420):
    """Distance of the walls for every upright direction: the most common one among the wall points of that direction."""
    P, N = c['P'], c['N']; az = np.arctan2(P[..., 0], P[..., 2]); rho = np.hypot(P[..., 0], P[..., 2]); wall = (np.abs(N[..., 1]) < .5) & (P[..., 1] < h - .9) & (P[..., 1] > top + .12); lo, hi = az[:, 1].max(), az[:, -2].min(); i = np.floor((az - lo) / (hi - lo) * n).astype(int); out = np.full(n, np.nan)
    for b in range(n):
        q = np.log(rho[wall & (i == b)])
        if len(q) < 12: continue
        g, e = np.histogram(q, np.arange(q.min() - .02, q.max() + .05, .02)); g = np.convolve(g, [1, 1, 1], 'same'); k = g.argmax(); out[b] = np.exp(np.median(q[np.abs(q - (e[k] + .01)) < .035]))
    good = np.isfinite(out); x = np.arange(n); return lo + (x + .5) / n * (hi - lo), np.interp(x, x[good], out[good])

def reach(c, h, az):
    """How far the floor goes in every direction: the foot of the wall, also of a glass wall that the depth model looks through. Unknown (nan) where the camera is too low to tell."""
    P, N = c['P'], c['N']; d = np.hypot(P[..., 0], P[..., 2]); i = np.round((np.arctan2(P[..., 0], P[..., 2]) - az[0]) / (az[1] - az[0])).astype(int); ok = (np.abs(P[..., 1] - h) < .02 * d + .03) & (np.abs(N[..., 1]) > .8) & (P[..., 2] > .3) & (i >= 0) & (i < len(az)); out = np.full(len(az), np.nan); o = np.argsort(i[ok]); I, D = i[ok][o], d[ok][o]; e = np.searchsorted(I, np.arange(len(az) + 1))
    for k in range(len(az)):
        q = D[e[k]:e[k + 1]]
        if len(q) > 5: out[k] = np.percentile(q, 99)
    out[~(out < 20 * h)] = np.nan; x = np.arange(len(az)); good = np.isfinite(out)
    if good.sum() < 20: return np.full(len(az), np.nan)
    full = ndi.median_filter(np.interp(x, x[good], out[good]), 9, mode='nearest'); return np.where(ndi.binary_closing(good, iterations=3) | good, full, np.nan)

def footwalls(az, r, dirs, least=.45):
    """Walls that only show in the edge of the floor, in the directions the room already has."""
    good = np.isfinite(r); p = np.stack([np.sin(az), np.cos(az)], 1) * np.where(good, r, 0)[:, None]; t = np.gradient(p, axis=0); length = np.hypot(t[:, 0], t[:, 1]); out = []
    for u in dirs:
        o = -(p @ u); face = np.abs(t @ u) < .35 * np.maximum(length, 1e-6); m = good & face & (o > .4) & (length < .5)
        if m.sum() < 5: continue
        g, e = np.histogram(o[m], np.arange(.3, o[m].max() + .3, .05), weights=length[m]); g = np.convolve(g, [1, 1, 1], 'same')
        for _ in range(6):
            k = int(g.argmax())
            if g[k] < least: break
            q = m & (np.abs(o - e[k] - .025) < .1); out.append((u, float(np.median(o[q])), float(g[k] * 2.5))); g[max(0, k - 7):k + 8] = 0
    return out

def ceiling(c):
    """Height of a flat ceiling (y, negative) if the picture shows one."""
    P, N = c['P'], c['N']; m = (N[..., 1] > .88) & (P[..., 1] < 0)
    if m.mean() < .012: return None
    y = P[..., 1][m]; g, e = np.histogram(y, np.arange(y.min() - .05, .05, .05)); g = np.convolve(g, [1, 1, 1], 'same'); k = g.argmax(); y0 = e[k] + .025; near = np.abs(y - y0) < .15 + .03 * abs(y0)
    if (P[..., 1] < y0 - .3 - .05 * abs(y0)).mean() > .02: return None      # the room goes on above it: only the underside of a cornice
    return float(np.median(y[near])) if near.mean() > .45 else None

def families(c, h, top):
    """Large upright surfaces as (normal towards the camera, distance, area in square metres). Rooms have two main directions; others are added when they carry enough wall."""
    P, N, f = c['P'], c['N'], c['k'][1, 1]; rho = np.hypot(P[..., 0], P[..., 2]); m = np.isfinite(N).all(-1) & (np.hypot(N[..., 0], N[..., 2]) > .5) & (np.abs(N[..., 1]) < .35) & (P[..., 1] < h - .7) & (P[..., 1] > top + .1); p, n = P[m][:, [0, 2]], N[m][:, [0, 2]]; n = n / np.linalg.norm(n, axis=1, keepdims=True); cosv = np.abs((n * p).sum(1)) / np.linalg.norm(p, axis=1); area = (np.linalg.norm(P[m], axis=1) / f) ** 2 / np.maximum(cosv, .15); ang = np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360
    hist = ndi.gaussian_filter1d(np.bincount(ang.astype(int), area, 360), 2.5, mode='wrap'); main = int(np.argmax([hist[(q + np.arange(4) * 90) % 360].sum() for q in range(90)])); dirs = [main + 90. * k for k in range(4)]; far = lambda a: np.min([np.abs((ang - q + 180) % 360 - 180) for q in a], 0)
    for _ in range(4):
        rest = far(dirs) > 15; g = ndi.gaussian_filter1d(np.bincount(ang[rest].astype(int), area[rest], 360), 3, mode='wrap'); k = int(g.argmax()); near = rest & (np.abs((ang - k + 180) % 360 - 180) < 12)
        if area[near].sum() < .07 * area.sum(): break
        dirs.append(float(k))
    out = []
    for d in dirs:
        near = np.abs((ang - d + 180) % 360 - 180) < 15; a = np.radians(d + (np.average(((ang - d + 180) % 360 - 180)[near], weights=area[near]) if near.any() and d not in dirs[:4] else 0)); u = np.array([np.sin(a), np.cos(a)]); o = -(p[near] @ u); w = area[near]
        if len(o) < 200: continue
        g, e = np.histogram(o, np.arange(o.min() - .1, o.max() + .2, .06), weights=w); g = ndi.gaussian_filter1d(g, 1.5)
        for _ in range(8):
            k = int(g.argmax()); c0 = e[k] + .03; q = np.abs(o - c0) < .2; s = w[q].sum()
            if s < max(.8, .008 * area.sum()): break
            if c0 < .4: g[max(0, k - 6):k + 7] = 0; continue
            order = np.argsort(o[q]); cum = np.cumsum(w[q][order]); out.append((u, float(o[q][order][np.searchsorted(cum, cum[-1] / 2)]), float(s))); g[max(0, k - 7):k + 8] = 0
    return out, main

def smooth_over(az, rho, wide, up):
    """Skips everything narrower than `wide` metres: things standing in front (up) or holes going deeper (not up)."""
    a = np.max if up else np.min; b = np.min if up else np.max; step = az[1] - az[0]; k = np.maximum(1, (wide / 2 / rho / step).round().astype(int)); n = len(rho); f = np.array([a(rho[max(0, i - k[i]):i + k[i] + 1]) for i in range(n)]); k = np.maximum(1, (wide / 2 / f / step).round().astype(int)); g = np.array([b(f[max(0, i - k[i]):i + k[i] + 1]) for i in range(n)]); return np.maximum(g, rho) if up else np.minimum(g, rho)

def line_at(w, az): """Distance along a horizontal direction to a wall line."""; q = -(np.sin(az) * w[0][0] + np.cos(az) * w[0][1]); return np.where(q > .02, w[1] / np.maximum(q, .02), np.inf)
def meet(a, b): A = np.array([a[0], b[0]]); return None if abs(np.linalg.det(A)) < .05 else np.linalg.solve(A, [-a[1], -b[1]])

WIDE = [1.9, 2.4, 9.]                   # metres: what is narrower and stands in front, or goes deeper, is no wall; and the price of another wall
def plan(c, h, log=print, outdoor=False):
    """Closed floor plan in metres. Returns corners in walking order, round columns and the ceiling (y)."""
    seen = None if outdoor else ceiling(c); seen = seen if seen is None or h - seen > 2.15 else None; P = c['P']; high = float(np.percentile(P[0, :, 1], 20)); top = h - 30. if outdoor else seen if seen is not None else min(-2.6 + h, 1.12 * high);          # outdoors the sky is a far, high ceiling
    az, rho = profile(c, h, top); W, main = families(c, h, top); n = len(az)
    if not outdoor:
        foot = reach(c, h, az); rho = np.where(np.isfinite(foot) & (rho > 1.03 * foot), foot, rho); dirs = []
        for w in W:
            if all(w[0] @ d < .985 for d in dirs): dirs.append(w[0])
        W = W + [w for w in footwalls(az, foot, dirs) if all(w[0] @ v[0] < .985 or abs(w[1] - v[1]) > .3 for v in W)]
    # Columns stand free in front of the wall, narrow and tall; holes (doors, windows, glass) go deeper. The wall line ignores both.
    raw = rho; clean = smooth_over(az, rho, WIDE[0], True); cols = []; L_, k_ = ndi.label(ndi.binary_closing(raw < clean - np.maximum(.35, .03 * clean), iterations=1)); step = az[1] - az[0]
    for j in range(1, k_ + 1):
        q = np.where(L_ == j)[0]; half = len(q) * step / 2; front = float(np.percentile(raw[q], 25)); rad = front * np.sin(half) / max(1e-3, 1 - np.sin(half)); mid = (az[q[0]] + az[q[-1]]) / 2
        # A real column is seen over most of the height of the wall.
        A = np.arctan2(P[..., 0], P[..., 2]); m = (A > az[q[0]] + step) & (A < az[q[-1]] - step) & (P[..., 1] < h - .3) & (P[..., 1] > top + .3); near = np.hypot(P[..., 0], P[..., 2]) < (front + float(clean[q].mean())) / 2 + .1; tall = float((m & near).sum() / max(1, m.sum()))
        if .2 < rad < .95 and tall > .7 and 2 < q[0] and q[-1] < n - 3 and float(np.median(clean[q])) - front > .5: cols.append(dict(c=np.array([np.sin(mid), np.cos(mid)]) * (front + rad), r=float(rad)))
        else: clean[q] = raw[q]
    rho = smooth_over(az, clean, WIDE[1], False)
    # Every direction gets one wall; changing walls has a price, so small dents and open doors disappear.
    D = np.stack([line_at(w, az) for w in W]); E = np.minimum(np.abs(np.log(D / rho)), .3) / .035; E = np.where(np.isfinite(D), E, 30); E = E - np.array([min(w[2], 12) for w in W])[:, None] * .02; price = WIDE[2]; best = E[:, 0].copy(); back = np.zeros((len(W), n), int)
    for i in range(1, n): k = int(best.argmin()); stay = best <= best[k] + price; back[:, i] = np.where(stay, np.arange(len(W)), k); best = np.where(stay, best, best[k] + price) + E[:, i]
    lab = np.zeros(n, int); lab[-1] = int(best.argmin())
    for i in range(n - 1, 0, -1): lab[i - 1] = back[lab[i], i]
    runs = lambda: [(int(a), int(b), int(lab[a])) for a, b in zip(np.r_[0, np.where(np.diff(lab))[0] + 1], np.r_[np.where(np.diff(lab))[0] + 1, n])]
    R = runs()
    pts = []
    def P2(w, a): d, r = float(line_at(W[w], np.array(a))), float(np.interp(a, az, rho)); return np.array([np.sin(a), np.cos(a)]) * (d if d < 3 * r else r)      # a wall that this direction never meets: then the measured distance
    for k, (a, b, w) in enumerate(R):
        if k == 0: pts.append(P2(w, az[0]))
        if k + 1 == len(R): pts.append(P2(w, az[-1])); break
        v = R[k + 1][2]; g = (az[b - 1] + az[b]) / 2; x = meet(W[w], W[v]); p, q = P2(w, g), P2(v, g)
        if x is not None and x @ [np.sin(g), np.cos(g)] > 0 and abs(np.arctan2(*x) - g) < .07: pts.append(x)
        else:                                                # two walls behind each other: a square step, hidden behind the nearer one
            near, far_ = (w, v) if p @ p < q @ q else (v, w); e = P2(near, g); t = e - W[far_][0] * (e @ W[far_][0] + W[far_][1]); pts += [e, t] if near == w else [t, e]
    wall = D[lab, np.arange(n)]; cols = [q for q in cols if np.interp(np.arctan2(*q['c']), az, wall) > np.linalg.norm(q['c']) + .3]
    return dict(foot=None if outdoor or not np.isfinite(foot).any() else (az, foot), corners=np.array(pts), columns=cols, top=float(top), ceiling_seen=seen is not None, height=h, main=float(main), walls=W, labels=lab, az=az, rho=rho)

def close(L, back=None):
    """Closes the room behind the camera: the last walls run on, side walls follow the main direction, a back wall ends it."""
    p = [q for q in L['corners']]; depth = max(q[1] for q in p); back = back or float(np.clip(.45 * depth, 3.2, 8)); m = np.radians(L['main']); axes = [np.array([np.sin(m + k * np.pi / 2), np.cos(m + k * np.pi / 2)]) for k in range(4)]; home = max(axes, key=lambda a: -a[1]); side = np.array([home[1], -home[0]])          # `home` points back past the camera
    out = {}
    for end, s in (('l', 0), ('r', -1)):
        a, b = p[s], p[1 if s == 0 else -2]; d = (a - b) / max(np.linalg.norm(a - b), 1e-6); chain = []
        if d @ home < np.cos(np.radians(20)):                # the last wall seen does not run back towards us: let it go on a little, then turn
            sgn = -1 if s == 0 else 1; e = side if side[0] * sgn > 0 else -side; more = max(.8, .12 * depth) if d @ e > .2 else 0; a = a + d * more
            if abs(a @ e) < 2.2: a = a + e * (2.2 - a @ e)
            chain.append(a)
        out[end] = (a, chain)
    far = max(-min(out['l'][0] @ -home, out['r'][0] @ -home), 0) + back; far = back
    q = lambda a: a + home * (far - a @ home); L['corners'] = np.array([q(out['l'][0]), *out['l'][1][::-1], *p[0 if not out['l'][1] else 0:], *out['r'][1], q(out['r'][0])]); L['back'] = back; return L

def tidy(L, least=.42):
    """Very short pieces are measuring noise: their two ends become one corner."""
    p = [np.array(q) for q in L['corners']]
    while len(p) > 4:
        e = [np.linalg.norm(p[(i + 1) % len(p)] - p[i]) for i in range(len(p))]; i = int(np.argmin(e))
        if e[i] >= least: break
        j = (i + 1) % len(p); a, b, c, d = p[i - 1], p[i], p[j], p[(j + 1) % len(p)]; x = cross2(a, b, c, d); m = (b + c) / 2; p[i] = x if x is not None and np.linalg.norm(x - m) < .6 else m; del p[j]
    # Corners on a straight line are no corners.
    k = 0
    while k < len(p) and len(p) > 4:
        a, b, c = p[k - 1], p[k], p[(k + 1) % len(p)]; u, v = b - a, c - b; bend = abs(u[0] * v[1] - u[1] * v[0]) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        if bend < .035 and u @ v > 0: del p[k]
        else: k += 1
    L['corners'] = np.array(p); return L

def cross2(a, b, c, d):
    A = np.array([b - a, c - d]).T; return None if abs(np.linalg.det(A)) < .02 * np.linalg.norm(b - a) * np.linalg.norm(d - c) else a + (b - a) * np.linalg.solve(A, c - a)[0]

def cross(o, d, a, b):
    """Where the ray from o along d meets the line through a and b (plan)."""
    e = b - a; det = d[0] * e[1] - d[1] * e[0]
    if abs(det) < 1e-6: return None
    t = ((a[0] - o[0]) * e[1] - (a[1] - o[1]) * e[0]) / det; return o + t * d if t > .3 else None

def snap(L, bare, K, lv, reach=.035, log=lambda *a: None):
    """Wall ends that hide something behind them must lie exactly on the upright edge the picture shows there; otherwise a slice of a far door lands on the near wall. Only the plan moves, along the walls it already has."""
    C = [np.asarray(p, float) for p in L['corners']]; h, top = L['height'], L['top']; H, W = bare.shape[:2]; g = cv2.GaussianBlur(bare.astype(np.float32).mean(2), (0, 0), 1.6); g = np.abs(cv2.Sobel(np.log(g + 6), cv2.CV_32F, 1, 0, ksize=3)); g = np.minimum(g, np.percentile(g, 98))
    ys = np.linspace(h - .3, top + .1, 160)
    def column(az, rho): X = np.stack([np.full(160, rho * np.sin(az)), ys, np.full(160, rho * np.cos(az))], 1) @ lv; z = X[:, 2]; return X[:, 0] / z * K[0, 0] + K[0, 2], X[:, 1] / z * K[1, 1] + K[1, 2]
    def edge(az, rho): u, v = column(az, rho); m = (u > 3) & (u < W - 4) & (v > 3) & (v < H - 4); return float(cv2.remap(g, u[m][None].astype(np.float32), v[m][None].astype(np.float32), cv2.INTER_LINEAR).mean()) if m.sum() > 30 else 0.
    away = lambda p, q: np.linalg.norm(q - p) > .5 and min(p[1], q[1]) > 1 and abs(np.degrees(np.arctan2(p[0], p[1]) - np.arctan2(q[0], q[1]))) < .22 * np.degrees(np.linalg.norm(q - p) / max(np.linalg.norm(p), np.linalg.norm(q))) + .3
    shafts = [(float(np.arctan2(*q['c'])), float(np.arcsin(min(.9, q['r'] / np.linalg.norm(q['c'])))), float(np.linalg.norm(q['c']))) for q in L['columns']]      # edges on a column say nothing about the wall behind it
    zero = np.zeros(2); i = 0
    while i < len(C):
        n = len(C); done = False
        for step in (1, -1):                                 # C[i] is the near end, C[i + step] the hidden far end, the near wall goes on to the other side
            if done: break
            far, one, two, back = C[(i + step) % n], C[(i - step) % n], C[(i - 2 * step) % n], C[(i + 2 * step) % n]; p = C[i]
            if not away(p, far) or np.linalg.norm(p) > np.linalg.norm(far) or away(p, one): continue
            turn = lambda q: np.degrees(np.arctan2(q[0], q[1]) - np.arctan2(p[0], p[1])); side_ = -np.sign(turn(two) or 1); short = np.linalg.norm(one - p) < .9 and np.linalg.norm(two - one) > 2 and n > 5 and turn(one) * side_ > -1.      # a sliver without a face of its own
            if turn(far) * side_ > .6: continue              # its side is in view: both ends have their own lines (`corners`)
            a, b = (one, two) if short else (p, one); az0 = np.arctan2(p[0], p[1]); span = reach * W / K[0, 0]; azf = np.arctan2(far[0], far[1]); best = None
            for az in np.linspace(az0 - span, az0 + span, 81):
                d = np.array([np.sin(az), np.cos(az)]); q = cross(zero, d, a, b)
                if q is None or np.linalg.norm(q - p) > 4 or (az - azf) * (az0 - azf) < .6 * (az0 - azf) ** 2 or any(abs(az - a_) < .9 * w_ and np.linalg.norm(q) > d_ for a_, w_, d_ in shafts): continue      # the far end's own edge is not this one's
                v = edge(az, np.linalg.norm(q)) * np.exp(-.5 * ((az - az0) / (.55 * span)) ** 2)
                if best is None or v > best[0]: best = (v, az, q)
            if best is None: continue
            f = cross(zero, np.array([np.sin(best[1]), np.cos(best[1])]), far, back); log(f'  falvég {column(az0, np.linalg.norm(p))[0][80]:.0f} -> {column(best[1], np.linalg.norm(best[2]))[0][80]:.0f}. képoszlop'); C[i] = best[2]; done = True
            if f is not None and np.linalg.norm(f - far) < 3 and np.linalg.norm(f) > np.linalg.norm(best[2]): C[(i + step) % n] = f
            if short: k = (i - step) % n; del C[k]; i -= k < i
        i += 1
    old, new = (abs(cv2.contourArea(np.asarray(q, np.float32))) for q in (L['corners'], C)); return dict(L, corners=np.array(C)) if abs(new - old) < .15 * old else L

def corners(L, bare, K, lv, log=lambda *a: None, reach=.013):
    """Every corner in view stands exactly on its upright line in the picture; it moves along the wall that faces the camera more, so distances stay."""
    C = [np.asarray(p, float) for p in L['corners']]; n = len(C); h, top = L['height'], L['top']; H, W = bare.shape[:2]; g = np.log(cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2) + 6); g = np.minimum(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)), .6); ys = np.linspace(h - .1, top + .05, 160); told = []
    def column(q): X = np.stack([np.full(160, q[0]), ys, np.full(160, q[1])], 1) @ lv; z = np.maximum(X[:, 2], 1e-3); return X[:, 0] / z * K[0, 0] + K[0, 2], X[:, 1] / z * K[1, 1] + K[1, 2]
    for i in range(n):
        p, a, b = C[i], C[i - 1], C[(i + 1) % n]; la, lb = np.linalg.norm(a - p), np.linalg.norm(b - p)
        if p[1] < 1 or min(la, lb) < .15: continue
        turn = abs(np.degrees(np.arctan2(*(p - a)) - np.arctan2(*(b - p)))) % 360; turn = min(turn, 360 - turn); u, v = column(p); m = (u > 8) & (u < W - 9) & (v > 2) & (v < H - 3)
        if turn < 35 or m.sum() < 50: continue
        across = lambda q, l: abs((q - p)[0] * p[1] - (q - p)[1] * p[0]) / l / np.linalg.norm(p); end = a if across(a, la) >= across(b, lb) else b; az0 = np.arctan2(*p); span = reach * W / K[0, 0]; best = []
        for az in np.linspace(az0 - span, az0 + span, 61):
            q = cross(np.zeros(2), np.array([np.sin(az), np.cos(az)]), end, p + (p - end) * .5)
            if q is None or np.linalg.norm(q - p) > .6: continue
            u, v = column(q); m = (u > 3) & (u < W - 4) & (v > 2) & (v < H - 3)
            if m.sum() < 16: continue
            e = cv2.remap(g, u[m][None].astype(np.float32), v[m][None].astype(np.float32), cv2.INTER_LINEAR)[0]; best.append((float(np.minimum(e, 4 * np.median(e) + .02).mean() * .4 + .6 * np.mean(np.sort([np.median(q_) for q_ in np.array_split(e, 8)])[:4])) * np.exp(-.5 * ((az - az0) / (.7 * span)) ** 2), az, q))
        if len(best) < 20: continue
        e = np.array([x[0] for x in best]); k = int(e.argmax())
        if e[k] > 1.5 * np.median(e): C[i] = best[k][2]; told.append(f'{column(p)[0][80]:.0f} -> {column(best[k][2])[0][80]:.0f}')
    if told: log('  sarkok a kép élein: ' + ', '.join(told))
    return dict(L, corners=np.array(C))

def notch(L, log=lambda *a: None, deep=.8, wide=1.6, off=.4):
    """A small niche in the middle of a long wall is mostly a thing that stands there or a window; the wall goes straight on."""
    C = [np.asarray(p, float) for p in L['corners']]; k = 0
    while len(C) > 7 and k < len(C):
        n = len(C); a, p, q, r, t, b = [C[(k + i) % n] for i in range(6)]; u, v, w = q - p, r - q, t - r; lu, lv_, lw = [np.linalg.norm(x) for x in (u, v, w)]; way = b - a; far = np.linalg.norm(way); side = lambda x: abs((x - a)[0] * way[1] - (x - a)[1] * way[0]) / far
        if max(lu, lw) < deep and lv_ < wide and u @ w < -.5 * lu * lw and far > 2.5 * lv_ and max(side(p), side(t)) < off: drop = {(k + i) % n for i in range(1, 5)}; C = [x for i, x in enumerate(C) if i not in drop]; log(f'  kis beugró kisimítva: {lv_:.1f} m széles'); k = 0; continue
        k += 1
    return dict(L, corners=np.array(C))

def jog(L, K, log=lambda *a: None, share=.06, px=9):
    """A step between two walls that the film sees exactly from its edge has no picture of its own, only a depth that was guessed. When it is no deeper than measuring errors are at that distance, both walls lie in one plane; every corner keeps its direction as seen from the camera, so the film stays in its place."""
    C = [np.asarray(p, float) for p in L['corners']]; k = 0; u = lambda p: p[0] / p[1] * K[0, 0]
    while len(C) > 5 and k < len(C):
        n = len(C); a, p, q, b = [C[(k + i) % n] for i in range(4)]; deep = np.linalg.norm(q - p)
        if min(v[1] for v in (a, p, q, b)) < 1 or abs(u(p) - u(q)) > px or deep > share * np.linalg.norm(p + q) / 2: k += 1; continue
        left = np.linalg.norm(p - a) < np.linalg.norm(b - q); end, old, stay = (a, p, q) if left else (b, q, p); way = end - old; m = np.array([way[1], -way[0]]); t = (stay @ m) / (end @ m) if abs(end @ m) > 1e-6 else 1.
        if not .85 < t < 1.18: k += 1; continue
        C[(k if left else k + 3) % n] = end * t; del C[(k + 1 if left else k + 2) % n]; log(f'  {deep:.2f} m mély lépcső a falban elsimítva: a film éppen élről látja'); k = 0
    return dict(L, corners=np.array(C))

def level_lines(bare, K, lv):
    """All straight lines of the picture that may be level: their direction in the level plane, where they lie (azimuth), and how much they count."""
    H, W = bare.shape[:2]; g = cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY), (0, 0), 1.2); g = cv2.createCLAHE(3., (8, 8)).apply(g); S = cv2.createLineSegmentDetector(0).detect(g)[0]; S = np.zeros((0, 4)) if S is None else S.reshape(-1, 4).astype(float); long_ = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]); S, long_ = S[long_ > .018 * W], long_[long_ > .018 * W]
    ray = lambda u, v: np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ lv.T; a, b = ray(S[:, 0], S[:, 1]), ray(S[:, 2], S[:, 3]); m = np.cross(a, b); m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12; steep = np.hypot(m[:, 0], m[:, 2]); lean = np.abs(S[:, 3] - S[:, 1]) / np.maximum(np.abs(S[:, 2] - S[:, 0]), 1e-6); ok = (lean < 1.2) & (steep > .05)
    return np.stack([-m[:, 2], m[:, 0]], 1)[ok] / steep[ok][:, None], np.arctan2((a + b)[:, 0], (a + b)[:, 2])[ok], (long_ * np.minimum(steep, .35))[ok] / W

def agree_lines(p, q, lines, tol=2.5):
    """How much of the level lines between two corners really runs along this piece of wall: (agreeing, all that lie there)."""
    d, az, w = lines; a, b = sorted((np.arctan2(*p), np.arctan2(*q))); on = (az > a) & (az < b); t = (q - p) / max(np.linalg.norm(q - p), 1e-9); off = np.degrees(np.arccos(np.clip(np.abs(d[on] @ t), 0, 1))); near = off < 40; return float((w[on] * np.exp(-.5 * (off / tol) ** 2))[near].sum()), float(w[on][near].sum())

def facets(L, bare, K, lv, log=lambda *a: None, most=3):
    """A wall that the plan drew as one straight line may step or bend a little; up high even a few centimetres make its mouldings run askew. The measured distances propose a finer line, and only if the mouldings of the picture then run level, it is taken."""
    if 'az' not in L: return L
    C = [np.asarray(p, float) for p in L['corners']]; az, rho = L['az'], L['rho']; lines = level_lines(bare, K, lv); out, told = [], []; n = len(C)
    for i in range(n):
        p, q = C[i], C[(i + 1) % n]; out.append(p); a, b = np.arctan2(*p), np.arctan2(*q); m = (az > min(a, b) + .012) & (az < max(a, b) - .012)
        if m.sum() < 8 or p[1] < 1 or q[1] < 1 or np.linalg.norm(q - p) < 1.5: continue
        X = np.stack([np.sin(az[m]), np.cos(az[m])], 1) * rho[m][:, None]; X = X if a < b else X[::-1]; far = float(np.median(rho[m])); chain = [0, len(X) - 1]
        for _ in range(most + 1):                            # Douglas-Peucker: the point that lies farthest off becomes a corner
            best = (0, None)
            for s_, e in zip(chain[:-1], chain[1:]):
                if e - s_ < 4: continue
                t = X[e] - X[s_]; t = t / max(np.linalg.norm(t), 1e-9); off = np.abs((X[s_:e + 1] - X[s_]) @ np.array([-t[1], t[0]])); k = int(off.argmax()); best = max(best, (float(off[k]), s_ + k), key=lambda v: v[0])
            if best[1] is None or best[0] < max(.15, .012 * far): break
            chain = sorted(set(chain + [best[1]]))
        new = [X[k] for k in chain[1:-1]]
        if not new: continue
        # The ends stay where they are; pieces shorter than half a metre go.
        way = [p]
        for x in new:
            if np.linalg.norm(x - way[-1]) > .45: way.append(x)
        while len(way) > 1 and np.linalg.norm(way[-1] - q) < .45: way.pop()
        way.append(q); old = agree_lines(p, q, lines); got = [agree_lines(u, v, lines) for u, v in zip(way[:-1], way[1:])]; g = sum(x[0] for x in got)
        log(f'   fal {i}: {len(way) - 1} darab, vízszintes élek {old[0]:.3f}/{old[1]:.3f} -> {g:.3f}')
        if len(way) > 2 and g > 1.4 * old[0] + .01: out += way[1:-1]; told.append(f'{i}. fal {len(way) - 1} darabban')
    if told: log('  tört falsík: ' + ', '.join(told))
    return dict(L, corners=np.array(out))

def straighten(L, bare, K, lv, log=lambda *a: None, most=28.):
    """Mouldings and other level lines tell the true direction of the wall they run on, without any depth: the plane through the lens and the line in the picture cuts the level in exactly that direction. Corners stay on their picture columns and only move nearer or farther."""
    C = np.array(L['corners'], float); area = .5 * np.sum(C[:, 0] * np.roll(C[:, 1], -1) - np.roll(C[:, 0], -1) * C[:, 1]); n = len(C); H, W = bare.shape[:2]; g = cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY), (0, 0), 1.2); g = cv2.createCLAHE(3., (8, 8)).apply(g); S = cv2.createLineSegmentDetector(0).detect(g)[0]
    if S is None: return L
    hor = K[1, 2] + K[1, 1] * float((lv.T @ np.array([0, 0, 1.]))[1] / max((lv.T @ np.array([0, 0, 1.]))[2], .1)); S = S.reshape(-1, 4).astype(float); long_ = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]); S, long_ = S[long_ > .025 * W], long_[long_ > .025 * W]; ray = lambda u, v: np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ lv.T; a, b = ray(S[:, 0], S[:, 1]), ray(S[:, 2], S[:, 3]); m = np.cross(a, b); m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12; steep = np.hypot(m[:, 0], m[:, 2]); d = np.stack([-m[:, 2], m[:, 0]], 1) / np.maximum(steep, 1e-9)[:, None]      # level direction (x, z) of each line
    lean = np.abs(S[:, 3] - S[:, 1]) / np.maximum(np.abs(S[:, 2] - S[:, 0]), 1e-6); ok = (lean < 1.2) & (steep > .035); az = np.arctan2((a + b)[:, 0], (a + b)[:, 2]); left, right = np.arctan2(*ray(np.array([0., W - 1.]), np.array([H / 2.] * 2))[:, [0, 2]].T)
    for q in L['columns']: p = np.asarray(q['c'], float); ok &= np.abs(az - np.arctan2(*p)) > 1.15 * np.arcsin(min(.9, q['r'] / np.linalg.norm(p)))
    hit = np.full(len(S), -1); far = np.full(len(S), np.inf); e = np.stack([np.sin(az), np.cos(az)], 1); X = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    for i in range(n):
        p, w = C[i], C[(i + 1) % n] - C[i]; den = X(e, w[None]); t = X(p[None], w[None]) / np.where(np.abs(den) < 1e-9, 1e-9, den); u = X(p[None], e) / np.where(np.abs(den) < 1e-9, 1e-9, den); near = (t > .2) & (u >= 0) & (u <= 1) & (t < far); hit[near] = i; far[near] = t[near]
    rho = np.linalg.norm(C, axis=1); A = np.arctan2(C[:, 0], C[:, 1]); rows, goal = [], []; u = C / rho[:, None]; told = []
    def eq(i, j, v, w): r = np.zeros(n); r[j], r[i] = w, -w; rows.append(r); goal.append(v * w)
    for i in range(n):
        j = (i + 1) % n; w = C[j] - C[i]; old = np.log(rho[j] / rho[i]); mine = ok & (hit == i); now = np.degrees(np.arctan2(w[0], w[1])); turn = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) - now + 90) % 180 - 90; mine &= np.abs(turn) < most; wt = long_ * np.minimum(steep, .35); best = None
        if mine.sum() >= 2 and np.linalg.norm(w) > 1. and min(C[i][1], C[j][1]) > -30:
            x = np.linspace(-most, most, 225); k = (wt[mine] * np.exp(-.5 * ((x[:, None] - turn[mine]) / 1.6) ** 2)).sum(1); t = float(x[k.argmax()]); close_ = mine & (np.abs(turn - t) < 4); force = float(wt[close_].sum() / W); rest = float(wt[mine].sum() / W)
            if log is print: print('   wall', i, 'lines', int(mine.sum()), 'mode', round(t, 1), 'force', round(force, 3), 'of', round(rest, 3), [(int(q[0]), int(q[1]), int(q[2]), int(q[3]), round(float(z), 1), round(float(y), 3)) for q, z, y in sorted(zip(S[mine], turn[mine], wt[mine] / W), key=lambda v: -v[2])[:7]])
            two = close_.sum() >= 2 and (S[close_, 1] < hor).any() and (S[close_, 1] > hor).any() if best is None else False      # one line above and one below the eye agree
            if (force > .035 or two and force > .02) and force > .45 * rest and close_.sum() >= 2: t = float(np.average(turn[close_], weights=wt[close_])); best = t
        if best is not None:
            v = np.radians(now + best); v = np.array([np.sin(v), np.cos(v)]); p, q = X(u[i], v), X(u[j], v)
            if p * q > 0 and .1 < p / q < 10 and abs(np.log(p / q) - old) < 1.: eq(i, j, np.log(p / q), 6 * min(1., force / .1) + 1); told.append((i, round(best, 1), round(force, 3))); continue
        eq(i, j, old, 1.)
    foot = L.get('foot')
    for i in range(n):
        r = np.zeros(n); seen = left < A[i] < right; r[i] = (float(np.clip(.0187 * L['height'] * K[1, 1] / rho[i], .35, 5.)) if foot is not None and np.isfinite(np.interp(A[i], *foot)) else .35) if seen else .15      # the edge of the floor knows the distance better than any line, unless the camera lies almost on the floor
        rows.append(r); goal.append(0.)
    if not told: return L
    R, G = np.array(rows), np.array(goal); G[-n:] = R[-n:] @ np.log(rho); x = np.linalg.lstsq(R, G, rcond=None)[0]; new = u * np.exp(x)[:, None]
    for _ in range(4):                                       # a free column stands in front of its wall, never in it
        more, aim = [], []
        for q in L['columns']:
            p = np.asarray(q['c'], float); far_ = np.linalg.norm(p); e_ = p / far_; need = far_ + min(float(q['r']), .45) + .4; hits = []
            for i in range(n):
                a_, w = new[i], new[(i + 1) % n] - new[i]; den = X(e_, w)
                if abs(den) < 1e-9: continue
                t, f_ = X(a_, w) / den, X(a_, e_) / den
                if t > .5 * far_ and 0 <= f_ <= 1: hits.append((t, f_, i))
            if not hits or min(hits)[0] >= need - .02: continue
            t, f_, i = min(hits); j = (i + 1) % n; r = np.zeros(n); r[i], r[j] = 8 * (1 - f_), 8 * f_; more.append(r); aim.append(8 * ((1 - f_) * x[i] + f_ * x[j] + np.log(need / t)))
        if not more: break
        R, G = np.vstack([R] + more), np.concatenate([G, aim]); x = np.linalg.lstsq(R, G, rcond=None)[0]; new = u * np.exp(x)[:, None]
    now = .5 * np.sum(new[:, 0] * np.roll(new[:, 1], -1) - np.roll(new[:, 0], -1) * new[:, 1]); log('  falirány a párkányokból: ' + ', '.join(f'{i}. fal {t:+.1f}°' for i, t, f in told))
    return dict(L, corners=new) if np.sign(now) == np.sign(area) and .6 < now / area < 1.6 else L

def higher(L, bare, K, lv):
    """Walls whose picture goes on above the plane of the ceiling (a recess with a ceiling of its own): (number of the wall, height at which its upper edge is seen). The strip between belongs to the wall, not to the ceiling."""
    if L.get('outdoor') or not L.get('ceiling_seen', True): return []
    C = np.asarray(L['corners'], float); H, W = bare.shape[:2]; g = np.log(cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.3) + 6); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); top = L['top']; out = []
    def edge(p, q, t):
        P = p + (q - p) * np.linspace(.03, .97, 300)[:, None]; X = np.c_[P[:, 0], np.full(300, t), P[:, 1]] @ lv; u = X[:, :2] / np.maximum(X[:, 2:], .3) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]; ok = (X[:, 2] > .3) & (u[:, 0] > 3) & (u[:, 0] < W - 4) & (u[:, 1] > 3) & (u[:, 1] < H - 4)
        if ok.sum() < 200: return 0., 0.
        a = u[ok].astype(np.float32); d = np.gradient(a, axis=0); l = np.hypot(d[:, 0], d[:, 1]) + 1e-6; s = lambda G: cv2.remap(G, a[None, :, 0], a[None, :, 1], cv2.INTER_LINEAR)[0]; return float((np.minimum(np.abs(-d[:, 1] / l * s(gx) + d[:, 0] / l * s(gy)), .5) * l).sum() / l.sum()), float(np.ptp(a[:, 0]))
    for i in range(len(C)):
        p, q = C[i], C[(i + 1) % len(C)]
        if min(p[1], q[1]) < 1 or edge(p, q, top)[1] < .08 * W: continue
        own = max(edge(p, q, top * f)[0] for f in (.985, 1., 1.015)); s, f = max((edge(p, q, top * f)[0], f) for f in np.arange(1.03, 1.26, .006))
        if own < .12 and s > .35: out.append((i, float(top * f)))
    return out

def lift(L, bare, K, lv, log=lambda *a: None, reach=.16):
    """The ceiling exactly where the picture shows the upper edge of the walls."""
    if not L.get('ceiling_seen', True): return L
    C = np.asarray(L['corners'], float); H, W = bare.shape[:2]; g = np.log(cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.3) + 6); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); top = L['top']; S = []
    for i in range(len(C)):
        p, q = C[i], C[(i + 1) % len(C)]
        if np.linalg.norm(q - p) > .4 and max(p[1], q[1]) > .5: S.append(p + (q - p) * np.linspace(.04, .96, 240)[:, None])
    if not S: return L
    def strength(t):
        n = v = 0.
        for P in S:
            X = np.c_[P[:, 0], np.full(len(P), t), P[:, 1]] @ lv; ok = X[:, 2] > .3; u = X[:, :2] / np.maximum(X[:, 2:], .3) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]; d = np.gradient(u, axis=0); l = np.hypot(d[:, 0], d[:, 1]); ok &= (u[:, 0] > 3) & (u[:, 0] < W - 4) & (u[:, 1] > 3) & (u[:, 1] < H - 4) & (l < 40)
            if ok.sum() < 20: continue
            a = u[ok].astype(np.float32); m = d[ok] / l[ok][:, None]; s = lambda G: cv2.remap(G, a[None, :, 0], a[None, :, 1], cv2.INTER_LINEAR)[0]; e = np.minimum(np.abs(-m[:, 1] * s(gx) + m[:, 0] * s(gy)), .5); v += float((e * l[ok]).sum()); n += float(l[ok].sum())
        return v / n if n > .12 * W else 0.
    T_ = top * np.linspace(1 - reach, 1 + reach, 81); V = np.array([strength(t) for t in T_]); V = V * np.exp(-.5 * ((T_ / top - 1) / (.8 * reach)) ** 2); k = int(V.argmax()); base = float(np.median(V))
    if V[k] < 1.25 * base or V[k] <= 0: return L
    log(f'  mennyezet {-top:.2f} -> {-T_[k]:.2f} m a kamera felett'); return dict(L, top=float(T_[k]))

def misfit(L, d, size, K, m, step=8):
    """How badly the floor plan explains the measured distances of the empty picture: (middle deviation, part that is off by more than 40 %). Good rooms have 0.01 to 0.13 and hardly anything far off; a view through open doors into a garden has 0.26 and a quarter."""
    H, W = size; h, w = d.shape[:2]; k = shrink(K, w / W, h / H); u, v = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step)); D = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(u.shape)], -1) @ m['level'].T; t = np.full(u.shape, np.inf); C = L['corners']
    with np.errstate(all='ignore'):
        for y in (m['height'], L['top']): q = y / D[..., 1]; t = np.where((q > 0) & (q < t), q, t)
        for a, b in zip(C, np.roll(C, -1, 0)):
            e = b - a; n = np.array([e[1], -e[0]]); q = (a @ n) / (D[..., 0] * n[0] + D[..., 2] * n[1]); s = ((D[..., 0] * q - a[0]) * e[0] + (D[..., 2] * q - a[1]) * e[1]) / (e @ e); t = np.where((q > 0) & (s >= 0) & (s <= 1) & (q < t), q, t)
        e = np.log(t / d[v, u])
    e = e[np.isfinite(e)]; e = np.abs(e - np.median(e)); return (float(np.median(e)), float((e > .4).mean())) if len(e) else (9., 1.)

def draw_top(c, h, pts, cols, plate, gain=1, size=(960, 760), far=None):
    P, N = c['P'], c['N']; wall = np.abs(N[..., 1]) < .4; far = far or np.percentile(P[..., 2][wall], 98); lo = min(-1, pts[:, 1].min() - 1); k = (size[1] - 60) / (max(far, pts[:, 1].max()) - lo); o = np.array([size[0] / 2, size[1] - 30 + lo * k]); top = np.full((size[1], size[0], 3), 255, np.uint8); col = cv2.resize(plate, (P.shape[1], P.shape[0]), interpolation=cv2.INTER_AREA); px = lambda p: (np.asarray(p) * [k, -k] + o).round().astype(int)
    q = px(P[..., [0, 2]][wall]); ok = ((q >= 0) & (q < size)).all(1); top[q[ok][:, 1], q[ok][:, 0]] = (col[wall][ok] * gain).clip(0, 255)
    for m in range(int(lo), int(far) + 2, 5): cv2.line(top, tuple(px((-99, m)).clip(0, 9999)), (size[0], int(px((0, m))[1])), (215, 215, 215), 1); cv2.putText(top, f'{m} m', (6, int(px((0, m))[1]) - 3), 0, .4, (90, 90, 90))
    cv2.polylines(top, [px(pts).reshape(-1, 1, 2)], True, (230, 40, 40), 2)
    for p in pts: cv2.circle(top, tuple(int(v) for v in px(p)), 4, (230, 40, 40), -1)
    for q in cols: cv2.circle(top, tuple(int(v) for v in px(q['c'])), max(3, int(q['r'] * k)), (30, 120, 230), 2)
    cv2.circle(top, tuple(int(v) for v in px((0, 0))), 6, (0, 150, 0), -1); return top

if __name__ == '__main__':
    import pickle, sys, measure, turns; from pathlib import Path; ROOT = Path(__file__).resolve().parent.parent; rows = []
    for n in sys.argv[1:]:
        r = pickle.loads((ROOT / f'out/saved_{n}.pkl').read_bytes())['room']; r['K'] = square_lens(r['K']); m = measure.solve(r, measure.CHILDREN.get(n, ())); f = ROOT / f'out/cloud_{n}.npz'
        if not f.exists():
            with turns.card():
                from da3 import load, torch; c = cloud(r['plate'], r['K'], m, load('da3-base'), r['D']); np.savez(f, **c, height=m['height'])
        c = dict(np.load(f)); h = float(c['height']); L = tidy(close(plan(c, h))); pts, cols = L['corners'], L['columns']; print(n, f"camera {h:.2f}, ceiling {h - L['top']:.2f} m high {'seen' if L['ceiling_seen'] else 'guessed'}, main {L['main']}", 'walls', [(int(np.degrees(np.arctan2(*w[0]))), round(w[1], 2), round(w[2], 1)) for w in L['walls']], 'corners', pts.round(2).tolist(), 'columns', [(q['c'].round(1).tolist(), round(q['r'], 2)) for q in cols]); rows.append(draw_top(c, h, pts, cols, r['plate'], 1.8 if n == 'elocsarnok' else 1))
    cv2.imwrite(str(ROOT / 'sheets/top.jpg'), np.hstack(rows)[..., ::-1], [1, 92])

def sky(img):
    """Share of the picture that is open sky: bright, smooth, reaching the upper edge. Rooms with a window show some; outdoor places much."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); H, W = g.shape; s = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.CV_32F)), (0, 0), 4); hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    c = (g > np.percentile(g, 70)) & (s < 2.2) & ((hsv[..., 1] < 120) | ((hsv[..., 0] > 90) & (hsv[..., 0] < 130))); c[int(.55 * H):] = False; n, lab = cv2.connectedComponents(c.astype(np.uint8)); top = set(np.unique(lab[0][c[0]])) - {0}; return float(np.isin(lab, list(top)).mean()) if top else 0.
