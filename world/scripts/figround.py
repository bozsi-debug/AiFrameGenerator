"""Round furniture (drums, stools, bins, round plinths): an upright cylinder whose outline lies on the film picture and that stands flat on the floor. Things of one kind that the first look missed are found by the size of those already known."""
import cv2, numpy as np
from scipy.optimize import minimize
RING = np.stack([np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))], 1)

PLAIN = ((0., 1., 1.),)                 # parts from the floor up: from, to (shares of the height), radius (share)

def outline(p, K, lv, height, size, k=1., form=PLAIN):
    """Filled outline of a cylinder (x, z, radius, height) in a picture shrunk by k."""
    x, z, r, h = p; out = np.zeros(size, np.uint8)
    for a, b, f in form:
        R = RING * r * f + [x, z]; P = np.vstack([np.c_[R[:, 0], np.full(48, height - a * h), R[:, 1]], np.c_[R[:, 0], np.full(48, height - b * h), R[:, 1]]]) @ lv
        if P[:, 2].min() < .05: return out > 0
        q = np.stack([P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2], P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]], 1); q = (q + .5) * k - .5; cv2.fillConvexPoly(out, cv2.convexHull((q * 16).round().clip(-3e5, 3e5).astype(np.int32)), 1, shift=4)
    return out > 0

def form_of(m, p, K, lv, height):
    """Rims: how much wider the top and the foot are than the middle, from one whole outline. Returns (parameters, form, agreement)."""
    ys, xs = np.where(m); g = 8; box = (max(0, xs.min() - g), max(0, ys.min() - g), xs.max() + g, ys.max() + g); q = m[box[1]:box[3], box[0]:box[2]]; k = 3.; K2 = K.copy(); K2[0, 2] -= box[0]; K2[1, 2] -= box[1]; q = cv2.resize(q.astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) > .5; form = lambda u: ((0., u[6], u[4]), (0., 1., 1.), (1 - u[7], 1., u[5]))
    def miss(u):
        if not (.95 < u[4] < 1.4 and .95 < u[5] < 1.4 and .02 < u[6] < .3 and .02 < u[7] < .3 and u[2] > .03 and u[3] > .05): return 2.
        o = outline(u[:4], K2, lv, height, q.shape, k, form(u)); return 1 - (o & q).sum() / max((o | q).sum(), 1)
    s = np.r_[p, 1.05, 1.05, .1, .1]; f = minimize(miss, s, method='Nelder-Mead', options=dict(initial_simplex=s + np.vstack([np.zeros(8), np.diag([.03, .06, -.04 * p[2], .05 * p[3], .05, .05, .05, .05])]), maxiter=900, xatol=1e-4, fatol=1e-5)); return f.x[:4], tuple(tuple(float(v) for v in t) for t in form(f.x)), 1 - float(f.fun)

def floor_at(x, y, K, lv, height):
    """The floor point under a picture point, level metres."""
    d = lv @ np.array([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.]); return d[[0, 2]] * height / d[1] if d[1] > 1e-3 else None

def fit(mask, free, K, lv, height, work=260):
    """The cylinder for an outline. `free`: where the film shows the thing or that it is not there (nothing nearer in front). Returns (parameters, agreement) or None."""
    ys, xs = np.where(mask)
    if len(ys) < 150: return None
    g = int(.4 * max(np.ptp(xs), np.ptp(ys))) + 6; y0, x0 = max(0, ys.min() - g), max(0, xs.min() - g); mask, free = mask[y0:ys.max() + g, x0:xs.max() + g], free[y0:ys.max() + g, x0:xs.max() + g]; K = K.copy(); K[0, 2] -= x0; K[1, 2] -= y0; ys, xs = np.where(mask)
    k = min(1., work / max(np.ptp(xs) + 1, np.ptp(ys) + 1)); H, W = mask.shape; S = (max(8, round(H * k)), max(8, round(W * k))); m = cv2.resize(mask.astype(np.float32), S[::-1], interpolation=cv2.INTER_AREA) > .5; ok = cv2.resize(free.astype(np.float32), S[::-1], interpolation=cv2.INTER_AREA) > .5; ok |= m; k = S[1] / W
    g = floor_at((xs.min() + xs.max()) / 2, ys.max(), K, lv, height)
    if g is None: return None
    far = float(np.hypot(*g)); r = .5 * np.ptp(xs) / K[0, 0] * far; c = g * (1 + r / far); top = np.array([(xs.min() + xs.max()) / 2, ys.min()]); d = lv @ np.array([(top[0] - K[0, 2]) / K[0, 0], (top[1] - K[1, 2]) / K[1, 1], 1.]); h = float(np.clip(height - d[1] / np.hypot(d[0], d[2]) * (far + 1.5 * r), .1, 3.)); start = np.array([c[0], c[1], r, h])
    def miss(p):
        if not (.05 < p[2] < 3 and .05 < p[3] < 3.5): return 2.
        o = outline(p, K, lv, height, S, k) & ok; return 1 - (o & m).sum() / max((o | m).sum(), 1)
    best = min((minimize(miss, start * np.array([1, 1, a, b]), method='Nelder-Mead', options=dict(initial_simplex=start * np.array([1, 1, a, b]) + np.vstack([np.zeros(4), np.diag([.12, .25, .08 * r / .25, .12 * h / .5])]), maxiter=260, xatol=1e-3, fatol=1e-4)) for a, b in ((1, 1), (.9, 1.1), (1.1, .9))), key=lambda q: q.fun); return best.x, 1 - float(best.fun)

def bent(ok, N, X, p):
    """Does the measured surface turn like a cylinder's? Median difference (degrees) between the way it faces and the way out from the axis, and the same for the best upright box."""
    n, q = N[ok], X[ok]; side = np.abs(n[:, 1]) < .5
    if side.sum() < 100: return None
    n, q = n[side], q[side]; out = q[:, [0, 2]] - p[:2]; a, b = np.arctan2(n[:, 0], n[:, 2]), np.arctan2(out[:, 0], out[:, 1]); turn = lambda d, w: (d + w / 2) % w - w / 2; round_ = np.degrees(np.median(np.abs(turn(a - b, 2 * np.pi)))); box = min(np.degrees(np.median(np.abs(turn(a - t, np.pi / 2)))) for t in np.linspace(0, np.pi / 2, 46)); return float(round_), float(box)

def one(finder, film, pts, box, off=()):
    """SAM 2.1 on an enlarged part of the film: its proposals as masks of the whole picture with their marks. `off`: points that do not belong to it."""
    import torch; from PIL import Image
    x0, y0, x1, y1 = box; part = film[y0:y1, x0:x1]; k = min(4., 1000 / max(part.shape[:2])); big = Image.fromarray(cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)); at = lambda P: [[float((x - x0) * k), float((y - y0) * k)] for x, y in P]
    with torch.inference_mode(): inp = finder.proc(images=big, input_points=[[at(pts) + at(off)]], input_labels=[[[1] * len(pts) + [0] * len(off)]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); L = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu(), binarize=False)[0].numpy()[0]
    out = []
    for l, a in zip(L, o.iou_scores[0].float().cpu().numpy().ravel()):
        m = np.zeros(film.shape[:2], bool); m[y0:y1, x0:x1] = cv2.resize(l.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0; out.append((m, float(a)))
    return out

def missed(finder, film, may, known, people, say=print, least=.0006, most=8):
    """Things nobody has named yet: where the film differs from the bare room and no known thing or person is. One question to SAM per leftover; what it answers must lie in that difference."""
    H, W = may.shape; left = may & ~known & ~people; left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))); found = []
    for _ in range(3 * most):
        d = cv2.distanceTransform(left, cv2.DIST_L2, 5); y, x = np.unravel_index(int(d.argmax()), d.shape); r = float(d[y, x])
        if r < .008 * H or len(found) >= most: break
        w = int(max(90, 9 * r)); box = (max(0, x - w), max(0, y - w), min(W, x + w), min(H, y + w)); best = None
        for m, a in one(finder, film, [(x, y)], box):
            n = m.sum()
            if n < least * H * W or a < .72: continue
            inside, new = (m & may).sum() / n, (m & ~known & ~people).sum() / n; edge = m[box[1]:box[3], box[0]:box[2]]; whole = 1 - (edge[0].mean() + edge[-1].mean() + edge[:, 0].mean() + edge[:, -1].mean()) / 4; s = a + .3 * inside + .3 * new + .3 * whole
            if inside > .8 and new > .6 and whole > .9 and (best is None or s > best[0]): best = (s, m)
        cv2.circle(left, (int(x), int(y)), int(max(4, 1.2 * r)), 0, -1)
        if best is not None: m = best[1] & ~people; found.append(m); known = known | m; left[m] = 0; say(f'  még egy tárgy: {int(m.sum())} képpont, középen {x}, {y}')
    return found

def facing(m, room, measured, K):
    """Level points and the way the measured surface faces, over the picture."""
    H, W = m.shape; D = room['depth_things']; D = (D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H))) * measured['scale']; ys, xs = np.where(m); y0, y1, x0, x1 = max(0, ys.min() - 3), ys.max() + 4, max(0, xs.min() - 3), xs.max() + 4; yy, xx = np.mgrid[y0:min(H, y1), x0:min(W, x1)]; d = D[y0:y1, x0:x1]; q = m[y0:y1, x0:x1]
    X = np.stack([(xx - K[0, 2]) / K[0, 0] * d, (yy - K[1, 2]) / K[1, 1] * d, d], -1) @ measured['level'].T; s = max(1., .03 * min(q.shape)); w = cv2.GaussianBlur(q.astype(np.float32), (0, 0), s)[..., None]; S = cv2.GaussianBlur((X * q[..., None]).astype(np.float32), (0, 0), s) / np.maximum(w, 1e-3); n = np.cross(np.gradient(S, axis=1), np.gradient(S, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; n[(n * X).sum(-1) > 0] *= -1; core = cv2.erode(q.astype(np.uint8), np.ones((3, 3)), iterations=max(2, int(1.5 * s))) > 0; return X, n, core

def solid(m, near, room, measured, K):
    """Is this outline an upright cylinder on the floor? Returns its (x, z, r, h), agreement, and how badly its surface turns like a cylinder's and like a box's."""
    f = fit(m, ~near, K, measured['level'], measured['height'])
    if f is None: return None
    X, n, core = facing(m, room, measured, K); p = f[0]; c = X[core][:, [0, 2]]
    if len(c) < 60: return None
    k = np.hypot(p[0], p[1]) / max(1e-6, np.median(np.hypot(c[:, 0], c[:, 1])) + .6 * p[2]); return p, f[1], bent(core, n, X * k, p)

def stands_at(m, r, h, near, K, lv, height, form=PLAIN, start=None, work=220):
    """Where a thing of known size stands, from the part of it that shows. `near`: what stands in front. Returns (x, z, r, h), how well the visible parts agree, and how much of it shows."""
    H, W = m.shape; ys, xs = np.where(m); best = None
    if len(ys) < 60: return None
    mid = (xs.min() + xs.max()) / 2; top = lv @ np.array([(mid - K[0, 2]) / K[0, 0], (ys.min() - K[1, 2]) / K[1, 1], 1.]); far0 = None
    if top[1] > 1e-3: far0 = (height - h) / (top[1] / np.hypot(top[0], top[2])) - r         # its upper edge lies at a known height
    if far0 is None or not .5 < far0 < 60: return None
    e = top[[0, 2]] / np.hypot(top[0], top[2]); side = np.array([e[1], -e[0]]); px = K[1, 1] / far0; box = [int(max(0, xs.min() - 3 * r * px)), int(max(0, ys.min() - 1.5 * r * px)), int(min(W, xs.max() + 3 * r * px)), int(min(H, ys.max() + (h + 2 * r) * px))]; k = min(1., work / max(box[2] - box[0], box[3] - box[1], 1)); size = (max(8, round((box[3] - box[1]) * k)), max(8, round((box[2] - box[0]) * k))); K2 = K.copy(); K2[0, 2] -= box[0]; K2[1, 2] -= box[1]; shrink = lambda a: cv2.resize(a[box[1]:box[3], box[0]:box[2]].astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA) > .5; q, n = shrink(m), shrink(near & ~m)
    def at(u): c = e * u[1] + side * u[0]; return outline((c[0], c[1], r * u[2], h * u[2]), K2, lv, height, size, k, form)
    def miss(u):
        if not .7 < u[2] < 1.4: return 2.
        o = at(u) & ~n; return 1 - (o & q).sum() / max((o | q).sum(), 1) + .012 * (np.log(u[2]) / .1) ** 2
    for a in np.linspace(-1.6, 1.6, 9) * r:
        for b in far0 + np.linspace(-1.2, 1.2, 9) * r:
            v = miss((a, b, 1.))
            if best is None or v < best[0]: best = (v, a, b, 1.)
    if start is not None: a, b = side @ start[:2], e @ start[:2]; v = miss((a, b, start[2] / r)); best = min(best, (v - .02, a, b, start[2] / r))
    f = min((minimize(miss, np.array(best[1:]) * [1, 1, z], method='Nelder-Mead', options=dict(initial_simplex=np.array(best[1:]) * [1, 1, z] + [[0, 0, 0], [.25 * r, 0, 0], [0, .3 * r, 0], [0, .5 * r, .06]], maxiter=180)) for z in (1., 1.12, .9)), key=lambda t: t.fun); o = at(f.x); c = e * f.x[1] + side * f.x[0]; f.fun -= .012 * (np.log(f.x[2]) / .1) ** 2; return (float(c[0]), float(c[1]), float(r * f.x[2]), float(h * f.x[2])), 1 - float(f.fun), float((o & ~n).sum() / max(o.sum(), 1))

def by_rim(m, r, h, wide, near, K, lv, height):
    """Where a thing of known size stands when little more than its upper rim shows: the rim's top row gives the distance, its two ends the direction and, once more, the distance. Returns (x, z, r, h) and how far (share of the rim's width) they disagree."""
    from scipy.optimize import least_squares
    ys, xs = np.where(m)
    if len(ys) < 60: return None
    top = ys.min(); ray = lv @ np.array([((xs.min() + xs.max()) / 2 - K[0, 2]) / K[0, 0], (top - K[1, 2]) / K[1, 1], 1.])
    if ray[1] < 1e-3: return None
    far = (height - h) / (ray[1] / np.hypot(ray[0], ray[2])) - wide; e = ray[[0, 2]] / np.hypot(ray[0], ray[2])
    if not .5 < far < 60: return None
    band = ys < top + .16 * h * K[1, 1] / far; a, b = xs[band].min(), xs[band].max()
    def ends(c): P = np.c_[RING[:, 0] * wide * c[2] + c[0], np.full(48, height - h * c[2]), RING[:, 1] * wide * c[2] + c[1]] @ lv; u, v = P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2], P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]; i, j = u.argmin(), u.argmax(); return np.array([v.min(), u[i], u[j]]), (int(u[i]), int(v[i])), (int(u[j]), int(v[j]))
    f = least_squares(lambda c: np.r_[(ends(c)[0] - [top, a, b + 1]) * [2., 1, 1], .5 * np.log(max(c[2], .1)) / .1], [*(e * far), 1.], x_scale=[.05, .05, .02]); d, p, q = ends(f.x); size = d[2] - d[1]; free = lambda t: not near[min(max(t[1], 0), len(near) - 1), min(max(t[0], 0), near.shape[1] - 1)]
    return (float(f.x[0]), float(f.x[1]), float(r * f.x[2]), float(h * f.x[2])), float(np.abs(d - [top, a, b + 1]).max() / size + (1 if not .75 < f.x[2] < 1.33 else 0)), free(p) and free(q)

def again(finder, film, q):
    """The outline drawn anew on an enlarged picture: (outline, mark), the best first."""
    d = cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5); y, x = np.unravel_index(int(d.argmax()), d.shape); ys, xs = np.where(q); w = int(max(60, 1.1 * max(np.ptp(xs), np.ptp(ys)))); return sorted(one(finder, film, [(x, y)], (max(0, x - w), max(0, y - w), min(q.shape[1], x + w), min(q.shape[0], y + w))), key=lambda t: -t[1])

def tidy(m):
    """The largest piece without holes and threads."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return m > 0
    m = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return cv2.drawContours(np.zeros_like(m), cs, -1, 1, -1) > 0

def kin(cand, people, room, measured, say=print, finder=None, debug=None):
    """Rows of equal round things. `cand`: [(name, outline, mark)], several proposals for one thing are welcome. Returns [(x, z, r, h, visible part, name)], nearest first, and their form; empty when nothing is surely round."""
    K, lv, height = room['K'], measured['level'], measured['height']; cand = [(n, tidy(q), a) for n, q, a in cand if q.mean() < .05]; cand = [c for c in cand if c[1].sum() > 200]; D = room['depth_things']; D = D if D.shape == people.shape else cv2.resize(D.astype(np.float32), people.shape[::-1]); sure = []
    for name, q, a in cand:                                  # patterns: whole, clearly round, nothing in front
        if a < .8 or (cv2.dilate(q.astype(np.uint8), np.ones((9, 9))).astype(bool) & people).any(): continue
        s = solid(q, np.zeros_like(q), room, measured, K)
        if s and s[2] and s[1] > .9 and s[2][0] < 12 and s[2][0] < .8 * s[2][1] and s[0][2] > .08: sure.append((s[1], s[0], name, a, q))
    if not sure: return [], PLAIN
    whole = sorted(sure, key=lambda s: -s[0] * s[3])[:3]; forms = [form_of(s[4], s[1], K, lv, height) for s in whole]; u, form, ok = max(forms, key=lambda t: t[2]); r, h = float(u[2]), float(u[3]); wide = r * max(f[2] for f in form); say(f'  kerek tárgyak: sugár {r * 100:.0f} cm (perem {wide * 100:.0f} cm), magasság {h * 100:.0f} cm, minta: {[(s[2], round(s[0], 2)) for s in whole]}, egyezés {ok:.1%}'); hidden = people.copy(); out = []
    def boxy(q): t = solid(q, np.zeros_like(q), room, measured, K); return bool(t and t[2] and t[2][0] > 1.3 * t[2][1])
    few = []
    for n, q, a in sorted(cand, key=lambda c: -c[2]):        # the same proposal twice helps nobody
        if all((q & o).sum() < .92 * (q | o).sum() for _, o, _ in few): few.append((n, q, a))
    cand = few; known_ = {}
    cand = [(n, q, a, boxy(q)) for n, q, a in cand]; left = [c for c in cand if (c[1] & hidden).sum() < .3 * c[1].sum()]
    def look(s):                                             # its outline drawn anew, told what belongs to it and what stands in front
        o = outline(s, K, lv, height, people.shape, form=form); v = o & ~hidden
        if finder is None or v.sum() < 150: return None
        good, d = [], cv2.distanceTransform(v.astype(np.uint8), cv2.DIST_L2, 5)
        for _ in range(4):
            y, x = np.unravel_index(int(d.argmax()), d.shape)
            if d[y, x] < 2.5: break
            good.append((int(x), int(y))); cv2.circle(d, (int(x), int(y)), int(max(4, .35 * np.sqrt(v.sum()))), 0, -1)
        if not good: return None
        ys, xs = np.where(o); g = int(.5 * (np.ptp(xs) + 1)) + 6; box = (max(0, xs.min() - g), max(0, ys.min() - g), min(o.shape[1], xs.max() + g), min(o.shape[0], ys.max() + g)); bad = []; f = cv2.distanceTransform((hidden[box[1]:box[3], box[0]:box[2]]).astype(np.uint8), cv2.DIST_L2, 5)
        for _ in range(2):
            y, x = np.unravel_index(int(f.argmax()), f.shape)
            if f[y, x] < 4: break
            bad.append((int(x + box[0]), int(y + box[1]))); cv2.circle(f, (int(x), int(y)), 40, 0, -1)
        best = max(one(finder, film, good, box, bad), key=lambda t: t[1] + (t[0] & v).sum() / max((t[0] | v).sum(), 1) - .5 * (t[0] & hidden).sum() / max(t[0].sum(), 1)); return tidy(best[0] & ~hidden)
    def rims():                                              # the best placed upper rim among all proposals that are left
        best = None
        for c in left:
            q = c[1] & ~hidden
            if q.sum() < 150 or c[3]: continue
            q = tidy(q); t = by_rim(q, r, h, wide, hidden, K, lv, height)
            if t is None or t[1] > .07 or not t[2] or any(np.hypot(t[0][0] - o[0], t[0][1] - o[1]) < 1.7 * wide for o in out): continue
            o = outline(t[0], K, lv, height, people.shape, form=form) & ~hidden; inside = (q & o).sum() / max(q.sum(), 1)
            if inside > .82 and (best is None or np.hypot(*t[0][:2]) - 2 * wide * (inside - t[1]) < best[0]): best = (np.hypot(*t[0][:2]) - 2 * wide * (inside - t[1]), (t[0], float(inside), float(o.sum() / max(outline(t[0], K, lv, height, people.shape, form=form).sum(), 1))), c, q)
        return best
    film = room['full']; failed, perhaps = [], []
    while left:                                              # nearest first: who stands in front hides those behind
        tries = []
        for c in left:
            q = c[1] & ~hidden
            if q.sum() < 200 or c[3] and q.sum() > .7 * c[1].sum(): continue
            q = tidy(q); mark = (int(q.sum()), int(q.argmax()))
            if known_.get(id(c[1]), (None,))[0] != mark: known_[id(c[1])] = (mark, stands_at(q, r, h, hidden, K, lv, height, form))
            s = known_[id(c[1])][1]
            if s and s[1] > .3 and s[2] > .06 and all(np.hypot(s[0][0] - o[0], s[0][1] - o[1]) > 1.7 * wide for o in out) and all(np.hypot(s[0][0] - o[0], s[0][1] - o[1]) > .5 * wide for o in failed): tries.append((s, c))
        sure_ = [t for t in tries if t[0][1] > .9]; g = None if sure_ else rims()
        if not tries and g is None: break
        if tries:
            s, c = min(tries, key=lambda t: np.hypot(*t[0][0][:2]) - 1.5 * r * t[0][1]); near = [t for t in tries if np.hypot(t[0][0][0] - s[0][0], t[0][0][1] - s[0][1]) < 1.6 * wide]; s, c = max(near, key=lambda t: t[0][1])
            first = s[0]
            for _ in range(3):
                q = look(s[0]); t = stands_at(q, r, h, hidden, K, lv, height, form, s[0]) if q is not None and q.sum() > 150 else None
                if t is None or t[1] <= s[1] + .005: break
                s = t
        if g is not None and (not tries or s[1] < .8 or np.hypot(*g[1][0][:2]) < np.hypot(*s[0][:2]) - .5 * wide):
            _, s, c, q = g; first = s[0]
            for _ in range(3):
                w = look(s[0]); t = stands_at(w, r, h, hidden, K, lv, height, form, s[0]) if w is not None and w.sum() > 150 else None
                if t is None or t[1] < .7: break
                if t[1] > .75: s, q = t, w
        if debug is not None: debug.append((c[0], s, q if q is not None else tidy(c[1] & ~hidden), outline(s[0], K, lv, height, people.shape, form=form) & ~hidden))
        if s[1] < .77 or s[2] < .07: failed += [s[0], first]; perhaps.append((s, c[0])); left = [l for l in left if l[1] is not c[1]]; say(f'  nem kerek vagy bizonytalan ({c[0]}): {s[0][0]:.2f}, {s[0][1]:.2f} m, egyezés {s[1]:.0%}'); continue
        o = outline(s[0], K, lv, height, people.shape, form=form); out.append((*s[0], o & ~hidden, c[0])); hidden = hidden | o; left = [l for l in left if l[1] is not c[1] or (l[1] & ~hidden).sum() > 200]; say(f'  kerek tárgy ({c[0]}): {s[0][0]:.2f}, {s[0][1]:.2f} m, egyezés {s[1]:.0%}, látszik {s[2]:.0%}')
    for s, name in sorted(perhaps, key=lambda t: -t[0][1]):      # surely a thing, and the best guess is one more of the same
        if s[1] > .6 and s[2] > .5 and name[0].isdigit() and all(np.hypot(s[0][0] - o[0], s[0][1] - o[1]) > 1.7 * wide for o in out): out.append((*s[0], outline(s[0], K, lv, height, people.shape, form=form) & ~hidden, name)); hidden = hidden | out[-1][4]; say(f'  kerek tárgy, feltehetően ({name}): {s[0][0]:.2f}, {s[0][1]:.2f} m, egyezés {s[1]:.0%}')
    return out, form

def skin_of(p, form, vis, film, view, K, lv, height, seen, seg=192, rows=96):
    """The film picture unrolled around one thing: side (rows from the top, angle 0 = towards the camera) and lid, with how well the film shows each point."""
    x, z, r, h = p; look = -np.array([x, z]) / np.hypot(x, z); side = np.array([-look[1], look[0]]); t = (np.arange(seg) + .5) / seg * 2 * np.pi - np.pi; y = (np.arange(rows) + .5) / rows; R = r * np.max([np.where((1 - y >= a) & (1 - y <= b), f, 0) for a, b, f in form], 0); d = np.cos(t)[:, None] * look + np.sin(t)[:, None] * side
    P = np.stack([x + R[:, None] * d[None, :, 0], np.repeat((height - h * (1 - y))[:, None], seg, 1), z + R[:, None] * d[None, :, 1]], -1); u, v = np.meshgrid((np.arange(rows) + .5) / rows * 2 - 1, (np.arange(rows) + .5) / rows * 2 - 1); w = r * max(f for a, b, f in form if b > .99); L = np.stack([x + w * (u * side[0] + v * look[0]), np.full(u.shape, height - h), z + w * (u * side[1] + v * look[1])], -1); out = []
    for Q, n in ((P, np.stack([np.repeat(d[None, :, 0], rows, 0), np.zeros((rows, seg)), np.repeat(d[None, :, 1], rows, 0)], -1)), (L, np.broadcast_to(np.array([0, -1., 0]), L.shape))):
        C = Q @ lv; q = np.stack([C[..., 0] / C[..., 2] * K[0, 0] + K[0, 2], C[..., 1] / C[..., 2] * K[1, 1] + K[1, 2]], -1).astype(np.float32); face = -(n * Q).sum(-1) / np.linalg.norm(Q, axis=-1); a = cv2.remap(vis.astype(np.float32), q[..., 0], q[..., 1], cv2.INTER_LINEAR); lid = Q is L; ok = np.clip((face - (.03 if lid else .22)) / (.05 if lid else .3), 0, 1) * np.clip((a - .6) / .4, 0, 1) * (1 if not lid else (u ** 2 + v ** 2 < 1)); k = view.k; m = view.M; c = cv2.remap(film, q[..., 0] * k + m[0, 2], q[..., 1] * k + m[1, 2], cv2.INTER_CUBIC); out.append((c.astype(np.float32), ok.astype(np.float32)))
    return out

def bodies(found, form, room, measured, picture, say=print, first=300, seg=192, rows=96):
    """Exact bodies for equal round things: the film where it shows them, for the rest what the film shows of the same thing further round, or of its twins."""
    K, lv, height = room['K'], measured['level'], measured['height']; S = []
    for x, z, r, h, vis, name in found:
        ys, xs = np.where(vis); o = outline((x, z, r, h), K, lv, height, vis.shape, form=form); yy, xx = np.where(o); g = 6; img, view = picture(room['full'], (xx.min() - g, yy.min() - g, xx.max() + g, yy.max() + g), 640); core = cv2.erode(vis.astype(np.uint8), np.ones((3, 3))) > 0; S.append(skin_of((x, z, r, h), form, core, img, view, K, lv, height, o, seg, rows))
    out = []; t = (np.arange(seg) + .5) / seg * 2 * np.pi - np.pi; back = np.where(np.abs(t) > 1.13, np.sign(t) * np.interp(np.abs(t), [1.13, np.pi], [1.13, 0]), t); bi = np.clip(((back + np.pi) / (2 * np.pi) * seg).astype(int), 0, seg - 1)
    for k, (x, z, r, h, vis, name) in enumerate(found):
        parts = []
        for j in (0, 1):
            col, w = S[k][j]; order = sorted((q for q in range(len(S)) if q != k), key=lambda q: -S[q][j][1].sum()); have = w > .5; full = col * w[..., None]; left = 1 - w; plain = np.median(col[have], 0) if have.sum() > 50 else None
            if j == 0: c2, w2 = col[:, bi], w[:, bi]; a = left * w2; full += c2 * a[..., None]; left = left - a      # its own front continues round the back
            for q in order:                                  # then the twins, in this one's light
                c2, w2 = S[q][j]; c2, w2 = (c2[:, bi], w2[:, bi]) if j == 0 else (c2, w2); both = (w2 > .5) & have; gain = np.clip(np.median(col[both].mean(-1)) / max(np.median(c2[both].mean(-1)), 1), .4, 1.6) if both.sum() > 80 else (np.clip(plain.mean() / max(np.median(c2[w2 > .5].mean(-1)), 1), .4, 1.6) if plain is not None and (w2 > .5).any() else 1.); a = left * w2; full += gain * c2 * a[..., None]; left = left - a
            done = 1 - left; low = cv2.GaussianBlur(full, (0, 0), 6) / np.maximum(cv2.GaussianBlur(done.astype(np.float32), (0, 0), 6), 1e-3)[..., None]; flat = np.median(full[done > .9], 0) if (done > .9).any() else np.full(3, 60.); low = np.where(cv2.GaussianBlur(done.astype(np.float32), (0, 0), 6)[..., None] > .02, low, flat); parts.append((full + low * left[..., None]).clip(0, 255))
        side, lid = parts; shade = (.82 + .18 * np.cos(np.clip(np.abs(t) - 1.2, 0, None)))[None, :, None]; side = side * shade; up = 4; A = cv2.resize(np.hstack([side[:, -4:], side, side[:, :4]]).astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); B = cv2.resize(lid.astype(np.float32), (rows * up, rows * up), interpolation=cv2.INTER_CUBIC); W = A.shape[1] + B.shape[1]; atlas = np.hstack([A, B]).clip(0, 255).astype(np.uint8)
        look = -np.array([x, z]) / np.hypot(x, z); s_ = np.array([-look[1], look[0]]); n = 72; T = np.linspace(-np.pi, np.pi, n + 1); d = np.cos(T)[:, None] * look + np.sin(T)[:, None] * s_; bands = sorted({0., 1.} | {v for a, b, f in form for v in (a, b)}); prof = []
        for a, b in zip(bands[:-1], bands[1:]): f = max(f for u, v, f in form if u <= a + 1e-6 and v >= b - 1e-6) * r; e = min(.012, .25 * (b - a) * h) / h; prof += [(a, f - .4 * e * h), (a + e, f), (b - e, f), (b, f - .4 * e * h)]
        V = np.concatenate([np.c_[x + f * d[:, 0], np.full(n + 1, height - a * h), z + f * d[:, 1]] for a, f in prof]); uv = np.concatenate([np.c_[((T + np.pi) / (2 * np.pi) * seg + 4) * up / W, np.full(n + 1, 1 - a)] for a, f in prof]); m = n + 1; F = [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1) for j in range(len(prof) - 1) for i in range(n)] + [(j * m + i, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(prof) - 1) for i in range(n)]
        top = prof[-1][1]; wl = r * max(f for a, b, f in form if b > .99); c = len(V); V = np.vstack([V, np.c_[x + top * d[:, 0], np.full(n + 1, height - h), z + top * d[:, 1]], [[x, height - h, z]]]); q = lambda a, b: np.c_[(A.shape[1] + (a + 1) / 2 * B.shape[1]) / W, (b + 1) / 2]; uv = np.vstack([uv, q(np.sin(T) * top / wl * .985, np.cos(T) * top / wl * .985), q(np.zeros(1), np.zeros(1))]); F += [(c + i, c + i + 1, c + n + 1) for i in range(n)]
        from pose import outward
        V = (V * [1, -1, -1]).astype(np.float32); F = outward(V, np.array(F, np.int32)); N = len(V); out.append(dict(kind='thing', i=first + k, V=V, tri=F, film=atlas, uv=uv.clip(0, 1).astype(np.float32), col=np.zeros((N, 3), np.float32), own=np.zeros(N, np.float32), unseen=np.zeros(N, np.float32), sides=([], [], np.zeros((N, 0), np.uint8)), report=dict(height=h, distance=float(np.hypot(x, z)), wanted=float(np.hypot(x, z)), floor_gap=0., iou=1., iou_bent=1., iou_pose=1., iou_whole=1., slip_film_px=0., moved=0., grown=0., turn=0., loose=0, painted=0., faces=len(F), child=False, round=True)))
    return out

def make(finder, room, measured, things, changed, picture, say=print):
    """Finds the round things of a scene. `things`: [(number, outline)] of everything that would become a body; `changed`: where the film differs from the bare room. Returns their bodies (numbers 300..) and the numbers of the things that need no other body."""
    import flush
    size = room['full'].shape[:2]; D = room['depth_things']; D = D if D.shape == size else cv2.resize(D.astype(np.float32), size[::-1]); people = np.any([np.asarray(q) > 0 for q in room['people']] or [np.zeros(size, bool)], 0); K, lv, height = room['K'], measured['level'], measured['height']; T = [(str(i) + 'abc'[k], q) for i, m in things if m.mean() < .05 for k, q in enumerate(flush.split(m, D)[:3])]; cand = [(n, q, a) for n, m in T for q, a in again(finder, room['full'], m)]
    def round_(q, a): q = tidy(q); t = solid(q, np.zeros_like(q), room, measured, K) if a > .8 and 200 < q.sum() < .05 * q.size else None; return bool(t and t[2] and t[1] > .9 and t[2][0] < 12 and t[2][0] < .8 * t[2][1])
    if not any(round_(q, a) for _, q, a in cand): return [], set()
    known = np.any([m for _, m in T], 0); more = missed(finder, room['full'], changed, known, people, lambda t: None); cand += [(f'új{k}', q, a) for k, m in enumerate(more) for q, a in again(finder, room['full'], m)] + [(n + '*', q, .5) for n, q in T] + [(f'új{k}*', q, .5) for k, q in enumerate(more)]
    found, form = kin(cand, people, room, measured, say, finder)
    if not found: return [], set()
    cover = np.any([outline(p[:4], K, lv, height, size, form=form) for p in found], 0); cover = cv2.dilate(cover.astype(np.uint8), np.ones((5, 5))) > 0; done = {i for i, m in things if (m & cover).sum() > .55 * m.sum()}; return bodies(found, form, room, measured, picture, say), done
