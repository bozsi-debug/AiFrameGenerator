"""Sorts the found things before bodies are made of them: parts of one thing are joined, what a person hides is dropped (nobody saw it), and what stands flat at a wall (a door, the foot of a pilaster) goes back into the picture of the bare room."""
import cv2, numpy as np
from scipy import ndimage as ndi

def same(film, bare, m):
    """How alike the film and the bare picture are inside m (fine structure only): near 1 when nothing was taken away there but a shadow."""
    if m.sum() < 200: return 0.
    f = lambda a: (lambda g: g - cv2.GaussianBlur(g, (0, 0), 6))(cv2.GaussianBlur(np.log(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) + 6), (0, 0), 1.2)); core = cv2.erode(m.astype(np.uint8), np.ones((7, 7))) > 0; core = core if core.sum() > 200 else m; a, b = f(film)[core], f(bare)[core]; a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

def thin(m):
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5).max(); ys, xs = np.where(m); return 2 * d < .09 * np.hypot(np.ptp(ys), np.ptp(xs))

def split(m, D, least=.05, sure=.09):
    """One find that is really two things behind each other (a scale in front of a heap): cut where the measured distance leaps. Returns the parts, the largest first."""
    g = np.log(np.maximum(D, 1e-6)).astype(np.float32); H = m.shape[0]; lab = np.zeros(m.shape, np.int32); n = 0
    for r, limit in ((max(2, H // 260), .085), (max(3, H // 160), .05), (max(4, H // 110), .05)):      # soft leaps need a wider look
        k = np.ones((2 * r + 1,) * 2); step = cv2.dilate(g, k) - cv2.erode(g, k); l, c = ndi.label(cv2.erode((m & (step < limit)).astype(np.uint8), np.ones((3, 3))) > 0); size = np.bincount(l.ravel(), minlength=c + 1); size[0] = 0; big = [q for q in np.argsort(-size) if size[q] > least * m.sum()]
        if len(big) > n: lab, n, wide = np.where(np.isin(l, big), l, 0).astype(np.int32), len(big), r
    if n < 2: return [m]
    edge = cv2.GaussianBlur(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 1); edge = (255 * np.clip(edge / max(np.percentile(edge[m], 99), 1e-6), 0, 1)).astype(np.uint8); w = lab.copy(); w[~m] = lab.max() + 1; full = np.where(m, cv2.watershed(np.dstack([edge] * 3), w), 0); full[full > lab.max()] = 0; near = ndi.distance_transform_edt(full <= 0, return_distances=False, return_indices=True); full = np.where(m, full[tuple(near)], 0)
    names = [int(q) for q in np.unique(lab) if q]; box = np.ones((2 * wide + 3,) * 2); between = {}
    def leap(a, b):                                          # how much further b lies than a along their common border
        touch = (cv2.dilate((full == a).astype(np.uint8), box) > 0) & (cv2.dilate((full == b).astype(np.uint8), box) > 0); reach = cv2.dilate(touch.astype(np.uint8), box) > 0; u, v = g[reach & (lab == a)], g[reach & (lab == b)]; return None if touch.sum() < 60 or min(len(u), len(v)) < 25 else float(np.median(v) - np.median(u))
    while len(names) > 1:
        between = {(a, b): leap(a, b) for a in names for b in names if a < b}; close = [(abs(d), a, b) for (a, b), d in between.items() if d is not None and abs(d) < sure]
        if not close:                                        # what one thing in front cuts in two is one thing behind it
            behind = {}
            for (a, b), d in between.items():
                if d is not None: behind.setdefault(a if d > 0 else b, set()).add(b if d > 0 else a)
            close = [(0, a, b) for v in behind.values() for a in v for b in v if a < b and between.get((a, b)) is None]
        if not close: break
        _, a, b = min(close); full[full == b] = a; lab[lab == b] = a; names.remove(b)
    return sorted((full == q for q in names), key=lambda q: -int(q.sum()))

def sort_out(room, corners, height, level, say=lambda *a: None):
    """Fills room['joined'] {number: [numbers]}, room['fixed'] (parts of the room) and room['unseen'] (hidden by people)."""
    H, W = room['full'].shape[:2]; K, D = room['K'], room['depth_things']; room.setdefault('things_found', list(room['things'])); T = []; more = []
    for i, m in enumerate(room['things_found']):
        m = np.asarray(m).astype(bool); p = split(m, D if D.shape == (H, W) else cv2.resize(D.astype(np.float32), (W, H)), sure=.12) if m.mean() > .03 else [m]; T.append(p[0]); more += p[1:]
        if len(p) > 1: say(f'tárgy {50 + i}: {len(p)} külön tárgy egymás mögött')
    T += more; room['things'] = T; people = np.any([np.asarray(p).astype(bool) for p in room['people']], 0) if len(room['people']) else np.zeros((H, W), bool); C = np.asarray(corners, float); joined, fixed, unseen, laid = {}, [], [], set()
    back = room['bare_depth'] if room['bare_depth'].shape == (H, W) else cv2.resize(room['bare_depth'], (W, H)); size = [int(m.sum()) for m in T]; gone = set()
    import names; seat = lambda i: names.share(room, i, names.SEAT) > .6
    for j in np.argsort(size):                               # small to large: a part goes to the largest thing it lies in
        j = int(j)
        for i in np.argsort(size)[::-1]:
            i = int(i)
            if i == j or i in gone or size[i] < size[j] or seat(i) != seat(j): continue      # a chair is no part of the table before it
            if (cv2.dilate(T[i].astype(np.uint8), np.ones((13, 13))) > 0)[T[j]].mean() > .18 and abs(np.log(np.median(D[T[i]]) / np.median(D[T[j]]))) < .25: joined.setdefault(i, []).append(j); joined[i] += joined.pop(j, []); gone.add(j); say(f'tárgy {50 + j}: a(z) {50 + i}. tárgy része'); break
    for j in np.argsort(size):                               # what lies exactly on top of something (the cloth on a table, the table's dark space below it) is one thing with it
        j = int(j)
        if j in gone or not size[j]: continue
        yj, xj = np.where(T[j]); wide = np.ptp(xj) + 1
        for i in range(len(T)):
            if i == j or i in gone or size[i] < size[j]: continue
            yi, xi = np.where(T[i]); w = np.ptp(xi) + 1
            if xj.min() < xi.min() - .05 * w or xj.max() > xi.max() + .12 * w or np.median(yj) > np.median(yi): continue
            low, up_ = T[j].shape[0] - 1 - T[j][::-1].argmax(0), T[i].argmax(0); c = T[j].any(0) & T[i].any(0)
            if c.sum() > .7 * wide and (np.abs(up_ - low)[c] < .012 * H).mean() > .7 and abs(np.log(np.median(D[T[i]]) / np.median(D[T[j]]))) < .15: joined.setdefault(i, []).append(j); joined[i] += joined.pop(j, []); gone.add(j); laid.add(i); say(f'tárgy {50 + j}: a(z) {50 + i}. tárgyon fekszik, egybe tartoznak'); break
    for i, m in enumerate(T):
        if i in gone or not size[i]: continue
        if (m & people).sum() > .4 * size[i]: unseen.append(i); say(f'tárgy {50 + i}: szereplő takarja, kimarad'); continue
        alike = same(room['full'], room['bare'], m & ~people)
        if alike > .5: unseen.append(i); say(f'tárgy {50 + i}: az üres teremben is megvan, kimarad'); continue
        if thin(m): unseen.append(i); say(f'tárgy {50 + i}: vékony kötél vagy léc, kimarad'); continue
        flat = float(np.median(D[m] / back[m]))              # 1 = as far as the bare room behind it
        if flat > .93: (unseen if alike > .25 else fixed).append(i); say(f'tárgy {50 + i}: egybeesik a terem falával vagy padlójával'); continue
        ys, xs = np.where(m); low = ys.max() - 2 if ys.max() < H - 5 else ys.max()      # outlines reach a little too far down
        if low > H - 5: continue
        x = float(np.median(xs[ys > low - .1 * np.ptp(ys) - 1])); r = np.array([(x - K[0, 2]) / K[0, 0], (low - K[1, 2]) / K[1, 1], 1.]) @ np.asarray(level).T; way = r[[0, 2]]; e = way / np.linalg.norm(way); wall = np.inf
        for a, b in zip(C, np.roll(C, -1, 0)):
            w = b - a; den = e[0] * w[1] - e[1] * w[0]
            if abs(den) < 1e-9: continue
            t, f = (a[0] * w[1] - a[1] * w[0]) / den, (a[0] * e[1] - a[1] * e[0]) / den
            if t > .3 and 0 <= f <= 1: wall = min(wall, t)
        if not np.isfinite(wall): continue
        slope = r[1] / np.linalg.norm(way)
        if slope <= 1e-3: continue
        foot = height / slope; gap = wall - foot; rows_ = abs(height * K[1, 1] * (1 / foot - 1 / wall)); at_wall = abs(gap) < .12 or rows_ < 4 or gap < 0 and flat > .86      # from a camera near the floor a few picture rows are metres
        if at_wall and names.share(room, i, names.SEAT | {'table', 'coffee table'}) > .6:      # a chair is never a picture on the wall
            if gap < -.3: unseen.append(i); say(f'tárgy {50 + i}: a lába a fal mögé esne, a helye nem tudható, kimarad')
            continue
        if at_wall and alike > .25: unseen.append(i); say(f'tárgy {50 + i}: a fal része, az üres teremben is megvan')
        elif at_wall: fixed.append(i); say(f'tárgy {50 + i}: a fal része (a talpa {foot:.1f} m-re, a fal {wall:.1f} m-re)')
    room.update(joined=joined, fixed=fixed, unseen=unseen, laid=sorted(laid - gone)); return room

def things(room, all_=False):
    """(number, mask) of everything that becomes a body of its own; `all_`: with those that other makers have built (heaps, round things)."""
    T = [np.asarray(m).astype(bool) for m in room['things']]; joined = room.get('joined', {}); out = set(room.get('fixed', [])) | set(room.get('unseen', [])) | (set() if all_ else set(room.get('apart', []))) | {k for v in joined.values() for k in v}; return [(i, np.any([m] + [T[k] for k in joined.get(i, [])], 0)) for i, m in enumerate(T) if i not in out and m.any()]

def give_back(room, bare):
    """The bare picture with the parts of the room that had been taken for furniture."""
    for i in room.get('fixed', []):
        m = np.asarray(room['things'][i]).astype(np.uint8); m = cv2.dilate(m, np.ones((13, 13))); hide = np.any([np.asarray(p).astype(bool) for p in room['people']], 0) if len(room['people']) else np.zeros(m.shape, bool); m[cv2.dilate(hide.astype(np.uint8), np.ones((9, 9))) > 0] = 0; a = cv2.GaussianBlur(cv2.erode(m, np.ones((5, 5))).astype(np.float32), (0, 0), 2)[..., None]; bare = (bare * (1 - a) + room['full'] * a).round().astype(np.uint8)
    return bare

if __name__ == '__main__':
    import pickle, sys, torch; sys.stdout.reconfigure(encoding='utf-8'); import os, level, measure, upright, make
    for n in sys.argv[1:]:
        r = pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']; r['K'] = level.square_lens(r['K']); bare = cv2.imread(f'out/bare_{n}.png')[..., ::-1].copy(); r['bare_depth'], _ = upright.like(np.load(f'out/cloud6_{n}.npz')['d'], r['D'], bare, r['full']); m = upright.shift(r, measure.CHILDREN.get(n, ())); r['bare'] = bare; r['outdoor'] = False; L = make.drawn(r, m, r['bare_depth'], None); print(n); sort_out(r, L['corners'], m['height'], m['level'], print); print('  bodies:', [50 + i for i, _ in things(r)]); cv2.imwrite(f'sheets/back_{n}.jpg', give_back(r, bare)[..., ::-1])
