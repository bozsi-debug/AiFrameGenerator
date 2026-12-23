"""Plans the views from which the unfinished parts of a room are painted, paints them one after the other and closes the last gaps."""
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from surfaces import T, DEV, look, lens
from paint import sketch, soft, WEAK

def grade(new, base, hole, sig=40, much=.9):
    """Gives the painted part the large-scale colours of the sketch: the generator adds detail, not a new light."""
    n, b, m = new.astype(np.float32), base.astype(np.float32), hole.astype(np.float32); lab = lambda x: cv2.cvtColor((x / 255).clip(0, 1), cv2.COLOR_RGB2LAB); L, B = lab(n), lab(b); w = cv2.GaussianBlur(m, (0, 0), sig) + 1e-3; low = lambda x: np.dstack([cv2.GaussianBlur(x[..., i] * m, (0, 0), sig) / w for i in range(3)]); a, c = low(L), low(B)
    d = L - a; d[..., 0] *= np.clip((c[..., 0] + 6) / (a[..., 0] + 6), .5, 1.15); L = np.where(m[..., None] > 0, (c * much + a * (1 - much)) + d, L); return (cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB).clip(0, 1) * 255).astype(np.uint8)

def places(M, step=.6, off=1.1):
    """Where a camera can stand: inside, away from walls and columns."""
    lo, hi = M.c.min(0), M.c.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2); g = g[M.contains(g)]; ok = [M.clear(p) > off * .8 and all(np.linalg.norm(p - c.cpu().numpy()) > r + off for c, r in M.cols) for p in g]; g = g[ok]; return g if len(g) else M.point_inside()[None]

class Plan:
    """Coarse copy of the room: which places of the surfaces are still open, and how much a view would close."""
    def __init__(self, M, cell=.25):
        P, N, A, S, I = [], [], [], [], []
        for s in range(len(M.tex)):
            X, n = M.points(s); q = max(1, round(cell * M.ppm[s])); X, n = X[q // 2::q, q // 2::q], n[q // 2::q, q // 2::q]; h, w = X.shape[:2]; i = torch.arange(h * w, device=DEV); X, n = X.reshape(-1, 3), n.reshape(-1, 3); k = torch.ones(len(X), dtype=torch.bool, device=DEV)
            if M.W <= s < M.W + 2: k = torch.as_tensor(M.contains(X[:, [0, 2]].cpu().numpy()), device=DEV)
            P.append(X[k]); N.append(n[k]); A.append(torch.full((int(k.sum()),), (q / M.ppm[s]) ** 2, device=DEV)); S.append(torch.full((int(k.sum()),), s, device=DEV)); I.append(torch.stack([(i // w)[k] * q + q // 2, (i % w)[k] * q + q // 2], 1))
        self.P, self.N, self.A, self.S, self.I, self.M = torch.cat(P), torch.cat(N), torch.cat(A), torch.cat(S), torch.cat(I), M
    def open(self):
        o = torch.zeros(len(self.P), device=DEV)
        for s in range(len(self.M.tex)):
            m = self.S == s
            if m.any(): i = self.I[m]; c = self.M.conf[s]; o[m] = (c[i[:, 0].clamp(max=c.shape[0] - 1), i[:, 1].clamp(max=c.shape[1] - 1)] < WEAK).float()
        return o
    def seen(self, O):
        """For one place of the camera: how frontal and near every surface place is (0 = hidden), independent of the direction of view."""
        k = tuple(np.round(O, 3)); self.cache = getattr(self, 'cache', {})
        if k not in self.cache:
            d = self.P - T(O); r = d.norm(dim=1); f = -(d * self.N).sum(1) / r; m = f > .08; g = torch.zeros_like(r)
            if m.any(): who, t, _ = self.M.cast(T(O), d[m]); g[m] = torch.where((who == self.S[m]) & (t > .97), f[m] / r[m], torch.zeros_like(r[m]))
            i = torch.where(g > 0)[0]; self.cache[k] = (d[i], g[i], i)
        return self.cache[k]

def turns_of(M):
    """Straight looks at the walls: seen head-on or down the room, a wall leaves no doubt where it stands."""
    out = []
    for i in np.argsort([-w for w, _ in M.dim[:M.W]]):
        yaw = float(np.degrees(np.arctan2(-float(M.n[i, 0]), -float(M.n[i, 1])))) % 360
        if M.dim[i][0] > 1 and all(abs((yaw - o + 180) % 360 - 180) > 12 for o in out): out.append(yaw)
    out = out[:6]; return [(y, p) for y in out for p in ((0, -34, 34) if M.h - M.top > 3.5 else (0,))] + [(y, p) for y in out for p in ((-60, 60) if M.h - M.top > 3.5 else (-38, 38))]

def choose(plan, spots, size, fov=88, want=70.):
    """The view that closes most open surface while still showing enough finished surface to continue from."""
    M = plan.M; TURN = plan.turns = getattr(plan, 'turns', None) or turns_of(M); o = plan.open(); K = lens(*size, fov); fx, tx, ty = K[0, 0], (size[0] / 2 - 6) / K[0, 0], (size[1] / 2 - 6) / K[1, 1]; best = (0, None); eyes = [M.h - 1.6] if M.h - M.top < 3.5 else [M.h - 1.7, M.h - .45 * (M.h - M.top)]; R = torch.stack([T(look(*t)) for t in TURN]); level = torch.tensor([1. if t[1] == 0 else .45 for t in TURN], device=DEV)
    if float((o * plan.A).sum()) < 1e-6: return None
    for p in spots:
        for y in eyes:
            O = np.array([p[0], y, p[1]]); d, g, i = plan.seen(O); c = torch.einsum('nk,vkj->vnj', d, R); z = c[..., 2]; m = (z > .1) & (c[..., 0].abs() < z * tx) & (c[..., 1].abs() < z * ty); op, area = o[i], plan.A[i]; gain = op * area * (g * fx / want).clamp(max=1) ** .5; size_ = area * g * g; v = (m * gain).sum(1); know = (m * size_ * (1 - op)).sum(1) / ((m * size_).sum(1) + 1e-6); v = v * (know / .3 + .15).clamp(max=1) * level
            for O2, y2, p2 in getattr(plan, 'used', []):          # the same look twice brings nothing new
                if np.linalg.norm(O - O2) < 1.2: v = v * torch.tensor([0. if t == (y2, p2) else 1. for t in TURN], device=DEV)
            j = int(v.argmax())
            if float(v[j]) > best[0]: best = (float(v[j]), (O, *TURN[j], float(know[j])))
    return best[1]

def last(M):
    """Whatever no view reached (narrow corners) continues from its surroundings on the same surface."""
    sk = sketch(M)
    for s in range(len(M.tex)):
        c = M.conf[s]; w = (c >= .1).float()
        if w.mean() < .999 and w.sum() > 200: big, d = soft(M.tex[s], w, .6, M.ppm[s]); a = w[None]; M.tex[s] = M.tex[s] * a + (big if d.max() > 0 else sk[s]) * (1 - a)
        elif w.sum() <= 200: M.tex[s] = sk[s]

def sharp_(img):
    """Twice as sharp, so that walls stay crisp from near (Real-ESRGAN x2)."""
    from sharp import sharpen; return sharpen(img)

def soft_edge(hole, wide=9):
    """1 inside the painted part, falling to 0 towards its border and towards the border of the picture."""
    h = np.pad(hole.astype(np.uint8), 1); return np.clip(cv2.distanceTransform(h, cv2.DIST_L2, 5)[1:-1, 1:-1] / wide, 0, 1).astype(np.float32)

def scan(M, s, ask, kind, seed, area=.79e6):
    """Floor and ceiling are finished straight-on, as one flat picture: patterns stay straight and the same everywhere."""
    from sharp import sharpen
    w, h = M.dim[s]; k = min(np.sqrt(area / (w * h)), 150.); size = tuple(int(max(320, round(x * k / 32) * 32)) for x in (w, h)); t = sketch(M)[s]; g = F.interpolate(t[None], size[::-1], mode='area')[0]; c = F.adaptive_avg_pool2d(M.conf[s][None, None], size[::-1])[0, 0]; hole = (c < WEAK).cpu().numpy().astype(np.uint8); hole = 1 - cv2.morphologyEx(1 - hole, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.3 * k)) + 1,) * 2), borderValue=0); hole = cv2.dilate(cv2.morphologyEx(hole, cv2.MORPH_CLOSE, np.ones((9, 9))), np.ones((9, 9))); base = g.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
    if hole.mean() < .02: return None
    if hasattr(M, 'film'): M.film[s] &= F.interpolate(T(hole)[None, None].float(), tuple(M.conf[s].shape), mode='nearest')[0, 0] < .5      # narrow slips of film (a cornice, an edge) are painted over
    M.park(); new = np.asarray(ask(Image.fromarray(base), Image.fromarray(hole * 255), size, seed, kind)); out = grade(new, base, hole, much=1.); big = sharpen(out); M.park(DEV); H, W = M.conf[s].shape; tex = lambda x, m: F.interpolate(T(x).permute(2, 0, 1)[None], (H, W), mode=m, align_corners=False)[0]; a = tex(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None], 'bilinear'); M.tex[s] = M.tex[s] * (1 - a) + tex(big, 'bicubic').clamp(0, 255) * a; M.conf[s] = torch.maximum(M.conf[s], a[0]); return base, new, out

def bent(depth, true, hole):
    """How far a painted view departs from the real room: typical error of its measured depth."""
    d = np.log(cv2.resize(depth, hole.shape[::-1], interpolation=cv2.INTER_AREA).clip(1e-4)) - np.log(true.clip(.05)); d = d - np.median(d); return float(np.abs(d)[hole > 0].clip(0, .6).mean())

def hints(M):
    """What the size of the place already says: nobody lives in a hall of 90 square metres or under a suspended ceiling, and a small low room is no palace."""
    C = M.c.cpu().numpy() if torch.is_tensor(M.c) else np.asarray(M.c); area = abs(.5 * np.sum(C[:, 0] * np.roll(C[:, 1], -1) - np.roll(C[:, 0], -1) * C[:, 1])); tall = float(M.dim[0][1]); return dict(spot_home=-.12 * (area > 60) - .12 * (tall > 3.6) - .2 * getattr(M, 'panels', False), spot_modern=.05 * getattr(M, 'panels', False), spot_hall=-.12 * (tall < 3) - .2 * getattr(M, 'panels', False), spot_rustic=-.1 * getattr(M, 'panels', False) - .06 * (tall > 4.5 and area > 80), spot_works=-.12 * (tall < 4.8) - .12 * (area < 50) - .2 * getattr(M, 'panels', False))

STYLES = ('spot_modern', 'spot_hall', 'spot_rustic', 'spot_works', 'spot_home')
def paint_all(M, ask, say, eye=None, depth=None, size=(1024, 768), most=14, enough=.98, style=None, tries=2, shown=None):
    """ask(base, mask, size, seed, kind) paints the masked part of a sketch; eye(picture, hole) tells how well it belongs to the film; depth(picture) measures it.
    First what surrounds the film picture, then floor and ceiling, then the rest."""
    done, kind = [], [style]
    def view(O, yaw, pit, seed, tries=tries):
        K, R = lens(*size, 88), look(yaw, pit); img, cf, who, t = M.view(K, R, O, size, tex=sketch(M)); true = t.cpu().numpy(); hole = (cf < WEAK).cpu().numpy().astype(np.uint8); hole = cv2.dilate(cv2.morphologyEx(hole, cv2.MORPH_CLOSE, np.ones((7, 7))), np.ones((19, 19))); base = img.clamp(0, 255).byte().cpu().numpy(); del img, cf, who, t; M.park(); go = lambda k, q, z: np.asarray(ask(Image.fromarray(base).resize(z, Image.LANCZOS), Image.fromarray(hole * 255).resize(z), z, q, k)); note = ''
        best = None
        for q in range(tries):
            new = go(kind[0], seed + 50 * q, size); e = bent(depth(new), true, hole) if depth else 0
            if best is None or e < best[0]: best = (e, new)
            note += f' {e:.2f}'
            if e < .11: break
        M.park(DEV)
        if best[0] > .22 and seed > 4: return note + ' (eldobva)'          # it painted another room: better no picture than a wrong one
        g = grade(best[1], base, hole); M.park(); big = sharp_(g); M.park(DEV); f = big.shape[1] / g.shape[1]; K2 = K.copy(); K2[:2] *= f; K2[0, 2] += (f - 1) / 2; K2[1, 2] += (f - 1) / 2; w2 = cv2.resize(soft_edge(hole), big.shape[1::-1], interpolation=cv2.INTER_LINEAR); M.lay(big, K2, R, O, weight=w2, over=True); done.append((base, best[1], g)); return note
    spots = places(M); eye_y = M.h - 1.6; yaw = min((y for y, _ in turns_of(M)), key=lambda y: abs((y + 180) % 360 - 180)); back = [spots[np.linalg.norm(spots - [0, z], axis=1).argmin()] for z in (-1.2, M.c[:, 1].min() + 1.)]
    if kind[0] is None and getattr(M, 'panels', False): kind[0] = 'spot_modern'; say('  stílus: modern (álmennyezet)')
    if kind[0] is None:                                        # what kind of place is it? Paint it small in every style and keep the one that belongs best to the film
        z = tuple(int(x * .625) // 32 * 32 for x in size); K = lens(*z, 88); O = np.array([back[0][0], eye_y, back[0][1]]); img, cf, *_ = M.view(K, look(yaw), O, z, tex=sketch(M)); hole = cv2.dilate((cf < WEAK).cpu().numpy().astype(np.uint8), np.ones((11, 11))); base = Image.fromarray(img.clamp(0, 255).byte().cpu().numpy()); del img, cf; M.park(); lead = hints(M); [lead.update({k: max(lead.get(k, 0), -.06) + .25 * v}) for k, v in (shown or {}).items() if v >= .75]; tried = {k: np.asarray(ask(base, Image.fromarray(hole * 255), z, 3, k)) for k in STYLES if lead.get(k, 0) > -.12}; like = {k: eye(v, hole) for k, v in tried.items()}; M.park(DEV);      # styles the size of the room speaks against are not even tried
        kind[0] = max(like, key=lambda k: like[k] + lead.get(k, 0)); say('  stílus: ' + ', '.join(f'{k[5:]} {v:.3f}' for k, v in like.items()))
    for s, k in ((M.W, 'flat_ground' if kind[0] == 'spot_outside' else 'flat_floor'), (M.W + 1, 'flat_sky' if kind[0] == 'spot_outside' else 'flat_ceiling_hall' if kind[0] == 'spot_hall' else 'flat_ceiling')):
        if s == M.W and kind[0] == 'spot_hall' and getattr(M, 'polished', False) and float((M.conf[s] > WEAK).float().mean()) < .3: import ground; say(f'  padló: {ground.slabs(M, ask) * 100:.0f} cm-es kőlapok'); continue
        d = scan(M, s, ask, k, 5)
        if d: f = min(1024 / d[0].shape[1], 768 / d[0].shape[0]); q = [cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for x in d]; done.append([np.pad(x, ((0, 768 - x.shape[0]), (0, 1024 - x.shape[1]), (0, 0))) for x in q]); say('  ' + k)
    flat = {'spot_hall': 'flat_wall_hall', 'spot_modern': 'flat_wall_modern', 'spot_rustic': 'flat_wall_rustic', 'spot_works': 'flat_wall_works', 'spot_home': 'flat_wall_home'}.get(kind[0])
    if flat:                                                   # indoors every wall is painted unrolled and straight on; views only close what is left (columns)
        from walls import paint_walls; q, _ = paint_walls(M, ask, flat, say, grade, sharp_, soft_edge); done += [[np.pad(cv2.resize(x, (1024, round(x.shape[0] * 1024 / x.shape[1])), interpolation=cv2.INTER_AREA), ((0, 768 - round(x.shape[0] * 1024 / x.shape[1])), (0, 0), (0, 0))) for x in d] for d in q]; back = []
    for n, p in enumerate(back): say(f'  nézet {n + 1}, a film körül, eltérés' + view(np.array([p[0], eye_y, p[1]]), yaw, 0, 3 + n))      # the film picture stays in the middle while the camera steps back
    plan = Plan(M); pick = spots[np.linspace(0, len(spots) - 1, min(len(spots), 60)).astype(int)]; whole = float(plan.A.sum())
    for n in range(most):
        left = float((plan.open() * plan.A).sum()) / whole; v = choose(plan, pick, size) if left > 1 - enough else None
        if v is None: break
        O, yaw, pit, know = v; e = view(O, yaw, pit, 7 + n); plan.used = getattr(plan, 'used', []) + [(O, yaw, pit)]; say(f'  nézet {n + 3}: hely {O.round(1).tolist()}, irány {yaw:.0f}/{pit}, ismert {know:.0%}, eddig nyitott {left:.0%}, eltérés{e}')
    last(M); return done
