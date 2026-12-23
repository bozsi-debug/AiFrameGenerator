"""Boxy furniture (desks, counters, cabinets, plinths) as one to three upright blocks. The blocks are searched so that their outline AND their measured distance agree with the film; they stand flat on the floor and never inside a person."""
import cv2, numpy as np, torch
from draw import draw, T, DEV
from figbox import CUBE, block
BESIDE = 180                                                   # number of a thing: 50 + its place in the list; of what stands beside person i: BESIDE + i
SIZE = 6                                                       # numbers per block: middle x, middle z, turn, width, depth, height

def corners(P, height):
    """(n, 6) blocks -> (n, 8, 3) corners in level metres, y down."""
    P = np.asarray(P, float); c, s = np.cos(P[:, 2]), np.sin(P[:, 2]); out = []
    for a in (-.5, .5):
        for b in (-.5, .5):
            for top in (0, 1): out.append(np.stack([P[:, 0] + c * a * P[:, 3] - s * b * P[:, 4], height - top * P[:, 5], P[:, 1] + s * a * P[:, 3] + c * b * P[:, 4]], 1))
    return np.stack(out, 1)

def clear(P, people, room=.2):
    """How deep each block reaches into the place a person needs (metres)."""
    out = np.zeros(len(P))
    for x, z in people:
        c, s = np.cos(P[:, 2]), np.sin(P[:, 2]); dx, dz = x - P[:, 0], z - P[:, 1]; u, v = np.abs(dx * c + dz * s) - P[:, 3] / 2, np.abs(-dx * s + dz * c) - P[:, 4] / 2; d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0); out += np.maximum(0, room - d)
    return out

def cloud(c, room, measured, units):
    """Measured points of the thing and the way its surface faces (level metres), from the depth of the whole film picture."""
    lv = measured['level']; Kc = c['view'].lens(room['K']); m = c['mask'] & c['known']; h, w = m.shape; yy, xx = np.mgrid[:h, :w]; dist = c['view'].get(units.astype(np.float32), how=cv2.INTER_LINEAR) * measured['scale']; dist = dist * (c['wanted'] / float(np.median(dist[m]) * np.median(np.linalg.norm((np.stack([(xx[m] - Kc[0, 2]) / Kc[0, 0], (yy[m] - Kc[1, 2]) / Kc[1, 1], np.ones(m.sum())], 1) @ lv.T)[:, [0, 2]], axis=1)))) if c['i'] >= BESIDE else dist; ray = np.stack([(xx - Kc[0, 2]) / Kc[0, 0], (yy - Kc[1, 2]) / Kc[1, 1], np.ones((h, w))], -1); r = max(4, int(.012 * max(h, w))); smooth = cv2.bilateralFilter(dist.astype(np.float32), 9, .03 * float(np.median(dist[m])), 5); X = (ray * smooth[..., None]) @ lv.T; a, b = np.roll(X, -r, 1) - np.roll(X, r, 1), np.roll(X, -r, 0) - np.roll(X, r, 0); N = np.cross(b, a); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9; N *= np.where((N * X).sum(-1, keepdims=True) > 0, -1, 1); z = np.stack([np.roll(dist, s, ax) for s, ax in ((r, 0), (-r, 0), (r, 1), (-r, 1))]); flat = (z.max(0) / np.maximum(z.min(0), 1e-3)) < 1.12; core = cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1,) * 2), borderValue=0) > 0; return dist, ray, X, N, core & flat

def boxy(c, room, measured, units):
    """Share of the seen surface that faces up or one of two upright directions at right angles, and the direction of the front."""
    dist, ray, X, N, ok = cloud(c, room, measured, units); n = N[ok]
    if len(n) < 200: return 0., None
    up = n[:, 1] < -.85; side = np.abs(n[:, 1]) < .4; a = np.arctan2(n[side, 0], n[side, 2]); h, e = np.histogram(np.mod(a, np.pi / 2), 90, (0, np.pi / 2)); h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(7), 'valid'); t = (np.argmax(h) + .5) * np.pi / 180; d = np.abs(((a - t + np.pi / 4) % (np.pi / 2)) - np.pi / 4) < np.radians(14); cand = [np.array([np.sin(t + k * np.pi / 2), 0, np.cos(t + k * np.pi / 2)]) for k in range(4)]; return float((up.sum() + d.sum()) / len(n)), min(cand, key=lambda q: q[2])

class Judge:
    """Draws many candidates at once and compares them with the film's outline and the measured distances."""
    def __init__(self, mask, valid, dist, Kc, lv, height, people, res=170):
        h, w = mask.shape; self.k = k = res / max(h, w); self.R = (int(np.ceil(h * k)), int(np.ceil(w * k))); small = lambda m: cv2.resize(m.astype(np.float32), self.R[::-1], interpolation=cv2.INTER_AREA) > .5; self.m, self.ok = T(small(mask)) > 0, T(small(valid)) > 0; self.d = T(cv2.resize(cv2.medianBlur(dist.astype(np.float32), 5), self.R[::-1], interpolation=cv2.INTER_NEAREST)); self.K, self.lv, self.height, self.people = Kc, lv, height, people; self.f = T(CUBE, torch.int64)
    def __call__(self, P):
        """P: (n, J, 6). Returns score, outline agreement and distance agreement."""
        n, J = P.shape[:2]; side = int(np.ceil(n ** .5)); k, R, K = self.k, self.R, self.K; C = corners(P.reshape(-1, SIZE), self.height) @ self.lv; z = np.maximum(C[..., 2], .05); t = np.repeat(np.arange(n), J); ox, oy = (t % side) * R[1], (t // side) * R[0]
        Q = np.stack([(C[..., 0] / z * K[0, 0] + K[0, 2]) * k + ox[:, None], (C[..., 1] / z * K[1, 1] + K[1, 2]) * k + oy[:, None], -1 / z], -1).reshape(-1, 3).astype(np.float32); F = (self.f[None] + torch.arange(n * J, device=DEV)[:, None, None] * 8).reshape(-1, 3); bx = T(np.repeat(np.stack([ox, oy, ox + R[1] - 1, oy + R[0] - 1], 1), 12, 0))
        near, who, _ = draw(Q, F, (side * R[0], side * R[1]), box=bx); cut = lambda a: a.view(side, R[0], side, R[1]).transpose(1, 2).reshape(side * side, *R)[:n]; m = cut(who >= 0) & self.ok; far = -1 / cut(near).clamp(max=-1e-3); e = torch.log(far / self.d.clamp(min=.05)); q = .5 * torch.exp(-(e / .025) ** 2) + .5 * torch.exp(-(e / .1) ** 2); b = self.m & self.ok; both = m & b; un = (m | b).sum((1, 2)).clamp(min=1).float(); iou = (both.sum((1, 2)) / un).cpu().numpy(); like = ((both * q).sum((1, 2)) / un).cpu().numpy()
        flat = P.reshape(-1, SIZE); inside = clear(flat, self.people).reshape(n, J).sum(1); size = (np.abs(np.log(np.maximum(flat[:, 4], .02) / .5)).reshape(n, J) + .5 * np.abs(np.log(np.maximum(flat[:, 3], .02) / .8)).reshape(n, J)).mean(1); turn = np.abs(((P[..., 2] - P[:, :1, 2] + np.pi / 4) % (np.pi / 2)) - np.pi / 4).mean(1)
        return .5 * iou + .5 * like - 1.5 * inside - .008 * size - .08 * turn, iou, like
    def at(self, P):
        """What a set of blocks explains: outline and distance picture at the working size."""
        z = np.maximum((C := corners(P, self.height) @ self.lv)[..., 2], .05); Q = np.stack([(C[..., 0] / z * self.K[0, 0] + self.K[0, 2]) * self.k, (C[..., 1] / z * self.K[1, 1] + self.K[1, 2]) * self.k, -1 / z], -1).reshape(-1, 3).astype(np.float32); near, who, _ = draw(Q, np.concatenate([CUBE + 8 * i for i in range(len(P))]), self.R); return (who >= 0).cpu().numpy(), (-1 / near.clamp(max=-1e-3)).cpu().numpy()

def search(judge, start, spread, rounds=22, many=361, seed=0):
    rng = np.random.default_rng(seed); keep = [np.array(start, float)]; best = (-9, keep[0], 0, 0)
    for r in range(rounds):
        base = np.array([keep[i % len(keep)] for i in range(many)]); step = rng.standard_normal(base.shape) * spread * (.84 ** r); step *= rng.random(base.shape) < (1 if r < 4 else .5); P = base + step; P[:len(keep)] = keep; P[..., 3:5] = np.clip(P[..., 3:5], .1, 6); P[..., 5] = np.clip(P[..., 5], .1, 3); s, i, l = judge(P); o = np.argsort(-s); keep = [P[j] for j in o[:24]]
        if s[o[0]] > best[0]: best = (float(s[o[0]]), P[o[0]].copy(), float(i[o[0]]), float(l[o[0]]))
    return best

def guess(P, w, phi, height):
    """A first block around a cloud of measured points."""
    e1, e2 = np.array([np.cos(phi), 0, np.sin(phi)]), np.array([-np.sin(phi), 0, np.cos(phi)]); u, s, y = P @ e1, P @ e2, P[:, 1]; a, b = np.percentile(u, [4, 96]); c, d = np.percentile(s, [4, 90]); d = max(d, c + .15); m = e1 * (a + b) / 2 + e2 * (c + d) / 2; return np.array([m[0], m[2], phi, max(b - a, .1), d - c, height - np.percentile(y, 6)])

def straight(judge, best, say, near=.07):
    """Blocks of one piece of furniture get one common direction, and sides that almost lie in one plane come into one plane."""
    B = best[1].copy()
    if len(B) < 2: return B
    size = B[:, 3] + B[:, 4]; turn = lambda a: (a + np.pi / 4) % (np.pi / 2) - np.pi / 4; phi = B[0, 2] + float(np.average(turn(B[:, 2] - B[0, 2]), weights=size)); A = B.copy()
    for b in A:
        if abs(((b[2] - phi + np.pi / 2) % np.pi) - np.pi / 2) > np.pi / 4: b[3], b[4] = b[4], b[3]
        b[2] = phi
    A = search(judge, A, np.array([.08, .08, 0, .08, .08, .04]), rounds=12, seed=9)[1]; c, s = np.cos(phi), np.sin(phi); u, v = A[:, 0] * c + A[:, 1] * s, -A[:, 0] * s + A[:, 1] * c; E = np.stack([u - A[:, 3] / 2, u + A[:, 3] / 2, v - A[:, 4] / 2, v + A[:, 4] / 2], 1)
    for k in range(4):
        o = np.argsort(E[:, k]); g = [[o[0]]]
        for j in o[1:]: (g[-1].append(j) if E[j, k] - E[g[-1][0], k] < near else g.append([j]))
        for q in g: E[q, k] = np.average(E[q, k], weights=size[q])
    A[:, 3], A[:, 4] = E[:, 1] - E[:, 0], E[:, 3] - E[:, 2]; u, v = (E[:, 0] + E[:, 1]) / 2, (E[:, 2] + E[:, 3]) / 2; A[:, 0], A[:, 1] = u * c - v * s, u * s + v * c; t, i, l = judge(A[None]); say(f'   egy irányba állítva: jóság {t[0]:.3f}, körvonal {i[0]:.1%}, távolság {l[0]:.1%}'); return A if t[0] > best[0] - .04 and (A[:, 3:5] > .05).all() else B

def fitted(c, room, measured, depth_units, people=(), say=print, most=3):
    """Returns (points in level metres y down, faces, report, blocks) or None when the thing is not boxy."""
    lv, height, K = measured['level'], measured['height'], room['K']; V = c['view']; Kc = V.lens(K); share, front = boxy(c, room, measured, depth_units)
    if front is None or share < .45: return None
    m = c['mask'] & c['known']; valid = c['known'] & ~(c['front'] & ~c['full']); h, w = m.shape; yy, xx = np.mgrid[:h, :w];
    dist, ray, S, N, ok = cloud(c, room, measured, depth_units); core = cv2.erode(m.astype(np.uint8), np.ones((7, 7))) > 0; X = (ray * dist[..., None])[core] @ lv.T; judge = Judge(m, valid, dist, Kc, lv, height, people); phi = float(np.arctan2(front[0], -front[2])); sp = np.array([.25, .25, np.radians(7), .3, .3, .08]); starts = [[guess(X, None, phi, height)]]
    e1, e2 = np.array([np.cos(phi), 0, np.sin(phi)]), np.array([-np.sin(phi), 0, np.cos(phi)]); walls = []; Q, n_ = S[ok], N[ok]                      # every upright side the film shows may be a wall of its own: a desk is often an L of two thin walls
    for d, along, thick in ((-e2, e1, e2), (e1, e2, -e1), (-e1, e2, e1)):
        q = Q[(n_ @ d) > .75]
        if len(q) < .06 * len(Q): continue
        lo, hi = np.percentile(q @ along, [4, 96]); at = float(np.median(q @ thick)); t = .2; mid = along * (lo + hi) / 2 + thick * (at + t / 2); size = (hi - lo, t) if along is e1 else (t, hi - lo); walls.append(np.array([mid[0], mid[2], phi, *np.maximum(size, .1), height - np.percentile(q[:, 1], 5)]))
    if len(walls) > 1: starts.append(walls[:2])
    best = max((search(judge, np.array(st), sp * (1 if len(st) == 1 else .5), seed=s, rounds=16) for s, st in enumerate(starts * (2 if len(starts) == 1 else 1))), key=lambda b: b[0] - .012 * len(b[1])); say(f'   {len(best[1])} tömb: jóság {best[0]:.3f}, körvonal {best[2]:.1%}, távolság {best[3]:.1%}')
    while len(best[1]) < most:                               # another block where the present ones do not explain outline or distance
        got, z = judge.at(best[1]); dd = judge.d.cpu().numpy(); mm = judge.m.cpu().numpy() & judge.ok.cpu().numpy(); bad = mm & (~got | (np.abs(np.log(np.maximum(z, .05) / np.maximum(dd, .05))) > .06)); bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        if bad.sum() < .04 * mm.sum(): break
        n, lab, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8)); tries = []
        for j in (1 + np.argsort(-st[1:, 4]))[:2]:
            q = cv2.resize((lab == j).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; q &= m
            if q.sum() < 200: continue
            tries.append(search(judge, np.vstack([best[1], guess((ray * dist[..., None])[q] @ lv.T, None, best[1][0, 2], height)]), sp * .7, seed=j))
        new = max(tries, key=lambda b: b[0], default=None)
        if new is None or new[0] < best[0] + .012: break
        best = new; say(f'   {len(best[1])} tömb: jóság {best[0]:.3f}, körvonal {best[2]:.1%}, távolság {best[3]:.1%}')
    B = straight(judge, best, say); say('   ' + '; '.join(f'{b[3]:.2f} x {b[4]:.2f} x {b[5]:.2f} m, közepe {b[0]:.2f}, {b[1]:.2f}, fordulás {np.degrees(b[2]):.0f}°' for b in B)); v, f = mesh(B, height); return v, f, dict(boxy=share, pieces=len(B), outline=best[2], distance_ok=best[3]), B

def mesh(B, height, cell=.035):
    """The blocks as one surface of small faces. Faces that lie wholly inside another block are left out."""
    from pose import outward; V, F = [], []; o = 0
    for i, b in enumerate(B):
        c, s = np.cos(b[2]), np.sin(b[2]); M = np.stack([[c, 0, s], [0, 1., 0], [-s, 0, c]], 1); v, f, side = block(np.array([-b[3] / 2, height - b[5], -b[4] / 2]), np.array([b[3] / 2, height, b[4] / 2]), steps=int(np.clip(max(b[3:6]) / cell, 12, 64))); v = v @ M.T + [b[0], 0, b[1]]; mid = v[f].mean(1); hide = np.zeros(len(f), bool)
        for j, q in enumerate(B):
            if j == i: continue
            d = mid - [q[0], 0, q[1]]; cu, cs = np.cos(q[2]), np.sin(q[2]); hide |= (np.abs(d[:, 0] * cu + d[:, 2] * cs) < q[3] / 2 - .004) & (np.abs(-d[:, 0] * cs + d[:, 2] * cu) < q[4] / 2 - .004) & (mid[:, 1] > height - q[5] + .004)
        f = f[~hide & ~(side[f[:, 0]] == 3)]; V.append(v); F.append(f + o); o += len(v)
    v, f = np.vstack(V), np.vstack(F); u, i = np.unique(f, return_inverse=True); v, f = v[u], i.reshape(-1, 3); return v, outside(v, f, B)

def outside(v, f, B):
    """Turns every face outward (world axes: y up, z towards the viewer)."""
    W = v * [1, -1, -1]; a, b, c = W[f[:, 0]], W[f[:, 1]], W[f[:, 2]]; n = np.cross(b - a, c - a); mid = v[f].mean(1); best = np.full(len(f), np.inf); out = np.zeros_like(n)
    for q in B:                                              # the block whose surface the face lies on tells what outside means
        cu, cs = np.cos(q[2]), np.sin(q[2]); d = mid - [q[0], 0, q[1]]; x, z = d[:, 0] * cu + d[:, 2] * cs, -d[:, 0] * cs + d[:, 2] * cu
        for gap, axis in ((np.abs(np.abs(x) - q[3] / 2), np.stack([np.sign(x) * cu, 0 * x, np.sign(x) * cs], 1)), (np.abs(np.abs(z) - q[4] / 2), np.stack([-np.sign(z) * cs, 0 * x, np.sign(z) * cu], 1)), (np.abs(mid[:, 1] - (mid[:, 1] * 0 + v[:, 1].max() - q[5])), np.tile([0, -1., 0], (len(f), 1)))):
            on = (np.abs(x) < q[3] / 2 + 1e-3) & (np.abs(z) < q[4] / 2 + 1e-3) & (gap < best) & (np.abs((axis * [1, -1, -1] * n).sum(1)) > .9 * np.linalg.norm(n, axis=1)); best[on] = gap[on]; out[on] = (axis * [1, -1, -1])[on]
    turn = (n * out).sum(1) < 0; f = f.copy(); f[turn] = f[turn][:, ::-1]; return f.astype(np.int32)

if __name__ == '__main__':
    import pickle, sys, time, measure, turns; from figcut import square_lens
    sys.stdout.reconfigure(encoding='utf-8'); n = sys.argv[1]; d = pickle.load(open(f'out/fig_stage_{n}.pkl', 'rb')); room = square_lens(pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']); m = measure.solve(room, measure.CHILDREN.get(n, ())); who = []
    for p in m['people']:
        q = m['level'] @ p['head']; who.append(q[[0, 2]] / np.hypot(q[0], q[2]) * p['D'])
    print('people', [w.round(2).tolist() for w in who])
    with turns.card(quick=True):
        for c in d['shapes']:
            if c['kind'] != 'thing': continue
            t = time.time(); print(c['i'], 'boxy', boxy(c, room, m, room['depth_things'])); r = fitted(c, room, m, room['depth_things'] if c['i'] < BESIDE else room['depth_people'], who)
            if r is None: continue
            v, f, info, B = r; X = v @ m['level']; K = room['K']; P = np.stack([X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2], X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2], X[:, 2]], 1).astype(np.float32); z, who_, _ = draw(P, f, room['full'].shape[:2]); W = v * [1, -1, -1]; nn = np.cross(W[f[:, 1]] - W[f[:, 0]], W[f[:, 2]] - W[f[:, 0]]); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; w_ = who_.cpu().numpy(); im = room['full'].copy(); k = w_ >= 0; im[k] = im[k] * .45 + (nn[w_[k]] * 60 + 80) ; im = (255 * (im / 255.) ** .6).astype(np.uint8); cv2.imwrite(f"sheets/block_{n}_{c['i']}.png", im[..., ::-1]); print(info, round(time.time() - t, 1), 's')
