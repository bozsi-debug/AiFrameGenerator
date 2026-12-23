"""Takes the all-round picture apart: the ground as a smooth surface, houses as flat walls and roofs, trees and bushes as round shapes, poles and fences, and everything far away as one picture. Works on a map with equal steps of direction."""
import cv2, numpy as np, torch
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve
from ball import UP, DOWN, Ball
from surfaces import look, lens
import kinds
G = {n: i for i, n in enumerate(kinds.ORDER)}
BARE = 15.                              # metres: from here on a wood without leaves is a picture
FAR = 70.                               # metres: what is further away is part of the far picture

def soft(x, s):
    """Gaussian blur; wide ones are done on a smaller picture, which looks the same and costs next to nothing."""
    f = int(s / 4)
    if f < 2: return cv2.GaussianBlur(x, (0, 0), s)
    h, w = x.shape[:2]; f = min(f, max(1, min(h, w) // 8)); q = cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(q, (0, 0), s / f), (w, h), interpolation=cv2.INTER_LINEAR)

class Map:
    """Shares of the groups and distances (metres along the ray) for every direction, W columns all around."""
    def __init__(self, W=2048):
        self.W, self.H = W, round(W * (UP + DOWN) / 360); el = np.radians(UP - (np.arange(self.H) + .5) / self.H * (UP + DOWN)); az = ((np.arange(W) + .5) / W * 2 - 1) * np.pi; self.az, self.el = az, el; self.D = np.stack([np.sin(az)[None] * np.cos(el)[:, None], np.repeat(-np.sin(el)[:, None], W, 1), np.cos(az)[None] * np.cos(el)[:, None]], -1).astype(np.float32); self.share = np.zeros((len(kinds.ORDER), self.H, W), np.float32); self.soil = np.zeros((4, self.H, W), np.float32); self.log = np.zeros((self.H, W), np.float32); self.sure = np.zeros((self.H, W), np.float32); self.logw = np.zeros((self.H, W), np.float32)
    def onto(self, K, R, size):
        """Places in a camera's picture (R: camera to level) for every direction; mask of those inside."""
        c = self.D @ np.asarray(R, np.float32); z = np.maximum(c[..., 2], 1e-4); u = c[..., 0] / z * K[0, 0] + K[0, 2]; v = c[..., 1] / z * K[1, 1] + K[1, 2]; W, H = size; return u.astype(np.float32), v.astype(np.float32), (c[..., 2] > .05) & (u > 0) & (v > 0) & (u < W - 1) & (v < H - 1), z

def add(M, share, depth, K, R, size, power=1., floor=None, first=False, only=None, soil=None, quiet=False):
    """Adds what one picture shows. share: (9, h, w); depth: along the view axis, any unit; both cover the whole picture of `size`. quiet: it speaks only where nothing better is known (a look at the sky sees no more of a house than a strip of its roof and guesses how far it is). The unit is found from what is already known and from the ground (floor: height below the camera)."""
    W, H = size; u, v, m, z = M.onto(K, R, size); edge = np.minimum(np.minimum(u, W - 1 - u), np.minimum(v, H - 1 - v)) / (.12 * H); w = np.where(m, np.clip(edge, .02, 1) ** 2, 0).astype(np.float32) * power; w = w if only is None else w * only; w = w * np.clip(1 - M.sure / .5, 0, 1) if quiet else w
    at = lambda x: cv2.remap(x.astype(np.float32), (u + .5) * x.shape[1] / W - .5, (v + .5) * x.shape[0] / H - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    S = np.stack([at(x) for x in share]); t = np.log(np.maximum(at(depth), 1e-6) / z); g = S.argmax(0); k = []
    if M.sure.max() > 0: q = m & (M.sure > .3) & (M.group() == g) & (g != G['sky']); k += [(np.median((M.dist_log() - t)[q]), q.sum() * 2.)] if q.sum() > 400 else []
    if floor is not None:
        q = m & (g == G['ground']) & (M.el[:, None] < -np.radians(2.5)); k += [(np.median(np.log(floor / np.maximum(M.D[..., 1], 1e-3))[q] - t[q]), q.sum())] if q.sum() > 400 else []
    s = 0. if first or not k else float(np.average([x[0] for x in k], weights=[x[1] for x in k])); t = (join(M, t + s, g, m, 500., 2.) if quiet else join(M, t + s, g, m)) - s
    M.share += S * w; M.sure += w; M.log += (t + s) * w; M.logw += w; M.soil += 0 if soil is None else np.stack([at(x) for x in soil]) * w; return s, k

def join(M, t, g, m, reach=130., most=.4):      # a look at the sky measures only the relief of what it sees: how far it is comes from below
    """New distances run on from the known ones without a step: the difference along the common border fades out into the new part."""
    known = m & (M.sure > .02) & (M.logw > 0) & (g != G['sky']) & (M.group() != G['sky'])
    if known.sum() < 300: return t
    d = np.where(known, M.dist_log() - t, 0); ok = known & (np.abs(d) < most); f = 4; pad = 64; lo = lambda x: cv2.resize(np.concatenate([x[:, -pad:], x, x[:, :pad]], 1).astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA); w, v = lo(ok), lo(d * ok); out, left = np.zeros_like(v), np.ones_like(w)
    for s in (.8, 2, 5, 12, 30): a = cv2.GaussianBlur(w, (0, 0), s); b = cv2.GaussianBlur(v, (0, 0), s) / np.maximum(a, 1e-4); q = np.clip(a * 5, 0, 1) * left; out += b * q; left -= q
    out = cv2.resize(out, (M.W + 2 * pad, M.H), interpolation=cv2.INTER_LINEAR)[:, pad:-pad]; away = ndi.distance_transform_edt(np.concatenate([~ok[:, -400:], ~ok, ~ok[:, :400]], 1))[:, 400:-400]; return t + out * np.exp(-(away / reach) ** 2)

def group(M): return M.share.argmax(0)
def dist_log(M): return M.log / np.maximum(M.logw, 1e-6)
Map.group, Map.dist_log = group, dist_log

def terrain(M, g, t, h, reach=64., cell=2.):
    """Height of the ground (y down) on a grid of `cell` metres, `reach` metres around: smooth, through the measured ground, level where nothing is seen."""
    n = int(2 * reach / cell) + 1; P = M.D * np.exp(t)[..., None]; q = (g == G['ground']) & (np.hypot(P[..., 0], P[..., 2]) < reach * .98) & (M.el[:, None] < -np.radians(.8)) & (M.sure > .05); q &= ndi.binary_erosion(q, iterations=2, border_value=1); p = P[q]; area = (np.linalg.norm(p, axis=1) ** 2 * np.cos(np.repeat(M.el[:, None], M.W, 1)[q]))
    x, z = (p[:, 0] + reach) / cell, (p[:, 2] + reach) / cell; i, j = np.floor(z).astype(int).clip(0, n - 2), np.floor(x).astype(int).clip(0, n - 2); a, b = z - i, x - j; cells = i * n + j; cnt = np.bincount(cells, minlength=n * n); y = np.array(np.bincount(cells, p[:, 1], n * n) / np.maximum(cnt, 1)); have = cnt >= 3; med = {}
    o = np.argsort(cells); c, yy = cells[o], p[:, 1][o]; e = np.searchsorted(c, np.arange(n * n + 1)); y = np.array([np.median(yy[e[k]:e[k + 1]]) if have[k] else 0. for k in range(n * n)]); r = np.hypot(*(np.stack(np.divmod(np.arange(n * n), n)) + .5 - reach / cell)) * cell; w = np.where(have, np.minimum(cnt, 40) / 40. / (1 + (r / 25) ** 2), 0)
    I = np.arange(n * n).reshape(n, n); rows, cols, vals = [], [], []; k = 0
    for A in (I, I.T):                                       # bending costs
        q0, q1, q2 = A[:, :-2].ravel(), A[:, 1:-1].ravel(), A[:, 2:].ravel(); R_ = np.arange(len(q0)) + k; rows += [R_, R_, R_]; cols += [q0, q1, q2]; vals += [np.ones(len(q0)), -2 * np.ones(len(q0)), np.ones(len(q0))]; k += len(q0)
    B = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(k, n * n)); BB = B.T @ B * 6.; flat = .0015 + .02 * (r > reach * .8); w0 = w.copy()
    near = np.exp(-(r / 1.8) ** 2) * 4.                      # the film camera stands `h` above the ground
    for _ in range(8):
        s = spsolve((BB + sparse.diags(w + flat + near)).tocsc(), w * y + (flat + near) * h); e_ = np.abs(s - y); w = w0 / (1 + (e_ / .25) ** 2)
    return s.reshape(n, n), dict(reach=reach, cell=cell, seen=(have.reshape(n, n)), off=float(np.average(np.abs(s - y)[have], weights=w0[have])) if have.any() else 0.)

def ground_at(g, info, x, z):
    n = g.shape[0]; return ndi.map_coordinates(g, [(np.asarray(z) + info['reach']) / info['cell'], (np.asarray(x) + info['reach']) / info['cell']], order=1, mode='nearest')

def meet(g, info, D, far=400.):
    """How far along each direction the ground is (inf where it is never met)."""
    s = D.shape[:-1]; D = D.reshape(-1, 3); t = np.full(len(D), np.inf); lo = np.zeros(len(D)); T_ = np.concatenate([np.arange(.4, 20, .4), np.geomspace(20, far, 60)]); open_ = np.ones(len(D), bool); flat = np.hypot(D[:, 0], D[:, 2]) + 1e-9
    for a in T_:
        k = np.where(open_)[0]
        if not len(k): break
        p = D[k] * (a / flat[k])[:, None]; hit = p[:, 1] >= ground_at(g, info, p[:, 0], p[:, 2]); j = k[hit]
        if len(j):
            l, h_ = lo[j].copy(), np.full(len(j), a)
            for _ in range(12): m = (l + h_) / 2; p = D[j] * (m / flat[j])[:, None]; u = p[:, 1] >= ground_at(g, info, p[:, 0], p[:, 2]); h_ = np.where(u, m, h_); l = np.where(u, l, m)
            t[j] = h_ / flat[j]; open_[j] = False
        lo[k[~hit]] = a
    return t.reshape(s)

def storeys(lab, kind, flat, much=.5, step=.45, least=600):
    """Branches above the head and the trees across the street often touch in the picture: one piece of plants that reaches over very different distances is cut where the fewest leaves are. flat: log of the level distance."""
    W = lab.shape[1]; n = lab.max(); pad = lambda x: np.concatenate([x[:, -8:], x, x[:, :8]], 1); s = ndi.median_filter(pad(np.where(lab > 0, flat, 0)).astype(np.float32), 5)[:, 8:-8]; boxes = ndi.find_objects(lab); out = lab.copy()
    for i in range(1, n + 1):
        if boxes[i - 1] is None: continue
        b = boxes[i - 1]; m = lab[b] == i
        if kind[b][m][0] != 2 or m.sum() < 2 * least: continue
        v = s[b][m]; lo, hi = np.percentile(v, [3, 97])
        if hi - lo < much: continue
        h, e = np.histogram(v, bins=np.arange(lo - .05, hi + .1, .05)); h = ndi.gaussian_filter1d(h.astype(float), 1.2); k = max(2, int(np.ceil((hi - lo) / step))); cuts = []      # as many cuts as the depth needs, each in the emptiest place near its even share
        for q in range(1, k): c = lo + (hi - lo) * q / k; near = np.where(np.abs(e[1:-1] - c) < .4 * (hi - lo) / k)[0]; cuts.append(float(e[1:-1][near[np.argmin(h[:-1][near] + h[1:][near])]]) if len(near) else c)
        z = np.digitize(s[b], sorted(cuts)); sub = np.zeros(m.shape, np.int32); top = 0
        for q in range(k): l, c = ndi.label(m & (z == q), np.ones((3, 3))); sub[l > 0] = l[l > 0] + top; top += c
        size = np.bincount(sub.ravel(), minlength=top + 1); size[0] = 0; big = size >= least
        if not big.any(): continue
        for _ in range(3):                                   # crumbs join the part around them
            if not (m & ~big[sub]).any(): break
            j = ndi.distance_transform_edt(~(m & big[sub]), return_distances=False, return_indices=True); sub = np.where(m & ~big[sub], sub[tuple(j)], sub)
        u = np.unique(sub[m]); new = np.zeros(top + 1, np.int32); new[u] = np.r_[i, out.max() + 1 + np.arange(len(u) - 1)]; out[b][m] = new[sub[m]]
    return out

def apart(g, t, sure, jump=.075, least=40, flat=None):
    """Numbers of the upright pieces: one kind each, cut where the distance jumps."""
    H, W = g.shape; kind = np.where(np.isin(g, [G['build']]), 1, np.where(g == G['plant'], 2, np.where(np.isin(g, [G['thin']]), 3, np.where(np.isin(g, [G['thing'], G['person']]), 4, 0)))); kind[sure < .02] = 0; I = np.arange(H * W).reshape(H, W); E = []
    for A, B, a, b in ((I, np.roll(I, -1, 1), slice(None), 1), (I[:-1], I[1:], None, 0)):
        k0, k1, t0, t1 = kind.ravel()[A.ravel()], kind.ravel()[B.ravel()], t.ravel()[A.ravel()], t.ravel()[B.ravel()]; ok = (k0 == k1) & (k0 > 0) & (np.abs(t0 - t1) < np.where(k0 == 2, 1.5 * jump, jump)); E.append((A.ravel()[ok], B.ravel()[ok]))
    a, b = (np.concatenate([e[i] for e in E]) for i in (0, 1)); n, lab = csgraph.connected_components(sparse.coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(H * W, H * W)), directed=False); lab = lab.reshape(H, W); size = np.bincount(lab.ravel()); lab = np.where((kind > 0) & (size[lab] >= least), lab + 1, 0)
    # Crumbs along the jumps join the piece of the same kind that is nearest to them, in the picture and in distance.
    todo = (kind > 0) & (lab == 0)
    for _ in range(14):
        if not todo.any(): break
        best = np.full((H, W), 9.); new = np.zeros((H, W), lab.dtype)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            l = np.roll(lab, (dy, dx), (0, 1)); e = np.abs(np.roll(t, (dy, dx), (0, 1)) - t) + .6 * (np.roll(kind, (dy, dx), (0, 1)) != kind); m = todo & (l > 0) & (e < best); best[m] = e[m]; new[m] = l[m]
        lab = np.where(new > 0, new, lab); todo &= new == 0
    u, i = np.unique(lab, return_inverse=True); lab = i.reshape(H, W).astype(np.int32) + (u[0] != 0); return lab if flat is None else storeys(lab, kind, t + flat), kind

def further(M, meet, FAR=FAR, most=2.2):
    """Trees and houses stand where their foot meets the ground. Fills M.away: what is so far away that it stays in the far picture, and M.loose: twigs in the air that belong to nothing."""
    g, t = np.where(M.sure < .02, 255, M.group()), M.dist_log(); lab, kind = apart(g, t, M.sure); base = np.roll(g == G['ground'], -1, 0) | np.roll(g == G['ground'], -2, 0) | np.roll(g == G['ground'], -3, 0); reach = np.minimum(meet, 400.); M.away, M.loose = np.zeros(g.shape, bool), np.zeros(g.shape, bool); up = np.where(g == G['plant'], ndi.label(g == G['plant'], np.ones((3, 3)))[0], 0); n = np.bincount(up.ravel()); foot = np.bincount(up[(M.el[:, None] < np.radians(6)) & (up > 0)], minlength=len(n)) > 0; near_other = np.unique(up[ndi.binary_dilation(np.isin(g, (G['build'], G['thin'], G['ground'])), iterations=3)]); lost = (n < 1500) & ~foot; lost[near_other] = False; lost[0] = False; M.loose = lost[up]
    # What hangs in the sky and does not come down to the horizon was invented by the painter, unless the film itself shows it.
    for solid in (np.isin(g, (G['build'], G['plant'], G['thing'], G['person'])), g == G['thin']):
        l, n_ = ndi.label(solid, np.ones((3, 3))); seam = l[:, 0] * l[:, -1] > 0; pairs = {(max(a, b), min(a, b)) for a, b in zip(l[seam, 0], l[seam, -1]) if a != b}
        for a, b in pairs: l[l == a] = b
        size = np.bincount(l.ravel(), minlength=n_ + 1); down = np.bincount(l[(M.el[:, None] < np.radians(8)) & (l > 0)], minlength=n_ + 1) > 0; seen = np.bincount(l.ravel(), (M.film > .5).ravel(), minlength=n_ + 1) / np.maximum(size, 1); hang = ~down & (seen < .3); hang[0] = False; M.loose |= hang[l]
    for i, s in enumerate(ndi.find_objects(lab), 1):
        if s is None: continue
        q = lab[s] == i; k0 = np.median(kind[s][q])
        if k0 in (1, 2):
            low = q & ~np.vstack([q[1:], np.zeros((1, q.shape[1]), bool)]) & base[s]
            if low.sum() >= max(6, .3 * q.any(0).sum()):
                k = float(np.median(np.log(reach[s][low]) - t[s][low])); k = min(k, most) if k > -.45 else 0.; M.log[s][q] += k * M.logw[s][q]; t[s][q] += k
        if np.median(t[s][q]) > np.log(FAR): M.away[s] |= q
    # The upper half of a tree comes from a look at the sky, which cannot tell how far it is: it stands on the lower half, wherever that is.
    for _ in range(2):
        moved = False
        for i, s in enumerate(ndi.find_objects(lab), 1):
            if s is None: continue
            q = lab[s] == i
            if np.median(kind[s][q]) != 2 or (M.film[s][q] > .5).mean() > .4: continue
            low = q & ~np.vstack([q[1:], np.zeros((1, q.shape[1]), bool)]); y, x = np.where(low); y, x = y + s[0].start, x + s[1].start; y1 = np.minimum(y + 3, M.H - 1); on = (lab[y1, x] > 0) & (lab[y1, x] != i) & (kind[y1, x] == 2)
            if (low & base[s]).sum() >= max(6, .3 * q.any(0).sum()) or on.sum() < max(6, .25 * q.any(0).sum()): continue
            k = float(np.median((t[y1, x] - t[y, x])[on])); a0, a1, b0, b1 = max(0, s[0].start - 3), s[0].stop + 3, max(0, s[1].start - 3), s[1].stop + 3; own = lab[a0:a1, b0:b1] == i; ring = ndi.binary_dilation(own, iterations=2) & ~own; wood = ring & (kind[a0:a1, b0:b1] == 2) & (lab[a0:a1, b0:b1] > 0)
            if wood.sum() > .6 * ring.sum(): continue             # a patch in the middle of a wood is no upper half
            if .06 < abs(k) < 2.2: M.log[s][q] += k * M.logw[s][q]; t[s][q] += k; moved = True; M.away[s] &= ~q; M.away[s] |= q & (np.median(t[s][q]) > np.log(FAR))
        if not moved: break
    # A bare wood at the edge of the film: its twigs are so thin that the film's own part counts as sky, so the painted trunks above it would end in the air. Such a wood stays one picture, together with what the film shows of it.
    for i, s in enumerate(ndi.find_objects(lab), 1):
        if s is None: continue
        q = lab[s] == i
        if np.median(kind[s][q]) != 2 or (M.film[s][q] > .5).mean() > .4 or not np.log(BARE) < np.median(t[s][q]) < np.log(FAR): continue
        low = q & ~np.vstack([q[1:], np.zeros((1, q.shape[1]), bool)]); y, x = np.where(low); y, x = y + s[0].start, x + s[1].start; y1 = np.minimum(y + 4, M.H - 1); film = M.film[y1, x] > .5; airy = film & (g[y1, x] == G['sky'])
        if film.sum() < 12 or airy.sum() < .3 * film.sum(): continue
        M.away[s] |= q; b = tuple(slice(max(0, z.start - 6), z.stop + 6) for z in s); rim = ndi.binary_dilation(np.pad(q, 6)[6 - (s[0].start - b[0].start):, 6 - (s[1].start - b[1].start):][:lab[b].shape[0], :lab[b].shape[1]], iterations=5)
        for j in np.unique(lab[b][rim]):
            if j and j != i: p = lab == j; M.away |= p & (np.median(kind[p]) == 2 and np.median(t[p]) > np.log(BARE))
    for _ in range(4):                                         # a wood is not cut in two: what touches its far part and is not much nearer belongs to it
        more = False; rim = ndi.binary_dilation(M.away, iterations=3)
        for i, s in enumerate(ndi.find_objects(lab), 1):
            if s is None: continue
            q = (lab[s] == i) & ~M.away[s]
            if q.any() and np.median(kind[s][q]) == 2 and np.median(t[s][q]) > np.log(.55 * FAR) and (q & rim[s]).sum() > 4: M.away[s] |= q; more = True
        if not more: break

def normals(P):
    Q = cv2.GaussianBlur(P.astype(np.float32), (0, 0), 1.2); a, b = np.roll(Q, -1, 1) - np.roll(Q, 1, 1), np.gradient(Q, axis=0); n = np.cross(a, b); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; return n * -np.sign((n * P).sum(-1, keepdims=True))

def cut_at(mask):
    """The column where a piece begins; one that goes all around is cut where it is lowest."""
    W = mask.shape[1]; c = np.where(mask.any(0))[0]; gap = np.diff(np.r_[c, c[0] + W]); return (c[int(gap.argmax())] + int(gap.max())) % W if len(c) < W else int(cv2.blur(np.concatenate([mask[:, -8:], mask, mask[:, :8]], 1).sum(0).astype(np.float32)[None], (9, 1))[0, 8:-8].argmin())

def welded(T, t, planes, lab, mask, wide=140):
    """`weld` for a piece anywhere on the map: in one stretch, and where a full ring is cut its two ends are brought together."""
    c = cut_at(mask); T, t, lab, m = (np.roll(x, -c, 1) for x in (T, t, lab, mask)); T = weld(T, t, planes, lab, m); W = m.shape[1]
    for a in ('ring',) if m.any(0).all() else ():
        ok = m[:, 0] & m[:, -1] & (np.abs(t[:, 0] - t[:, -1]) < .08)
        if ok.sum() < 6: break
        e = np.where(ok, T[:, -1] - T[:, 0], 0.); k = cv2.GaussianBlur(ok.astype(np.float32)[:, None], (1, 41), 0)[:, 0]; e = cv2.GaussianBlur(e.astype(np.float32)[:, None], (1, 41), 0)[:, 0] / np.maximum(k, 1e-3); e = np.where(ok, np.where(ok, T[:, -1] - T[:, 0], e), e * np.clip(4 * k, 0, 1)); f = .5 * (1 - np.arange(wide) / wide) ** 2; T[:, :wide] += np.where(m[:, :wide], e[:, None] * f[None], 0); T[:, W - wide:] -= np.where(m[:, W - wide:], e[:, None] * f[None, ::-1], 0)
    return np.roll(T, c, 1)

def one_wall(D, planes, l, turn=20., step=.35, share=.4):
    """A patch in the middle of a wall that the measured depth put a metre in front of it or behind it, and that looks the same way, is that wall: it would tear a hole."""
    l = l.copy(); up = [abs(float(v[1])) < .3 for v, _ in planes]; T = {}
    for _ in range(3):
        size = np.bincount(l[l >= 0], minlength=len(planes)); done = True
        for a in np.argsort(size):
            if not size[a] or not up[a]: continue
            m = l == a; rim = ndi.binary_dilation(m, np.ones((3, 3))) & ~m & (l >= 0); near = np.bincount(l[rim], minlength=len(planes)) if rim.any() else np.zeros(len(planes), int)
            for b in np.argsort(-near)[:3]:
                if near[b] < max(12, .3 * (rim.sum())) or not up[b] or size[a] > share * size[b] or float(np.dot(planes[a][0], planes[b][0])) < np.cos(np.radians(turn)): continue
                for q in (a, b): T.setdefault(q, on_plane(D, planes[q]))
                d = np.abs(T[a] - T[b])[m]
                if np.isfinite(d).mean() > .95 and np.nanmax(d) < step: l[m] = b; size[b] += size[a]; size[a] = 0; done = False; break
        if done: break
    return l

def facets(D, t, mask, N, rng, **how):
    """Only the part of the map that the piece covers is worked on: a village has eighty of them."""
    W = mask.shape[1]; turn = cut_at(mask); D, t, mask, N = (np.roll(x, -turn, 1) for x in (D, t, mask, N))      # in one stretch
    ys, xs = np.where(mask); s = np.s_[max(0, ys.min() - 8):ys.max() + 9, max(0, xs.min() - 8):xs.max() + 9]; planes, l = facets_in(D[s], t[s], mask[s], N[s], rng, wide=W, **how); l = one_wall(D[s], planes, l); lab = np.full(mask.shape, -1, np.int16); lab[s] = l; return planes, np.roll(lab, turn, 1)

def facets_in(D, t, mask, N, rng, h=None, wide=2048, sector=512, near=.034, turn=24.):
    """A row of houses around the camera is searched in sectors, but every pixel chooses among the walls of its whole neighbourhood: no gap opens where one sector ends."""
    H, W = mask.shape; n = 1 if W <= sector * 1.3 else int(np.ceil(W / sector)); planes, span = [], []
    for i in range(n):
        a, b = i * W // n, (i + 1) * W // n; part = np.zeros_like(mask); part[:, a:b] = mask[:, a:b]
        if part.sum() < 40: continue
        p = search(D, t, part, N, rng, h=h, near=near, turn=turn); planes += p; span += [(max(0, a - 48), min(W, b + 48))] * len(p)
    return choose(D, t, mask, N, planes, span, h, near, wide, n)

def straightened(D, t, mask, N, h):
    """Near the ground every wall is upright; only higher up a roof may lean."""
    ys, xs = np.where(mask); low = np.zeros(mask.shape, bool); low[ys, xs] = (D[ys, xs, 1] * np.exp(t[ys, xs])) > (h - 2.4 if h is not None else 1e9); N = N.copy(); roof = np.zeros(mask.shape, bool); roof[ys, xs] = (N[ys, xs, 1] > .75) & (D[ys, xs, 1] * np.exp(t[ys, xs]) < -1.); up = (low | (np.abs(N[..., 1]) < .35) | (N[..., 1] > 0)) & ~roof; N[up, 1] = 0; N[roof] = (0, 1., 0); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9; return N, low      # what is seen from below, high above the head, is a level roof: a bridge, a canopy

def search(D, t, mask, N, rng, most=14, near=.034, turn=24., h=None):
    """Flat walls and roofs in a mask: list of (normal, offset) with n . p = -offset, and for each pixel the number of its facet (-1: none)."""
    ys, xs = np.where(mask); d, r = D[ys, xs], np.exp(t[ys, xs]); p = d * r[:, None]; N, low = straightened(D, t, mask, N, h); n = N[ys, xs]
    w = np.cos(np.arcsin(np.clip(-d[:, 1], -1, 1))); left = np.ones(len(p), bool); planes = []; c = np.cos(np.radians(turn)); total = len(p)
    for _ in range(most):
        k = np.where(left)[0]
        if len(k) < max(60, .012 * total): break
        s = rng.choice(k, min(len(k), 9000), replace=False); seeds = rng.choice(s, min(len(s), 260), replace=False); nn = n[seeds].copy(); o = -(nn * p[seeds]).sum(1); den = -(d[s] @ nn.T); q = o[None] / np.where(den > .02, den, np.nan); fit = (np.abs(np.log(np.where(q > 1e-6, q, np.nan) / r[s][:, None])) < near) & (n[s] @ nn.T > c); score = np.nansum(fit * w[s][:, None], 0); b = int(score.argmax()); v, off = nn[b], o[b]
        for _ in range(4):                                   # refined by the pixels that agree
            den = -(d[k] @ v); q = off / np.where(den > .02, den, np.nan); ok = (np.abs(np.log(np.where(q > 1e-6, q, np.nan) / r[k])) < near) & (n[k] @ v > c)
            if ok.sum() < 30: break
            P_, W_ = p[k][ok], (w[k] / r[k] ** 1.)[ok]; m = np.average(P_, axis=0, weights=W_); X = (P_ - m) * W_[:, None]
            if abs(v[1]) < 1e-6 or low[ys[k][ok], xs[k][ok]].mean() > .08: C = X[:, [0, 2]].T @ (P_ - m)[:, [0, 2]]; e, V = np.linalg.eigh(C); v2 = np.array([V[0, 0], 0, V[1, 0]])
            else: e, V = np.linalg.eigh(X.T @ (P_ - m)); v2 = V[:, 0]
            v2 = v2 * np.sign(v2 @ v); v, off = v2, float(-(v2 @ m))
        den = -(d @ v); q = off / np.where(den > .02, den, np.nan); ok = left & (np.abs(np.log(np.where(q > 1e-6, q, np.nan) / r)) < near * 1.5) & (n @ v > np.cos(np.radians(turn + 12)))
        if ok.sum() < max(40, .01 * total) or off < .3: left[seeds[b]] = False; left[k[np.abs((n[k] @ nn[b])) > .999]] = False; continue
        planes.append((v, off)); left &= ~ok
    return planes

def choose(D, t, mask, N, planes, span, h, near, wide, n=1):
    """Every pixel takes the facet that fits its distance and its slope and that its neighbours take as well."""
    lab = np.full(mask.shape, -1, np.int16); N, low = straightened(D, t, mask, N, h)
    if not planes: return planes, lab
    H, W = mask.shape; full = np.maximum(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.), 1e-3); cost = []
    for (v, o), (a, b) in zip(planes, span):                   # each facet only in the columns around its own sector
        m, D_ = mask[:, a:b], D[:, a:b]; f = -(D_ @ v); c = np.minimum(np.abs(np.nan_to_num(np.log(np.where(f > .02, o / np.maximum(f, .02), np.nan)) - t[:, a:b], nan=9.)) / near, 4.) + np.minimum((1 - (N[:, a:b] @ v)) * 6, 3.) + 9. * (abs(v[1]) > .1) * (low[:, a:b] | (v[1] > .5) & (f < .13)); cost.append(np.where(m, c, 0).astype(np.float32))
    now = cost
    for _ in range(12):
        share = [np.exp(-c) for c in now]; tot = np.zeros((H, W), np.float32)
        for s, (a, b) in zip(share, span): tot[:, a:b] += s
        now = [c - 1.44 * np.log(np.maximum(cv2.GaussianBlur(np.where(mask[:, a:b], s / np.maximum(tot[:, a:b], 1e-6), 0).astype(np.float32), (0, 0), 2.) / full[:, a:b], 1e-3)) for c, s, (a, b) in zip(cost, share, span)]
    def pick(without=()):
        best, l = np.full((H, W), 1e9, np.float32), np.full((H, W), -1, np.int16)
        for i, (c, (a, b)) in enumerate(zip(now, span)):
            if i in without: continue
            q = mask[:, a:b] & (c < best[:, a:b]); best[:, a:b][q] = c[q]; l[:, a:b][q] = i
        return l
    lab = pick()
    # What no large wall fits (a garden wall, a gate post) gets an upright wall of its own.
    err = np.zeros((H, W), np.float32)
    for i, x in enumerate(planes): m = lab == i; err[m] = np.abs(np.nan_to_num(on_plane(D[m], x) - t[m], nan=9.))
    left, k = ndi.label(ndi.binary_opening(err > np.where(low, .07, .13), np.ones((2, 2)))); own = {}
    for i, b in enumerate(ndi.find_objects(left), 1):
        q = left[b] == i
        if q.sum() < 60: continue
        p = D[b][q] * np.exp(t[b][q])[:, None]; m = np.median(p, 0); X = (p - m)[:, [0, 2]]; e, V = np.linalg.eigh(X.T @ (X / (1 + (X ** 2).sum(1, keepdims=True)))); v = np.array([V[0, 0], 0., V[1, 0]]); v = v * -np.sign(v @ m); o = float(-(v @ m))
        if o < .3 or np.median(np.abs(np.nan_to_num(on_plane(D[b][q], (v, o)) - t[b][q], nan=9.))) > .05: continue
        own[len(planes)] = (b, q); planes = planes + [(v, o)]; span = span + [(b[1].start, b[1].stop)]
    now = now + [np.full((H, b - a), 1e6, np.float32) for a, b in span[len(now):]]
    for i, (b, q) in own.items(): lab[b][q] = i
    # Parallel walls at nearly the same distance are one wall: a painted street front has steps where the guess has errors.
    size = np.bincount(lab[lab >= 0], minlength=len(planes)); order = np.argsort(-size); into = {}
    for a, j in enumerate(order[1:], 1):
        if not size[j]: continue
        e_ = ndi.binary_dilation(lab == j, iterations=2) & mask
        for i in order[:a]:
            i = into.get(i, i); (v, o), (v2, o2) = planes[i], planes[j]
            if i != j and v @ v2 > .97 and abs(np.log(o / o2)) < (.22 if span[i] == span[j] else .08) and (e_ & (lab == i)).sum() > 12: lab[lab == j] = i; into[j] = i; break
    # A house front is one plane from the ground up: a part right under or over a larger wall that lies at nearly the same distance belongs to it (shop windows, awnings, porches). Roofs stay.
    for j in np.argsort(size):
        m = lab == j; cols = m.any(0)
        if not m.any() or (abs(planes[j][0][1]) > .1 and low[m].mean() < .08): continue
        beside = np.zeros_like(m); beside[3:] |= m[:-3]; beside[:-3] |= m[3:]; beside &= ~m; here = np.bincount(lab[beside & (lab >= 0)], minlength=len(planes)); area = np.bincount(lab[lab >= 0], minlength=len(planes))
        for i in np.argsort(-here)[:3]:
            if not here[i] or area[i] < area[j] or abs(planes[i][0][1]) > .1 or planes[i][0] @ planes[j][0] < .5 or (beside & (lab == i)).any(0).sum() < .5 * cols.sum(): continue
            e_ = np.nan_to_num(on_plane(D[m], planes[i]) - t[m], nan=9.)
            if abs(np.median(e_)) < .3 and np.percentile(np.abs(e_), 80) < .6: lab[m] = i; into[j] = i; break
    # A narrow wall seen almost edge-on is only a step in the guessed distances: its picture would be drawn out into streaks. Its neighbours share it.
    flat = [i for i, (v, _) in enumerate(planes) if (q := lab == i).sum() and np.abs(D[q] @ v).mean() < .24 and q.any(0).sum() < wide / 40]
    if flat and len(flat) < len(planes) - len(into): l = pick({*flat, *into}); lab = np.where(np.isin(lab, flat) & (l >= 0), l, lab); lab[~mask] = -1
    return planes, flatten(D, t, planes, lab, mask, low=low, share=n, own=set(own))

def weld(T, t, planes, lab, mask, step=.1, most=.6, rounds=400):
    """A roof ends where its walls begin: its plane comes from a guess of its own and would hang above them. Where the measured distances run on without a step it is brought to the wall, and the correction fades smoothly over the roof."""
    T = T.copy(); size = mask.sum(); parts = []
    for i, (v, _) in enumerate(planes):
        c, n = ndi.label(mask & (lab == i), np.ones((3, 3)))
        parts += [(abs(v[1]) > .1 or (c == j).sum() < .01 * size, -(c == j).sum(), i, c == j) for j in range(1, n + 1)]
    done = np.zeros_like(mask)
    for lean, _, i, m in sorted(parts, key=lambda q: q[:3]):
        if lean and done.any():
            ys, xs = np.where(m); y0, y1, x0, x1 = max(0, ys.min() - 4), ys.max() + 5, max(0, xs.min() - 4), xs.max() + 5; s = np.s_[y0:y1, x0:x1]; M_, F_, T_, t_ = m[s], done[s], T[s], t[s]; fix = np.zeros(M_.shape); have = np.zeros(M_.shape, bool)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):      # own pixels right beside a finished wall
                sh = lambda a, k: ndi.shift(a, (-dy * k, -dx * k), order=0, mode='constant', cval=0); beside = M_ & sh(F_, 1); jump = np.abs(sh(np.where(M_ | F_, t_, 99.), 2) - np.where(M_, t_, 0)); e = sh(T_, 1) - T_; q = beside & (jump < step) & (np.abs(e) < most); fix[q & ~have] = e[q & ~have]; have |= q
            if have.sum() >= 6:
                mid = float(np.median(fix[have])); e = np.where(have, fix, mid); inside = M_.astype(np.float32); k = np.ones((3, 3), np.float32); level = [e.astype(np.float32)]
                for _ in range(rounds): new = cv2.filter2D(e.astype(np.float32) * inside, -1, k, borderType=cv2.BORDER_CONSTANT) / np.maximum(cv2.filter2D(inside, -1, k, borderType=cv2.BORDER_CONSTANT), 1); e = np.where(have, fix, new)
                T[s] = np.where(M_, T_ + e, T_)
        done |= m
    return T

def mend(L, kd, t, g, meet, most=6.):
    """Crumbs of houses behind trees and posts, whose distance was guessed wrong, float in front of the wall they belong to: they join the large wall around them. Returns the numbers and distances."""
    L, t = L.copy(), t.copy(); H, W = L.shape; size = np.bincount(L.ravel()); size[0] = 0; k_ = np.zeros(len(size), int); u, at = np.unique(L, return_index=True); k_[u] = kd.ravel()[at]; count = 0
    for i in np.argsort(size):
        if not size[i] or k_[i] != 1: continue
        m = L == i; ys, xs = np.where(m); area = float((np.exp(2 * t[m])).sum() * (2 * np.pi / W) ** 2)
        if area > most: continue
        c = np.unique(xs); low = np.array([ys[xs == x].max() for x in c]); under = np.minimum(low + 1, H - 1); stands = (g[under, c] == G['ground']) & (np.abs(np.log(np.clip(meet[under, c], .1, 1e4)) - t[low, c]) < .15)
        if stands.mean() > .35: continue                       # a garden wall with its foot on the ground is where it belongs
        rim = ndi.binary_dilation(m, iterations=3) & ~m; near = L[rim]; near = near[(near > 0) & (k_[near] == 1)]
        if not len(near): continue
        n = np.bincount(near, minlength=len(size)); j = int(n.argmax())
        if n[j] < .3 * rim.sum() or size[j] < 4 * size[i]: continue
        y0, y1, x0, x1 = max(0, ys.min() - 6), ys.max() + 7, max(0, xs.min() - 6), xs.max() + 7; q = (L[y0:y1, x0:x1] == j); a = ndi.distance_transform_edt(~q, return_distances=False, return_indices=True); t[y0:y1, x0:x1] = np.where(m[y0:y1, x0:x1], t[y0:y1, x0:x1][tuple(a)], t[y0:y1, x0:x1]); L[m] = j; size[j] += size[i]; size[i] = 0; count += 1
    return L, t, count

def on_plane(D, pl): v, o = pl; q = -(D @ v); return np.log(np.where(q > .02, o / np.maximum(q, .02), np.nan))

def flatten(D, t, planes, lab, mask, small=.035, rounds=4, low=None, share=1, own=()):
    """Fewer, larger walls: recesses, shop windows and rooms seen through the glass lie on the wall around them; crumbs join the neighbour that fits them best."""
    if not planes: return lab
    F = np.stack([on_plane(D, p) for p in planes]); lab = lab.copy(); total = mask.sum() / share; ring = np.ones((3, 3), np.uint8)
    for _ in range(rounds):
        changed = False
        for i in range(len(planes)):
            c, n = ndi.label(lab == i, np.ones((3, 3)))
            for j in range(1, n + 1):
                m = c == j; k = m.sum(); rim = (cv2.dilate(m.astype(np.uint8), ring) > 0) & ~m; nb = lab[rim]; nb = nb[nb >= 0]
                if not len(nb): continue
                cnt = np.bincount(nb, minlength=len(planes)); cnt[i] = 0; best = None
                for q in np.argsort(-cnt)[:3]:
                    if not cnt[q]: break
                    if low is not None and abs(planes[q][0][1]) > .1 and low[m].mean() > .3: continue      # no roof reaches down to the ground
                    if planes[q][0][1] > .5 and np.median(-(D[m] @ planes[q][0])) < .13: continue      # nor does one seen from below go on to the horizon
                    e = t[m] - F[q][m]; e = float(np.nanmedian(e)) if np.isfinite(e).any() else 9.
                    if i in own and abs(e) > .06: continue
                    part = cnt[q] / rim.sum()      # e > 0: it lies behind that wall
                    if (part > .5 and -.04 < e < .55 and k < .3 * total) or (k < small * total and abs(e) < .2) or (k < .006 * total and abs(e) < .5): best = q; break
                if best is not None: lab[m] = best; changed = True
        if not changed: break
    return lab

def on_facets(D, planes, lab, t, most=.12):
    """Distances of the pixels on their facets; far off ones keep the measured distance, brought near the facet."""
    out = t.copy()
    for i, (v, o) in enumerate(planes): m = lab == i; q = np.log(o / np.maximum(-(D[m] @ v), .02)); out[m] = q + np.clip(t[m] - q, -most, most) * 0
    return out

def spread(x, mask, steps=10, plane=None):
    """Values continue beyond a mask."""
    if mask.all() or not mask.any(): return x
    i = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True); return x[tuple(i)]

def onto_look(M, mask, K, R, size):
    """A mask on the map as a camera would see it (coarse)."""
    W, H = size; f = 8; v, u = np.meshgrid(np.arange(0, H, f), np.arange(0, W, f), indexing='ij'); d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ np.asarray(R).T; x = ((np.arctan2(d[..., 0], d[..., 2]) / np.pi + 1) / 2 * M.W).astype(int) % M.W; y = ((UP - np.degrees(np.arctan2(-d[..., 1], np.hypot(d[..., 0], d[..., 2])))) / (UP + DOWN) * M.H).astype(int); return np.where((y >= 0) & (y < M.H), mask[y.clip(0, M.H - 1), x], 0)

def sectors(mask, most=512):
    """A piece that goes far around the camera, in parts of at most `most` columns that share their borders."""
    W = mask.shape[1]; c = np.where(mask.any(0))[0]; gap = np.diff(np.r_[c, c[0] + W]); wide = W - int(gap.max()) + 1
    if wide <= most * 1.3: return [mask]
    s = (c[int(gap.argmax())] + int(gap.max())) % W; n = int(np.ceil(wide / most)); out = []
    for i in range(n): a, b = s + i * wide // n - 3 * (i > 0), s + (i + 1) * wide // n + 1 + 3 * (i < n - 1); p = np.zeros_like(mask); q = np.arange(a, b) % W; p[:, q] = mask[:, q]; out += [p] if p.sum() >= 40 else []
    return out

def tidy_kinds(g, behind=False, t=None):
    """Signs, awnings and lamps on a wall, which touch no ground, belong to the wall. behind: the layer behind everything that was taken away; there also climbing plants, rests of trees and small gaps in a wall become wall, unless they stand (t: log distance) far behind it, like the river bank under a bridge."""
    g = g.copy(); b = G['build']; loose = [G['thing'], G['thin'], G['person']]
    c, n = ndi.label(g == G['thing'], np.ones((3, 3)))         # a blind over a shop window stays with the wall even where a lamp post stands in front of it
    for i, s in enumerate(ndi.find_objects(c), 1):
        y = slice(max(0, s[0].start - 2), s[0].stop + 2); x = slice(max(0, s[1].start - 2), s[1].stop + 2); q = c[y, x] == i
        if q.sum() < 900: continue
        around = g[y, x][ndi.binary_dilation(q, iterations=2) & ~q]
        if len(around) and (around == G['thin']).mean() < .2 and (around == G['ground']).mean() < .04 and (around == b).mean() > .6: g[y, x][q] = b
    for kinds_, need, most in ((loose, .55, 1e9),) + (((loose + [G['plant']], .25, 1e9), ([G['sky'], G['far'], G['plant'], 255], .9, 2500)) if behind else ()):
        c, n = ndi.label(np.isin(g, kinds_), np.ones((3, 3)))
        for i, s in enumerate(ndi.find_objects(c), 1):
            y = slice(max(0, s[0].start - 2), s[0].stop + 2); x = slice(max(0, s[1].start - 2), s[1].stop + 2); q = c[y, x] == i; rim = ndi.binary_dilation(q, iterations=2) & ~q; around = g[y, x][rim]; around = around[~np.isin(around, loose)]
            if need < .5 and q.sum() > 1500 and (around == G['sky']).mean() > .2: continue      # treetops against the sky, above a wall
            if len(around) and q.sum() < most and (around == G['ground']).mean() < .04 and (around == b).mean() > need and (t is None or need > .5 or (np.abs(t[y, x][q] - np.median(t[y, x][rim & (g[y, x] == b)])) < .4).mean() > .5): g[y, x][q] = b
    return g
