"""Finds how a solid thing stands in front of the film camera: turn, tilt, size and place, with true perspective."""
import numpy as np, cv2
from skin import raster

def outward(v, f):
    """Faces must look outwards; a negative volume means the surface is inside out."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; return f if np.einsum('ij,ij->', a, np.cross(b, c)) > 0 else f[:, ::-1].copy()

def project(X, K): z = np.maximum(X[:, 2], 1e-4); return np.stack([X[:, 0] / z * K[0, 0] + K[0, 2], X[:, 1] / z * K[1, 1] + K[1, 2], X[:, 2]], 1)

def place(v, p, K, lv):
    """Model points -> points in front of the camera, for many poses at once.
    p: turn, tilt, lean, log size, picture x, picture y, log distance, log width, log depth. The model's up is the room's up."""
    import torch
    c, s, a, b, e, g = (f(p[:, i]) for i, f in ((0, torch.cos), (0, torch.sin), (1, torch.cos), (1, torch.sin), (2, torch.cos), (2, torch.sin))); o, l = torch.zeros_like(c), torch.ones_like(c); m = lambda *r: torch.stack(r, 1).view(-1, 3, 3)
    w = (v * v.new_tensor([1, -1, -1]))[None] * torch.stack([torch.exp(p[:, 7]), l, torch.exp(p[:, 8])], 1)[:, None]; R = m(e, -g, o, g, e, o, o, o, l) @ m(l, o, o, o, a, -b, o, b, a) @ m(c, o, s, o, l, o, -s, o, c)
    z = torch.exp(p[:, 6]); at = torch.stack([(p[:, 4] - K[0, 2]) / K[0, 0], (p[:, 5] - K[1, 2]) / K[1, 1], l], 1) * z[:, None]; return w @ R.transpose(1, 2) @ torch.as_tensor(lv, dtype=v.dtype, device=v.device) * torch.exp(p[:, 3])[:, None, None] + at[:, None]

def solve(v, f, mask, K, lv, dist, depth=None, turn=60, stretch=.22, tilt=8, rounds=15, many=196, seed=0, res=104, near=None, normal=None, valid=None, trust=.6, fine=True, roam=None):
    """Tries thousands of poses on the graphics card: the outline and the relief of the measured depth must agree. Returns points, picture points, agreement, pose.
    `normal`: surface directions instead of a depth picture; `valid`: where the film shows the body or its surroundings, not somebody in front.
    `roam`: how far (in sizes of the outline) the body may reach beyond its outline; outside the picture nothing else would stop it."""
    import torch, fast_simplification; from draw import draw, T, DEV
    mid = (v.min(0) + v.max(0)) / 2; q = v - mid; sv, sf = fast_simplification.simplify(q.astype(np.float32), f.astype(np.int32), max(0, 1 - (3500 if near is None else 9000) / len(f))) if len(f) > (3500 if near is None else 9000) else (q, f)
    ys, xs = np.where(mask); H, W = mask.shape; bw, bh = np.ptp(xs) + 1, np.ptp(ys) + 1; side = (1.45 if near is None else 1.2) * max(bw, bh); cx, cy = xs.min() + bw / 2, ys.min() + bh / 2; R = res; k = R / side; M = np.float32([[k, 0, R / 2 - k * cx], [0, k, R / 2 - k * cy]]); area = lambda x: cv2.warpAffine(cv2.GaussianBlur(x.astype(np.float32), (0, 0), max(.1, .4 / k)), M, (R, R), flags=cv2.INTER_LINEAR)
    m1 = T(area(mask)) > .5; known = T(cv2.warpAffine(np.ones((H, W), np.float32) if valid is None else valid.astype(np.float32), M, (R, R), flags=cv2.INTER_NEAREST)) > .5; n1 = None
    if depth is not None or normal is not None:
        from align import relief
        n1 = T(area(relief(depth, K) if normal is None else normal)); n1 = n1 / (n1.norm(dim=-1, keepdim=True) + 1e-6); calm = T(area(mask)) > .95
    sv, sf = T(sv), T(sf, torch.int64); n, nf = len(sv), len(sf); side_n = int(np.ceil(many ** .5)); many = side_n ** 2; off = torch.stack([torch.arange(many, device=DEV) % side_n, torch.arange(many, device=DEV) // side_n], 1).float() * R
    size0 = np.log(bh * dist / K[1, 1] / np.ptp(v[:, 1])); g = torch.Generator(DEV).manual_seed(seed); rad = np.radians
    base = T([0, 0, 0, size0, cx, cy, np.log(dist), 0, 0]); spread = T([rad(turn) / 1.7, rad(tilt) / 2, rad(2), .12, .07 * bw, .07 * bh, .16, stretch / 3, stretch / 2]); limit = T([rad(turn), rad(tilt), rad(4), .7, .5 * bw, .5 * bh, .4, stretch, stretch * 1.4])
    if near is not None: keep0 = T(near)[None]; spread = spread * .16
    faces = (sf[None] + torch.arange(many, device=DEV)[:, None, None] * n).view(-1, 3); boxes = torch.cat([off, off + R - 1], 1).repeat_interleave(nf, 0); keep, best = (None if near is None else keep0), None
    for r in range(rounds):
        e = torch.randn(many, 9, device=DEV, generator=g); p = base + e * spread if keep is None else keep[torch.randint(len(keep), (many,), device=DEV, generator=g)] + e * spread * (.72 ** r)
        if keep is None: p[:, 0] = torch.linspace(-rad(turn), rad(turn), many, device=DEV)
        else: p[:len(keep)] = keep
        p = base + torch.maximum(torch.minimum(p - base, limit), -limit); X = place(sv, p, K, lv); z = X[..., 2].clamp(min=1e-3); P = torch.stack([(X[..., 0] / z * K[0, 0] + K[0, 2] - cx) * k + R / 2 + off[:, None, 0], (X[..., 1] / z * K[1, 1] + K[1, 2] - cy) * k + R / 2 + off[:, None, 1], X[..., 2]], -1)
        X_, Y_, xs_, ys_ = X[..., 0] / z * K[0, 0] + K[0, 2], X[..., 1] / z * K[1, 1] + K[1, 2], (float(xs.min()), float(xs.max())), (float(ys.min()), float(ys.max()))
        bad = X[..., 2].amin(1) < .1 * dist; _, who, _ = draw(P.view(-1, 3), faces, (side_n * R, side_n * R), box=boxes); tile = lambda x: x.view(side_n, R, side_n, R, *x.shape[2:]).transpose(1, 2).reshape(many, R, R, *x.shape[2:]); w_ = tile(who); m0 = (w_ >= 0) & known; t1 = m1 & known; both = (m0 & t1).sum((1, 2)).float(); iou = both / (m0 | t1).sum((1, 2)).clamp(min=1); val = iou.clone()
        if n1 is not None:
            Y = X.view(-1, 3); a, b, c = Y[faces[:, 0]], Y[faces[:, 1]], Y[faces[:, 2]]; fn = torch.cross(b - a, c - a, dim=1); fn = fn / (fn.norm(dim=1, keepdim=True) + 1e-9); o = m0 & t1 & calm; nn = fn[w_.clamp(min=0)]; val = val + trust * ((nn * n1).sum(-1).clamp(min=-.2) * o).sum((1, 2)) / t1.sum().clamp(min=1)
        d = (p - base) / limit; val = val - .02 * (d[:, 7] ** 2 + d[:, 8] ** 2) - .015 * d[:, 1] ** 2 - .01 * d[:, 2] ** 2; val = val if roam is None else val - .4 * ((torch.stack([xs_[0] - X_.amin(1), X_.amax(1) - xs_[1], ys_[0] - Y_.amin(1), Y_.amax(1) - ys_[1]]).amax(0) / max(bw, bh)) - roam).clamp(0, 2); val[bad] = -1; o = val.argsort(descending=True); keep = p[o[:max(6, int(many * .16 * .85 ** r))]]
        if best is None or val[o[0]] > best[0]: best = (float(val[o[0]]), p[o[0]].clone(), float(iou[o[0]]))
    if near is None and fine:                               # once more, twice as fine, close to the best pose
        return solve(v, f, mask, K, lv, dist, depth, turn, stretch, tilt, 9, 64, seed + 1, 2 * res, best[1], normal, valid, trust, roam=roam)
    X = place(T(q), best[1][None], K, lv)[0].cpu().numpy().astype(np.float64); return X, project(X, K), best[2], best[1].cpu().numpy()      # with fine=False the pose can be given back as `near` later
