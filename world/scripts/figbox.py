"""Boxy furniture (desks, counters, cabinets, plinths) as upright blocks: solid from every side, exactly on the floor, and with the film's own surface on every face."""
import cv2, numpy as np
from scipy import ndimage as ndi

def boxy(c, lv):
    """Share of the seen surface that faces up or one of two upright directions at right angles. Furniture is near 1, a figure or a round bin much less. Returns the share and the front direction (level frame)."""
    n = c['relief'][c['mask'] & c['known']] @ lv.T; n = n[np.isfinite(n).all(1)]
    if len(n) < 100: return 0., None
    up = n[:, 1] < -.85; side = np.abs(n[:, 1]) < .35; a = np.arctan2(n[side, 0], n[side, 2]); h, e = np.histogram(np.mod(a, np.pi / 2), 90, (0, np.pi / 2)); h = np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(5), 'valid'); t = (np.argmax(h) + .5) * np.pi / 180
    d = np.abs(((a - t + np.pi / 4) % (np.pi / 2)) - np.pi / 4) < np.radians(12); share = (up.sum() + d.sum()) / len(n)
    cand = [np.array([np.sin(t + k * np.pi / 2), 0, np.cos(t + k * np.pi / 2)]) for k in range(4)]; front = min(cand, key=lambda q: q[2])      # the face turned to the camera looks back along -z
    return float(share), front

def segments(x, y, w, most=3, price=.004):
    """Splits a profile into at most `most` flat pieces (fewest pieces that follow it). Returns the cut positions."""
    n = len(x); best = {(0, 0): (0., [])}
    cost = lambda i, j: float(np.sum(w[i:j] * (y[i:j] - np.average(y[i:j], weights=w[i:j] + 1e-9)) ** 2)) if j > i else 0.
    D = [[np.inf] * (n + 1) for _ in range(most + 1)]; P = [[0] * (n + 1) for _ in range(most + 1)]; D[0][0] = 0.
    for k in range(1, most + 1):
        for j in range(1, n + 1):
            for i in range(k - 1, j):
                v = D[k - 1][i] + cost(i, j) + price * w.sum()
                if v < D[k][j]: D[k][j], P[k][j] = v, i
    k = int(np.argmin([D[k][n] for k in range(most + 1)])); cuts = []; j = n
    while k > 0: i = P[k][j]; cuts.append((i, j)); j, k = i, k - 1
    return cuts[::-1]

def block(lo, hi, steps=24):
    """A box from lo to hi (three corners) with faces split into a grid, outward faces."""
    V, F, S = [], [], []
    for ax in range(3):
        for side in (0, 1):
            a, b = [q for q in range(3) if q != ax]; g = np.linspace(0, 1, steps + 1); A, B = np.meshgrid(g, g, indexing='ij'); P = np.zeros(A.shape + (3,)); P[..., ax] = hi[ax] if side else lo[ax]; P[..., a] = lo[a] + A * (hi[a] - lo[a]); P[..., b] = lo[b] + B * (hi[b] - lo[b]); o = sum(len(v) for v in V); V.append(P.reshape(-1, 3))
            i, j = np.meshgrid(np.arange(steps), np.arange(steps), indexing='ij'); q = lambda i, j: (o + i * (steps + 1) + j).ravel(); f = np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i, j + 1)], 1), np.stack([q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], 1)])
            nrm = np.cross(P[1, 0] - P[0, 0], P[0, 1] - P[0, 0]); out = np.zeros(3); out[ax] = 1 if side else -1; F.append(f if nrm @ out > 0 else f[:, ::-1]); S.append(np.full((steps + 1) ** 2, 2 * ax + side))
    return np.vstack(V), np.vstack(F), np.concatenate(S)

def furniture(c, room, measured, depth_units, deep=(.6, 1.2), say=print):
    """Upright blocks for a piece of furniture from its film outline, its measured surface and the floor. Returns (V level metres y down, faces, uv in the enlarged picture, report) or None when it is not boxy."""
    from draw import draw
    lv, height, K = measured['level'], measured['height'], room['K']; V_ = c['view']; Kc = V_.lens(K); share, front = boxy(c, lv)
    if front is None or share < .45: return None
    m = c['mask'] & c['known']; ys, xs = np.where(m); d = V_.get(depth_units.astype(np.float32), how=cv2.INTER_NEAREST)[ys, xs] * measured['scale']; R = np.stack([(xs - Kc[0, 2]) / Kc[0, 0], (ys - Kc[1, 2]) / Kc[1, 1], np.ones(len(xs))], 1); P = (R * d[:, None]) @ lv.T; n = c['relief'][ys, xs] @ lv.T
    away = -front; across = np.cross([0, 1., 0], away); across /= np.linalg.norm(across); u, s = P @ across, P @ away; up = n[:, 1] < -.85; face = (n @ front) > .8
    # Along the front: the top height and the front of every strip; flat pieces of it become blocks.
    lo_u, hi_u = np.percentile(u, [.5, 99.5]); bins = np.linspace(lo_u, hi_u, int(np.clip((hi_u - lo_u) / .03, 6, 80)) + 1); k = np.clip(np.digitize(u, bins) - 1, 0, len(bins) - 2); top, fr, wt = [], [], []
    for b in range(len(bins) - 1):
        q = k == b
        if q.sum() < 5: top.append(np.nan); fr.append(np.nan); wt.append(0); continue
        t_ = P[q & up, 1] if (q & up).sum() > 8 else P[q, 1]; top.append(float(np.percentile(t_, 5 if (q & up).sum() <= 8 else 50))); f_ = s[q & face] if (q & face).sum() > 8 else s[q]; fr.append(float(np.percentile(f_, 10))); wt.append(float(q.sum()))
    top, fr, wt = np.array(top), np.array(fr), np.array(wt); ok = wt > 0; idx = np.arange(len(top)); top = np.interp(idx, idx[ok], top[ok]); fr = np.interp(idx, idx[ok], fr[ok])
    pieces = segments(np.arange(len(top)), top, wt + 1); far_all = float(np.percentile(s, 97)); out_V, out_F, mirror = [], [], []; M = np.stack([across, [0, 1., 0], away], 1)       # block axes (u, y, s) -> level
    for i, j in pieces:
        t_ = float(np.average(top[i:j], weights=wt[i:j] + 1)); f_ = float(np.average(fr[i:j], weights=wt[i:j] + 1)); b_ = f_ + float(np.clip(far_all - f_, *deep)); lo, hi = np.array([bins[i], t_, f_]), np.array([bins[j], height, b_]); Vb, Fb, side = block(lo, hi)
        mid = (lo + hi) / 2; L = Vb @ M.T; C = mid @ M.T
        # A face the camera cannot see shows the face across the block.
        for f_id in range(6):
            q = side == f_id; ax = f_id // 2; nrm = np.zeros(3); nrm[ax] = 1 if f_id % 2 else -1; nl = M @ nrm; c0 = L[q].mean(0); seen = nl @ (-c0) > 0; w_ = Vb[q].copy()
            if not seen: w_[:, ax] = lo[ax] + hi[ax] - w_[:, ax]
            mirror.append((np.where(q)[0] + sum(len(v) for v in out_V), w_ @ M.T))
        out_F.append(Fb + sum(len(v) for v in out_V)); out_V.append(L)
    V = np.vstack(out_V); F = np.vstack(out_F); src = V.copy()
    for ix, pts in mirror: src[ix] = pts
    from pose import outward; F = outward(V * [1, -1, -1], F); say(f"   tömb: {len(pieces)} rész, egyenes felületek aránya {share:.0%}")
    return V, F.astype(np.int32), src, dict(boxy=share, pieces=len(pieces))


def corners(p, height):
    """p: centre x, z on the floor, turn, width, depth, height (level metres). Eight corners, y down."""
    x, z, phi, W, D, Ht = p; e1 = np.array([np.cos(phi), 0, np.sin(phi)]); e2 = np.array([-np.sin(phi), 0, np.cos(phi)]); out = []
    for a in (-.5, .5):
        for b in (-.5, .5):
            for y in (height, height - Ht): out.append(np.array([x, y, z]) + e1 * a * W + e2 * b * D)
    return np.array(out)
CUBE = np.array([[0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3], [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]])

def fit_box(mask, valid, Kc, lv, height, p0, spread, rounds=18, many=400, res=200, seed=0, under=None, least=.45, far=None):
    """`far`: the measured distance of the block's middle; with the floor hidden by the picture's edge the outline alone cannot tell near and small from far and large."""
    """Searches the block whose outline seen from the film camera agrees best with `mask` where the film shows it (`valid`). Many candidates are drawn at once on the graphics card."""
    import torch; from draw import draw, T, DEV
    h, w = mask.shape; k = res / max(h, w); R = (int(np.ceil(h * k)), int(np.ceil(w * k))); small = lambda m: cv2.resize(m.astype(np.float32), (R[1], R[0]), interpolation=cv2.INTER_AREA) > .5; m1, ok = T(small(mask)) > 0, T(small(valid)) > 0; held = T(small(under)) > 0 if under is not None else None
    side = int(np.ceil(many ** .5)); many = side * side; rng = np.random.default_rng(seed); best = (-9, np.array(p0, float), 0.); keep = [np.array(p0, float)]; f = T(CUBE, torch.int64)
    for r in range(rounds):
        base = np.array([keep[i % len(keep)] for i in range(many)]); P = base + rng.standard_normal((many, 6)) * np.array(spread) * (.8 ** r); P[:len(keep)] = keep; P[:, 3:] = np.maximum(P[:, 3:], .05); P[:, 4] = np.maximum(P[:, 4], least)
        C = np.stack([corners(q, height) for q in P]) @ lv; z = np.maximum(C[..., 2], 1e-3); u = (C[..., 0] / z * Kc[0, 0] + Kc[0, 2]) * k; v = (C[..., 1] / z * Kc[1, 1] + Kc[1, 2]) * k; ox, oy = (np.arange(many) % side) * R[1], (np.arange(many) // side) * R[0]
        Q = np.stack([u + ox[:, None], v + oy[:, None], z], -1).reshape(-1, 3).astype(np.float32); F = (f[None] + torch.arange(many, device=DEV)[:, None, None] * 8).reshape(-1, 3); bx = T(np.repeat(np.stack([ox, oy, ox + R[1] - 1, oy + R[0] - 1], 1), 12, 0))
        who = draw(Q, F, (side * R[0], side * R[1]), box=bx)[1]; m0 = (who >= 0).view(side, R[0], side, R[1]).transpose(1, 2).reshape(many, R[0], R[1]); m0 = m0 | held[None] if held is not None else m0; a, b = m0 & ok, m1 & ok; iou = (a & b).sum((1, 2)).float() / (a | b).sum((1, 2)).clamp(min=1)
        iou = iou.cpu().numpy(); score = iou - (.6 * np.abs(np.log(np.hypot(P[:, 0], P[:, 1]) / far)) if far else 0); o = np.argsort(-score); keep = [P[i] for i in o[:max(8, many // 12)]]
        if score[o[0]] > best[0]: best = (float(score[o[0]]), P[o[0]].copy(), float(iou[o[0]]))
    return best[1], best[2]

def fitted(c, room, measured, depth_units, say=print, deep=(.5, 1.)):
    """Furniture as one or two blocks fitted to the film outline: the first block takes most of it, a second one what is left (a raised counter, a side cabinet)."""
    lv, height, K = measured['level'], measured['height'], room['K']; V_ = c['view']; Kc = V_.lens(K); share, front = boxy(c, lv)
    if front is None or share < .45: return None
    m = c['mask'] & c['known']; valid = c['known'] & ~(c['front'] & ~c['full']); ys, xs = np.where(m); d = V_.get(depth_units.astype(np.float32), how=cv2.INTER_NEAREST)[ys, xs] * measured['scale']; R = np.stack([(xs - Kc[0, 2]) / Kc[0, 0], (ys - Kc[1, 2]) / Kc[1, 1], np.ones(len(xs))], 1); P = (R * d[:, None]) @ lv.T
    phi = float(np.arctan2(-front[0], -front[2])); e1 = np.array([np.cos(phi), 0, np.sin(phi)]); e2 = np.array([-np.sin(phi), 0, np.cos(phi)]); u, s = P @ e1, P @ e2; W = float(np.ptp(np.percentile(u, [2, 98]))); Dp = float(np.clip(np.ptp(np.percentile(s, [5, 95])), *deep)); top = float(np.percentile(P[:, 1], 3)); mid = e1 * np.median(u) + e2 * (np.percentile(s, 10) + Dp / 2)
    p0 = [mid[0], mid[2], phi, W, Dp, height - top]; sp = [.08 * W, .08 * W, np.radians(4), .06 * W, .2 * Dp, .05 * (height - top)]; boxes = []; left = m.copy(); kept = np.zeros_like(m)
    from draw import draw
    for n in range(2):
        p, iou = fit_box(m, valid, Kc, lv, height, p0, sp, under=kept if n else None, seed=n, least=deep[0], far=float(np.hypot(p0[0], p0[1])))
        if n and iou < first + .01: break                  # a second block must really help
        first = iou if not n else first
        boxes.append(p); C = corners(p, height) @ lv; Pq = np.stack([C[:, 0] / C[:, 2] * Kc[0, 0] + Kc[0, 2], C[:, 1] / C[:, 2] * Kc[1, 1] + Kc[1, 2], C[:, 2]], 1).astype(np.float32); sil = draw(Pq, CUBE, m.shape)[1].cpu().numpy() >= 0; kept |= sil; left = m & ~sil
        say(f"   tömb {n + 1}: {p[3]:.2f} x {p[4]:.2f} x {p[5]:.2f} m, egyezés {iou:.1%}, maradék {left.sum() / m.sum():.0%}")
        if left.sum() < .08 * m.sum(): break
        lys, lxs = np.where(left); q = P[np.isin(np.arange(len(xs)), np.where(left[ys, xs])[0])]
        if len(q) < 50: break
        uu, ss = q @ e1, q @ e2; W2 = float(np.ptp(np.percentile(uu, [5, 95]))) + .05; mid2 = e1 * np.median(uu) + e2 * (np.percentile(ss, 10) + Dp / 2); p0 = [mid2[0], mid2[2], phi, W2, Dp, height - float(np.percentile(q[:, 1], 3))]; sp = [.1 * W2, .1 * W2, np.radians(2), .1 * W2, .2 * Dp, .05 * p0[5]]
    if len(boxes) == 2: boxes = joined(*boxes)
    V, F, src = mesh_of(boxes, height); from pose import outward; F = outward(V * [1, -1, -1], F); return V, F.astype(np.int32), src, dict(boxy=share, pieces=len(boxes))

def joined(a, b):
    """Two blocks of one piece of furniture touch: a gap between them in the plan is closed by the one behind growing forward (or sideways)."""
    phi = a[2]; e1 = np.array([np.cos(phi), 0, np.sin(phi)]); e2 = np.array([-np.sin(phi), 0, np.cos(phi)]); span = lambda p, e, size: (lambda c: (c - size / 2, c + size / 2))(np.array([p[0], 0, p[1]]) @ e)
    a, b = np.array(a, float), np.array(b, float); b[2] = phi
    for e, k in ((e2, 4), (e1, 3)):
        (a0, a1), (b0, b1) = span(a, e, a[k]), span(b, e, b[k])
        if b0 > a1: grow = b0 - a1; b[k] += grow; c = np.array([b[0], 0, b[1]]) - e * grow / 2; b[0], b[1] = c[0], c[2]
        elif a0 > b1: grow = a0 - b1; a[k] += grow; c = np.array([a[0], 0, a[1]]) - e * grow / 2; a[0], a[1] = c[0], c[2]
    return [a, b]

def mesh_of(boxes, height):
    """Blocks as one surface; for every point also where its colour is read: on the seen face itself, or across the block when the face is hidden."""
    out_V, out_F, mirror = [], [], []
    for p in boxes:
        x, z, phi, W, D, Ht = p; e1 = np.array([np.cos(phi), 0, np.sin(phi)]); e2 = np.array([-np.sin(phi), 0, np.cos(phi)]); M = np.stack([e1, [0, 1., 0], e2], 1); cu, cs = np.array([x, 0, z]) @ e1, np.array([x, 0, z]) @ e2; lo, hi = np.array([cu - W / 2, height - Ht, cs - D / 2]), np.array([cu + W / 2, height, cs + D / 2]); Vb, Fb, side = block(lo, hi); L = Vb @ M.T; o = sum(len(v) for v in out_V)
        for f_id in range(6):
            q = side == f_id; ax = f_id // 2; nrm = np.zeros(3); nrm[ax] = 1 if f_id % 2 else -1; w_ = Vb[q].copy()
            if (M @ nrm) @ (-L[q].mean(0)) <= 0: w_[:, ax] = lo[ax] + hi[ax] - w_[:, ax]
            mirror.append((np.where(q)[0] + o, w_ @ M.T))
        out_F.append(Fb + o); out_V.append(L)
    V = np.vstack(out_V); src = V.copy()
    for ix, pts in mirror: src[ix] = pts
    return V, np.vstack(out_F), src
