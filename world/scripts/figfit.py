"""Puts a solid body exactly onto its film picture: turn and place first, then gentle bending, then true size and the floor."""
import cv2, numpy as np
from blur import wide
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags, identity
from scipy.spatial import cKDTree
from draw import draw, T, DEV
from skin import normals
from pose import project, solve

def silhouette(P, tri, size): return draw(P, tri, size)[1].cpu().numpy() >= 0
def agree(a, b, valid): a, b = a & valid, b & valid; return float((a & b).sum() / max(1, (a | b).sum()))

def rim(m, soft=3.):
    """Points on the edge of an outline with their outward directions."""
    q = m.astype(np.uint8); e = (q > 0) & (cv2.erode(q, np.ones((3, 3), np.uint8), borderValue=0) == 0); y, x = np.where(e); g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(g, cv2.CV_32F, 0, 1)[y, x]; n = -np.stack([gx, gy], 1); return np.stack([x, y], 1).astype(np.float64), n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)

def bending(v, f):
    """Bending energy of a surface: how much a displacement differs from the mean of its neighbours."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = len(v); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = A + A.T; A.data[:] = 1; L = identity(n) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; return (L.T @ L).tocsc()

def calm(D, f, rounds=14):
    """Displacements without steps from point to point, or the skin would get rough."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = len(D); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = A + A.T; A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds): D = .4 * D + .6 * (A @ D)
    return D

def powers(v, degree):
    c = (v.min(0) + v.max(0)) / 2; q = (v - c) / np.ptp(v, 0).max() * 2; B = [np.ones(len(v))] + [q[:, i] for i in range(3)]
    if degree > 1: B += [q[:, i] * q[:, j] for i in range(3) for j in range(i, 3)]
    if degree > 2: B += [q[:, i] * q[:, j] * q[:, k] for i in range(3) for j in range(i, 3) for k in range(j, 3)]
    return np.stack(B, 1)

def bend(X, tri, K, mask, valid, rigid=False, rounds=10, stiff=(1e6, 8000.), reach=(.05, .02), extra=None, coarse=5000):
    """A large body is bent through a coarser copy of itself; every point follows its nearest coarse points."""
    if len(X) > 1.3 * coarse and not rigid:
        import fast_simplification; v2, f2 = fast_simplification.simplify(X.astype(np.float32), tri.astype(np.int32), 1 - coarse / len(X)); v2 = v2.astype(np.float64); d, j = cKDTree(v2).query(X, 12); w = np.exp(-(d / (.6 * d[:, 5:6] + 1e-6 * np.ptp(X, 0).max())) ** 2); w /= w.sum(1, keepdims=True)
        Y2, a, b, m = bend(v2, f2.astype(np.int64), K, mask, valid, rigid, rounds, stiff, reach, extra, coarse); P0, P2, Q2 = project(X, K), project(v2, K), project(Y2, K); D = calm(((Q2 - P2)[:, :2][j] * w[..., None]).sum(1), tri); P = P0.copy(); P[:, :2] += D; Y = X.copy(); Y[:, 0] = (P[:, 0] - K[0, 2]) / K[0, 0] * X[:, 2]; Y[:, 1] = (P[:, 1] - K[1, 2]) / K[1, 1] * X[:, 2]; h, w_ = mask.shape; return Y, agree(silhouette(P0, tri, (h, w_)), mask, valid), agree(silhouette(P, tri, (h, w_)), mask, valid), m
    if callable(extra) and getattr(extra, 'maker', False): extra = extra(X, tri)
    return _bend(X, tri, K, mask, valid, rigid, rounds, stiff, reach, extra)

def _bend(X, tri, K, mask, valid, rigid=False, rounds=16, stiff=(1e6, 8000.), reach=(.05, .02), extra=None):
    """Moves the points of a body sideways in the picture until its outline lies on the film's. A person bends like a soft surface, a thing only as a whole (its straight edges stay straight).
    `extra(P, D)` may add pairs from inside the outline. Returns points, agreement before and after, and the largest move as a share of the height."""
    from scipy.sparse.linalg import splu
    h, w = mask.shape; P0 = project(X, K); tall = float(np.ptp(np.where(mask.any(1))[0])); size = (h, w); q1, n1 = rim(mask); ok1 = cv2.erode(valid.astype(np.uint8), np.ones((5, 5)))[q1[:, 1].astype(int), q1[:, 0].astype(int)] > 0; q1, n1 = q1[ok1], n1[ok1]; lam = .06 * tall; tree1 = cKDTree(np.c_[q1, lam * n1]); D = np.zeros((len(X), 2)); before = agree(silhouette(P0, tri, size), mask, valid); best = (before, D.copy())
    if len(q1) < 20: return X.copy(), before, before, 0.      # the film shows nothing of its outline: there is nothing to bend it to
    E = None if rigid else bending(X, tri); B = powers(X, 2) if rigid else None; vok = cv2.erode(valid.astype(np.uint8), np.ones((5, 5))) > 0
    for r in range(rounds):
        t = r / max(1, rounds - 1); P = P0.copy(); P[:, :2] += D; z, who, bc = (a.cpu().numpy() for a in draw(P, tri, size)); m0 = who >= 0; now = agree(m0, mask, valid)
        if now > best[0]: best = (now, D.copy())
        q0, n0 = rim(m0); i0 = q0.astype(int); keep = vok[i0[:, 1], i0[:, 0]]; q0, n0, i0 = q0[keep], n0[keep], i0[keep]
        if len(q0) < 20: break
        c = tri[who[i0[:, 1], i0[:, 0]]]; near = c[np.arange(len(c)), bc[i0[:, 1], i0[:, 0]].argmax(1)]; tau = tall * (reach[0] * (1 - t) + reach[1] * t)
        d1, j1 = tree1.query(np.c_[q0, lam * n0]); d2, j2 = cKDTree(np.c_[q0, lam * n0]).query(np.c_[q1, lam * n1]); idx = np.r_[near, near[j2]]; move = np.r_[q1[j1] - q0, q1 - q0[j2]]; wt = np.exp(-(np.r_[d1, d2] / tau) ** 2)
        # Along the outline a point may slide: only the part across the edge is certain.
        nn = np.r_[n1[j1], n1]; across = (move * nn).sum(1, keepdims=True) * nn; move = across + .3 * (move - across)
        if extra is not None: i_, m_, w_ = extra(P, z, who); idx, move, wt = np.r_[idx, i_], np.r_[move, m_], np.r_[wt, w_]
        W = np.bincount(idx, wt, len(X)); goal = np.stack([np.bincount(idx, wt * (D[idx, k] + move[:, k]), len(X)) for k in range(2)], 1)
        if rigid:
            A = B.T @ (B * W[:, None]); A[np.diag_indices(len(A))] += W.sum() * np.r_[1e-6, np.full(3, 2e-4), np.full(A.shape[0] - 4, 2e-2)]; D = B @ np.linalg.solve(A, B.T @ goal)
        else:
            a = np.exp(np.log(stiff[0]) * (1 - t) + np.log(stiff[1]) * t) * W.sum() / len(X) * 1.; D = splu((a * E + diags(W + 1e-4 * W.mean())).tocsc()).solve(goal)
    P = P0.copy(); P[:, :2] += D; now = agree(silhouette(P, tri, size), mask, valid)
    if now < best[0] - .002: now, D = best
    P = P0.copy(); P[:, :2] += D; Y = X.copy(); Y[:, 0] = (P[:, 0] - K[0, 2]) / K[0, 0] * X[:, 2]; Y[:, 1] = (P[:, 1] - K[1, 2]) / K[1, 1] * X[:, 2]; return Y, before, now, float(np.percentile(np.linalg.norm(D, axis=1), 99) / tall)

def inside(K, mask, relief, share=.25, points=2500):
    """Pairs from inside the outline: where the relief of the body and the measured relief of the picture show the same nose, lapel or fold, the body follows. Returns a maker for `bend`."""
    def make(X, tri): return _inside(X, tri, K, mask, relief, share, points)
    make.maker = True; return make

def _inside(X, tri, K, mask, relief, share, points):
    N = normals(X.astype(np.float32), tri); h, w = mask.shape; tall = float(np.ptp(np.where(mask.any(1))[0])); rng = np.random.default_rng(1); lamps = [np.array(l, np.float32) / np.linalg.norm(l) for l in ((.8, -.3, -.5), (-.8, -.3, -.5), (0, .85, -.5))]; core = cv2.erode(mask.astype(np.uint8), np.ones((9, 9))) > 0
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); s = max(.8, .004 * tall)
    def shade(n, m, l): a = np.clip(n @ l, 0, 1); a = cv2.GaussianBlur(np.where(m, a, 0).astype(np.float32), (0, 0), s) / np.maximum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), s), .02); return a
    def even(a, m): q = .05 * tall; wt = m.astype(np.float32); low = np.maximum(wide(wt, q), .02); lo = lambda x: wide(x * wt, q) / low; d = a - lo(a); return np.where(m, 128 + 70 * d / (np.sqrt(lo(d * d)) + .03), 128).clip(0, 255).astype(np.uint8)
    measured_ = [even(shade(relief, mask, l), mask) for l in lamps]
    def pairs(P, z, who):
        m0 = who >= 0; n0 = np.zeros((h, w, 3), np.float32); n0[m0] = N[tri[who[m0]]].mean(1); n0 /= np.linalg.norm(n0, axis=-1, keepdims=True) + 1e-6; both = m0 & core; flow, conf = np.zeros((h, w, 2), np.float32), np.full((h, w), 1e-6, np.float32)
        for l, B in zip(lamps, measured_):
            A = even(shade(n0, m0, l), m0); d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setFinestScale(1); d.setPatchSize(16); d.setPatchStride(5); f = d.calc(A, B, None); g = d.calc(B, A, None); err = np.linalg.norm(f + cv2.remap(g, u + f[..., 0], v + f[..., 1], cv2.INTER_LINEAR), axis=-1); a, b = A.astype(np.float32) - 128, cv2.remap(B, u + f[..., 0], v + f[..., 1], cv2.INTER_LINEAR).astype(np.float32) - 128; q = .02 * tall; bl = lambda x: wide(x, q); like = bl(a * b) / np.sqrt(bl(a * a) * bl(b * b) + 60); c = (np.exp(-(err / (.004 * tall)) ** 2) * np.clip((like - .55) / .3, 0, 1) * both * (np.linalg.norm(f, axis=-1) < .05 * tall)).astype(np.float32); flow += f * c[..., None]; conf += c
        flow /= conf[..., None]; y, x = np.where(conf > .3)
        if len(y) < 50: return np.zeros(0, int), np.zeros((0, 2)), np.zeros(0)
        k = rng.choice(len(y), min(points, len(y)), replace=False); y, x = y[k], x[k]; c = tri[who[y, x]]; near = c[np.arange(len(c)), rng.integers(0, 3, len(c))]; return near, flow[y, x].astype(np.float64), share * np.minimum(conf[y, x], 1.5)
    return pairs
