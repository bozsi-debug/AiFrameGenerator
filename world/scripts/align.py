"""Bends a solid body until its picture lies exactly on the film: outline first, then the relief inside."""
import cv2, numpy as np
from draw import draw
from skin import normals

def relief(depth, K):
    """Surface directions of a measured depth picture (x right, y down, z away)."""
    h, w = depth.shape; d = cv2.bilateralFilter(depth.astype(np.float32), 7, .03 * float(np.median(depth)), 3); u, v = np.meshgrid(np.arange(w), np.arange(h)); P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1).astype(np.float32)
    a = cv2.Sobel(P, cv2.CV_32F, 1, 0, ksize=3); b = cv2.Sobel(P, cv2.CV_32F, 0, 1, ksize=3); n = np.cross(b, a); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; return (n * np.where(n[..., 2:] > 0, -1, 1)).astype(np.float32)

def bend(X, tri, K, mask, depth=None, res=640, rounds=2, limit=.02, smooth=.07):
    """X: points in front of the film camera. Moves them sideways only. Returns new points and how far they moved (share of the size)."""
    ys, xs = np.where(mask); H, W = mask.shape; size = max(np.ptp(ys), np.ptp(xs)) + 1; pad = .18 * size; x0, y0 = xs.min() - pad, ys.min() - pad; s = res / (size + 2 * pad); w, h = int((np.ptp(xs) + 1 + 2 * pad) * s), int((np.ptp(ys) + 1 + 2 * pad) * s); M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    m1 = cv2.warpAffine(mask.astype(np.float32), M, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) > .5; known = cv2.warpAffine(np.ones((H, W), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0; n1 = None
    if depth is not None: n1 = cv2.warpAffine(relief(depth, K), M, (w, h), flags=cv2.INTER_LINEAR)
    sdf = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5); X = X.astype(np.float64).copy(); start = X.copy(); band = res / 9
    for r in range(rounds):
        z = X[:, 2]; P = np.stack([(X[:, 0] / z * K[0, 0] + K[0, 2] - x0) * s, (X[:, 1] / z * K[1, 1] + K[1, 2] - y0) * s, z], 1); N = normals(X.astype(np.float32), tri); zz, who, bc = (a.cpu().numpy() for a in draw(P, tri, (h, w))); m0 = who >= 0
        if not m0.any(): return X, 0
        n0 = np.zeros((h, w, 3), np.float32); n0[m0] = (N[tri[who[m0]]] * bc[m0][..., None]).sum(1)
        g = lambda m: ((np.clip(sdf(m) / band, -1, 1) + 1) * 127).astype(np.uint8); a, b = g(m0), g(m1); b[~known] = a[~known]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(2); dis.setPatchSize(12); dis.setPatchStride(5); flow = dis.calc(a, b, None); wt = np.exp(-(np.minimum(np.abs(sdf(m0)), np.abs(sdf(m1))) / (band * .5)) ** 2).astype(np.float32) * known + 1e-4
        blur = lambda f, w_, q: cv2.GaussianBlur(f * w_[..., None], (0, 0), q) / np.maximum(cv2.GaussianBlur(w_, (0, 0), q), 1e-6)[..., None]; flow = blur(flow, wt, res * smooth)
        if n1 is not None:
            u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); go = np.zeros((h, w), np.float32)
            for l in ((.7, -.5, -.5), (-.7, -.5, -.5)):       # two lamps show the relief from both sides
                shade = lambda n, m: np.where(m, (np.clip(n @ np.array(l, np.float32), -.2, 1) + .2) * 200, 120).astype(np.uint8); A = cv2.GaussianBlur(shade(n0, m0), (0, 0), 1.5); B = cv2.GaussianBlur(shade(n1, m1), (0, 0), 1.5); Bw = cv2.remap(B, u + flow[..., 0], v + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                d2 = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d2.setFinestScale(2); d2.setPatchSize(16); d2.setPatchStride(6); f = d2.calc(A, Bw, None); back = d2.calc(Bw, A, None); err = np.linalg.norm(f + cv2.remap(back, u + f[..., 0], v + f[..., 1], cv2.INTER_LINEAR), axis=-1)
                go_ = (np.exp(-(err / 3) ** 2) * cv2.erode((m0 & m1).astype(np.uint8), np.ones((5, 5)))).astype(np.float32) * np.clip(np.hypot(cv2.Sobel(A.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(A.astype(np.float32), cv2.CV_32F, 0, 1)) / 40, .05, 1); flow = flow + .5 * blur(f, go_ + 1e-3 * wt, res * smooth * .7); go = go + go_
        lim = limit * res; l = np.linalg.norm(flow, axis=-1, keepdims=True); flow = flow * np.minimum(1, lim / np.maximum(l, 1e-6)); fx, fy = (cv2.remap(flow[..., i], P[:, 0].astype(np.float32).reshape(1, -1) if len(P) < 32000 else fold(P[:, 0]), P[:, 1].astype(np.float32).reshape(1, -1) if len(P) < 32000 else fold(P[:, 1]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:len(P)] for i in (0, 1))
        X[:, 0] += fx / s * z / K[0, 0]; X[:, 1] += fy / s * z / K[1, 1]
    return X, float(np.median(np.linalg.norm((X - start)[:, :2], axis=1)) / np.ptp(start[:, 1]))

def fold(x):
    """OpenCV cannot remap rows longer than 32767."""
    n = -(-len(x) // 16384) * 16384; return np.pad(x.astype(np.float32), (0, n - len(x)), 'edge').reshape(-1, 16384)
