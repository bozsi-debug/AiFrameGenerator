"""Thin things that stand free in a place (rope posts, stands, poles) and what hangs between them. They are too thin for the first look; the measured distance shows them, SAM 2.1 draws them."""
import cv2, numpy as np
from scipy import ndimage as ndi
ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)

def slim(near, W):
    """Where something thin is nearer than what is left and right of it."""
    k = int(.045 * W) | 1; n = near.astype(np.float32); back = cv2.morphologyEx(n, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)); return back / np.maximum(n, 1e-6)

def slender(m):
    """A thing that may be a post itself: small, high and thin."""
    ys, xs = np.where(m); return len(ys) > 0 and len(ys) < .006 * m.size and np.ptp(ys) > 1.9 * np.ptp(xs)

def find(F, room, share=.02):
    """Returns outlines of free-standing thin things: (mask, how upright)."""
    from objects import masks_at
    img, near = room['furnished'], room['depth_things']; H, W = img.shape[:2]; own = np.any(list(room['people']) + [m for m in room['things'] if not slender(m)] or [np.zeros((H, W), bool)], 0); rel = slim(near, W); a, b = img.astype(np.float32), room['plate'].astype(np.float32); ch = cv2.GaussianBlur(np.abs(np.log((a + 8) / (b + 8))).mean(-1), (0, 0), 1.) > .12; seed = ((rel > 1.05) | ch) & ~cv2.dilate(own.astype(np.uint8), ball(4)).astype(bool); d = ndi.distance_transform_edt(seed); peak = (d == ndi.maximum_filter(d, 15)) & (d > 1.5); ys, xs = np.where(peak); o = np.argsort(-rel[ys, xs])[:160]; pts = [(int(xs[i]), int(ys[i])) for i in o]; keep = []
    if not pts: return [], seed
    big = cv2.resize(img, None, fx=1, fy=1); cand = []
    for m, q, p in masks_at(F, big, pts):
        n = m.sum()
        if q < .7 or n > share * H * W or n < 60: continue
        l, k = ndi.label(m); m = l == l[p[1], p[0]] if l[p[1], p[0]] else l == np.bincount(l.ravel())[1:].argmax() + 1; ys, xs = np.where(m); h, w = np.ptp(ys) + 1, np.ptp(xs) + 1; r = float(np.median(rel[m])); on = float((ch[m] | (rel[m] > 1.04)).mean())
        cand.append((m, q, int(m.sum()), h / w, r, on))
    cand.sort(key=lambda c: -c[2] * c[1])
    for c in cand:
        if c[5] < .45 or any((c[0] & k[0]).sum() > .4 * min(c[2], k[2]) for k in keep): continue
        keep.append(c)
    return keep, seed

if __name__ == '__main__':
    import pickle, sys, turns; from people import Finder; from figcut import square_lens
    with turns.card(quick=True):
        F = Finder(); F.det.cpu()
        for n in sys.argv[1:]:
            r = square_lens(pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']); K, seed = find(F, r); o = (255 * (r['furnished'] / 255.) ** .6).astype(np.uint8); s = o.copy(); s[seed] = [0, 255, 0]; rng = np.random.default_rng(3)
            for i, (m, q, a, t, near, on) in enumerate(K): o[m] = o[m] * .3 + rng.integers(60, 255, 3) * .7; y, x = [int(v.mean()) for v in np.where(m)]; cv2.putText(o, str(i), (x, y), 0, .6, (255, 255, 0), 2); print(n, i, 'area', a, 'tall/wide', round(t, 2), 'near', round(near, 3), 'on', round(on, 2), 'q', round(q, 2))
            cv2.imwrite(f'sheets/posts_{n}.png', np.vstack([o, s])[..., ::-1])
