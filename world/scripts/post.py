"""Things on a post that the picture cuts off (a scale, a sign, a floor lamp): the post goes on down to the floor as a solid column with a foot. A shape maker draws what it never saw as a sheet of paper."""
import cv2, numpy as np

def narrow(cols, mask, edge, stop):
    """Is what runs over the picture's edge only a post under something wider?"""
    x = np.where(mask.any(0))[0]; return len(cols) and len(cols) < .5 * np.ptp(x) and stop - edge > 1.5 * len(cols)

def paint(c, L, cols, edge, stop, seed=3):
    """Post and foot in the outline and in the picture: the thing's own colour in the shade, round light across, a little wear. Returns (outline, film, lifted picture, foot rows)."""
    m = c['mask']; h, w = m.shape; full = m.copy(); a, b = cols[0], cols[-1] + 1; n = b - a; plate = max(6, int(.035 * (stop - np.where(m.any(1))[0][0]))); out = []; rng = np.random.default_rng(seed); full[edge - 2:stop + 1, a:b] = True; p, q = max(0, int(a - .4 * n)), min(w, int(b + .4 * n)); full[stop - plate:stop + 1, p:q] = True
    x = np.linspace(-1, 1, n); round_ = .82 + .3 * np.clip(1 - (x + .25) ** 2, 0, 1); wear = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.2) * .06 + cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 14) * .7
    for img in (c['img'], L):
        P = img[m].astype(np.float32); lum = P.mean(-1); tone = np.median(P[(lum > np.percentile(lum, 20)) & (lum < np.percentile(lum, 55))], 0); new = img.astype(np.float32).copy(); r = np.arange(edge + 1, stop + 1); new[edge + 1:stop + 1, a:b] = tone * (round_[None, :, None] * np.exp(wear[edge + 1:stop + 1, a:b, None])); new[stop - plate:stop + 1, p:q] = tone * 1.06 * np.exp(wear[stop - plate:stop + 1, p:q, None]); out.append(new.clip(0, 255).astype(np.uint8))
    return full, *out, plate

def column(v, f, top, foot, width, around=8):
    """Replaces everything of the shape (y up) below the height `top` by a column of rounded square section, with a foot plate of height `foot`; the column stands under the middle of what is above."""
    v, f = np.asarray(v, float), np.asarray(f); lo = v[:, 1].min(); keep = (v[f][:, :, 1] > top).any(1); f = f[keep]; used, inv = np.unique(f, return_inverse=True); v = v[used].copy(); f = inv.reshape(-1, 3); v[:, 1] = np.maximum(v[:, 1], top); tall = v[:, 1].max() - lo
    low = v[v[:, 1] < top + .05 * tall]; body = v[v[:, 1] < top + .2 * tall]; mid = .5 * (np.percentile(low[:, [0, 2]], 5, 0) + np.percentile(low[:, [0, 2]], 95, 0)); wide = np.percentile(body[:, [0, 2]], 95, 0) - np.percentile(body[:, [0, 2]], 5, 0); mid_b = .5 * (np.percentile(body[:, [0, 2]], 5, 0) + np.percentile(body[:, [0, 2]], 95, 0)); thin = int(np.argmin(wide)); mid[thin] = mid_b[thin]; half = np.array([.5 * width] * 2); half[thin] = min(.5 * width, max(.5 * wide[thin], .3 * width))
    t = np.linspace(0, 2 * np.pi, 8 * around, endpoint=False); ring = np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .35, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .35], 1); n = len(ring); step = .2 * width; ys = [top + .012 * tall, *np.linspace(top, lo + foot, max(3, int((top - lo - foot) / step)))]; rows = [(y, 1.) for y in ys] + [(lo + foot, 1.75), (lo + .5 * foot, 1.8), (lo, 1.8)]
    V = np.concatenate([np.c_[mid[0] + ring[:, 0] * half[0] * s, np.full(n, y), mid[1] + ring[:, 1] * half[1] * s] for y, s in rows] + [[[mid[0], rows[0][0], mid[1]], [mid[0], lo, mid[1]]]]); i = np.arange(n); j = (i + 1) % n; F = [np.r_[np.c_[a + i, a + j, a + n + i], np.c_[a + j, a + n + j, a + n + i]] for a in range(0, n * (len(rows) - 1), n)]; e = n * len(rows); F += [np.c_[j, i, np.full(n, e)], np.c_[e - n + i, e - n + j, np.full(n, e + 1)]]
    F = np.concatenate(F); X = V[F]; F = F if np.einsum('ij,ij->i', X[:, 0], np.cross(X[:, 1], X[:, 2])).sum() > 0 else F[:, ::-1]; return np.r_[v, V], np.r_[f, F + len(v)]
