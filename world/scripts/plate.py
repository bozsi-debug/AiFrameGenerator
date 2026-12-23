"""Second look at the bare place, at the film's own size: film pixels come back wherever nothing stood in front, small leftovers (rope posts, bases, shadows) go, and the painted parts get sharp."""
import cv2, numpy as np
from blur import wide
from PIL import Image
from scipy import ndimage as ndi
ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
grow = lambda m, r: cv2.dilate(m.astype(np.uint8), ball(r)) > 0
soft = lambda m, s: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)[..., None]
def differ(a, b, s=1.5):
    """How different two pictures look; film grain alone does not count."""
    return cv2.GaussianBlur(np.abs(cv2.GaussianBlur(np.log((a.astype(np.float32) + 12) / (b.astype(np.float32) + 12)), (0, 0), 1.2 + s / 2)).mean(-1), (0, 0), .7 * s)

def meet(new, film, hole, width=.03):
    """The painted part takes the film's tone where both touch; this fades out towards its middle, so no step shows."""
    H, W = hole.shape; w = width * W; ring = (grow(hole, max(4, round(.008 * W))) & ~grow(hole, 1)).astype(np.float32); c = np.clip(np.log((film.astype(np.float32) + 8) / (new.astype(np.float32) + 8)), -.6, .6); out = np.zeros_like(c); tot = np.zeros((H, W, 1), np.float32)
    for s in (w / 6, w / 2.5, w): b = wide(ring, s)[..., None]; v = wide(c * ring[..., None], s) / np.maximum(b, 1e-5); k = np.clip(b * 12, 0, 1) * (1 - tot); out += v * k; tot += k
    d = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 5)[..., None]; return ((new.astype(np.float32) + 8) * np.exp(out * np.exp(-d / w)) - 8).clip(0, 255)

def level(new, old, calm, s=40):
    """Large colours of `new` follow `old` where nothing changed."""
    w = calm.astype(np.float32); lo = lambda x: wide(x.astype(np.float32) * w[..., None], s) / np.maximum(wide(w, s), 1e-3)[..., None]; return (new.astype(np.float32) * ((lo(old) + 4) / (lo(new) + 4)).clip(.6, 1.6)).clip(0, 255)

def tuned(new, film, hole, s=.022, rounds=4):
    """The painter also changes light and contrast a little. Where both pictures show the same thing, a smooth local curve per colour leads back to the film's tones; things that were removed do not fit any curve and stay out of it."""
    H, W = hole.shape; q = 4; size = (W // q, H // q); d = lambda x: cv2.resize(x, size, interpolation=cv2.INTER_AREA); n, f = np.log(new.astype(np.float32) + 8), np.log(film.astype(np.float32) + 8); free = (~hole).astype(np.float32); w = free.copy(); r = s * W / q
    def fit(w):
        g = lambda x, r=r: cv2.GaussianBlur(x, (0, 0), r); A = B = 0.; tot = np.zeros((*size[::-1], 1), np.float32); W3 = np.repeat(w[..., None], 3, 2)
        S0, Sn, Sf, Snn, Snf = [d(x) for x in (W3, W3 * n, W3 * f, W3 * n * n, W3 * n * f)]
        for k in (1., 3., 9.):                               # near neighbours first, farther ones where those are missing
            m = [g(x, r * k) for x in (S0, Sn, Sf, Snn, Snf)]; c = np.maximum(m[0], 1e-6); mn, mf = m[1] / c, m[2] / c; a = np.clip((m[4] / c - mn * mf + .004) / (m[3] / c - mn * mn + .004), .5, 2.); b = mf - a * mn; t = np.clip(m[0][..., :1] * 4 - .4, 0, 1) * (1 - tot); t = t if k < 9 else 1 - tot; A, B, tot = A + a * t, B + b * t, tot + t
        up = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR); return up(A) * n + up(B)
    for _ in range(rounds): p = fit(w); e = np.abs(cv2.GaussianBlur(p - f, (0, 0), 2.)).max(-1); w = free * np.exp(-(e / max(.1, float(np.percentile(e[~hole], 50)) * 2)) ** 2)
    return (np.exp(p) - 8).clip(0, 255)

def holes(room):
    """What the camera could not see: everybody and everything that was taken out, with a seam."""
    H, W = room['full'].shape[:2]; m = np.any(list(room['people']) + list(room['things']) or [np.zeros((H, W), bool)], 0); m = grow(m, max(4, round(.0045 * W))); gap = ndi.binary_fill_holes(cv2.morphologyEx(np.pad(m, 60).astype(np.uint8), cv2.MORPH_CLOSE, ball(max(4, W // 110)))[60:-60, 60:-60] > 0) & ~m; lab, k = ndi.label(gap); n = np.bincount(lab.ravel(), minlength=k + 1); return m | (gap & (n[lab] < .004 * H * W))      # small gaps between things only show more things

def again(flux, room, extra=None, seed=4, say=lambda s: None):
    """Returns the new bare picture, the hidden part, and the outlines of small things that were removed only now."""
    film, first = room['full'], room['plate']; H, W = film.shape[:2]; hole = holes(room) | (extra if extra is not None else False); a = soft(hole, 3.); base = (film * (1 - a) + meet(first, film, hole) * a).clip(0, 255).astype(np.uint8)
    n = max(1, int(np.ceil((W * H / 2**20) / .84))) if W > H else 1; w = min(W, int(np.ceil((W / n + (0 if n == 1 else .16 * W)) / 16)) * 16); xs = np.linspace(0, W - w, n).round().astype(int); out = np.zeros((H, W, 3), np.float32); tot = np.full((H, W, 1), 1e-6, np.float32); size = (w // 16 * 16, round(H / 16) * 16)
    for i, x in enumerate(xs):
        t = base[:, x:x + w]; new = np.asarray(flux('bare_again', [Image.fromarray(t).resize(size, Image.LANCZOS)], size, seed=seed).resize((w, H), Image.LANCZOS)); d = differ(new, t, 3); calm = d < np.percentile(d, 55); new = level(new, t, calm); mid = [xs[i - 1] + w if i else 0, xs[i + 1] if i + 1 < n else W]; l = np.clip((np.arange(x, x + w) - (x + mid[0]) / 2 + 12) / 24, 0, 1) if i else 1.; r = np.clip(((mid[1] + x + w) / 2 - np.arange(x, x + w) + 12) / 24, 0, 1) if i + 1 < n else 1.; k = (np.ones(w) * l * r)[None, :, None].astype(np.float32); out[:, x:x + w] += new * k; tot[:, x:x + w] += k; say(f'háttér tisztítása {i + 1}/{n}')
    out /= tot; return joined(film, out, hole)

def joined(film, out, hole, limit=.085):
    """The cleaned picture wherever it differs from the film (things, their shadows, their mirror images); the film's own pixels, with their fine grain, everywhere else."""
    W = film.shape[1]; out = tuned(out, film, hole); d = differ(out, film, 2.5); near = grow(hole, max(6, W // 120)); ch = ((d > limit) | near & (d > .5 * limit) | hole).astype(np.uint8); ch = cv2.morphologyEx(cv2.morphologyEx(ch, cv2.MORPH_CLOSE, ball(max(5, W // 200))), cv2.MORPH_OPEN, ball(3)) > 0; lab, k = ndi.label(~ch); n = np.bincount(lab.ravel()); few = np.isin(lab, np.where(n < .0025 * film.shape[0] * W)[0]) & ~ch; take = grow(ch | few | hole, 4)
    a = soft(take, 3.); return (film * (1 - a) + out * a).clip(0, 255).astype(np.uint8), take, out.clip(0, 255).astype(np.uint8)

def show(n, r, p, take, out):
    o = p.copy(); o[take] = o[take] * .7 + np.array([0, 70, 0]); g = lambda x: (255 * (x / 255.) ** .7).astype(np.uint8); cv2.imwrite(f'sheets/plate_{n}.png', g(np.vstack([out, p, o]))[..., ::-1]); cv2.imwrite(f'out/plate2_{n}.png', out[..., ::-1]); print(n, f'{take.mean():.0%} new', flush=True)

if __name__ == '__main__':
    import pickle, sys, turns; from flux import Flux
    with turns.card():
        F = Flux()
        for n in sys.argv[1:]:
            r = pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']; p, take, out = again(F, r, say=lambda s: print(s, flush=True)); show(n, r, p, take, out)
