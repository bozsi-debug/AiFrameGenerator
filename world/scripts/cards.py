"""Makes the upright pieces of an open place into surfaces with a picture and an outline: houses flat, trees and bushes round, all standing on the ground."""
import cv2, numpy as np
from scipy import ndimage as ndi
import kinds, pieces as pc
from pieces import G, FAR

class Look:
    """Colours by direction: from the film picture where it reaches, else from the painted ball."""
    def __init__(self, B, bare, K, L, hole=None):      # hole: directions (on the map) where the film picture does not count any more
        self.hole = None if hole is None else cv2.GaussianBlur(np.concatenate([hole[:, -4:], hole, hole[:, :4]], 1).astype(np.float32), (0, 0), .7)
        self.ball = B.tex.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(); self.bare, self.K, self.L = bare, K, np.asarray(L, np.float32); self.H, self.W = self.ball.shape[:2]; self.fh, self.fw = bare.shape[:2]
    def dirs(self, az, el): return np.stack([np.sin(az) * np.cos(el), -np.sin(el), np.cos(az) * np.cos(el)], -1).astype(np.float32)
    def film_place(self, d): c = d @ self.L; z = np.maximum(c[..., 2], 1e-4); u = c[..., 0] / z * self.K[0, 0] + self.K[0, 2]; v = c[..., 1] / z * self.K[1, 1] + self.K[1, 2]; e = np.minimum(np.minimum(u, self.fw - 1 - u), np.minimum(v, self.fh - 1 - v)); return u, v, np.where(c[..., 2] > .05, e, -1e9)
    def pixels(self, az, el):
        """Picture points per radian there: many in the film, fewer in the painted surroundings."""
        _, _, e = self.film_place(self.dirs(az, el)); return np.where(e > 4, float(self.K[1, 1]), 700.)
    def __call__(self, az, el, use_film=True):
        x = ((az / np.pi + 1) / 2 * self.W - .5) % self.W; y = (pc.UP - np.degrees(el)) / (pc.UP + pc.DOWN) * self.H - .5; k = 8; t = getattr(self, 'wide', None)
        if t is None: t = self.wide = np.concatenate([self.ball[:, -k:], self.ball, self.ball[:, :k]], 1)
        out = grab(t, x + k, y)
        if use_film:
            u, v, e = self.film_place(self.dirs(az, el)); a = np.clip((e - 3) / 14, 0, 1)[..., None]
            if self.hole is not None: h, w = self.hole.shape; a = a * (1 - np.clip(2 * grab(self.hole, ((az / np.pi + 1) / 2 * (w - 8) - .5) % (w - 8) + 4, (pc.UP - np.degrees(el)) / (pc.UP + pc.DOWN) * h - .5), 0, 1))[..., None]
            if a.max() > 0: out = out * (1 - a) + grab(self.bare, np.clip(u, 0, self.fw - 1), np.clip(v, 0, self.fh - 1)) * a
        return out.astype(np.float32)

def grab(img, x, y, how=cv2.INTER_LINEAR):
    """cv2.remap for pictures wider than it can take."""
    x, y = x.astype(np.float32), y.astype(np.float32); x0 = max(0, int(np.floor(x.min())) - 3); x1 = min(img.shape[1], int(np.ceil(x.max())) + 4); y0 = max(0, int(np.floor(y.min())) - 3); y1 = min(img.shape[0], int(np.ceil(y.max())) + 4)
    return cv2.remap(img[max(0, min(y0, img.shape[0] - 1)):max(y1, 1), x0:x1], x - x0, y - y0, how, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

def matte(img, soft, r=9, eps=3e-4):
    """Outline at the full size of the picture: the soft mask is drawn along the borders in the colours."""
    k = min(1., 1400 / max(img.shape[:2])); I = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255; m = cv2.resize(soft.astype(np.float32), (I.shape[1], I.shape[0]), interpolation=cv2.INTER_LINEAR); a = kinds.guided(I, m, r, eps); a = np.clip((a - .5) * 1.7 + .5, 0, 1); return cv2.resize(a.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

def keyed(img, a, sky):
    """Leaves against the sky: a pixel as bright as the sky behind it is sky. a: outline so far; sky: colours of the sky alone."""
    near = cv2.dilate((sky.max(-1) > 0).astype(np.uint8), np.ones((3, 3))) > 0; inside = a > .95
    if inside.sum() < 50: return a
    lum = lambda x: x @ np.array([.3, .59, .11], np.float32); leaf = float(np.percentile(lum(img)[inside], 35)); B = lum(sky); k = np.clip((B - lum(img)) / np.maximum(B - leaf, 12), 0, 1); return np.where(B > leaf + 25, np.minimum(np.maximum(a, 0), np.clip(k * 1.25 - .1, 0, 1)), a)

def bleed(img, a):
    """Under the outline's edge the colours of the inside go on, so no rim of the background shows."""
    w = np.clip((a - .75) * 4, 0, 1).astype(np.float32); out = img * w[..., None]; left = w.copy()
    for s in (2, 6, 20, 60):
        g = pc.soft(w, s); c = pc.soft(img * w[..., None], s) / np.maximum(g, 1e-4)[..., None]; f = np.clip(g * 8, 0, 1) * (1 - left); out += c * f[..., None]; left += f
    return np.where(left[..., None] > .02, out / np.maximum(left, .02)[..., None], img)

def stilt(part, T, el, h, most=.5):
    """The top of a mast whose lower part was taken for the house behind it: its shaft goes on down to the ground. Returns the mask and the fold for its picture, or None when it stands already."""
    H, W = part.shape; r = np.where(part.any(1))[0]; low = int(r[-1]); d = float(np.exp(np.median(T[part]))) * float(np.cos(np.median(el[np.where(part)[0]]))); air = h + d * np.tan(el[low])
    if air < most: return None
    foot = int(np.clip((pc.UP + np.degrees(np.arctan(h / d))) / (pc.UP + pc.DOWN) * H, low + 1, H - 2)); half = part[low - max(4, len(r) // 2):low + 1]; c = np.where(half.sum(0) > .4 * half.shape[0])[0]; c = c if len(c) else np.array([int(half.sum(0).argmax())]); c = c if len(c) > 2 else np.arange(c[0] - 1, c[0] + 2) % W; m = part.copy(); n = part[:, c].sum(0).max(); own = np.full(len(c), int(np.median([np.where(part[:, x])[0][-1] if part[:, x].any() else low for x in c])))
    for x, y in zip(c, own): m[y:foot + 1, x] = True
    fold = np.full(W, float(H)); fold[c] = own - 1.; return m, (fold, np.full(W, max(3., .3 * n)))

def stump(part, off=.25):
    """What looks out from behind a nearer column: its foot does not stand under its shaft, or no line goes through it from top to bottom."""
    y, x = np.where(part); x = (x - x[0] + part.shape[1] // 2) % part.shape[1]; h = np.ptp(y) + 1; w = np.ptp(x) + 1; u = (y - y.min()) / h; foot, shaft = x[u > .85], x[(u > .3) & (u < .7)]; return w > 5 and (h > 2 * w and np.bincount(x).max() < .88 * h or len(shaft) < 3 or len(foot) > 2 and abs(foot.mean() - shaft.mean()) > off * w)

def go_down(mask, T, t, g, most=18, el=None, h=None, near=.05, trunk=False):
    """A tree whose lower part is hidden by something nearer (a roof, a wall) goes on behind it; a house (h: height of the camera, el: elevation of the rows) down to the ground. Returns distances, mask and for every column the row where its picture is folded."""
    H, W = mask.shape; rows = np.arange(H)[:, None]; low = np.where(mask.any(0), H - 1 - mask[::-1].argmax(0), -1); c = np.where((low > 0) & (low < H - 6))[0]; fold = np.full(W, float(H)); out = mask.copy(); num = mask.sum(0); hid = np.zeros(W, bool)
    under = low[c] + 3; hid[c] = np.isin(g[under, c], [G['build'], G['thin'], G['thing'], G['plant']]) & (t[under, c] < T[low[c], c] - near); hid = ndi.binary_opening(hid, np.ones(5))
    if not hid.any(): return T, mask, None
    n = np.where(hid, np.minimum(most, .7 * num), 0)
    if h is not None and trunk:                                # the crown of a tree gets a trunk under its middle
        far = np.exp(T[low.clip(0), np.arange(W)]) * np.cos(el[low.clip(0)]); foot = (pc.UP + np.degrees(np.arctan(h / np.maximum(far, .5)))) / (pc.UP + pc.DOWN) * H; at = np.where(hid)[0]; mid = int(at[len(at) // 2]); wide = max(1, round(.05 * mask.any(0).sum())); x = np.arange(mid - wide, mid + wide + 1) % W; x = x[low[x] > 0]; n[x] = np.clip(foot[x] - low[x], n[x], 150)
    elif h is not None: far = np.exp(T[low.clip(0), np.arange(W)]) * np.cos(el[low.clip(0)]); foot = (pc.UP + np.degrees(np.arctan(h / np.maximum(far, .5)))) / (pc.UP + pc.DOWN) * H; n = np.where(hid & (num > 3), np.clip(foot - low, 0, 110), 0)
    add = (rows > low[None]) & (rows <= low[None] + n[None]) & hid[None]; T = np.where(add, T[low.clip(0), np.arange(W)][None], T); fold[hid] = low[hid] - 1.; much = np.maximum(ndi.minimum_filter1d(np.where(num > 0, num, H), 9, mode='wrap') * (.35 if h is not None and not trunk else 1.), 3.); return T, mask | add, (fold, much)

def gaps(part, T, t, g, near=0., most=.75, small=400):
    """Where something far away stands in front of the middle of a wall: the wall goes on behind it, between what is seen of it above and below, or left and right."""
    W = part.shape[1]; wide = np.concatenate([part, part[:, :W // 2]], 1); before = lambda m, ax: np.maximum.accumulate(m, ax); above, below = before(part, 0), before(part[::-1], 0)[::-1]; left, right = before(wide, 1)[:, :W], before(wide[:, ::-1], 1)[:, ::-1][:, :W]
    i = ndi.distance_transform_edt(~part, return_distances=False, return_indices=True); T_ = np.where(part, T, T[tuple(i)]); mid = (above & below | left & right & above) & ~part & np.isin(g, [G['thin'], G['thing'], G['plant']]) & (t < T_ - near)
    mid = ndi.binary_opening(mid, np.ones((2, 2))) & ~part; lab, n = ndi.label(mid); rim = np.zeros((2, n + 1))      # a chimney against the sky has no wall behind it
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): o, q = np.roll(lab, (dy, dx), (0, 1)), lab == 0; k = (o > 0) & q; rim += np.stack([np.bincount(o[k], minlength=n + 1), np.bincount(o[k & np.isin(g, [G['sky'], G['far']])], minlength=n + 1)])
    mid &= (rim[1] < .2 * np.maximum(rim[0], 1))[lab]; mid = mid if 12 < mid.sum() < most * part.sum() else np.zeros_like(part); lab, n = ndi.label(ndi.binary_fill_holes(part | mid) & ~part & ~mid); size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0
    return mid | ((size > 0) & (size < small))[lab]           # and a crumb of anything else in the middle of a wall is no window through the house

def wiped(look, holes, g, most=8, pad=40):
    """The same ball with the plants and things in front of the walls taken out of the picture, for the walls behind them. Around every hole a window of its own."""
    import copy; from build import fill; H, W = holes.shape; k = look.H / H; out = copy.copy(look); out.ball = look.ball.copy(); out.wide = None; del out.wide; off = ndi.binary_dilation(np.isin(g, [G['thin'], G['thing'], G['plant'], G['person']]), np.ones((3, 3)), iterations=2); lab, n = ndi.label(ndi.binary_dilation(holes, np.ones((3, 3)), iterations=6)); size = ndi.sum(holes, lab, range(1, n + 1)) if n else []; done = 0
    for i in np.argsort(-np.asarray(size))[:most]:
        ys, xs = np.where(lab == i + 1); y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad); edges = list(range(xs.min(), xs.max() + 1, 300))
        for a in edges:
            b = min(a + 300, xs.max() + 1); xa, xb = max(0, a - pad), min(W, b + pad); s = np.s_[int(y0 * k):int(y1 * k), int(xa * k):int(xb * k)]; img = out.ball[s]; h, w = img.shape[:2]; f = min(1., 900 / max(h, w)); size_ = (max(64, round(w * f / 8) * 8), max(64, round(h * f / 8) * 8)); m = cv2.resize(off[y0:y1, xa:xb].astype(np.uint8), size_, interpolation=cv2.INTER_NEAREST) > 0
            if not m.any() or m.mean() > .9: continue
            new = cv2.resize(np.asarray(fill(cv2.resize(img, size_, interpolation=cv2.INTER_AREA), m)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); keep = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (w, h)), (0, 0), 1.5)[..., None]; ramp = np.ones(w, np.float32); q = int(pad * k * .5)
            if a > xs.min(): ramp[:q] = 0
            out.ball[s] = (img * (1 - keep * ramp[None, :, None]) + new * keep * ramp[None, :, None]).clip(0, 255).astype(np.uint8); done += 1
    if look.hole is not None or done: h_ = off & ndi.binary_dilation(holes, np.ones((3, 3)), iterations=8); extra = cv2.GaussianBlur(np.concatenate([h_[:, -4:], h_, h_[:, :4]], 1).astype(np.float32), (0, 0), .7); out.hole = extra if look.hole is None else np.maximum(look.hole, extra)
    return out, done

def one_colour(look, a, el, f, much, q, differ=26.):
    """How far above the edge `f` a wall keeps its colour, column by column: only that much of it is folded down, no roof and no window frame."""
    k = np.arange(0, int(np.ceil(much.max())) + 1, .5)[:, None]; C = look(np.repeat(a[None], len(k), 0), el(f[None] - k)).astype(np.float32); d = np.abs(C - C[2:7].mean(0)).max(-1); d = ndi.uniform_filter1d(d, max(3, int(3 * q)), axis=1); bad = d > differ; bad[:5] = False; first = np.where(bad.any(0), k[bad.argmax(0), 0], 1e9); first = ndi.minimum_filter1d(first, max(3, int(5 * q))); return np.clip(np.minimum(much, first - 1.), 2.5, None)

def card(M, look, mask, t, kind, sky=None, film_px=None, most=3072, cut=.18, ground=None, soft=None, fold=None, leafy=None, facet=None, post=False):
    """One piece: mask and log distance on the map M. Returns points (level frame), texture places, triangles, picture and outline."""
    cols = np.where(mask.any(0))[0]; gap = np.diff(np.r_[cols, cols[0] + M.W]); s = (cols[int(gap.argmax())] + int(gap.max())) % M.W if gap.max() > 1 else 0; roll = lambda x: np.roll(x, -s, 1); m = roll(mask); T = roll(t); cs, rs = np.where(m.any(0))[0], np.where(m.any(1))[0]; pad = 3; x0, x1 = cs[0] - pad, cs[-1] + pad + 1; y0, y1 = max(0, rs[0] - pad), min(M.H, rs[-1] + pad + 1); xi = np.arange(x0, x1) % M.W; m = m[y0:y1][:, xi]; T = T[y0:y1][:, xi]; h, w = m.shape
    az = lambda x: ((np.asarray(x, np.float32) + s + .5) / M.W * 2 - 1) * np.pi; el = lambda y: np.radians(pc.UP - (np.asarray(y, np.float32) + .5) / M.H * (pc.UP + pc.DOWN))
    q = min(film_px or 4., most / max(h, w)); q = max(q, 1.); tw, th = max(8, round(w * q)), max(8, round(h * q)); X, Y = np.meshgrid(x0 + (np.arange(tw) + .5) * w / tw - .5, y0 + (np.arange(th) + .5) * h / th - .5); 
    if fold is not None: f, much = (np.interp(X[0], np.arange(x0, x1), np.roll(q_, -s)[np.arange(x0, x1) % M.W])[None] for q_ in fold); much = one_colour(look, az(X[0]), el, f[0], much[0], q)[None] if kind == 1 else much; below = Y > f + .5; Y = np.where(Y > f, f - (much - np.abs((Y - f) % (2 * much) - much)), Y)      # the picture above the edge, folded down as often as needed
    A, E = az(X), el(Y); img = look(A, E); S = m.astype(np.float32) if soft is None else np.minimum(roll(soft)[y0:y1][:, xi], cv2.dilate(m.astype(np.float32), np.ones((5, 5)))); a = matte(img, cv2.resize(S, (tw, th), interpolation=cv2.INTER_LINEAR), r=max(3, round(1.6 * q)))
    if kind == 3 and fold is not None:                         # the added shaft of a mast has the colours of the shaft above, row by row, and nothing of the sky beside it
        a_ = np.clip(a * 1.6 - .6, 0, 1) ** 2 * (1 - below); s_ = a_.sum(1); c_ = (img * a_[..., None]).sum(1) / np.maximum(s_, 1e-3)[:, None]; good = np.where(s_ > .3 * np.median(s_[s_ > 0]))[0] if (s_ > 0).any() else np.zeros(0, int)
        if len(good) > 3: c_ = .25 * c_ + .75 * np.median(c_[good], 0); back_ = np.clip(((Y - y0 + .5) * th / h - .5).round().astype(int), good[0], good[-1]); img = np.where(below[..., None], c_[good[np.abs(np.searchsorted(good, back_)).clip(0, len(good) - 1)]], img).astype(img.dtype)
    if kind == 2 and sky is not None: a = keyed(img, a, sky(A, E))
    elif fold is not None: a = np.where(below, np.clip(cv2.resize(S, (tw, th), interpolation=cv2.INTER_LINEAR) * 2 - .5, 0, 1), a).astype(a.dtype)      # the borders in a folded picture are not its outline
    img = bleed(img, a); big = cv2.dilate(m.astype(np.uint8), np.ones((5, 5))) > 0; far = pc.spread(T, m); d = look.dirs(*np.meshgrid(az(np.arange(x0, x1)), el(np.arange(y0, y1)))); r = np.exp(far); P = d * r[..., None]; ok = big[:-1, :-1] & big[1:, :-1] & big[:-1, 1:] & big[1:, 1:]; I = np.arange(h * w).reshape(h, w); q4 = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1); F4 = np.stack([far[:-1, :-1], far[1:, :-1], far[1:, 1:], far[:-1, 1:]], -1); tear = np.ptp(F4, axis=-1) >= (.12 if kind == 1 else cut)
    if facet is not None: f_ = roll(facet)[y0:y1][:, xi]; c4 = np.stack([f_[:-1, :-1], f_[1:, :-1], f_[1:, 1:], f_[:-1, 1:]], -1); tear &= (np.ptp(c4, axis=-1) > 0) | (c4[..., 0] < 0)      # a wall tears only where another house stands far behind it, never within itself
    bridge = None
    if kind == 1:
        step_ = tear.copy(); up_all = np.clip((F4[..., 0] + F4[..., 3] - F4[..., 1] - F4[..., 2]) / 2, 0, None); up_all = np.where(up_all > .02, up_all, 0.); run_, _ = ndi.label(up_all > 0, [[0, 1, 0], [0, 1, 0], [0, 1, 0]]); step_ &= np.bincount(run_.ravel(), up_all.ravel())[run_] < .42      # single steps, not a wall's top that runs far back
                                                               # only along an upright step between two walls: a step in height is a roof's edge
        side = np.abs(F4[..., 0] + F4[..., 1] - F4[..., 2] - F4[..., 3]) > 1.5 * np.abs(F4[..., 0] + F4[..., 3] - F4[..., 1] - F4[..., 2]); at = ok & tear & (np.ptp(F4, axis=-1) < .5); col = ndi.binary_opening(cv2.dilate((at & side).astype(np.uint8), np.ones((3, 13))) > 0, np.ones((max(9, h // 8), 1))); bridge = at & col; along = np.abs(F4[..., 0] + F4[..., 1] - F4[..., 2] - F4[..., 3]) / 2; flat_ = ok & ~tear & side & (along > .035); lab_, _ = ndi.label(flat_, [[0, 0, 0], [1, 1, 1], [0, 0, 0]]); flat_ &= np.bincount(lab_.ravel(), (along * flat_).ravel())[lab_] > .15; long_ = ndi.binary_opening(cv2.dilate(flat_.astype(np.uint8), np.ones((3, 3))) > 0, np.ones((max(7, h // 10), 1))); bridge |= flat_ & long_; up_ = np.where(ok & ~tear & ~side & (F4[..., 0] + F4[..., 3] > F4[..., 1] + F4[..., 2]), (F4[..., 0] + F4[..., 3] - F4[..., 1] - F4[..., 2]) / 2, 0.); up_ = np.where(up_ > .035, up_, 0.); runs, _ = ndi.label(up_ > 0, [[0, 1, 0], [0, 1, 0], [0, 1, 0]]); whole_ = np.bincount(runs.ravel(), up_.ravel())[runs]; tear |= flat_ & long_ | (up_ > 0) & (whole_ > .15)      # a wall seen almost along its surface has no picture of its own, and the top of a wall does not run on to the house behind it
        c_ = cv2.blur(cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), (3, 3)); d_ = np.zeros((h, w), np.float32); d_[3:-3] = np.abs(c_[6:] - c_[:-6]).max(-1); d_[:, 3:-3] = np.maximum(d_[:, 3:-3], np.abs(c_[:, 6:] - c_[:, :-6]).max(-1)); same_ = ok & step_ & (np.ptp(F4, axis=-1) < .32) & (cv2.blur(d_, (9, 9))[:-1, :-1] < 30); bridge |= same_ & side; tear &= ~(same_ & ~side)      # one wall that the measured distance broke in two: the same colour on both sides, so the step is closed
    ok &= ~tear
    more = None
    if bridge is not None and bridge.any(): more = True
    q4 = q4[ok]; tri = np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]]); V = P.reshape(-1, 3)
    uv = np.stack(np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h), -1).reshape(-1, 2)
    if kind in (2, 4):                                    # round: a back side as far behind the front as the piece is wide there
        px = 2 * np.pi / M.W * np.median(r[m]); e = ndi.distance_transform_edt(big) * px; R = ndi.maximum_filter(e, size=int(np.clip(2 * e.max() / px, 3, 61))); R = cv2.blur(R.astype(np.float32), (9, 9)); b = np.sqrt(np.maximum(e * (2 * R - e), 0)) * (.8 if kind != 4 else 1.); b = np.minimum(b, 3.); calm = np.exp(cv2.GaussianBlur(far.astype(np.float32), (0, 0), 3)); back = np.maximum(calm + 2 * b, r + .02); V = np.concatenate([V, (d * back[..., None]).reshape(-1, 3)]); uv = np.concatenate([uv, uv]); tri = np.concatenate([tri, tri[:, ::-1] + h * w])
    axis = None; tufts = leaves(m, r, far, d, R, e, px, h, w, el(np.arange(y0, y1)), leafy) if leafy and kind == 2 else None
    if kind == 3 and (post or w * 2 * np.pi / M.W < .09): q_ = P[big]; axis = [float(np.median(q_[:, 0])), float(np.median(q_[:, 2]))]      # a pole looks the same from all sides: it turns with the viewer
    plain = None
    if more is not None:                                       # between two walls at different depths: a plain side wall in their colours
        plain = between(M, P, far, m, bridge, img, y0)
    u, i = np.unique(tri, return_inverse=True); return dict(plain=plain,axis=axis, tufts=tufts, V=V[u].astype(np.float32), uv=uv[u].astype(np.float32), tri=i.reshape(-1, 3).astype(np.uint32), image=img.clip(0, 255).astype(np.uint8), alpha=(a * 255).astype(np.uint8), kind=int(kind), far=float(np.median(r[m])), frame=(s, x0, y0, w, h))

def between(M, P, far, m, bridge, img, y0):
    """The side wall between a nearer and a farther wall: the picture of the nearer one goes on around the corner, folded where it is too short. Every row starts at the corner, so its joints run on level."""
    h, w = m.shape; th, tw = img.shape[:2]; ys, xs = np.where(bridge); left = far[ys, xs] + far[ys + 1, xs] < far[ys, xs + 1] + far[ys + 1, xs + 1]; px = 2 * np.pi / M.W; V, U, F = [], [], []; row = lambda y, d: (pc.UP - np.degrees(np.arctan2(-y, d))) / (pc.UP + pc.DOWN) * M.H - y0
    flat = np.log(np.maximum(np.hypot(P[..., 0], P[..., 2]), 1e-3)); smooth = np.abs(np.diff(flat, axis=1)) < .05; run = np.zeros((2, h, w), int)      # how many columns the wall goes on without a step, to the left and to the right
    for x in range(1, w): run[0][:, x] = np.where(smooth[:, x - 1] & m[:, x - 1], run[0][:, x - 1] + 1, 0)
    for x in range(w - 2, -1, -1): run[1][:, x] = np.where(smooth[:, x] & m[:, x + 1], run[1][:, x + 1] + 1, 0)
    chains = {}                                                # (corner column, side) -> rows with the columns that follow the corner
    for y in np.unique(ys):
        for side in (True, False):
            q = np.sort(xs[(ys == y) & (left == side)])
            for z in (np.split(q, np.where(np.diff(q) > 1)[0] + 1) if len(q) else []): chains.setdefault((int(z[0]) if side else int(z[-1]) + 1, side), []).append((y, z if side else z[::-1]))
    count = 0
    for (a0, side), rows_ in chains.items():
        at = np.array([y for y, _ in rows_]); have = float(np.clip(np.median(run[0 if side else 1][at, a0]), 3, 400)); near = float(np.median(np.hypot(P[at, a0, 0], P[at, a0, 2]))); wide = max(near * px, 1e-3)
        for y, z in rows_:
            start = 0.
            for x in z:
                a, b = (x, x + 1) if side else (x + 1, x); A = P[[y, y + 1], a]; B = P[[y, y + 1], b]; long = float(np.linalg.norm((B - A)[:, [0, 2]], axis=1).mean()) / wide; cuts = np.unique(np.r_[start, np.arange(np.floor(start / have + 1) * have, start + long, have), start + long]); k = ((cuts - start) / max(long, 1e-6))[:, None, None]; pts = A[None] * (1 - k) + B[None] * k; c = have - np.abs(cuts % (2 * have) - have); u = a0 - c if side else a0 + c; start += long
                V.append(pts.reshape(-1, 3)); U.append(np.stack([np.repeat(u, 2), row(pts[..., 1], near).ravel()], -1)); i = np.arange(len(cuts) - 1) * 2 + count; F.append(np.concatenate([np.stack([i, i + 1, i + 3], -1), np.stack([i, i + 3, i + 2], -1)])); count += 2 * len(cuts)
    if not V: return None
    V, U, F = np.concatenate(V), np.concatenate(U), np.concatenate(F); yy = np.where(m.any(1))[0]; U[:, 1] = U[:, 1].clip(yy[0] + 2, yy[-1] - 1); lo, hi = np.floor(U.min(0)).astype(int) - 1, np.ceil(U.max(0)).astype(int) + 2; lo, hi = np.maximum(lo, 0), np.minimum(hi, [w, h]); fx, fy = tw / w, th / h; part = img[int(lo[1] * fy):max(int(hi[1] * fy), int(lo[1] * fy) + 2), int(lo[0] * fx):max(int(hi[0] * fx), int(lo[0] * fx) + 2)]
    uv = (U + .5 - lo) / np.maximum(hi - lo, 1); return dict(axis=None, tufts=None, V=(V * 1.004).astype(np.float32), uv=uv.clip(0, 1).astype(np.float32), tri=F.astype(np.uint32), image=part.clip(0, 255).astype(np.uint8).copy(), alpha=np.full(part.shape[:2], 255, np.uint8), kind=1, far=float(np.median(np.exp(far)[m])))

def leaves(m, r, far, d, R, e, px, h, w, el, how, most=6000):
    """A tree or bush as many small pictures of its own leaves, which turn to the viewer and are spread through its depth. From the film camera they show the film's picture again, from the side a crown with depth.
    how: 'tree' (stands on a trunk in the middle of its depth) or 'hedge' (its front stands on the ground). Returns (n, 9): place, half size, place and half size in the picture, brightness."""
    rng = np.random.default_rng(int(m.sum())); size = float(np.clip(.2 * e.max(), .1, .38)); q = max(size / px, 1.6); step = q * .72; n = 3
    while m.sum() / step ** 2 * n > most: q *= 1.15; step = q * .72
    gy, gx = np.meshgrid(np.arange(step / 2, h, step), np.arange(step / 2, w, step), indexing='ij'); out = []
    for k in range(n):
        y, x = (gy + rng.uniform(-.35, .35, gy.shape) * step).ravel(), (gx + rng.uniform(-.35, .35, gx.shape) * step).ravel(); i, j = y.round().astype(int).clip(0, h - 1), x.round().astype(int).clip(0, w - 1); ok = m[i, j]; y, x, i, j = y[ok], x[ok], i[ok], j[ok]; b = np.sqrt(np.maximum(e[i, j] * (2 * R[i, j] - e[i, j]), 0)); b = np.minimum(b, 3.); u = (np.zeros(len(y)) if k == 0 else rng.uniform(.2, 1, len(y)) if k == 1 else rng.uniform(.75, 1, len(y))); rr = np.exp(far[i, j]); at = rr + b * (np.where(True, 2 * u - 1, 0) * np.where(u < .5, .6, 1.) if how == 'tree' else 1.7 * u); at = np.maximum(at, .55 * rr); half = q * 2 * np.pi / 2048 * at
        D = d[i, j]; out.append(np.c_[D * at[:, None], half, (x + .5) / w, (y + .5) / h, q / np.maximum(np.cos(el[i]), .2) / w, np.full(len(y), q / h), 1 - (.28 * u * rng.uniform(.5, 1, len(y)))])
    return np.concatenate(out).astype(np.float32)

def settle_on(M, mask, t, g, meet, most=.45):
    """Factor (log) that brings a piece's feet onto the ground right below them, and how many feet it has."""
    low = mask & ~np.roll(mask, -1, 0); low[-1] = False; under = np.roll(g == G['ground'], -1, 0) | np.roll(g == G['ground'], -2, 0) | np.roll(g == G['ground'], -3, 0); feet = low & under & np.isfinite(meet); ys, xs = np.where(feet)
    if len(ys) < 3: return 0., 0
    k = np.log(np.minimum(meet[ys, xs], 1e4)) - t[ys, xs]; k = k[np.abs(k) < most]; return (float(np.median(k)), len(k)) if len(k) >= 3 else (0., 0)

def feet(M, mask, t, g, meet, most=.5, wide=28):
    """For every column the factor (log) that puts the foot of a wall or fence onto the ground right below it, smooth from column to column; and how many feet were found."""
    low = mask & ~np.roll(mask, -1, 0); low[-1] = False; under = np.roll(g == G['ground'], -1, 0) | np.roll(g == G['ground'], -2, 0) | np.roll(g == G['ground'], -3, 0); ys, xs = np.where(low & under & np.isfinite(meet)); out = np.zeros(M.W)
    if len(ys) < 6: return out, len(ys)
    k = np.log(np.minimum(meet[ys, xs], 1e4)) - t[ys, xs]; ok = np.abs(k) < most; xs, k = xs[ok], k[ok]
    if len(xs) < 6: return out, len(xs)
    mid = float(np.median(k)); s = int(xs[0]); at = lambda x: (x - s + M.W // 2) % M.W - M.W // 2; u = at(xs); o = np.argsort(u); u, k = u[o], k[o]; cols = at(np.arange(M.W)); need = np.where(mask.any(0))[0]
    for c in range(3):                                         # smooth, and what disagrees with its surroundings counts less and less
        w = np.ones(len(k)) if c == 0 else 1 / (1 + ((k - f) / .04) ** 2); f = np.array([np.sum(w * np.exp(-.5 * ((u - q) / wide) ** 2) * k) / max(np.sum(w * np.exp(-.5 * ((u - q) / wide) ** 2)), 1e-9) for q in np.unique(u)])[np.unique(u, return_inverse=True)[1]]
    q = cols[need]; W_ = np.exp(-.5 * ((u[None] - q[:, None]) / wide) ** 2) * w[None]; tot = W_.sum(1); val = (W_ * k[None]).sum(1) / np.maximum(tot, 1e-9); far = np.interp(q, u, f); out[need] = np.where(tot > .5, val, far); return out, len(k)

def posts(M, mask, t, wide=2.8):
    """Columns, lamp posts and trunks of masts inside a railing or fence: what rises far above it and is narrow. Returns their masks and what is left. A post looks the same from all sides."""
    flat = t + np.log(np.maximum(np.cos(M.el), .05))[:, None]; px = 2 * np.pi / M.W; c = np.where(mask.any(0))[0]; gap = np.diff(np.r_[c, c[0] + M.W]); s = 0 if len(c) == M.W else int(c[(int(gap.argmax()) + 1) % len(c)]) - 2; m, f = np.roll(mask, -s, 1), np.roll(flat, -s, 1); el = np.tan(M.el); cols = np.where(m.any(0))[0]; top, low = np.zeros(M.W), np.zeros(M.W); D = np.full(M.W, np.nan)
    for x in cols: r = np.where(m[:, x])[0]; D[x] = np.exp(np.median(f[r, x])); top[x], low[x] = D[x] * el[r[0]], D[x] * el[r[-1]]
    tall = np.zeros(M.W); tall[cols] = top[cols] - low[cols]; tall = ndi.median_filter(tall, 5); usual = float(np.percentile(tall[cols], 35)) if len(cols) > 60 else 0.; high = tall > max(1.8, 1.7 * usual if len(cols) * px * np.nanmedian(D) > wide else 0.); high = ndi.binary_closing(np.pad(high, 4), np.ones(5))[4:-4]; ld = ndi.median_filter(np.where(np.isfinite(D), np.log(np.maximum(D, .1)), 0.), 5); high[1:] &= ~(np.abs(ld[1:] - ld[:-1]) > .06) | ~high[:-1]; lab, n = ndi.label(high); out, rest = [], m.copy()
    for i, (q,) in enumerate(ndi.find_objects(lab), 1):
        d = float(np.nanmedian(D[q])); rows = np.where(m[:, q].any(1))[0]; mid = m[rows[0] + len(rows) // 4: rows[-1] - len(rows) // 4 + 1, q]; w = float(np.median(mid.sum(1))) * px * d if len(mid) else 9.; tall_ = float(np.median(tall[q]))
        if w > wide or tall_ < 1.5 * w or (q.stop - q.start) * px * d > 1.3 * wide or q.stop - q.start < 2: continue
        if any((tall[z_] > .7 * tall_).mean() > .5 and abs(np.median(ld[z_]) - np.log(d)) < .05 for z_ in (slice(max(0, q.start - 5), q.start), slice(q.stop, q.stop + 5)) if z_.stop > z_.start and z_.stop <= M.W): continue      # a slice of a wall
        a, b = max(0, q.start - int(.6 * w / px / d)), min(M.W, q.stop + int(.6 * w / px / d)); part = np.zeros_like(m); part[:, q] = m[:, q]; beside = np.r_[a:q.start, q.stop:b]; other = np.nanmedian(np.log(D[np.setdiff1d(cols, np.arange(q.start, q.stop))])) if len(cols) > q.stop - q.start + 8 else np.log(d) + 1.
        if abs(other - np.log(d)) > .1: part[:, beside] = m[:, beside] & (np.abs(f[:, beside] - np.log(d)) < np.abs(f[:, beside] - other) * .7)      # its foot spreads in front of the fence
        z, k = ndi.label(part, np.ones((3, 3))); part = z == np.bincount(z[part]).argmax(); part = part if part.any(0).sum() * px * d < 1.5 * wide else part & (np.arange(M.W) >= q.start) & (np.arange(M.W) < q.stop); out.append(np.roll(part, s, 1)); rest &= ~part
    return out, np.roll(rest, s, 1)

def straight(az, R, n, least=14, most=.07, parts=7):
    """A fence seen from one spot: along a straight stretch 1/distance is a cos + b sin of the direction. Returns the log distances of as few straight stretches as the measured ones need."""
    A = np.stack([np.cos(az), np.sin(az)], 1); y = np.exp(-R)
    def line(a, b):
        w = n[a:b].astype(float).copy()
        for _ in range(6): k = np.linalg.lstsq(A[a:b] * w[:, None], y[a:b] * w, rcond=None)[0]; e = np.abs(np.log(np.maximum(A[a:b] @ k, 1e-4)) + R[a:b]); w = n[a:b] / (1 + (e / .05) ** 2)
        return k, float(np.average(np.minimum(e, .5), weights=n[a:b])), e
    done, todo = [], [(0, len(az))]
    while todo:
        a, b = todo.pop(); k, bad, _ = line(a, b)
        if bad < most or b - a < 2 * least or len(done) + len(todo) >= parts - 1: done.append((a, b, k)); continue
        cut = min(range(a + least, b - least + 1, max(1, (b - a) // 24)), key=lambda c: line(a, c)[1] * (c - a) + line(c, b)[1] * (b - c)); todo += [(cut, b), (a, cut)]
    out = R.copy()
    for a, b, k in done: v = A[a:b] @ k; lo, hi = np.percentile(R[a:b], [2, 98]); out[a:b] = np.clip(np.where(v > 1e-4, -np.log(np.maximum(v, 1e-4)), hi), lo - .15, hi + .15)
    return out

def curtain(M, mask, T, kind):
    """Poles and fences stand upright: one horizontal distance per column. Trees and bushes stay within a depth that fits their width."""
    flat = T + np.log(np.maximum(np.cos(M.el), .05))[:, None]; c = np.where(mask.any(0))[0]; med = np.array([np.median(flat[mask[:, x], x]) for x in c]); num = mask[:, c].sum(0)
    def mid(v, w): o = np.argsort(v); return float(v[o][min(np.searchsorted(np.cumsum(w[o]), w.sum() / 2), len(v) - 1)])
    wide = len(c) * 2 * np.pi / M.W; every = mid(med, num); R = np.full(M.W, every)
    if kind == 3 and wide > .05 or kind == 2:
        s = 6 if kind == 3 else 14; p = np.concatenate([med, med, med]) if len(c) == M.W else np.pad(med, 30, mode='edge'); n = np.concatenate([num, num, num]) if len(c) == M.W else np.pad(num, 30, mode='edge'); off = len(c) if len(c) == M.W else 30; p = ndi.median_filter(p, 2 * s + 1); g = ndi.gaussian_filter1d(p * n, s) / np.maximum(ndi.gaussian_filter1d(n.astype(float), s), 1e-6); R[c] = g[off:off + len(c)]
    if kind == 3 and wide > .15: a_ = (np.unwrap((c + .5) / M.W * 2 * np.pi) if len(c) == c[-1] - c[0] + 1 else (c + .5) / M.W * 2 * np.pi) - np.pi; R[c] = straight(a_, R[c], num)
    if kind == 2 and len(c) > 20:                              # where a hedge meets the trees far behind it there is a gap, not a sheet of leaves running along the line of sight
        x = R[c].copy(); steep = np.abs(np.gradient(x)) * M.W / (2 * np.pi) > 1.3; run, n = ndi.label(steep)
        for q in ndi.find_objects(run):
            a, b = q[0].start, q[0].stop - 1
            if abs(x[b] - x[a]) > .2: mid_ = (a + b + 1) // 2; x[a:mid_], x[mid_:b + 1] = x[a], x[b]
        R[c] = x
    base = np.repeat(R[None], M.H, 0)
    if kind == 2: lim = float(np.clip(.5 * wide, .02, .22)); base = base + np.clip(ndi.gaussian_filter(np.where(mask, flat - base, 0), 1.5) / np.maximum(ndi.gaussian_filter(mask.astype(float), 1.5), .2), -lim, lim)
    if kind == 2: base = trunks(M, mask, flat, base, float(np.exp(every)))
    return base - np.log(np.maximum(np.cos(M.el), .05))[:, None]

def trunks(M, mask, flat, base, r, thick=1.5):
    """A trunk is round and stands upright: all of it is equally far away. Between a near crown and a hedge behind it, its sides would be drawn out to them."""
    px = 2 * np.pi / M.W * r; n = int(np.clip(thick / px, 3, 400)); wide = ndi.binary_opening(np.pad(mask, ((0, 0), (n, n)), mode='wrap'), np.ones((1, n)))[:, n:-n]; lab, k = ndi.label(ndi.binary_opening(mask & ~wide, np.ones((3, 2)))); out = base.copy()
    for i, b in enumerate(ndi.find_objects(lab), 1):
        if b is None: continue
        high, broad = (b[0].stop - b[0].start) * px, (b[1].stop - b[1].start) * px
        if high < .9 or high < 1.3 * broad / 2 or broad > 3.5: continue
        q = lab[b] == i; s = tuple(np.s_[max(0, x.start - 6):x.stop + 6] for x in b); m = np.median(base[b][q]); d = float(np.clip(np.median(flat[b][q]), m - .12, m + .12)); w = ndi.gaussian_filter((lab[s] == i).astype(float), 1.5); w = np.clip(w * 2.2, 0, 1); out[s] = out[s] * (1 - w) + d * w
    return out

def around_corner(M, planes, lab, T, g, t, look, c, mine=None, deep=7., step=.45):
    """Walls the film camera could not see: at an open edge a house gets a side wall leading back, and a wall that runs behind something nearer goes on there. Both wear the mirrored picture of the wall itself. Adds to the card c."""
    if 'frame' not in c: return 0
    t = np.where(lab >= 0, T, t)                              # its own walls stand where they were put, not where they were measured: a second wall in the same plane would shine through in stripes
    V, U, F, n0, done = [], [], [], len(c['V']), 0; s, x0, y0, w, h = c['frame']; D = M.D; cosel = np.cos(M.el)
    def place(p):                                              # direction of a point -> place in the card's picture
        a, e = np.arctan2(p[..., 0], p[..., 2]), np.arctan2(-p[..., 1], np.hypot(p[..., 0], p[..., 2])); x = ((a / np.pi + 1) / 2 * M.W - .5 - s - x0) % M.W; x = np.where(x > M.W - 40, x - M.W, x); return np.stack([(x + .5) / w, ((pc.UP - np.degrees(e)) / (pc.UP + pc.DOWN) * M.H - y0) / h], -1)
    walls = []
    for i, (v, o) in enumerate(planes):                        # one wall can show in several places
        if abs(v[1]) > .12 or not (lab == i).any(): continue
        q, n = ndi.label(np.concatenate([lab == i] * 2, 1), np.ones((3, 3))); walls += [(v, m) for m in (np.logical_or(*np.split(q == j, 2, 1)) for j in np.unique(q[:, :M.W]) if j)]
    for v, m in walls:
        if m.sum() < 150: continue
        nrm = np.array([v[0], v[2]]) / np.hypot(v[0], v[2]); cols = np.where(m.any(0))[0]; gap = np.diff(np.r_[cols, cols[0] + M.W]); j = int(gap.argmax()); first, last = cols[(j + 1) % len(cols)], cols[j]
        if gap.max() < 3: continue
        for col, out in ((first, -1), (last, 1)):
            if mine is not None and not mine[col]: continue      # that edge is on another part of the same row of houses
            near = [(col - out * q) % M.W for q in range(1, 5)]; rows = np.where(m[:, near].sum(1) >= 2)[0]
            if len(rows) < 14: continue
            e_ = near[1]; P = D[rows, e_] * np.exp(T[rows, e_])[:, None]; P = P[np.isfinite(P).all(1)]
            if len(P) < 14: continue
            top, bottom = P[:, 1].min(), P[:, 1].max(); edge = np.median(P[:, [0, 2]], 0); own = np.log(np.hypot(*edge)); beyond = [(col + out * q) % M.W for q in (2, 3, 4)]; gb = g[rows][:, beyond]; tb = (t + np.log(cosel)[:, None])[rows][:, beyond]; solid = np.isin(gb, (G['build'], G['plant'], G['thin'], G['thing'], G['ground']))
            if bottom - top < 1.2: continue
            nearer, farther = float((solid & (tb < own - .05)).mean()), float((~solid | (tb > own + .05)).mean()); along = np.array([nrm[1], -nrm[0]]); inside = np.median((D[:, :, [0, 2]] * np.exp(T)[..., None])[m], 0) - edge; along = along * np.sign(along @ inside or 1.); length = float(np.percentile(np.abs((D[..., [0, 2]] * np.exp(T)[..., None])[m] @ along - edge @ along), 97)); ang = lambda p: np.arctan2(p[0], p[1])
            if length < .8: continue
            if farther > .5:                                   # an open edge: back along the wall's normal, but never into the film camera's view
                go = -nrm; turn = (ang(edge + go * deep) - ang(edge) + np.pi) % (2 * np.pi) - np.pi
                if turn * out > -.01: a = ang(edge) - out * .012; ray = np.array([np.sin(a), np.cos(a)]); go = ray
                n = max(2, int(min(deep, 1.6 * length) / step))
            elif nearer > .5: go = -along; n = 0; lim = own; r0 = int(np.median(rows))      # behind the nearer thing, as long as that hides it
            else: continue
            size = step; house = (gb == G['build']) & (tb > own + .05)
            if farther > .5 and house.mean() > .3:                  # beside a house further back: straight to its edge, exactly behind the own edge
                a = ang(edge) - out * .002; go = np.array([np.sin(a), np.cos(a)]); far_ = min(float(np.exp(np.median(tb[house]))) - np.hypot(*edge) + .4, 30.); n = int(np.clip(far_ / step, 1, 24)); size = far_ / n
            if nearer > .5 and farther <= .5:
                while n < 16:
                    p = edge + go * step * (n + 1); q = int(((ang(p) / np.pi + 1) / 2 * M.W)) % M.W; band = rows[len(rows) // 5: -max(1, len(rows) // 8)]
                    if np.hypot(*p) < .5 or ((t + np.log(cosel)[:, None])[band, q] < np.log(np.hypot(*p)) - .045).mean() < .85: break
                    n += 1
            if n < 1: continue
            k = np.arange(n + 1) * size; tri = np.abs((k + length) % (2 * length) - length); tri = np.clip(tri, .06, length * .97); ys = np.linspace(top + .02 * (bottom - top), bottom + .15, 13); src = np.stack([edge[0] + along[0] * tri, edge[1] + along[1] * tri], -1); dst = edge + go * k[:, None]; A = np.stack([np.stack([src[:, 0], np.full(n + 1, y), src[:, 1]], -1) for y in ys]); B = np.stack([np.stack([dst[:, 0], np.full(n + 1, y), dst[:, 1]], -1) for y in ys]); A[-1, :, 1] = bottom - .02; I = np.arange(13 * (n + 1)).reshape(13, n + 1) + n0 + sum(map(len, V)); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); V.append(B.reshape(-1, 3)); U.append(place(A).reshape(-1, 2)); F.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])); done += 1
    if done: c['V'] = np.concatenate([c['V']] + V).astype(np.float32); c['uv'] = np.concatenate([c['uv']] + U).clip(0, 1).astype(np.float32); c['tri'] = np.concatenate([c['tri']] + F).astype(np.uint32)
    return done
