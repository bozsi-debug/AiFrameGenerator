"""A floor that the film shows from above steeply enough: its own tiles, boards or carpet are cleaned of mirror pictures and light and become the pattern for the whole floor."""
import cv2, numpy as np, torch, torch.nn.functional as F
from surfaces import T, DEV

def patch(M, K, R, size=.79e6, fine=.035, least=2., s=None):
    """The best seen upright rectangle of the film's floor (after it was laid, before it is given up): picture from above without the large light, where it is really floor, and its place on the surface. None if the film looks too flat over the floor."""
    s = M.W if s is None else s; far = M.h if s == M.W else abs(M.top); H, W = M.conf[s].shape; k = M.ppm[s]; step = max(1, int(k // 24)); lo = np.asarray(M.lo, float); x, z = np.meshgrid(lo[0] + (np.arange(0, W, step) + .5) / k, lo[1] + (np.arange(0, H, step) + .5) / k); d2 = x ** 2 + z ** 2 + far ** 2; rough = d2 / (float(K[1, 1]) * far)      # metres of floor under one film pixel, along the line of sight
    seen = M.conf[s][::step, ::step].cpu().numpy() > .1; good = seen & (rough < fine); cell = (step / k) ** 2
    if good.sum() * cell < least: return None
    n, lab = cv2.connectedComponents(good.astype(np.uint8)); good = lab == np.bincount(lab[good]).argmax(); ys, xs = np.where(good)
    if len(ys) * cell < least: return None
    best = None; sums = np.pad(good.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); q = np.percentile(xs, np.linspace(0, 100, 9)).astype(int), np.percentile(ys, np.linspace(0, 100, 9)).astype(int)
    for a in q[0][:-1]:
        for b in q[0][1:]:
            for c in q[1][:-1]:
                for e in q[1][1:]:
                    if b - a < 8 or e - c < 8: continue
                    n = sums[e + 1, b + 1] - sums[c, b + 1] - sums[e + 1, a] + sums[c, a]; area = (b + 1 - a) * (e + 1 - c)
                    if n > .8 * area and (best is None or n > best[0]): best = (n, a, b + 1, c, e + 1)
    if best is None or best[0] * cell < least: return None
    _, a, b, c, e = best; a, b, c, e = a * step, min(W, b * step), c * step, min(H, e * step); f = min(np.sqrt(size / ((b - a) * (e - c))), 3.); shape = tuple(int(max(320, round(v * f / 32) * 32)) for v in (b - a, e - c))
    cut = lambda t: F.interpolate(t[None], shape[::-1], mode='bicubic', align_corners=False)[0]; img = cut(M.tex[s][:, c:e, a:b]).clamp(0, 255).permute(1, 2, 0).cpu().numpy(); ok = (cut(M.conf[s][None, c:e, a:b])[0] > .1).cpu().numpy(); ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5))) > 0
    w = ok.astype(np.float32); r = .3 * k * f; g = np.log(img + 6); low = cv2.GaussianBlur(g * w[..., None], (0, 0), r) / np.maximum(cv2.GaussianBlur(w, (0, 0), r), 1e-3)[..., None]; lum = img[ok].mean(1); dark = img[ok][(lum > np.percentile(lum, 15)) & (lum < np.percentile(lum, 45))].mean(0); g = np.clip(g - low, -.7, .5); tone = .5 * (dark + 4) / (dark + 4).mean() + .5; tone = 92 * tone / tone.mean(); out = np.exp(g) * tone; out[~ok] = tone;      # shown in good light: nobody paints well in the dark
    return out.clip(0, 255).astype(np.uint8), ok, (a, b, c, e), dark

def comb(q, ok, k, wide=(.12, 1.3)):
    """The joints of a regular floor in a picture from above (k pixels per metre): for lines that run up the picture and for those across it (angle in degrees, spacing in metres, first line in metres from the turned picture's middle, how sure), or None for a floor without lines."""
    g = np.log(q.astype(np.float32).mean(-1) + 6); h, w = g.shape; n = int(np.hypot(h, w)) + 2; ok = cv2.erode(ok.astype(np.uint8), np.ones((max(3, int(.06 * k)),) * 2)); found = []; d = max(2, int(round(.02 * k))); run = max(5, int(.3 * k))
    def profile(turn):
        A = cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1.); A[:, 2] += [n / 2 - w / 2, n / 2 - h / 2]; a, m = cv2.warpAffine(g, A, (n, n), flags=cv2.INTER_LINEAR), cv2.warpAffine(ok, A, (n, n), flags=cv2.INTER_NEAREST); l, r = np.roll(a, d, 1), np.roll(a, -d, 1); t = np.maximum(np.minimum(a - l, a - r), np.minimum(l - a, r - a)).clip(0, .3) * m; t = cv2.blur(t, (1, run)).clip(0, .12); c = m.sum(0); p = t.sum(0) / np.maximum(c, .15 * c.max()); return p - cv2.GaussianBlur(p[None], (0, 0), .08 * k)[0], c > .15 * c.max()
    for base in (0, 90):
        best = max(((lambda p, c: p[c].std())(*profile(base + a)), a) for a in np.arange(-6, 6.1, .5))[1]; p, c = profile(base + best); p = np.where(c, p, 0); f = np.fft.rfft(p, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; cc = np.fft.rfft(c.astype(float), 2 * n); cc = np.fft.irfft(cc * np.conj(cc))[:n]; ac = cv2.GaussianBlur((ac / np.maximum(cc, .2 * cc[0]))[None], (0, 0), max(.6, .006 * k))[0]; ac = ac / max(p[c].var(), 1e-12); a, b = int(wide[0] * k), min(int(wide[1] * k), n - 2)
        lag = [i for i in range(a, b) if ac[i] == ac[max(0, i - int(.05 * k)):i + int(.05 * k) + 1].max()]
        if not lag: found.append(None); continue
        top = max(ac[i] for i in lag); per = next(i for i in lag if ac[i] >= .6 * top); x = np.arange(n); s = cv2.GaussianBlur(p[None], (0, 0), max(.6, .006 * k))[0]; fit = []
        for q_ in np.linspace(per * .97, per * 1.03, 41):
            for ph in np.arange(0, q_, max(.5, q_ / 60)): i = np.arange(ph, n - 1, q_); i = i[c[i.astype(int)]]; fit.append((np.interp(i, x, s).mean() if len(i) else 0, q_, ph))
        v, q_, ph = max(fit); found.append((float(best), q_ / k, float((ph - n / 2) / k), float(top), float(v / (p[c].std() + 1e-12))))
    return found

def slabs(M, ask, seed=4, wide=1.2, view=1024):
    """The floor of a classical hall whose joints the film does not show (it mirrors, or lies too flat): square slabs along the longest wall. One large piece of stone is painted and every slab is cut from another place of it, so nothing repeats and all joints are straight. Keeps the floor's colour as the film has it. Returns the size of a slab."""
    from PIL import Image; from paint import sketch, WEAK
    s = M.W; H, W = M.conf[s].shape; ppm = float(M.ppm[s]); t = sketch(M)[s]; k = M.conf[s] > WEAK; tone = (t[:, k].T if int(k.sum()) > 2000 else t.flatten(1).T)[::7].median(0).values.cpu().numpy(); lit = 105 * tone / max(tone.mean(), 1); base = np.tile(lit[None, None], (view, view, 1)).clip(0, 255).astype(np.uint8); M.park(); new = np.asarray(ask(Image.fromarray(base), Image.fromarray(np.full((view, view), 255, np.uint8)), (view, view), seed, 'flat_stone')).astype(np.float32); M.park(DEV)
    # Stone only: no light falling off across the picture, veins of moderate strength.
    g = np.log(new + 6); g = g - cv2.GaussianBlur(g, (0, 0), view / 7); g = g * min(1., .085 / max(float(g.mean(-1).std()), 1e-4)); up = 2 if H * W < 9e6 else 1; px = ppm * up; n = max(8, int(round(wide * px))); piece = 2.3 * wide; big = cv2.resize(g, (int(piece * px),) * 2, interpolation=cv2.INTER_CUBIC if piece * px > view else cv2.INTER_AREA); room = len(big) - n - 4
    i = int(np.argmax([d[0] for d in M.dim[:M.W]])); q = (M.c[(i + 1) % M.W] - M.c[i]).cpu().numpy() if torch.is_tensor(M.c) else np.asarray(M.c[(i + 1) % M.W]) - np.asarray(M.c[i]); a = np.arctan2(q[1], q[0]); u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); y, x = np.meshgrid((np.arange(H * up) + .5) / px, (np.arange(W * up) + .5) / px, indexing='ij'); lo = np.asarray(M.lo, float); o = M.c[i].cpu().numpy() if torch.is_tensor(M.c) else np.asarray(M.c[i]); x, y = x + lo[0] - o[0], y + lo[1] - o[1]; A, B = (x * u[0] + y * u[1]) / wide, (x * v[0] + y * v[1]) / wide
    ca, cb = np.floor(A).astype(int), np.floor(B).astype(int); fa, fb = A - ca, B - cb; ca, cb = ca - ca.min(), cb - cb.min(); rng = np.random.default_rng(seed); shape = (ca.max() + 1, cb.max() + 1); ox, oy, turn, shade = rng.integers(0, room, shape), rng.integers(0, room, shape), rng.integers(0, 8, shape), rng.normal(0, .02, shape).clip(-.045, .045); r = turn[ca, cb]; p, w = np.where(r & 1, 1 - fa, fa), np.where(r & 2, 1 - fb, fb); p, w = np.where(r & 4, w, p), np.where(r & 4, p, w); stone = cv2.remap(big.astype(np.float32), (ox[ca, cb] + p * n).astype(np.float32), (oy[ca, cb] + w * n).astype(np.float32), cv2.INTER_LINEAR)
    edge = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb)) * wide; joint = np.clip(1.4 - edge / (.5 / px + .002), 0, 1); out = (tone + 6)[None, None] * np.exp(stone + shade[ca, cb][..., None]) * (1 - .38 * joint[..., None]) - 6
    M.tex[s] = F.interpolate(T(out.clip(0, 255).astype(np.float32)).permute(2, 0, 1)[None], (H, W), mode='area')[0]; M.conf[s] = M.conf[s] * 0 + 1; return wide

def tiled(M, spot, seed=4):
    """A floor of tiles or boards whose joints the film shows: the whole floor is laid with the same spacing, direction and place of the joints and the film's own dark tone. Returns (width, angle), or None if the film shows no sure joints."""
    q, ok, (a, b, c, e), dark = spot; s = M.W; ppm = M.ppm[s]; f = q.shape[1] / (b - a); F_ = comb(q, ok, ppm * f); sure = [(r[3] * min(r[4], 2.), j) for j, r in enumerate(F_) if r and r[3] > .25 and r[4] > 1.2]
    if not sure: return None
    j = max(sure)[1]; turn, wide, first = F_[j][:3]; other = F_[1 - j]; other = other if other and other[3] > .45 and other[4] > 1.5 else None; t = np.radians(turn + 90 * j); u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]); H, W = M.conf[s].shape; up = 2 if H * W < 9e6 else 1; mid = np.array([(a + b) / 2, (c + e) / 2]); x, y = np.meshgrid((np.arange(W * up) + .5) / up, (np.arange(H * up) + .5) / up); x, y = (x - mid[0]) / ppm, (y - mid[1]) / ppm; A = (x * u[0] + y * u[1] - first) / wide; B = x * v[0] + y * v[1]
    rng = np.random.default_rng(seed); col = np.floor(A).astype(int); lo = col.min(); n = col.max() - lo + 1; long_ = other[1] if other else float(np.clip(2.2 * wide, .3, 1.4)); shift = np.zeros(n) if other else (rng.random(n) * .5 + .5 * (np.arange(n) % 2)); B = B / long_ - (other[2] / long_ if other else 0) + shift[col - lo]; row = np.floor(B).astype(int); lr = row.min(); m = row.max() - lr + 1
    edge = np.minimum(np.minimum(A % 1, 1 - A % 1) * wide, np.minimum(B % 1, 1 - B % 1) * long_); joint = np.clip(1.4 - edge / (.5 / (ppm * up) + .0015), 0, 1); tone = rng.normal(1, .055, (n, m)).clip(.85, 1.15)[col - lo, row - lr]; tint = rng.normal(1, .012, (n, m, 3))[col - lo, row - lr]
    def cloud(size, much): z = rng.normal(size=(max(3, int(H / ppm / size) + 2), max(3, int(W / ppm / size) + 2))).astype(np.float32); z = cv2.resize(z, (W * up, H * up), interpolation=cv2.INTER_CUBIC); return 1 + much * z
    stone = tone * cloud(.5, .06) * cloud(.09, .05) * cloud(.022, .06) * cloud(1.2 / ppm / up, .07); g = (dark + 5)[None, None] * (stone[..., None] * tint); g = g * (1 - .55 * joint[..., None]) + (dark * .9 + 16) * .55 * joint[..., None]
    M.tex[s] = F.interpolate(T(g.clip(0, 255).astype(np.float32)).permute(2, 0, 1)[None], (H, W), mode='area')[0]; M.conf[s] = M.conf[s] * 0 + 1; return wide, turn + 90 * j

def even(img, ok, side, want=6, soft=.16):
    """The calmest squares of a picture (no sun edge, no line, no thing in them) as patterns around zero, without what is larger than about a quarter of the square."""
    from blur import wide
    g = np.log(img.astype(np.float32) + 8); w = ok.astype(np.float32); r = soft * side; low = wide(g * w[..., None], r) / np.maximum(wide(w, r), 1e-3)[..., None]; p = g - low; e = cv2.boxFilter((p.mean(-1) ** 2) * w, -1, (max(3, side // 12) | 1,) * 2); h, W = ok.shape; s = np.pad(ok.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); out = []
    if h <= side or W <= side: return []
    full = (s[side:, side:] - s[:-side, side:] - s[side:, :-side] + s[:-side, :-side]) > .999 * side * side; ys, xs = np.where(full)
    if not len(ys): return []
    pick = np.linspace(0, len(ys) - 1, min(500, len(ys))).astype(int); score = []
    for i in pick: q = e[ys[i]:ys[i] + side, xs[i]:xs[i] + side]; score.append(float(np.percentile(q, 99) / (np.median(q) + 1e-6)))
    for i in np.array(pick)[np.argsort(score)]:
        if all(abs(ys[i] - a) > side // 3 or abs(xs[i] - b) > side // 3 for _, a, b in out): out.append((p[ys[i]:ys[i] + side, xs[i]:xs[i] + side], ys[i], xs[i]))
        if len(out) >= want: break
    best = min(score); return [q for q, a, b in out if float(np.percentile(e[a:a + side, b:b + side], 99) / (np.median(e[a:a + side, b:b + side]) + 1e-6)) < max(2.2 * best, 6)]

def grown(squares, shape, scale=1., seed=0, much=.04):
    """Any size of the same stuff: noise with exactly the coarseness and colour play of the squares, the same in all directions, so nothing repeats and no streak of light comes along."""
    n = min(min(q.shape[:2]) for q in squares); w = np.hanning(n)[:, None] * np.hanning(n)[None]; fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]; f = np.hypot(fy, fx); edge = np.linspace(0, .5, max(12, n // 4) + 1); at = np.digitize(f.ravel(), edge) - 1; mid = (edge[1:] + edge[:-1]) / 2; P = np.zeros((len(mid), 3))
    for c in range(3):
        e = np.median([np.abs(np.fft.rfft2(q[:n, :n, c] * w)) ** 2 for q in squares], 0).ravel(); P[:, c] = [np.median(e[at == i]) if (at == i).any() else 0 for i in range(len(mid))]
    rng = np.random.default_rng(seed); H, W = shape; W2 = W + W % 2; white = np.fft.rfft2(rng.normal(size=(H, W2)).astype(np.float32)); f = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W2)[None]) * scale; out = np.stack([np.fft.irfft2(white * np.sqrt(np.interp(f, mid, P[:, c], right=0)), (H, W2))[:, :W] for c in range(3)], -1).astype(np.float32); s = float(out.mean(-1).std()); like = float(np.median([q.mean(-1).std() for q in squares])); return out / max(s, 1e-9) * min(like, much)

def cloud(shape, size, much, rng):
    z = rng.normal(size=(max(3, int(shape[0] / size) + 2), max(3, int(shape[1] / size) + 2))).astype(np.float32); return much * cv2.resize(z, shape[::-1], interpolation=cv2.INTER_CUBIC)

def plain(M, spot, seed=4, side=.5):
    """A floor without joints (poured, sanded, worn stone): the film's own surface, taken from its calmest places, goes on over the whole floor in its true size. Seen from above at a flat angle a painter takes the smear of the distance for boards. Returns the metres of the squares used, or None if the film has no calm place or shows joints."""
    q, ok, (a, b, c, e), dark = spot; s = M.W; ppm = float(M.ppm[s]); k = ppm * q.shape[1] / (b - a)
    if any(r and r[3] > .25 and r[4] > 1.2 for r in comb(q, ok, k)): return None
    for wide_ in (side, .7 * side, .5 * side):
        S = even(q, ok, max(24, int(wide_ * k)))
        if len(S) >= 2: break
    if len(S) < 2: return None
    from paint import sketch, WEAK
    H, W = M.conf[s].shape; rng = np.random.default_rng(seed); g = grown(S, (H, W), ppm / k, seed); g = g + (cloud((H, W), 1.1 * ppm, .015, rng) + cloud((H, W), .2 * ppm, .008, rng) + cloud((H, W), 1.3, .022, rng))[..., None]; g = g * (.35 if getattr(M, 'wet', False) else 1.)      # a polished floor is calm: its life comes from what it mirrors
   
    base = sketch(M)[s].permute(1, 2, 0).cpu().numpy(); base = cv2.GaussianBlur(cv2.resize(base, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), (0, 0), .5 * ppm / 8); lum = base.mean(-1, keepdims=True); tone = dark[None, None] / max(float(dark.mean()), 1); base = cv2.resize((np.minimum(lum, 1.25 * float(dark.mean())) * (.7 * tone + .3 * base / np.maximum(lum, 1))).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * (.62 if getattr(M, 'wet', False) else 1.); new = T(((base + 6) * np.exp(g) - 6).clip(0, 255).astype(np.float32)).permute(2, 0, 1)
    seen = (M.conf[s] > WEAK).cpu().numpy().astype(np.uint8); far = cv2.distanceTransform(1 - cv2.resize(seen, None, fx=.125, fy=.125, interpolation=cv2.INTER_NEAREST), cv2.DIST_L2, 5) * 8 / ppm; wall = float(torch.stack([t.float().mean() for t in M.tex[:M.W]]).mean()); calm = float(np.clip(1.35 * wall / max(float(dark.mean()), 1), .6, 1)); f = np.clip((far - .5) / 5, 0, 1); f = 1 - (1 - calm) * f * f * (3 - 2 * f); new = new * T(cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR))[None]      # away from the film's light the floor is no brighter than its walls allow
    r = .3 * ppm; keep = np.clip(cv2.distanceTransform(np.pad(seen, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / r, 0, 1); keep = T((keep * keep * (3 - 2 * keep)).astype(np.float32)); M.tex[s] = M.tex[s] * keep + new * (1 - keep); M.conf[s] = M.conf[s].clamp(min=.5); return wide_

def judge(M, spot, before, alike, side=2.4):
    """The painted floor or the film's own surface going on (`plain`)? Both are compared with the film's floor seen from above; the painter must be clearly nearer to it to win. `before`: (colours, conf) of the floor before painting. Returns what was decided, as text, or None when there was nothing to choose."""
    s = M.W; painted = M.tex[s], M.conf[s]; M.tex[s], M.conf[s] = before[0].clone(), before[1].clone(); used = plain(M, spot)
    if not used: M.tex[s], M.conf[s] = painted; return None
    own = M.tex[s]; new = (before[1] < .1).cpu().numpy(); ppm = float(M.ppm[s]); q, ok, (a, b, c, e), _ = spot; k = ppm * q.shape[1] / (b - a); n = int(side * ppm); sums = np.pad(new.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); H, W = new.shape; n = min(n, H - 1, W - 1); room = (sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]) > .97 * n * n; ys, xs = np.where(room)
    if not len(ys): return f'a film saját padlója folytatva ({used:.2f} m-es minták)'
    near = np.argsort(np.hypot(ys - (c + e) / 2, xs - (a + b) / 2)); film = q; m = int(side * k); w = np.pad(ok.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); m = min(m, *(v - 1 for v in ok.shape)); full = w[m:, m:] - w[:-m, m:] - w[m:, :-m] + w[:-m, :-m]; y, x = np.unravel_index(full.argmax(), full.shape); film = q[y:y + m, x:x + m]; cut = lambda t, i: t[:, ys[i]:ys[i] + n, xs[i]:xs[i] + n].permute(1, 2, 0).clamp(0, 255).cpu().numpy(); pick = near[[0, len(near) // 3, 2 * len(near) // 3]]; A, B = (float(np.mean([alike(cut(t, i), film) for i in pick])) for t in (painted[0], own))
    if A > B + .13: M.tex[s], M.conf[s] = painted; return f'a festett padló illik jobban a filmhez ({A:.2f} > {B:.2f})'
    return f'a film saját padlója folytatva ({B:.2f}, a festett {A:.2f})'
