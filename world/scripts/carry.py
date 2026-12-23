"""What the film shows goes on where it ends: the grid of a suspended ceiling, the ribs of a wall, the roughness of plaster. Measured, not painted."""
import cv2, numpy as np, torch, torch.nn.functional as F
from surfaces import T
import ground
pic = lambda M, s: M.tex[s].clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.float32)
def put(M, s, img, conf): M.tex[s] = T(img.clip(0, 255).astype(np.float32)).permute(2, 0, 1); M.conf[s] = T(conf.astype(np.float32))
def low(x, w, s):
    """Smooth mean of x where w > 0 (wide ones on a small picture)."""
    q = max(1, int(s // 6)); H_, W_ = w.shape
    def g(a):
        a = a.astype(np.float32)
        if q == 1: return cv2.GaussianBlur(a, (0, 0), s)
        a = cv2.resize(a, (max(2, W_ // q), max(2, H_ // q)), interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(a, (0, 0), sigmaX=s * a.shape[1] / W_, sigmaY=s * a.shape[0] / H_), (W_, H_), interpolation=cv2.INTER_LINEAR)
    d = np.maximum(g(w), 1e-4); return g(x * (w if x.ndim == 2 else w[..., None])) / (d if x.ndim == 2 else d[..., None])
def beyond(x, w, k, edge=None):
    """x is known where w > 0 and goes on smoothly everywhere else (coarse to fine, k pixels per metre). edge: how much a place counts for what lies far away."""
    n = max(1, int(k * .1)); h, W = w.shape; s = lambda a: cv2.resize(a.astype(np.float32), (max(2, W // n), max(2, h // n)), interpolation=cv2.INTER_AREA); a, b = s(x * (w if x.ndim == 2 else w[..., None])), s(w.astype(np.float32)); out = None; far = (b > .02).astype(np.float32) * (1 if edge is None else s(edge.astype(np.float32)))
    for r in (40, 18, 8, 4, 2): q = low(np.where((b > .02) if a.ndim == 2 else (b > .02)[..., None], a / np.maximum(b if a.ndim == 2 else b[..., None], 1e-3), 0), far if r > 4 else (b > .02).astype(np.float32), r); c = np.clip(cv2.GaussianBlur((b > .02).astype(np.float32), (0, 0), r) * 6, 0, 1); c = c if a.ndim == 2 else c[..., None]; out = q if out is None else out * (1 - c) + q * c
    return cv2.resize(out, (W, h), interpolation=cv2.INTER_CUBIC)

def ceiling(M, K, R, seed=5):
    """A ceiling of square panels: the same panels, joints and light go on over the whole room. Returns the panel size in metres or None if the film shows no sure grid in both directions."""
    s, k = M.W + 1, M.ppm[M.W + 1]; spot = ground.patch(M, K, R, s=s, fine=.045)
    if spot is None: return None
    q, ok, (a, b, c, e), _ = spot; f = q.shape[1] / (b - a); F_ = ground.comb(q, ok, k * f)
    if any(r is None or r[3] < .26 or r[4] < 1.5 for r in F_) or max(r[3] for r in F_) < .45 or not .7 < F_[0][1] / F_[1][1] < 1.45: return None      # the joints across the view are always the fainter ones
    H, W = M.conf[s].shape; x, y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); x, y = (x - (a + b) / 2) / k, (y - (c + e) / 2) / k; J, cells = [], []
    for j, (turn, wide, first, *_r) in enumerate(F_): t = np.radians(turn + 90 * j); v = (x * np.cos(t) + y * np.sin(t) - first) / wide; cells.append(np.floor(v + .5).astype(int) if False else np.floor(v).astype(int)); J.append(np.clip(1.6 - np.minimum(v % 1, 1 - v % 1) * wide / .011, 0, 1).astype(np.float32))
    img = pic(M, s); film = (M.conf[s].cpu().numpy() > .1).astype(np.uint8); film = cv2.erode(film, np.ones((max(3, int(.05 * k)) | 1,) * 2)); inside = cv2.distanceTransform(np.pad(film, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / k; w = film.astype(np.float32); g = np.log(img + 5); lum = g.mean(-1); lamp = low((img.mean(-1) > 200).astype(np.float32), np.ones_like(w), .05 * k) > .02; w *= ~lamp
    wide = low(g, w, .3 * k); rest = (lum - wide.mean(-1)); field = beyond(wide, w, k, .03 + np.exp(-inside / .35)); panel = w * (J[0] + J[1] < .05); rough = float(np.sqrt(np.median((rest[panel > 0] - np.median(rest[panel > 0])) ** 2)) * 1.48); rng = np.random.default_rng(seed)
    noise = lambda size: cv2.resize(rng.normal(size=(max(3, int(H / k / size) + 2), max(3, int(W / k / size) + 2))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); tint = rng.normal(0, .02, (np.ptp(cells[1]) + 1, np.ptp(cells[0]) + 1))[cells[1] - cells[1].min(), cells[0] - cells[0].min()]; new = field + (tint + min(rough, .1) * (.4 * noise(.012) + .25 * noise(.03) + .2 * noise(.09)))[..., None]
    for j in J:                                              # every joint keeps the light the film shows on it: bright towards the windows, dark elsewhere
        m = j * w; near_ = beyond(low(rest, m, .2 * k), (cv2.GaussianBlur(m, (0, 0), .2 * k) > .01).astype(np.float32), k); base = float(np.percentile(rest[m > .6], 30)) if (m > .6).any() else -.2; away = cv2.distanceTransform(1 - film, cv2.DIST_L2, 5) / k; t = np.exp(-away / 1.6); new = new + (j * (near_ * t + min(base, -.12) * (1 - t)))[..., None]
    o = np.clip(inside / .14, 0, 1)[..., None]; o = o * o * (3 - 2 * o); out = img * o + (np.exp(new) - 5) * (1 - o); put(M, s, out, np.maximum(M.conf[s].cpu().numpy() * (o[..., 0] > .5), 1.)); return F_[0][1], F_[1][1]

def ribs_on(M, band=.8, weak=.36, share=.3, told=None):
    """A ribbed wall cut off sideways by the edge of the picture keeps its ribs up to the next corner. Returns metres of wall."""
    done = 0.
    for s in range(M.W):
        k = float(M.ppm[s]); c = M.conf[s].cpu().numpy(); H, W = c.shape; full = (c > weak).mean(0) > .6; n = int(band * k)
        if not full.any() or W < n: continue
        for right in (True, False):
            x = np.where(full)[0]; edge = x.max() if right else x.min(); out = W - 1 - edge if right else edge
            if out < .3 * k: continue
            a, b = (edge - n + 1, edge + 1) if right else (edge, edge + n)
            if a < 0 or b > W or full[a:b].mean() < .95: continue
            img = pic(M, s); g = np.log(img[:, a:b].mean(-1) + 6); w = (c[:, a:b] > weak).astype(np.float32); hp = g - low(g, w, .045 * k); hp = np.clip(hp, -.3, .3) * w; ok = w.mean(1) > .95; z = hp - hp.mean(1, keepdims=True); F_ = np.fft.rfft(z, 2 * n, axis=1); rows = np.fft.irfft(F_ * np.conj(F_), axis=1)[:, :n] * n / np.maximum(n - np.arange(n), n / 3); e = max(rows[ok, 0].mean(), 1e-9) if ok.any() else 1.; ac = rows[ok].mean(0) / e if ok.any() else np.zeros(n)
            lag = [i for i in range(max(3, int(.018 * k)), int(.3 * k)) if ac[i] == ac[max(1, i - 2):i + 3].max() and ac[i] > .12]
            step = int(.22 * k); best = None; mark = []
            for y0 in range(0, H - step, step // 2):          # the cleanest stretch of ribs, without boards, lamps and switches
                if lag and ok[y0:y0 + step].all(): p = hp[y0:y0 + step].mean(0); p = p - p.mean(); v = np.correlate(p, p, 'full')[n - 1:]; v = v * n / np.maximum(n - np.arange(n), n / 3); share_ = float(v[lag[0]] / max(v[0], 1e-9)); mark.append((y0, share_)); best = max(best or (-1,), (share_ * float(p.std()) ** .5, share_, y0), key=lambda q: q[0])
            if told: told(f'wall {s} {"right" if right else "left"}: period {lag[0] / k * 100 if lag else 0:.1f} cm ({ac[lag[0]] if lag else 0:.2f}), best stretch {best}, open {out / k:.1f} m')
            if not lag or best is None or best[1] < share: continue
            deep = int(max(0., .4 * H / k - band) * k); a3, b3 = (a - deep, b - deep) if right else (a + deep, b + deep)      # a fluted pilaster at the edge of the picture is no ribbed wall: the ribs must go on inwards as well
            if deep and (a3 < 0 or b3 > W): continue
            if deep:
                g3 = np.log(img[:, a3:b3].mean(-1) + 6); w3 = (c[:, a3:b3] > weak).astype(np.float32); h3 = np.clip(g3 - low(g3, w3, .045 * k), -.3, .3) * w3; most_ = 0.
                for y0 in range(0, H - step, step // 2):
                    if w3[y0:y0 + step].mean() > .9: p = h3[y0:y0 + step].mean(0); p = p - p.mean(); v = np.correlate(p, p, 'full')[n - 1:]; most_ = max(most_, float(v[max(1, lag[0] - 2):lag[0] + 3].max() / max(v[0], 1e-9)) if p.std() > .004 else 0)
                if told: told(f'   {deep / k:.1f} m further in: {most_:.2f}')
                if most_ < .5 * share: continue
            p = hp[best[2]:best[2] + step].mean(0); p = p - p.mean(); ac = np.correlate(p, p, 'full')[n - 1:] * n / np.maximum(n - np.arange(n), n / 3)
            if p.std() < .01: continue
            per = lag[0]; top = max(range(max(per, int(.45 * n / per) * per - per // 2), min(n - 1, int(.75 * n / per) * per + per)), key=lambda i: ac[i]); src = p[-top:] if right else p[:top]; xs = np.arange(edge + 1, W) if right else np.arange(0, edge); t = (xs - edge - 1) % top if right else (xs - edge) % top; d = np.abs(xs - edge) / k
            good = np.zeros(H, np.float32)
            for y0, v in mark: good[y0:y0 + step] = np.maximum(good[y0:y0 + step], float(v > .8 * best[1]))
            colour = np.median(img[:, (b - n // 2 if right else a):(b if right else a + n // 2)], 1); colour = low(np.repeat(colour[:, None], 5, 1), np.repeat(good[:, None] + 1e-3, 5, 1), .45 * k)[:, 2]; mean = colour.mean(0, keepdims=True); f = np.exp(-d / 2.5)[None, :, None]; new = (colour[:, None] * f + (.35 * colour + .65 * mean)[:, None] * (1 - f)); rng = np.random.default_rng(s); slow = np.interp(xs, np.arange(0, W + k, .4 * k), rng.normal(0, .035, len(np.arange(0, W + k, .4 * k))))
            grain = rng.normal(0, 1, (H, len(xs))).astype(np.float32); grain = cv2.GaussianBlur(grain, (0, 0), .8, sigmaY=3) * 2.5 * .02; new = (new + 6) * np.exp(src[t] + slow + grain)[..., None] - 6; y = np.arange(H) / k; img[:, xs] = np.where((c[:, xs] > .8)[..., None], img[:, xs], new); foot = H - int(.085 * k); rail = max(1, int(.006 * k)); c2 = c.copy(); open_ = (c[:, xs] <= .8)[..., None]; base = np.repeat(colour[foot - 1:foot] * .5 + 2, len(xs), 0)[None]; img[foot:, xs] = np.where(open_[foot:], base, img[foot:, xs]); img[foot:foot + rail, xs] = np.where(open_[foot:foot + rail], base * 1.9, img[foot:foot + rail, xs]); img[foot - rail:foot, xs] = np.where(open_[foot - rail:foot], img[foot - rail:foot, xs] * .45, img[foot - rail:foot, xs])      # a plain skirting
            c2[:, xs] = np.maximum(c2[:, xs], .5); put(M, s, img, c2); c = c2; done += len(xs) / k
    return done

def plain(M, most=1.9, weak=.36):
    """Short pieces of wall between two corners have no room for doors and pictures: they go on in the colours of the film and of their neighbours."""
    from paint import sketch
    todo = [s for s in range(M.W) if float(M.dim[s][0]) < most and bool((M.conf[s] < weak).any())]
    if not todo: return []
    tex = sketch(M)
    for s in todo: M.tex[s] = tex[s]; M.conf[s] = M.conf[s].clamp(min=.5)
    return todo

def rough(M, film, seed=9):
    """Painted walls get the film's own roughness at every size it shows (plaster, stone, cloth), so nobody sees where the film ends."""
    told = []; usual = {}
    for s in sorted(range(M.W), key=lambda s: -float(film[s].float().sum())):
        k = float(M.ppm[s]); f = film[s].cpu().numpy(); f = cv2.erode(f.astype(np.uint8), np.ones((5, 5))) > 0; p = ~(cv2.dilate(film[s].cpu().numpy().astype(np.uint8), np.ones((5, 5))) > 0)
        own = f.sum() >= .4 * k * k
        if (not own and not usual) or p.sum() < .1 * k * k: continue
        img = pic(M, s); g = np.log(img.mean(-1) + 6); add = np.zeros_like(g); rng = np.random.default_rng(seed + s); n = 0.
        for size in (.006, .014, .03):
            r = max(.6, size * k * .5); band = cv2.GaussianBlur(g, (0, 0), r) if r > .7 else g; band = band - cv2.GaussianBlur(g, (0, 0), 2 * r); e = cv2.blur(band * band, (max(3, int(.1 * k)),) * 2); std = lambda m: float(np.sqrt(np.percentile(e[m], 30))); want, have = std(f) if own else float(np.median(usual[size])), std(p); usual.setdefault(size, []).append(want); more = np.sqrt(max(0., min(want, .09) ** 2 - have ** 2))
            if more > .004: z = cv2.GaussianBlur(rng.normal(size=g.shape).astype(np.float32), (0, 0), r); z = z - cv2.GaussianBlur(z, (0, 0), 1.6 * r); add += z / z.std() * more; n += more
        if n: a = cv2.GaussianBlur((~film[s].cpu().numpy()).astype(np.float32), (0, 0), .03 * k); M.tex[s] = T(((img + 6) * np.exp(add * a)[..., None] - 6).clip(0, 255).astype(np.float32)).permute(2, 0, 1); told.append((s, n))
    return told

def frieze(M, band=.12, least=3.5):
    """High walls: where the film shows the wall up to the band below the ceiling but not the band itself, the painter sometimes hangs a capital there that has no column. The band gets the plain cornice of a calm painted stretch instead. Returns the metres that were changed."""
    walls = [s for s in range(M.W) if M.conf[s].shape[0] / float(M.ppm[s]) > least and M.conf[s].shape[1] > 12]
    if not walls: return 0.
    b = {s: max(6, int(band * M.conf[s].shape[0])) for s in walls}; take, free = {}, {}
    for s in walls:
        f = M.film[s].float(); n = b[s]; under = f[n + 2:n + 2 + n].mean(0); over = f[:n].mean(0); q = ((under > .6) & (over < .35)).float(); r = max(2, int(.12 * float(M.ppm[s]))); pool = lambda x, k: F.max_pool1d(x[None], 2 * k + 1, 1, k)[0]; q = -pool(-pool(q, 2 * r), 2 * r); take[s] = q; free[s] = ((under < .05) & (over < .05)).float()
    if sum(float(q.sum()) for q in take.values()) < 8: return 0.
    # The calmest painted stretch: closest to the common profile of all painted bands.
    rows = min(b.values()); fit = {s: F.interpolate(M.tex[s][:, :b[s]][None], (rows, M.conf[s].shape[1]), mode='bilinear', align_corners=False)[0] for s in walls}; have = [fit[s][:, :, free[s] > 0] for s in walls if float(free[s].sum()) > 0]
    if not have or sum(x.shape[2] for x in have) < 100: return 0.
    common = torch.cat(have, 2); common = common / common.mean((0, 1), keepdim=True).clamp(min=1); common = common.median(2).values[:, :, None]; best = None
    for s in walls:
        x = fit[s]; w = int(min(1.6 * float(M.ppm[s]), x.shape[2] - 1)); err = (x / x.mean((0, 1), keepdim=True).clamp(min=1) - common).abs().mean((0, 1)) + (free[s] < 1) * 9.
        if w < 24: continue
        a = F.avg_pool1d(err[None], w, 1)[0]; i = int(a.argmin())
        if best is None or float(a[i]) < best[0]: best = (float(a[i]), x[:, :, i:i + w])
    if best is None or best[0] > 3: return 0.
    done = 0.; piece = best[1]; row = piece.mean(2, keepdim=True); piece = row + (piece - row).mean(0, keepdim=True).clamp(-2.5, 2.5); best = (best[0], piece)      # no vein that would come back every few metres
    for s in walls:
        q = take[s]
        if float(q.sum()) < 4: continue
        W = len(q); w = best[1].shape[2]; j = torch.arange(W, device=q.device) % (2 * w); j = torch.where(j < w, j, 2 * w - 1 - j); new = F.interpolate(best[1][None], (b[s], w), mode='bilinear', align_corners=False)[0][:, :, j]; t = M.tex[s]; n = b[s]; own = t[:, n + 2:n + 2 + n // 2].mean(1); on = (q > 0).float(); own = own[:, q > 0].mean(1); gain = (own / new[:, -max(2, n // 8):].mean((1, 2)).clamp(min=1)).clamp(.5, 1.8); r = max(1, int(.05 * float(M.ppm[s]))); a = F.avg_pool1d(F.pad(on[None], (r, r), mode='replicate'), 2 * r + 1, 1)[0]; keep = 1 - (M.film[s][:n].float()); a = a[None, None] * keep[None]
        low_ = min(t.shape[1], int(1.7 * n)); gap = (~M.film[s][n:low_]).float() * (torch.cumsum(M.film[s][n:low_].float(), 0) < 1) * a[0].amax(0, keepdim=True); grain = t[:, low_:2 * low_ - n]; grain = (grain - grain.mean((1, 2), keepdim=True)).clamp(-4, 4)[:, :low_ - n] if grain.shape[1] >= low_ - n else 0; t[:, n:low_] = t[:, n:low_] * (1 - gap) + (own[:, None, None] + grain).clamp(0, 255) * gap
        t[:, :n] = t[:, :n] * (1 - a) + (new * gain[:, None, None]).clamp(0, 255) * a; done += float(on.sum()) / float(M.ppm[s])
    return done
