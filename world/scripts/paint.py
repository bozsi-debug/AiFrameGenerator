"""Finishes the room: what the film did not show is painted view by view onto the fixed geometry, so nothing can slip or bend."""
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from surfaces import Room, T, DEV, look, lens
FILM = .2                               # share of the wanted sharpness from which a film surface counts as seen; it is never painted over
WEAK = .36                              # painted surfaces below this are painted again from nearer

def settle(M, matt_floor=False, f=None, blur=.12):
    """After the film has been laid: what it shows well enough stays for good, the rest only gives its colours. f: focal length in pixels; a far floor is seen at a flat angle, but as long as a film pixel covers less than `blur` metres of it, the film knows it better than any painter."""
    for s in range(len(M.conf)):
        c = M.conf[s]; good = c >= FILM
        if f and s in (M.W, M.W + 1):
            X, N = M.points(s); d = X.norm(dim=-1); near = d * d / ((X * N).sum(-1).abs().clamp(min=1e-3) * f) < blur; k = 2 * round(.15 * float(M.ppm[s])) + 1; near &= c > 0; near = F.max_pool2d(1 - F.max_pool2d(1 - near[None, None].float(), k, 1, k // 2), k, 1, k // 2)[0, 0] > .5; good |= near
        good &= not (matt_floor and s == M.W); M.conf[s] = torch.where(good, torch.ones_like(c), c.clamp(max=.05))

def round_off(M):
    """The far side of a round column looks like the side the film shows: that part is mirrored around it."""
    for s in range(M.W + 2, len(M.tex)):
        t, c = M.tex[s], M.conf[s]; W = c.shape[1]; seen = (c >= .5).float().mean(0) > .35; n = int(seen.sum())
        if n < .12 * W: continue
        i = torch.arange(W, device=t.device); a = torch.where(seen)[0]; x = (a.float() + .5) / W * 2 * np.pi; mid = float(torch.atan2(torch.sin(x).mean(), torch.cos(x).mean())) / (2 * np.pi) * W; half = max(4, int(n * .42)); u = (i - mid + W / 2) % W - W / 2; k = (u.abs() + half) % (4 * half); u2 = torch.where(u.abs() <= half, u, torch.sign(u) * (half - (k - 2 * half).abs())); j = ((u2 + mid).round().long()) % W; new, ok = t[:, :, j], c[:, j]; put = (c < .5) & (ok >= .5); M.tex[s] = torch.where(put[None], new, t); M.conf[s] = torch.where(put, ok, c)

def crown(M, film):
    """Above the highest place the film shows of a column it goes on in the plain stone of its last seen decimetres, slowly taking the colour the walls have below the ceiling."""
    high = torch.cat([M.tex[s][:, :max(2, int(.25 * M.ppm[s]))].mean(1) for s in range(M.W)], 1).mean(1)
    for s in range(M.W + 2, len(M.tex)):
        t = M.tex[s]; H, W = film[s].shape; row = torch.where(film[s].float().mean(1) > .2)[0]; k = M.ppm[s]
        if not len(row): continue
        i = int(row[0]) + max(2, int(.05 * k))
        if i < .06 * k: continue
        n = max(3, int(.12 * k)); own = t[:, i:i + n].mean((1, 2)); y = (torch.arange(i, device=t.device).flip(0) + 1.) / max(i, 1); c = own[:, None] * (1 - y) + (.6 * high + .4 * own)[:, None] * y; g = (t[:, i:i + n] - t[:, i:i + n].mean(1, keepdim=True)).clamp(-5, 5); q = torch.arange(i, device=t.device) % (2 * n); q = torch.where(q < n, q, 2 * n - 1 - q); t[:, :i] = (c[:, :, None] + .35 * g[:, q]).clamp(0, 255)

def blur(x, s):
    k = int(3 * s) * 2 + 1; g = torch.exp(-(torch.arange(k, device=x.device) - k // 2) ** 2 / (2 * s * s)); g = g / g.sum(); x = x[None] if x.dim() == 3 else x[None, None]; c = x.shape[1]
    y = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='replicate'), g.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c); return F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode='replicate'), g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)[0]

def soft(tex, w, metres, ppm):
    """Large colours of a partly known surface, spread over the gaps."""
    q = max(1, int(ppm * metres / 6)); a = F.avg_pool2d((tex * w)[None], q, ceil_mode=True); b = F.avg_pool2d(w[None, None], q, ceil_mode=True); s = 6 if min(a.shape[2:]) > 8 else 2; pad = lambda v: blur(v, s); n = pad(a[0]); d = pad(b[0]); return F.interpolate((n / d.clamp(min=1e-4))[None], tex.shape[1:], mode='bilinear', align_corners=False)[0], F.interpolate(d[None], tex.shape[1:], mode='bilinear', align_corners=False)[0, 0]

def spread(tex, w):
    """Fills gaps from the nearest known places, softer the further away: averages on ever coarser copies."""
    t, k = tex * w, w; stack = []
    while min(t.shape[1:]) > 2: stack.append((t, k)); t = F.avg_pool2d(t[None], 2, ceil_mode=True)[0]; k = F.avg_pool2d(k[None, None], 2, ceil_mode=True)[0, 0]
    x = t.sum((1, 2), keepdim=True) / k.sum().clamp(min=1e-6); x = x.expand(3, *t.shape[1:])
    for t, k in reversed(stack): x = F.interpolate(x[None], t.shape[1:], mode='bilinear', align_corners=False)[0]; a = (k * 1.0).clamp(0, 1); a = (a * 4).clamp(0, 1); x = x * (1 - a) + t / k.clamp(min=1e-4) * a
    return x

def strip(M, rows=128, cell=.1):
    """All walls side by side around the room, every place filled: near a known wall with that wall's own colours, further away with the usual colours of the room at that height."""
    num, den, cut = [], [], [0]
    for s in range(M.W):
        cols = max(1, round(M.dim[s][0] / cell)); w = (M.conf[s] > FILM * .8).float(); l = M.tex[s].mean(0); w = w * (.02 + ((l < 205) & (l > 6)).float()); num.append(F.adaptive_avg_pool2d((M.tex[s] * w)[None], (rows, cols))[0]); den.append(F.adaptive_avg_pool2d(w[None, None], (rows, cols))[0, 0]); cut.append(cut[-1] + cols)
    n, d = torch.cat(num, 2), torch.cat(den, 1); up = max(1., .12 / (M.dim[0][1] / rows)); C = d.shape[1]
    def near(x, s): return blur(F.pad(x[None], (C, C, 0, 0), mode='circular')[0], s)[..., C:-C] if s * 3 < C else x.mean(-1, keepdim=True).expand_as(x)
    def tall(x, s): return blur(x.transpose(1, 2).reshape(x.shape[0] * C, 1, rows), s).reshape(x.shape[0], C, rows).transpose(1, 2) if s > 0 else x
    d = d[None]; row = lambda x: x.sum(2, keepdim=True); G = row(n) / row(d).clamp(min=1e-3); have = (row(d) / C / .02).clamp(0, 1); mean = n.sum((1, 2), keepdim=True) / d.sum().clamp(min=1e-3); G = tall((G * have + mean * (1 - have)).expand(3, rows, C), up * 3); one = near(n, .35 / cell), near(d, .35 / cell); two = near(n, 1.6 / cell), near(d, 1.6 / cell)
    x = G
    for (a, b), k, v in ((two, 6., up * 2), (one, 12., up)): w = (b * k).clamp(0, 1) ** .7; x = x * (1 - w) + tall(a / b.clamp(min=1e-3), v) * w
    return x, cut

def along(x, s):
    """Evens out along the last direction only."""
    q = x.reshape(-1, 1, x.shape[-1]); r = max(1, int(3 * s)); r = min(r, x.shape[-1] - 1); g = torch.exp(-.5 * (torch.arange(-r, r + 1, device=x.device) / max(s, .3)) ** 2); return F.conv1d(F.pad(q, (r, r), mode='replicate'), (g / g.sum())[None, None]).reshape(x.shape)

def ribs(M, reach=.5, base=.1, enough=.3):
    """A ribbed or panelled wall cut off by the edge of the film picture goes on straight down to the skirting and up to the ceiling: every column with its own seen colour. Only where the columns really stand out; plain walls are left to the painter. Returns the metres of wall that were continued."""
    done = 0.
    for s in range(M.W):
        t, c = M.tex[s], M.conf[s]; H, W = c.shape; ppm = float(M.ppm[s]); k = (c > WEAK).float(); n = max(6, round(reach * ppm)); y = torch.arange(H, device=DEV).float()[:, None]; near = lambda x, m: along(x, m * ppm)
        if W < 8 or not k.any(): continue
        for down in (True, False):
            edge = torch.where(k > 0, y.expand(H, W), torch.full((H, W), -1. if down else 1e9, device=DEV)); edge = edge.amax(0) if down else edge.amin(0); d = edge - y if down else y - edge; m = k * (d >= 2) * (d < n + 2); have = m.sum(0); g = t.mean(0); hp = g - near(g * k, .04) / near(k, .04).clamp(min=1e-3); mean = (hp * m).sum(0) / have.clamp(min=1); total = (hp * hp * m).sum(0) / have.clamp(min=1); ok = (have > .6 * n).float()
            share = near(mean * mean * ok, .25) / near(total * ok, .25).clamp(min=1e-3); strong = near(mean * mean * ok, .25).sqrt() / near((g * m).sum(0) / have.clamp(min=1) * ok, .25).clamp(min=1); use = ok * (share > enough) * (strong > .012); tall = H / ppm > 3.5; use = torch.maximum(use, ok * (edge < .5 * H)) if tall and not down else use;      # a high wall seen for the most part: what stands there goes on up; only the band below the ceiling is the painter's use = -F.max_pool1d(-F.max_pool1d(use[None], 2 * round(.15 * ppm) + 1, 1, round(.15 * ppm)), 2 * round(.15 * ppm) + 1, 1, round(.15 * ppm))[0] * ok
            open_ = (-d > -1.5) * (c < WEAK) * use[None] * ((y < H - base * ppm) if down else (y > (.12 * H if tall else 0))); 
            if open_.sum() < 50: continue
            col = (t * m).sum(1) / have.clamp(min=1); row = (edge - 2 - (-d) % n if down else edge + 2 + (-d) % n).clamp(0, H - 1).long(); grain = (g - near(g * k, .012) / near(k, .012).clamp(min=1e-3)).gather(0, row).clamp(-6, 6); a = open_[None] * 1.; last = k * (d >= 2) * (d < 2 + .06 * ppm); gap = along((t * last).sum(1) / last.sum(0).clamp(min=1) - col, .05 * ppm); M.tex[s] = t * (1 - a) + (col[:, None] + gap[:, None] * torch.exp(d.clamp(max=0) / ppm / .35)[None] + grain * .8).clamp(0, 255) * a; t = M.tex[s]; M.conf[s] = c = torch.where(open_ > 0, torch.full_like(c, .5), c); done += float(use.sum()) / ppm
    return done

def sketch(M):
    """Plain first colours for every unfinished surface: walls go on in the colours of their neighbours, floor and ceiling in their own large colours."""
    x, cut = strip(M); mean = x.mean((1, 2)); out = []
    for s in range(len(M.tex)):
        t, c = M.tex[s], M.conf[s]; H, W = c.shape; flat = M.W <= s < M.W + 2
        if flat:
            l = t.mean(0); w = (c > .003).float(); w = w * (.05 + (l < 170).float()); known = w.sum() > 200; g = (mean * (.8 if s == M.W + 1 else .7))[:, None, None].expand(3, H, W).clone()
            if known: q = max(1, round(M.ppm[s] * .25)); small = F.avg_pool2d((t * w)[None], q, ceil_mode=True)[0], F.avg_pool2d(w[None, None], q, ceil_mode=True)[0, 0]; g = F.interpolate(blur(spread(small[0] / small[1].clamp(min=1e-4), small[1]), 2.5)[None], (H, W), mode='bilinear', align_corners=False)[0]
            if s == M.W + 1 and float(w.sum()) / float(M.ppm[s]) ** 2 < max(2., .08 * H * W / float(M.ppm[s]) ** 2): d = .8 * float(mean.mean()); t_ = mean / mean.mean() - 1; t_ = t_ * min(1., .3 / max(float(t_.abs().max()), 1e-3)); g = g.mean(0, keepdim=True).clamp(.75 * d, 1.6 * d) * (1 + t_)[:, None, None]      # a ceiling the film hardly shows is white in the light of this room: not green from the garden behind the window, not black from one dark corner
        else:
            g = F.interpolate((x[:, :, cut[s]:cut[s + 1]] if s < M.W else x.mean(2, keepdim=True))[None], (H, W), mode='bilinear', align_corners=False)[0]; v = (torch.arange(H, device=DEV) + .5) / M.ppm[s]; g = g * (1 - .16 * torch.exp(-(v[-1] - v) / .3) - .14 * torch.exp(-v / .5))[None, :, None]; g = g * (.94 + .06 * float(M.n[s, 1]) if s < M.W else 1.)
            if s < M.W: u = (torch.arange(W, device=DEV) + .5) / M.ppm[s]; g = g * (1 - .16 * M.inner[s] * torch.exp(-u / .35) - .16 * M.inner[(s + 1) % M.W] * torch.exp(-(u[-1] - u) / .35))[None, None]
        a = ((c - .08) / .06).clamp(0, 1); out.append(t * a + g * (1 - a))
    return out

def ask(M, K, R, O, size, painter, kind, seed, skip=()):
    """One painted view: returns the finished picture, the part that is new and the sketch it was made from."""
    img, cf, who, t = M.view(K, R, O, size, tex=sketch(M), skip=skip); hole = (cf < WEAK).cpu().numpy().astype(np.uint8); hole = cv2.dilate(hole, np.ones((5, 5))); base = Image.fromarray(img.clamp(0, 255).byte().cpu().numpy()); return np.asarray(painter(kind, [], size, seed=seed, base=base, mask=Image.fromarray(hole * 255))), hole, np.asarray(base)

if __name__ == '__main__':
    import pickle, sys, time, turns, measure; from pathlib import Path; from level import *; from flux import Flux
    ROOT = Path(__file__).resolve().parent.parent; rows = []; X = None
    for n, kind in (a.split('=') for a in sys.argv[1:]):
        r = pickle.loads((ROOT / f'out/saved_{n}.pkl').read_bytes())['room']; K = square_lens(r['K']); r['K'] = K; m = measure.solve(r, measure.CHILDREN.get(n, ())); c = dict(np.load(ROOT / f'out/cloud_{n}.npz')); L = tidy(close(plan(c, m['height'])))
        with turns.card():
            X = X or Flux(); M = Room(L); M.lay(r['plate'], K, m['level'], np.zeros(3)); z0, z1 = L['corners'][:, 1].min(), L['corners'][:, 1].max(); p = M.point_inside(); eye = M.h - 1.7; S = (768, 768)
            for O, yaw in ((np.array([p[0] * .5, eye, z0 + 1.2]), 0), (np.array([p[0], eye, z0 + .62 * (z1 - z0)]), 180)):
                t = time.time(); new, hole, base = ask(M, lens(*S, 92), look(yaw, 0), O, S, X, kind, 3); print(n, yaw, f'{time.time() - t:.1f} s, new {hole.mean():.0%}', flush=True); g = 1.5 if n == 'elocsarnok' else 1; rows.append(np.hstack([cv2.resize(x, (640, 640)) for x in (base, new, np.where(hole[..., None] > 0, new // 2, new))]) * g)
    cv2.imwrite(str(ROOT / 'sheets/paint.jpg'), np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)]).clip(0, 255).astype(np.uint8)[..., ::-1], [1, 88])
