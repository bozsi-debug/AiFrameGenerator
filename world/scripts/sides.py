"""Gives the sides of a body that the film never showed real surface detail: rough pictures from around it are turned into photographs and laid back on."""
import cv2, numpy as np, torch
from blur import wide
import torch.nn.functional as F
from PIL import Image
from draw import draw, T, DEV
from skin import normals, spread
AROUND = {0: [], 1: [180], 2: [125, -125], 4: [180, 95, -95, 'top'], 6: [180, 125, -125, 65, -65, 'top']}

def axes(az, to_film):
    """Viewing directions of a picture taken from `az` degrees around the upright axis, 0 being the film camera."""
    if isinstance(az, tuple): az, to_film = az      # from above, turned its own way
    if az == 'top': d = np.array([0, 1., 0]); r = np.array([to_film[2], 0, -to_film[0]]); return r, np.cross(d, r), d
    a = np.radians(az); c, s = np.cos(a), np.sin(a); d = np.array([c * to_film[0] + s * to_film[2], 0, -s * to_film[0] + c * to_film[2]]); up = np.array([0, 1., 0]); return np.cross(up, d), up, d

def fine(img, size):
    """The finest pattern of a picture, as a logarithm around zero."""
    g = np.log(img.astype(np.float32).mean(-1) + 10); return g - cv2.GaussianBlur(g, (0, 0), .008 * size)

class Coat:
    show = ''
    """Everything that gives a body its colours; `paint` mixes them for any point of the surface, exactly like the viewer does."""
    def __init__(self, V, tri, film, uv, col, own):
        self.V, self.tri, self.N = T(V), T(tri, torch.int64), T(normals(V.astype(np.float32), tri)); self.film = T(film).permute(2, 0, 1)[None]; self.uv, self.col, self.own = T(uv), T(col), T(own); self.pics, self.maps, self.wts = [], [], []; self.np = (V, tri)
    def paint(self, who, bc):
        t = self.tri[who]; mix = lambda a: (a[t] * (bc[..., None] if a.dim() == 2 else bc)).sum(1); at = lambda pic, u: F.grid_sample(pic, (u * 2 - 1)[None, None], mode='bilinear', align_corners=False, padding_mode='border')[0, :, 0].T; own = mix(self.own)[:, None]; own = own * own * (3 - 2 * own); c = mix(self.col); X = mix(self.V)
        if self.pics:
            w = [mix(q) for q in self.wts]; tot = sum(w); g = sum(q[:, None] * at(p, X @ m[:, :3].T + m[:, 3]) for q, p, m in zip(w, self.pics, self.maps)); k = (tot * 4).clamp(0, 1)[:, None]; c = c * (1 - k) + g / tot.clamp(min=1e-4)[:, None] * k
        return at(self.film, mix(self.uv)) * (1 - own) + c * own
    def look(self, r, u, d, size):
        """Orthographic picture along -d. Returns colour, coverage, map from space to picture, and how well each point is seen."""
        V = self.V; a, b = V @ T(r), V @ T(u); lo, hi = torch.stack([a.min(), b.min()]), torch.stack([a.max(), b.max()]); span = (hi - lo).cpu().numpy() * 1.12 + 1e-3; k = size / max(span); w, h = (max(256, int(np.ceil(s * k / 16)) * 16) for s in span); mid = ((lo + hi) / 2).cpu().numpy()
        M = np.stack([np.r_[r * k / w, .5 - mid[0] * k / w], np.r_[-u * k / h, .5 + mid[1] * k / h]]); M = T(M); p = V @ M[:, :3].T + M[:, 3]; P = torch.stack([p[:, 0] * w - .5, p[:, 1] * h - .5, -(V @ T(d))], 1); z, who, bc = draw(P, self.tri, (h, w)); m = who >= 0; img = torch.zeros(h, w, 3, device=DEV); img[m] = self.paint(who[m], bc[m])
        front = (self.N @ T(d)).clamp(0, 1); ix, iy = P[:, 0].round().long().clamp(0, w - 1), P[:, 1].round().long().clamp(0, h - 1); zz = -F.max_pool2d(-torch.where(m, z, torch.full_like(z, 1e6))[None, None], 3, 1, 1)[0, 0]; tall = float(max(span)); seen = P[:, 2] < zz[iy, ix] + .025 * tall
        edge = T(cv2.distanceTransform(m.cpu().numpy().astype(np.uint8), cv2.DIST_L2, 5))[iy, ix]; return img, m, M, front ** 1.5 * seen * (edge / (.012 * max(w, h))).clamp(0, 1)
    def neck(self, to_film):
        """Width of the neck against the head, from the front or the side, whichever shows it better: long hair hides the neck. Without this hint the painter gives everybody long hair behind."""
        out = []
        for az in (0, 90):
            m = self.look(*axes(az, to_film), 1024)[1].cpu().numpy(); ys = np.where(m.any(1))[0]; H, t = np.ptp(ys), ys.min(); w = m[t:t + int(.25 * H)].sum(1).astype(float); out.append(w[int(.10 * H):int(.19 * H)].min() / max(w[int(.02 * H):int(.10 * H)].max(), 1))
        return min(out)
    def portrait(self, to_film, side=512):
        """Head and shoulders as the film shows them: what hair there is, and what the clothes are made of. None if the head is only a dark shape."""
        r, u, d = axes(0, to_film); img, m, *_ = self.look(r, u, d, 1536); x = torch.where(m[..., None], img, torch.full_like(img, 24.)).clamp(0, 255).byte().cpu().numpy(); ys, xs = np.where(m.cpu().numpy()); top, n = ys.min(), int(.36 * np.ptp(ys)); head = xs[ys < top + .14 * np.ptp(ys)]; c = int(np.median(head)); h = x[top:top + max(4, int(.14 * np.ptp(ys)))].mean(-1)[m.cpu().numpy()[top:top + max(4, int(.14 * np.ptp(ys)))]]; lo, hi = np.percentile(h, [10, 90])
        if hi < 1.6 * max(lo, 1): return None                # a head all in one shade (somebody against the light) tells nothing about hair; asked for its likeness the painter makes it bald
        # Bald: the top of the head is as bright as the face and has its colour. The painter is told so only then: the mere word makes everybody bald.
        part = lambda p, q: (lambda a: img.cpu().numpy()[a][m.cpu().numpy()[a]])(slice(top + int(p * np.ptp(ys)), top + int(q * np.ptp(ys)))); T_, F_ = part(.008, .035), part(.055, .105); shade = lambda v: np.median(v / (v.sum(1, keepdims=True) + 3), 0); self.bald = bool(len(T_) and len(F_) and np.median(T_.mean(1)) > .9 * np.percentile(F_.mean(1), 85) and np.abs(shade(T_) - shade(F_[F_.mean(1) >= np.median(F_.mean(1))])).max() < .04)
        H_ = part(.03, .1); self.fringe = bool(self.bald and len(H_) and .07 < float((H_.mean(1) < .5 * np.median(F_.mean(1))).mean()) < .5)      # bald above, hair around it
        x = np.pad(x, ((n, n), (n, n), (0, 0)), constant_values=24); y0, x0 = top - n // 16 + n, c - n // 2 + n; return cv2.resize(x[y0:y0 + n, x0:x0 + n], (side, side), interpolation=cv2.INTER_AREA if n > side else cv2.INTER_CUBIC)
    def grain(self, to_film, size):
        """How rough the material is where the film shows it: strength of the finest pattern, on pictures of the same scale as the painted ones."""
        own = self.own; r, u, d = axes(0, to_film); img, m, M, _ = self.look(r, u, d, size); P = self.V @ M[:, :3].T + M[:, 3]; z, who, bc = draw(torch.stack([P[:, 0] * m.shape[1] - .5, P[:, 1] * m.shape[0] - .5, -(self.V @ T(d))], 1), self.tri, tuple(m.shape)); o = torch.ones(*m.shape, device=DEV); o[m] = (own[self.tri[who[m]]] * bc[m]).sum(1); k = cv2.erode((o < .2).cpu().numpy().astype(np.uint8), np.ones((7, 7))) > 0
        return None if k.sum() < 2000 else float(np.percentile(np.abs(fine(img.cpu().numpy(), size)[k]), 85))
    def stuff(self, to_film, size):
        """The film's own finest pattern (stone, cloth, wood grain) as a square cut out where it is seen straight on and is the same all over, with its scale in pixels per metre. None if there is no such place."""
        r, u, d = axes(0, to_film); img, m, M, _ = self.look(r, u, d, size); P = self.V @ M[:, :3].T + M[:, 3]; z, who, bc = draw(torch.stack([P[:, 0] * m.shape[1] - .5, P[:, 1] * m.shape[0] - .5, -(self.V @ T(d))], 1), self.tri, tuple(m.shape)); o = torch.ones(*m.shape, device=DEV); o[m] = (self.own[self.tri[who[m]]] * bc[m]).sum(1); f = torch.zeros(*m.shape, device=DEV); f[m] = ((self.N[self.tri[who[m]]] * bc[m][..., None]).sum(1) @ T(d)); k = cv2.erode(((o < .1) & (f > .7)).cpu().numpy().astype(np.uint8), np.ones((7, 7)))
        x = img.cpu().numpy(); lum = float(np.median(x.mean(-1)[k > 0])) if k.any() else 0.; p = fine(x * np.clip(105 / max(lum, 4), .7, 7), size); e = cv2.boxFilter(p * p, -1, (15, 15)); s1 = np.pad(k.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); best = None
        for n in (200, 160, 128, 96, 64):
            if min(k.shape) <= n: continue
            full = (s1[n:, n:] - s1[:-n, n:] - s1[n:, :-n] + s1[:-n, :-n]) > n * n - 1; ys, xs = np.where(full)
            if not len(ys): continue
            for i in np.linspace(0, len(ys) - 1, min(60, len(ys))).astype(int):      # the most even one: no edge, no drawer, no lamp in it
                w = e[ys[i]:ys[i] + n, xs[i]:xs[i] + n]; v = float(np.percentile(w, 98) / (np.median(w) + 1e-7)); best = (v, p[ys[i]:ys[i] + n, xs[i]:xs[i] + n]) if best is None or v < best[0] else best
            if best[0] < 4: break
        if best is None or best[0] > 9: return None
        q = best[1] - best[1].mean(); return q, float(np.percentile(np.abs(q), 85)), float(torch.linalg.norm(M[0, :3])) * m.shape[1]
    def grown(self, q, scale, shape, seed):
        """The square laid side by side, mirrored and shifted, so that no repeat shows."""
        n = max(24, round(len(q) * scale)); q = cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC); rng = np.random.default_rng(seed); out = np.zeros(shape, np.float32); wt = np.zeros(shape, np.float32); step = max(8, n * 5 // 8); win = np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1).clip(max=n // 5).astype(np.float32); win = win[:, None] * win[None] / win.max() ** 2
        for y in range(-n // 2, shape[0], step):
            for x in range(-n // 2, shape[1], step):
                t = q[::rng.choice([-1, 1]), ::rng.choice([-1, 1])]; y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + n, shape[0]), min(x + n, shape[1])
                if y1 > y0 and x1 > x0: g = win[y0 - y:y1 - y, x0 - x:x1 - x]; out[y0:y1, x0:x1] += t[y0 - y:y1 - y, x0 - x:x1 - x] * g; wt[y0:y1, x0:x1] += g * g
        return out / np.sqrt(np.maximum(wt, 1e-3))      # keeps its strength where squares overlap
    def refine(self, flux, to_film, count, size, say=lambda s: None, seed=5, kind='refine_person', sample=None, plan=None, same=False, hair=False, near=True, like=None, check=None, face=None):
        """`plan`: pairs of direction and prompt instead of the standard ones. `like`: a picture of the whole thing; then the colours come from the painting that knows it, not from what flows around from the film's side."""
        stuff = self.stuff(to_film, size) if same else None
        rough_ = self.grain(to_film, size) if plan and any(k.startswith('refine_thing') for _, k in plan) else None
        if hair: sample = self.portrait(to_film); self.cut = 'fringe' if near and getattr(self, 'fringe', False) else 'bald' if near and getattr(self, 'bald', False) else 'short' if hair and self.neck(to_film) < .8 else 'as'      # from afar a cap looks like a bald head
        for az, kind in plan or [(q, kind) for q in AROUND[count]]:
            alone, kind = kind.startswith('head:'), kind.removeprefix('head:')
            r, u, d = axes(az, to_film); img, m, M, w = self.look(r, u, d, size)
            if float((w * self.own).sum()) < 30: continue
            rough = img.cpu().numpy(); mk = m.cpu().numpy(); lum = float(np.median(cv2.cvtColor(rough.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)[mk])); g = float(np.clip(105 / max(lum, 4), .7, 7)); lit = rough * g; N = torch.zeros(*m.shape, 3, device=DEV)
            # Lamp light over the rough picture tells the painter where folds and edges are.
            P_ = self.V @ M[:, :3].T + M[:, 3]; z, who, bc = draw(torch.stack([P_[:, 0] * m.shape[1] - .5, P_[:, 1] * m.shape[0] - .5, -(self.V @ T(d))], 1), self.tri, tuple(m.shape)); N[m] = (self.N[self.tri[who[m]]] * bc[m][..., None]).sum(1); lamp = T(r * -.35 + u * .55 + d * .76); s = (.62 + .5 * (N @ lamp).clamp(0, 1)).cpu().numpy()[..., None]
            show = np.where(mk[..., None], lit * s, 150).clip(0, 255).astype(np.uint8); with_ = sample is not None and kind != 'figure_front'; g = 1. if like is not None else g; show = np.where(mk[..., None], (.35 * rough + .65 * float(np.percentile(like[like.min(-1) < 235], 60))) * s, 150).clip(0, 255).astype(np.uint8) if like is not None else show; new = np.asarray(flux(kind + ('_' + self.cut) if with_ else kind, [Image.fromarray(show)] + ([Image.fromarray((sample.astype(np.float32) * g).clip(0, 255).astype(np.uint8))] if with_ else [Image.fromarray(like)] if like is not None else []), (m.shape[1], m.shape[0]), seed=seed)).astype(np.float32)
            if kind == 'figure_front' and check is not None and not check(new, mk):      # a face as large as the body: once more, else the plain colours stay
                new = next((n_ for n_ in (np.asarray(flux(kind, [Image.fromarray(show)], (m.shape[1], m.shape[0]), seed=seed + q)).astype(np.float32) for q in (1, 2)) if check(n_, mk)), None)
                if new is None: continue
            if face is not None:                             # the face of the painting belongs where the film's face is; elsewhere the head keeps the film's own colours
                new, w = self.settled(face, new, mk, M, d, w, lambda q, behind=False: np.asarray(flux('figure_back' + ('_' + self.cut if with_ else '') if behind else kind + ('_' + self.cut) if with_ else kind, [Image.fromarray(show)] + ([Image.fromarray((sample.astype(np.float32) * g).clip(0, 255).astype(np.uint8))] if with_ else []), (m.shape[1], m.shape[0]), seed=seed + q)).astype(np.float32), kind, az, alone)
            if like is not None: self.pics.append(T(spread(np.where(mk[..., None], new, 0).clip(0, 255).astype(np.uint8), mk, 2)).permute(2, 0, 1)[None]); self.maps.append(M); self.wts.append(w); say('hátoldal'); continue
            if rough_:                                       # smooth marble stays smooth: no pits and grains that the film's side does not have
                p_ = fine(new, size); inner = cv2.erode(mk.astype(np.uint8), np.ones((9, 9))) > 0; have = float(np.percentile(np.abs(p_[inner]), 85)) if inner.any() else 0.; new = ((new + 10) * np.exp(-(1 - min(1., 1.15 * rough_ / max(have, 1e-4))) * p_)[..., None] - 10).clip(0, 255)
            if stuff:                                        # the same stone or wood as on the film's side, grain and all
                p_ = fine(new, size); inner = cv2.erode(mk.astype(np.uint8), np.ones((9, 9))) > 0; have = float(np.percentile(np.abs(p_[inner]), 85)) if inner.any() else 0.; add = np.sqrt(max(0., stuff[1] ** 2 - have ** 2)) / max(stuff[1], 1e-5); here = float(torch.linalg.norm(M[0, :3])) * m.shape[1]; new = ((new + 10) * np.exp(add * self.grown(stuff[0], here / stuff[2], mk.shape, seed + len(self.pics)))[..., None] - 10).clip(0, 255)
            # Large colours come from the film, detail from the painting.
            wt = cv2.erode(mk.astype(np.uint8), np.ones((3, 3))).astype(np.float32); q = .028 * max(m.shape); low = lambda x: wide(x * wt[..., None], q) / np.maximum(wide(wt, q), 1e-3)[..., None]; detail = np.log((new + 10) / (low(new) + 10)); grey = detail.mean(-1, keepdims=True); shade = low(show.astype(np.float32)).mean(-1, keepdims=True) / np.maximum(low(lit).mean(-1, keepdims=True), 1)
            if with_ or alone:                                        # hair and scalp have the colours of the painting, which knows the film's hair; the skin that flowed around the head does not
                ys = np.where(mk.any(1))[0]; tall_ = float(torch.linalg.norm(M[0, :3])) * m.shape[1]; t = np.clip((ys[0] + max(.15 * np.ptp(ys), .3 * tall_) - np.arange(len(mk))) / (.05 * tall_), 0, 1)[:, None, None]; a_, b_ = low(lit), low(new); same_ = float(np.median(a_.mean(-1)[mk])) / max(float(np.median(b_.mean(-1)[mk])), 1.); t = .9 * t; rough = np.maximum(rough * (1 - t) + b_ * same_ / g * t, 0)
            out = (rough + 10 / g) * np.exp((grey * .85 + (detail - grey) * .6).clip(-.9, .3)) * (.55 + .45 * shade / max(float(np.median(shade[mk])), 1e-3)) - 10 / g; out = spread(np.where(mk[..., None], out, 0).clip(0, 255).astype(np.uint8), mk, 2)
            self.pics.append(T(out).permute(2, 0, 1)[None]); self.maps.append(M); self.wts.append(w); say('hátoldal')
        if like is not None and self.wts: W = torch.stack(self.wts); self.wts = list(W * (W / W.amax(0).clamp(min=1e-6)) ** 6)      # two paintings of one lamp do not mix
    def settled(self, face, new, mk, M, d, w, again, kind, az, alone=False):
        """`face`: (joint finder, the film's nose on this body or None, the direction in which the head looks, report). The head often looks another way than the chest, so a picture of the body from the front has its face in a wrong place: there the head is left out, and a picture taken from where the nose points (`alone`) gives the face. A face a few centimetres beside the film's nose is moved there. Returns the painting and how well each point is seen."""
        net, nose, look, tell = face; h, wd = mk.shape; size = np.array([wd, h], np.float32); metre = float(torch.linalg.norm(M[0, :3])) * wd; best = None
        def where(x):
            f = [(s, k) for _, s, k in net(x.clip(0, 255).astype(np.uint8)) if s > .7]
            if not f: return None
            k = max(f, key=lambda q: q[0])[1]; return k[0, :2] if k[0, 2] > 5 and k[1:3, 2].max() > 5 else None      # None: no face to be seen
        N = None if nose is None else T(np.asarray(nose, np.float32)); far = None if N is None else torch.linalg.norm(self.V - N, dim=1); bare = lambda: w * ((far - .24) / .06).clamp(0, 1); off = 0 if N is None else abs((az - look + 180) % 360 - 180)
        if N is None:
            at = where(new) if kind.startswith('figure_back') else None
            if at is None: return new, w
            top = float(self.V[:, 1].max()); tell('festett arc a tarkóján, a fej a film színeit kapja'); return new, w * ((top - .27 - self.V[:, 1]) / .06).clamp(0, 1)
        profile = alone and kind == 'figure_side'
        if alone: w = w * (((.34 - far) / .08) if profile else ((.155 - far) / .05)).clamp(0, 1)      # from the front the face only: its painted hair is not the film's
        elif kind == 'figure_front' and off > 25: return new, bare()
        to = (M[:, :3] @ N + M[:, 3]).cpu().numpy() * size; most = .07 if alone and not profile else .09
        for q in (0, 1, 2):
            x = new if q == 0 else again(q); at = where(x)
            if at is None:
                if alone and not profile: continue
                return x, w
            gap = float(np.linalg.norm(at - to)) / metre if off < 145 else 1.
            if best is None or gap < best[0]: best = gap, x, at
            if gap < most: break
        if best is None: return new, w * 0
        gap, new, at = best
        if self.show:                                        # for looking: green the film's nose, red the painted one
            import glob; o = new.clip(0, 255).astype(np.uint8).copy(); [cv2.circle(o, tuple(int(v) for v in q_), 5, c_, -1) for q_, c_ in ((at, (255, 0, 0)), (to, (0, 255, 0)))]; cv2.imwrite(f"{self.show}_{len(glob.glob(self.show + '_*'))}.png", o[..., ::-1])
        if gap < (.02 if off < 40 else .05): return new, w
        if gap > most and off > 95 and not alone:             # seen from behind: hair without any face is right as well
            x = again(0, True)
            if where(x) is None: tell('festett arc rossz helyen, a feje hátulról festve'); return x, w
        if gap > most: tell(f'festett arc rossz helyen ({gap * 100:.0f} cm)' + ('' if alone else ', a fej a film színeit kapja')); return new, w * 0 if alone else bare()
        # moved as a whole head, fading out below the neck
        step = to - at; body = mk & (np.abs(new - np.median(new[~mk], 0) if (~mk).any() else new - 128).max(-1) > 14); full = spread(new.clip(0, 255).astype(np.uint8), cv2.erode(body.astype(np.uint8), np.ones((3, 3))) > 0, 2).astype(np.float32); y, x = np.mgrid[0:h, 0:wd].astype(np.float32); a = np.clip((.30 * metre - np.hypot(x - to[0], y - to[1])) / (.12 * metre), 0, 1); a = a * a * (3 - 2 * a); moved = cv2.remap(full, (x - a * step[0]).astype(np.float32), (y - a * step[1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); a = np.clip(a * 8, 0, 1)[..., None]; tell(f'festett arc {gap * 100:.0f} cm-rel a helyére tolva'); return new * (1 - a) + moved * a, w
    def crown(self, nose):
        """Behind the face and on top the head has hair, not skin: every place the film does not show takes the colour the film shows there on the back half of this head (or else on top). Returns that colour or None."""
        if nose is None: return None
        V = self.V.cpu().numpy(); q = V[(np.linalg.norm(V - nose, axis=1) < .26) & (V[:, 1] > nose[1] - .05)]; mid = (np.percentile(q, 2, axis=0) + np.percentile(q, 98, axis=0)) / 2; top = float(q[:, 1].max()); d = (V - mid) * [1, 0, 1]; far = np.linalg.norm(d, axis=1); ahead = (nose - mid) * [1, 0, 1]; ahead = ahead / max(np.linalg.norm(ahead), 1e-6)
        own = self.own.cpu().numpy().ravel(); film = F.grid_sample(self.film, (self.uv * 2 - 1)[None, None], mode='bilinear', align_corners=False, padding_mode='border')[0, :, 0].T.cpu().numpy(); head = (own < .6) & (far < .17) & (V[:, 1] <= top + .01); s = head & (V[:, 1] > nose[1] - .02) & (d @ ahead < .1 * far); s = s if s.sum() >= 20 else head & (own < .3) & (V[:, 1] > top - .045)
        if s.sum() < 20: return None
        hair = np.median(film[s], 0); step = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); back = step((.35 - (d @ ahead) / np.maximum(far, 1e-3)) / .4) * step((V[:, 1] - nose[1] + .05) / .05); w = np.maximum(back, step((V[:, 1] - top + .06) / .03)) * (far < .2) * (V[:, 1] <= top + .02); w = w[:, None]
        col = self.col.cpu().numpy(); shade = (col.mean(1, keepdims=True) + 8) / (np.median(col[w[:, 0] > .5].mean(1)) + 8 if (w > .5).any() else 1.); self.col = T((col * (1 - w) + hair * np.clip(shade, .75, 1.3) * w).astype(np.float32)); return hair
    def borrow(self, to_film, size, head=.17):
        """Without any painter: the sides the film did not show keep the colours that flow over the surface and get folds and weave from this body's own visible clothes. The head gets no detail, so no second face."""
        own, k = self.own, len(self.pics); top = float(self.V[:, 1].max()); tall = top - float(self.V[:, 1].min())
        for az in (180,):
            r, u, d = axes(az, to_film); self.own = own; flow, m, M, w = self.look(r, u, d, size); self.own = torch.zeros_like(own); film, *_ = self.look(r, u, d, size); self.own = own; mk = m.cpu().numpy(); wt = cv2.erode(mk.astype(np.uint8), np.ones((5, 5))).astype(np.float32); q = .016 * max(m.shape); low = lambda x: cv2.GaussianBlur(x * wt[..., None], (0, 0), q) / np.maximum(cv2.GaussianBlur(wt, (0, 0), q), 1e-3)[..., None]
            g = film.cpu().numpy().mean(-1); lo2 = cv2.GaussianBlur(g * wt, (0, 0), q) / np.maximum(cv2.GaussianBlur(wt, (0, 0), q), 1e-3); detail = (np.log((g + 8) / (lo2 + 8)).clip(-.5, .35) * wt)[..., None]; y = (.5 + float(M[1, 3]) - .5 - np.arange(m.shape[0]) / m.shape[0]) / float(-M[1, 1]); body = np.clip((top - head * tall - y) / (.04 * tall), 0, 1)[:, None, None]; out = (flow.cpu().numpy() + 6) * np.exp(.8 * detail * body) - 6
            self.pics.append(T(spread(np.where(mk[..., None], out, 0).clip(0, 255).astype(np.uint8), mk, 2)).permute(2, 0, 1)[None]); self.maps.append(M); self.wts.append(w)
    def pack(self, side=768):
        """Pictures of equal size, their maps and the share of each picture per point."""
        n = len(self.pics)
        if not n: return [], [], np.zeros((len(self.V), 0), np.uint8)
        w = torch.stack(self.wts, 1); return [F.interpolate(p, (side, side), mode='area' if min(p.shape[2:]) > side else 'bilinear')[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8) for p in self.pics], [m.cpu().numpy() for m in self.maps], (w * 255).clamp(0, 255).byte().cpu().numpy()
