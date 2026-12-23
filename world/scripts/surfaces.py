"""The room as textured surfaces. Pictures are laid onto it from any viewpoint and views of it are drawn, always with the same exact geometry (torch, on the card)."""
from vram import patient
import cv2, numpy as np, torch
import torch.nn.functional as F
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BAND = 1.5e6                         # texels worked on at a time
T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=DEV)

def dense(L, budget=36e6, least=100, most=240):
    """As fine as the pixels allow: a small room gets twice the detail of a hall."""
    c = np.asarray(L['corners'], float); around = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1).sum(); area = around * (L['height'] - L['top']) + 2 * np.prod(np.ptp(c, axis=0)); return float(np.clip(np.sqrt(budget / area), least, most))

class Room:
    """Level frame: x right, y down, z away, metres, the film camera at 0. Surfaces: walls, then floor, ceiling, then columns."""
    def __init__(self, L, density=None, most=4096):
        density = density or L.get('density', 120)          # pixels per metre; `dense` picks it for a plan
        c = np.asarray(L['corners'], float); area = .5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]); c = c if area < 0 else c[::-1]          # walking order: the room lies to the right
        self.h, self.top, self.c = float(L['height']), float(L['top']), c; self.a, self.b = T(c), T(np.roll(c, -1, 0)); d = self.b - self.a; self.len = d.norm(dim=1); self.d = d / self.len[:, None]; self.n = torch.stack([self.d[:, 1], -self.d[:, 0]], 1); inside = ((T(self.point_inside()) - self.a) * self.n).sum(1); self.n = self.n * torch.sign(inside.median()); self.inner = [float((torch.roll(self.d, 1, 0)[i] * self.n[i]).sum() < -.15) for i in range(len(c))];          # is corner i a hollow one (dark), or does it stick out?
        self.W = len(c)
        self.lo, hi = c.min(0) - .05, c.max(0) + .05; self.size = hi - self.lo; self.cols = [(T(q['c']), float(q['r'])) for q in L['columns']]; self.names = [f'wall{i}' for i in range(self.W)] + ['floor', 'ceiling'] + [f'column{i}' for i in range(len(self.cols))]
        self.line = [q.get('line') or [(self.top, float(q['r'])), (self.h, float(q['r']))] for q in L['columns']]; self.square = [q.get('square') for q in L['columns']]; self.turn = [float(q.get('turn', 0.)) for q in L['columns']]; yy = np.linspace(self.top, self.h, 1024); self.rt = [T(np.interp(yy, [p[0] + 1e-6 * i for i, p in enumerate(l)], [p[1] for p in l])) for l in self.line]; self.sq = [T((yy >= q) if q is not None else np.zeros(1024)) for q in self.square]
        tall = self.h - self.top; self.dim = [(float(l), tall) for l in self.len] + [tuple(self.size), tuple(self.size)] + [(2 * np.pi * r, tall) for _, r in self.cols]; self.ppm = [min(density, most / max(w, h)) for w, h in self.dim]; self.tex, self.conf = [], []
        for (w, h), k in zip(self.dim, self.ppm): s = (max(8, round(h * k)), max(8, round(w * k))); self.tex.append(torch.zeros(3, *s, device=DEV)); self.conf.append(torch.zeros(s, device=DEV))
    def park(self, dev='cpu'):
        """Leaves the card to the painter (and comes back with dev='cuda')."""
        self.tex = [t.to(dev) for t in self.tex]; self.conf = [c.to(dev) for c in self.conf]
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    def point_inside(self):
        """A point well inside the plan (the middle of the largest free circle, roughly)."""
        c = self.c; g = np.stack(np.meshgrid(np.linspace(*c[:, 0][[c[:, 0].argmin(), c[:, 0].argmax()]], 60), np.linspace(*c[:, 1][[c[:, 1].argmin(), c[:, 1].argmax()]], 60)), -1).reshape(-1, 2); m = self.contains(g); d = np.min([self.away(g, c[i], c[(i + 1) % len(c)]) for i in range(len(c))], 0); return g[np.where(m, d, -1).argmax()]
    def contains(self, p): p = np.asarray(p, np.float32).reshape(-1, 2); return np.array([cv2.pointPolygonTest(self.c.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) > 0 for x, y in p])
    @staticmethod
    def away(p, a, b): t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(p - a - t[:, None] * (b - a), axis=1)
    def clear(self, p): c = self.c; return float(min(self.away(np.asarray(p, float)[None], c[i], c[(i + 1) % len(c)])[0] for i in range(len(c))))

    def points(self, s, first=0, end=None):
        """Centre of every texel of a surface, (H, W, 3); first and end choose a band of rows."""
        H, W = self.conf[s].shape; u = (torch.arange(W, device=DEV) + .5) / W; v = (torch.arange(first, H if end is None else min(end, H), device=DEV) + .5) / H; H = len(v); v, u = torch.meshgrid(v, u, indexing='ij'); y = self.top + v * (self.h - self.top)
        if s < self.W: p = self.a[s] + (u * self.len[s])[..., None] * self.d[s]; return torch.stack([p[..., 0], y, p[..., 1]], -1), torch.stack([self.n[s, 0], torch.zeros((), device=DEV), self.n[s, 1]]).expand(H, W, 3)
        if s < self.W + 2: fl = s == self.W; return torch.stack([self.lo[0] + u * self.size[0], torch.full_like(u, self.h if fl else self.top), self.lo[1] + v * self.size[1]], -1), torch.tensor([0, -1. if fl else 1., 0], device=DEV).expand(H, W, 3)
        c, r = self.cols[s - self.W - 2]; a = u * 2 * np.pi; n = torch.stack([torch.sin(a), torch.zeros_like(a), torch.cos(a)], -1); r = self.thick(s - self.W - 2, y, a); return torch.stack([c[0] + r * n[..., 0], y, c[1] + r * n[..., 2]], -1), n

    def thick(self, j, y, a):
        """Distance of a column's surface from its axis at height y in direction a: round, or a square block at the base."""
        i = ((y - self.top) / (self.h - self.top) * 1023).round().long().clamp(0, 1023); b = a - self.turn[j]; m = torch.maximum(torch.cos(b).abs(), torch.sin(b).abs()); return self.rt[j][i] / torch.where(self.sq[j][i] > 0, m, torch.ones_like(m))
    def meet_column(self, j, O, D):
        """Distance factor at which rays meet a column of any profile: walked through its hull in small steps, then halved."""
        c = self.cols[j][0]; far = float((self.rt[j] * torch.where(self.sq[j] > 0, 1.4143, 1.)).max()) + .01; q = O[:, [0, 2]] - c; A = (D[:, 0] ** 2 + D[:, 2] ** 2).clamp(min=1e-9); B = (q * D[:, [0, 2]]).sum(1); C = (q * q).sum(1) - far * far; disc = B * B - A * C; out = torch.full((len(D),), 1e9, device=DEV); k = torch.where((disc > 0) & (-B + disc.clamp(min=0).sqrt() > 0))[0]
        if not len(k): return out
        o, d, root = O[k], D[k], disc[k].sqrt(); a, b = ((-B[k] - root) / A[k]).clamp(min=1e-4), (-B[k] + root) / A[k]; inside = lambda t: (lambda p: torch.hypot(p[:, 0] - c[0], p[:, 2] - c[1]) < self.thick(j, p[:, 1], torch.atan2(p[:, 0] - c[0], p[:, 2] - c[1])))(o + t[:, None] * d); n = 40; hit = torch.zeros(len(k), dtype=torch.bool, device=DEV); lo, hi = a.clone(), b.clone()
        for i in range(n + 1): t = a + (b - a) * i / n; now = ~hit & inside(t); hi = torch.where(now, t, hi); lo = torch.where(now, a + (b - a) * max(0, i - 1) / n, lo); hit |= now
        for _ in range(9): t = (lo + hi) / 2; m = inside(t); hi = torch.where(m, t, hi); lo = torch.where(m, lo, t)
        out[k] = torch.where(hit, hi, out[k]); return out
    def cast(self, O, D, skip=()):
        """First surface along each ray: number, distance factor and texture place (u, v in 0..1)."""
        shape = D.shape[:-1]; D = D.reshape(-1, 3); O = O.reshape(-1, 3).expand(len(D), 3) if O.numel() == 3 else O.reshape(-1, 3); best = torch.full((len(D),), 1e9, device=DEV); who = torch.full((len(D),), -1, dtype=torch.long, device=DEV); uv = torch.zeros(len(D), 2, device=DEV); tall = self.h - self.top
        for s in range(self.W):
            q = self.a[s] - O[:, [0, 2]]; e = self.d[s] * self.len[s]; det = D[:, 0] * e[1] - D[:, 2] * e[0]; det = torch.where(det.abs() < 1e-9, torch.full_like(det, 1e-9), det); t = (q[:, 0] * e[1] - q[:, 1] * e[0]) / det; w = (q[:, 0] * D[:, 2] - q[:, 1] * D[:, 0]) / det; m = (t > 1e-5) & (t < best) & (w >= -1e-4) & (w <= 1 + 1e-4); best = torch.where(m, t, best); who[m] = s; uv[m, 0] = w[m]
        wall = who >= 0; uv[wall, 1] = ((O[:, 1] + best * D[:, 1] - self.top) / tall)[wall]
        for j, (c, r) in enumerate(self.cols):
            t = self.meet_column(j, O, D); m = (t > 1e-5) & (t < best); best = torch.where(m, t, best); who[m] = self.W + 2 + j; p = O + best[:, None] * D; uv[m] = torch.stack([(torch.atan2(p[:, 0] - c[0], p[:, 2] - c[1]) / (2 * np.pi)) % 1, (p[:, 1] - self.top) / tall], 1)[m]
        for s, y in ((self.W, self.h), (self.W + 1, self.top)):
            if s in skip: continue
            t = (y - O[:, 1]) / torch.where(D[:, 1].abs() < 1e-9, torch.full_like(best, 1e-9), D[:, 1]); m = (t > 1e-5) & (t < best); best = torch.where(m, t, best); who[m] = s; p = O + best[:, None] * D; uv[m] = torch.stack([(p[:, 0] - self.lo[0]) / self.size[0], (p[:, 2] - self.lo[1]) / self.size[1]], 1)[m]
        return who.view(shape), best.view(shape), uv.view(*shape, 2)

    @patient
    def lay(self, img, K, R, O, gain=1., ramp=0, weight=None, least=0., grazing=.09, over=False, done=.37):
        """Lays a picture onto every surface it sees. R: camera to level frame. The sharper, more frontal source wins; edges of the picture fade."""
        H, W = img.shape[:2]; I = T(img).permute(2, 0, 1)[None]; R, O = T(R), T(O); w_ = T(weight)[None, None] if weight is not None else None
        bands = [(s, y, y + max(8, int(BAND / c.shape[1]))) for s, c in enumerate(self.conf) for y in range(0, len(c), max(8, int(BAND / c.shape[1])))]
        for s, y0, y1 in bands:                                  # in bands, so that large surfaces need little extra memory
            tex, conf = self.tex[s][:, y0:y1], self.conf[s][y0:y1]; X, N = self.points(s, y0, y1); d = X - O; c = d @ R; z = c[..., 2]; u = c[..., 0] / z.clamp(min=1e-4) * K[0, 0] + K[0, 2]; v = c[..., 1] / z.clamp(min=1e-4) * K[1, 1] + K[1, 2]; m = (z > .02) & (u > 0) & (v > 0) & (u < W - 1) & (v < H - 1) & ((d * N).sum(-1) < 0)
            if not m.any(): continue
            who, t, _ = self.cast(O, d[m]); ok = (who == s) & (t > .985); m = m.clone(); m[m.clone()] = ok
            if not m.any(): continue
            dist = d.norm(dim=-1); face = (-(d * N).sum(-1) / dist).clamp(0, 1); dens = K[1, 1] * face / dist / min(self.ppm[s], 120) * gain; dens = dens * ((face - grazing) / .06).clamp(.02, 1); g = torch.stack([(u + .5) / W * 2 - 1, (v + .5) / H * 2 - 1], -1)[None]; new = F.grid_sample(I, g, mode='bicubic', align_corners=False, padding_mode='border')[0].clamp(0, 255); q = dens.clamp(0, 1)
            if ramp: q = q * (torch.minimum(torch.minimum(u, W - 1 - u), torch.minimum(v, H - 1 - v)) / ramp).clamp(.02, 1)
            sure = F.grid_sample(w_, g, mode='bilinear', align_corners=False)[0, 0] if w_ is not None else torch.ones_like(q)
            if over:                                             # a finished painting: it replaces what lies under its mask, with a soft edge
                old = conf; worth = torch.where(old > .9, torch.ones_like(q), ((q / old.clamp(min=.02) - .6) / .3).clamp(0, 1)); a = torch.where(m, sure * worth, torch.zeros_like(q)); tex.copy_(tex * (1 - a) + new * a); conf.copy_(torch.where(a > .5, torch.maximum(old, q.clamp(min=done)), old)); continue
            q = q * sure
            q = torch.where(m & (dens > least), q, torch.zeros_like(q)); old = conf; a = q / (q + old * 1.0 + 1e-6); a = torch.where(old <= 0, (q > 0).float(), a ** 2 / (a ** 2 + (1 - a) ** 2)); tex.copy_(tex * (1 - a) + new * a); conf.copy_(torch.maximum(old, q))

    @patient
    def view(self, K, R, O, size, tex=None, conf=None, skip=()):
        """Draws the room. Returns picture, confidence, surface numbers and distance."""
        W, H = size; v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij'); D = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) @ T(R).T; who, t, uv = self.cast(T(O), D, skip); img = torch.zeros(H, W, 3, device=DEV); cf = torch.zeros(H, W, device=DEV); tex, conf = tex or self.tex, conf or self.conf
        for s in range(len(self.tex)):
            m = who == s
            if m.any(): g = (uv[m] * 2 - 1)[None, None]; img[m] = F.grid_sample(tex[s][None], g, mode='bilinear', align_corners=False, padding_mode='border')[0, :, 0].T; cf[m] = F.grid_sample(conf[s][None, None], g, mode='bilinear', align_corners=False, padding_mode='border')[0, 0, 0]
        return img, cf, who, t

def look(yaw, pitch=0):
    """Camera to level rotation; yaw to the right, pitch downwards, degrees."""
    a, b = np.radians(yaw), np.radians(pitch); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
def lens(W, H, fov): f = W / 2 / np.tan(np.radians(fov) / 2); return np.array([[f, 0, W / 2 - .5], [0, f, H / 2 - .5], [0, 0, 1]])
