"""Closes the place around the paused camera: a full turn of pictures painted from the same point, so walls simply continue."""
import cv2, numpy as np
from PIL import Image
W, H = 8192, 4096                                       # whole sphere; the paused frame keeps its own sharper texture

def rot(yaw, pitch):
    """Camera-to-paused-camera rotation; x right, y down, z forward."""
    a, b = np.radians(yaw), np.radians(pitch); Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); X = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    return Y @ X                                        # positive pitch looks down

def level(up):
    """Rotation from the paused camera to a frame whose y axis is exactly down, keeping its heading."""
    d = -np.asarray(up, float); d /= np.linalg.norm(d); z = np.array([0, 0, 1.]) - d[2] * d; z /= np.linalg.norm(z); return np.stack([np.cross(d, z), d, z])

def lens(size, fov):
    f = size[0] / 2 / np.tan(np.radians(fov) / 2); return np.array([[f, 0, size[0] / 2 - .5], [0, f, size[1] / 2 - .5], [0, 0, 1]])

def grid(size, K):
    u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1])); return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)

def to_pano(d, w=W, h=H):
    """Direction -> panorama pixel."""
    return ((np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + .5) * w - .5).astype(np.float32), ((np.arcsin(np.clip(d[..., 1] / np.linalg.norm(d, axis=-1), -1, 1)) / np.pi + .5) * h - .5).astype(np.float32)

def dirs(w=W, h=H, rows=slice(None)):
    t = ((np.arange(w) + .5) / w - .5) * 2 * np.pi; p = ((np.arange(h)[rows] + .5) / h - .5) * np.pi; c = np.cos(p)[:, None]
    return np.stack([np.sin(t)[None] * c, np.repeat(np.sin(p)[:, None], w, 1), np.cos(t)[None] * c], -1).astype(np.float32)

class Sphere:
    def __init__(self, w=W, h=H):
        self.w, self.h = w, h; self.rgb = np.zeros((h, w, 3), np.uint8); self.know = np.zeros((h, w), np.float32)
    def look(self, R, K, size):
        """Perspective view out of the panorama: picture and known share."""
        n = int(np.clip(round(self.w / 360 / (size[0] / (2 * np.degrees(np.arctan(size[0] / 2 / K[0, 0]))))), 1, 3)); big = (size[0] * n, size[1] * n); Kb = K.copy(); Kb[:2] *= n; Kb[0, 2] += (n - 1) / 2; Kb[1, 2] += (n - 1) / 2        # finer first, then averaged: nothing flickers
        u, v = to_pano(grid(big, Kb) @ R.T, self.w, self.h); f = dict(interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); img, know = cv2.remap(self.rgb, u, v, **f), cv2.remap(self.know, u, v, **f)
        return (img, know) if n == 1 else (cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(know, size, interpolation=cv2.INTER_AREA))
    def paste(self, img, R, K, only_new=True, ramp=0):
        """Adds a perspective picture; what is already known keeps priority."""
        import torch, torch.nn.functional as F
        h, w = img.shape[:2]; step = 1024; g = lambda x: torch.from_numpy(np.ascontiguousarray(x)).cuda(); src = g(img).permute(2, 0, 1)[None].float(); M = torch.tensor(np.asarray(R), dtype=torch.float32).cuda(); dens = w / (2 * np.degrees(np.arctan(w / 2 / K[0, 0]))) / (self.w / 360)
        if dens > 1.5: src = F.avg_pool2d(F.pad(src, (1, 1, 1, 1), mode='replicate'), 3, 1) * .6 + src * .4      # keeps fine lines from flickering
        a_ = ((torch.arange(self.w, device='cuda') + .5) / self.w - .5) * 2 * np.pi; sn, cs = torch.sin(a_)[None], torch.cos(a_)[None]
        for y in range(0, self.h, step):
            r = slice(y, min(self.h, y + step)); e_ = (((torch.arange(r.start, r.stop, device='cuda') + .5) / self.h - .5) * np.pi)[:, None]; c_ = torch.cos(e_); d = torch.stack([sn * c_, torch.sin(e_).expand(-1, self.w), cs * c_], -1) @ M; z = d[..., 2]; ok = z > .05; zz = torch.where(ok, z, torch.ones_like(z)); u, v = d[..., 0] / zz * K[0, 0] + K[0, 2], d[..., 1] / zz * K[1, 1] + K[1, 2]; ok &= (u > .5) & (v > .5) & (u < w - 1.5) & (v < h - 1.5)
            if not ok.any(): continue
            new = F.grid_sample(src, torch.stack([(u + .5) / w * 2 - 1, (v + .5) / h * 2 - 1], -1)[None], mode='bicubic', align_corners=False, padding_mode='border')[0].permute(1, 2, 0); know = g(self.know[r]); a = ok.float() * (1 - know if only_new else 1); a = torch.where(ok & (know < .02), torch.ones_like(a), a)      # painted pictures fade out towards their edge and the next one fades in
            edge = (torch.minimum(torch.minimum(u, w - 1 - u), torch.minimum(v, h - 1 - v)) / ramp).clamp(0, 1) if ramp else 1.
            self.rgb[r] = (g(self.rgb[r]).float() * (1 - a[..., None]) + new * a[..., None]).clamp(0, 255).byte().cpu().numpy(); self.know[r] = torch.maximum(know, ok.float() * edge).cpu().numpy()

def match(new, old, know, wrap=False):
    """Carries the light and colour of the known pixels over into the new ones: exact at the seam, softer further away."""
    h, w = new.shape[:2]; k = 256 / w; sz = (256, max(2, round(h * k))); sm = lambda x: cv2.resize(x.astype(np.float32), sz, interpolation=cv2.INTER_AREA); m = sm((know > .97).astype(np.float32)); m = np.where(m > .6, m, 0)
    if m.sum() < 20: return new
    r = np.log((sm(old) + 5) / (sm(new) + 5)).clip(-1., 1.); acc = np.zeros_like(r); tot = np.zeros_like(m); pad = 64
    g = lambda x, s: cv2.GaussianBlur(np.pad(x, ((0, 0), (pad, pad)) + ((0, 0),) * (x.ndim - 2), 'wrap') if wrap else x, (0, 0), s)[:, pad:-pad] if wrap else cv2.GaussianBlur(x, (0, 0), s)
    for s, c in ((5, 1.), (14, .02), (40, .001)): acc += c * g(r * m[..., None], s); tot += c * g(m, s)
    # Lightness carries far, colour only close to the seam: spread further it turns into stains.
    r = acc / np.maximum(tot, 1e-9)[..., None]; far = cv2.distanceTransform((m < .5).astype(np.uint8), cv2.DIST_L2, 5)[..., None]; light = r.mean(-1, keepdims=True); r = light + (r - light) * (.12 + .75 * np.exp(-far / 12)); r = cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC); return ((new.astype(np.float32) + 5) * np.exp(r) - 5).clip(0, 255).astype(np.uint8)

def palette(img, m=None):
    """Median lightness and mean colour (Lab), ignoring burnt-out lights."""
    L = cv2.cvtColor((img / 255).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3); L = L if m is None else L[m.ravel()]; L = L[(L[:, 0] < 92)] if (L[:, 0] < 92).any() else L; return np.array([np.median(L[:, 0]), *L[:, 1:].mean(0)], np.float32)

def anchor(new, hole, film):
    """The magenta marker pushes painted areas towards green and blue. Bring them back to the colours of the film."""
    if hole.sum() < 200: return new
    L = cv2.cvtColor((new / 255).astype(np.float32), cv2.COLOR_RGB2LAB); now = palette(new, hole); w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 10)[..., None]; d = (film - now) * [0, .9, .9]
    k = np.clip((film[0] + 2) / (now[0] + 2), .45, 1.8) ** .6; T = L + d * np.clip(L[..., :1] / max(now[0], 8), .3, 1.5); T[..., 0] = L[..., 0] * k; L = L * (1 - w) + T * w
    return (cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB) * 255).clip(0, 255).astype(np.uint8)

def tones(img, m=None):
    """Colour per lightness: the film's mean and spread of a/L and b/L, without burnt-out or black areas."""
    L = cv2.cvtColor((img / 255).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3); L = L if m is None else L[m.ravel()]; ok = (L[:, 0] < 90) & (L[:, 0] > 4); L = L[ok] if ok.sum() > 100 else L; s = L[:, 1:] / (L[:, :1] + 12); lo, hi = np.percentile(s, 3, 0), np.percentile(s, 97, 0); s = s.clip(lo, hi); return np.array([np.median(s, 0), s.std(0) + 1e-3])

def grade(new, hole, film, strength=.85):
    """Gives a painted area the film's own range of colours: same centre, never a wider spread."""
    if hole.sum() < 200: return new
    L = cv2.cvtColor((new / 255).astype(np.float32), cv2.COLOR_RGB2LAB); now = tones(new, hole); s = L[..., 1:] / (L[..., :1] + 12); t = film[0] + (s - now[0]) * np.minimum(1, film[1] / now[1]); w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 6)[..., None] * strength; L[..., 1:] = (s * (1 - w) + t * w) * (L[..., :1] + 12); return (cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB) * 255).clip(0, 255).astype(np.uint8)
