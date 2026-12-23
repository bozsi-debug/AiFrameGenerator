"""The view all around the film camera as one picture (equal steps of direction), in the level frame: x right, y down, z away. Column = yaw (-180..180), row = height above the horizon."""
import cv2, numpy as np, torch
import torch.nn.functional as F
from surfaces import DEV, T, look, lens
from vram import patient
UP, DOWN = 78., 62.                   # degrees above and below the horizon that are kept

class Ball:
    def __init__(self, W=8192):
        self.W, self.H = W, round(W * (UP + DOWN) / 360); self.tex = torch.zeros(3, self.H, W, device=DEV); self.know = torch.zeros(self.H, W, device=DEV); self.fine = torch.zeros(self.H, W, device=DEV)      # know: 0 open, .6 painted, 1 film
    def dirs(self, a=0, b=None):
        """Directions of the rows a to b, (h, W, 3), length 1."""
        b = self.H if b is None else b; el = torch.deg2rad(UP - (torch.arange(a, b, device=DEV) + .5) / self.H * (UP + DOWN))[:, None]; az = ((torch.arange(self.W, device=DEV) + .5) / self.W * 2 - 1)[None] * np.pi; return torch.stack([torch.sin(az) * torch.cos(el), -torch.sin(el).expand(-1, self.W), torch.cos(az) * torch.cos(el)], -1)
    def place(self, d):
        """Column and row (in pixels) of directions in the level frame."""
        az = torch.atan2(d[..., 0], d[..., 2]); el = torch.rad2deg(torch.atan2(-d[..., 1], torch.hypot(d[..., 0], d[..., 2]))); return (az / np.pi + 1) / 2 * self.W - .5, (UP - el) / (UP + DOWN) * self.H - .5
    def sample(self, tex, x, y, mode='bilinear'):
        """tex (C, H, W) at pixel places; runs on across the seam behind the camera."""
        k = 8; t = torch.cat([tex[..., -k:], tex, tex[..., :k]], -1); g = torch.stack([(x + k + .5) / t.shape[-1] * 2 - 1, (y + .5) / t.shape[-2] * 2 - 1], -1); return F.grid_sample(t[None], g[None], mode=mode, align_corners=False, padding_mode='border')[0]
    @patient
    def look(self, K, R, size, tex=None):
        """The picture a camera would see (R: camera to level), and how well each pixel is known."""
        W, H = size; v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij'); d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) @ T(R).T; x, y = self.place(d); t = self.tex if tex is None else tex; k = self.W / (2 * np.pi) / K[0, 0]
        if k > 1.6: s = k / 2; t = blur(t, s)               # no jagged edges in small pictures
        out = (y >= -.5) & (y <= self.H - .5); return self.sample(t, x, y).permute(1, 2, 0), torch.where(out, self.sample(self.know[None], x, y)[0], torch.zeros_like(x))
    @patient
    def lay(self, img, K, R, weight=None, value=.6, ramp=0):
        """Puts a picture onto the ball, as far as `weight` allows, softly at its edges."""
        H, W = img.shape[:2]; I = T(img).permute(2, 0, 1)[None]; R = T(R); w_ = T(weight)[None, None] if weight is not None else None
        for a in range(0, self.H, 512):
            b = min(self.H, a + 512); c = self.dirs(a, b) @ R; z = c[..., 2].clamp(min=1e-4); u = c[..., 0] / z * K[0, 0] + K[0, 2]; v = c[..., 1] / z * K[1, 1] + K[1, 2]; m = (c[..., 2] > .02) & (u > -.5) & (v > -.5) & (u < W - .5) & (v < H - .5)
            if not m.any(): continue
            g = torch.stack([(u + .5) / W * 2 - 1, (v + .5) / H * 2 - 1], -1)[None]; new = F.grid_sample(I, g, mode='bicubic', align_corners=False, padding_mode='border')[0].clamp(0, 255); q = m.float()
            if ramp: q = q * (torch.minimum(torch.minimum(u + 1, W - u), torch.minimum(v + 1, H - v)) / ramp).clamp(0, 1)
            if w_ is not None: q = q * F.grid_sample(w_, g, mode='bilinear', align_corners=False)[0, 0]
            old = self.know[a:b]; s = torch.where(old <= .02, (q > 0).float(), q); self.tex[:, a:b] = self.tex[:, a:b] * (1 - s) + new * s; self.know[a:b] = torch.maximum(old, torch.where(q > .02, torch.full_like(old, value), torch.zeros_like(old)))
    def image(self, w=2048): return cv2.resize(self.tex.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(), (w, round(w * self.H / self.W)), interpolation=cv2.INTER_AREA)

def blur(t, s):
    k = max(3, int(s * 6) | 1); x = torch.arange(k, device=t.device, dtype=t.dtype) - k // 2; g = torch.exp(-.5 * (x / s) ** 2); g = g / g.sum(); c = t.shape[0]; y = F.conv2d(F.pad(t[None], (k // 2, k // 2, 0, 0), mode='circular'), g[None, None, None].expand(c, 1, 1, k), groups=c); return F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode='replicate'), g[None, None, :, None].expand(c, 1, k, 1), groups=c)[0]
