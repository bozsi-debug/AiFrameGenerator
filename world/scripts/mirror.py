"""Takes the mirror picture out of a polished floor: what the floor really looks like, and how strongly it mirrors."""
import cv2, numpy as np, torch
from surfaces import T, DEV

def fresnel(cos): return .04 + .96 * (1 - cos) ** 5
def grazing(cos): return .08 + .92 * (1 - cos) ** 3        # how the viewer lets the mirroring grow towards flat angles
def polish(gloss=0., rough=.006, ref=.5, wave=0.): return dict(gloss=float(gloss), rough=float(rough), ref=float(ref), wave=float(wave))      # strength in true (linear) light at the film's angles, spread in radians, mean `grazing` at the film's angles, how wavy the surface is

def streaks(M, reach=(2., 20.)):
    """Does the film's floor mirror something that is not in the picture (windows, the sky, high walls)? Such a mirror picture lies in long streaks that all run towards the camera. Returns how strongly the floor should mirror the room where it is painted, 0 for a matt floor. M is the room with the film laid on it."""
    s = M.W; lo = np.asarray(M.lo, float); k = float(M.ppm[s]); lum = np.log(M.tex[s].float().mean(0).cpu().numpy() + 8).astype(np.float32); seen = (M.conf[s] > .1).float().cpu().numpy()
    th = np.radians(np.linspace(-40, 40, 400)); z = np.linspace(*reach, 300); x = np.tan(th)[None] * z[:, None]; z = np.repeat(z[:, None], 400, 1); u, v = ((x - lo[0]) * k).astype(np.float32), ((z - lo[1]) * k).astype(np.float32); p = cv2.remap(lum, u, v, cv2.INTER_AREA, borderValue=0); w = (cv2.remap(seen, u, v, cv2.INTER_LINEAR, borderValue=0) > .99).astype(np.float32)
    soft = lambda r: cv2.GaussianBlur(p * w, (0, 0), sigmaX=r, sigmaY=.01) / np.maximum(cv2.GaussianBlur(w, (0, 0), sigmaX=r, sigmaY=.01), 1e-3)
    d = (soft(2) - soft(14)) * w; n = w.sum(0); col = n > 60
    if col.sum() < 40: return 0.
    much = float(d[w > 0].std()); share = float((((d.sum(0) / np.maximum(n, 1))[col]) ** 2).mean() / max((d[w > 0] ** 2).mean(), 1e-9)); return float(np.clip(2 * much, .25, .5)) if share > .2 and much > .14 else 0.

def unmirror(M, img, K, R, say=print):
    """img = the film's bare plate seen from (0, 0, 0). Returns the plate with a matt floor and how the floor mirrors (`polish`)."""
    H, W = img.shape[:2]; pic, cf, who, t = M.view(K, R, np.zeros(3), (W, H)); fl = (who == M.W)
    if fl.sum() < 2000: return img, polish()
    v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij'); D = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) @ T(R).T; P = D[fl] * t[fl][:, None]; d = D[fl] / D[fl].norm(dim=1, keepdim=True); up = d * torch.tensor([1, -1, 1], device=DEV); w2, t2, uv = M.cast(P - torch.tensor([0, 1e-3, 0], device=DEV), up)
    m, c = torch.zeros(H, W, 3, device=DEV), torch.zeros(H, W, device=DEV); a, b = torch.zeros(len(P), 3, device=DEV), torch.zeros(len(P), device=DEV)
    for s in range(len(M.tex)):
        k = w2 == s
        if k.any(): g = (uv[k] * 2 - 1)[None, None]; a[k] = torch.nn.functional.grid_sample(M.tex[s][None], g, align_corners=False)[0, :, 0].T; b[k] = torch.nn.functional.grid_sample(M.conf[s][None, None], g, align_corners=False)[0, 0, 0]
    m[fl], c[fl] = a, (b > .1).float(); F_ = torch.zeros(H, W, device=DEV); F_[fl] = fresnel(-d[:, 1].abs() * -1); m, c, F_, f = m.cpu().numpy(), c.cpu().numpy(), F_.cpu().numpy(), fl.cpu().numpy(); f = cv2.erode(f.astype(np.uint8), np.ones((5, 5))) > 0
    lin = lambda x: (np.asarray(x, np.float32) / 255) ** 2.2; back = lambda x: (x.clip(0, 1) ** (1 / 2.2)) * 255; I, best = lin(img), None
    for s in (3, 8, 18):                                       # how rough the polish is: the mirror picture is smeared, mostly downwards
        q = cv2.GaussianBlur(lin(m) * c[..., None], (0, 0), sigmaX=s * .6, sigmaY=s * 2); w = cv2.GaussianBlur(c, (0, 0), sigmaX=s * .6, sigmaY=s * 2); q = q / np.maximum(w, .05)[..., None]; ok = f & (w > .5)
        if ok.sum() < 2000: continue
        x, y = q[ok].mean(1), I[ok].mean(1); A = np.c_[x * F_[ok], x, np.ones(len(x))]; k, *_ = np.linalg.lstsq(A[:, [1, 2]], y, rcond=None); r = 1 - ((A[:, [1, 2]] @ k - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r > best[0]: best = (r, float(k[0]), q, ok, w, s)
    if best is None: return img, polish()
    r, g, q, ok, w, s = best; ang = np.zeros((H, W), np.float32); ang[fl.cpu().numpy()] = d[:, 1].abs().cpu().numpy(); say(f'  padló tükrözése: erősség {g:.2f}, egyezés {r:.0%}, elmosás {s}'); g = float(np.clip(g, 0, 1.3))      # above 1: lamps and windows are brighter than white in the picture
    if r < .15 or g < .02: return img, polish()
    a = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2)[..., None]; matt = np.maximum(I - g * q, .1 * I); return (img * (1 - a) + back(matt) * a).astype(np.uint8), polish(g, s / K[1, 1], float(grazing(ang[ok]).mean()))
