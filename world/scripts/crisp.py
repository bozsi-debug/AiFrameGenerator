"""Walls that the film sees at a very flat angle: one film pixel covers many centimetres there, so seen straight on they are smeared. The painter gets that part straight-on and draws the same wall sharply; the film keeps its colours, its light and the place of everything."""
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from surfaces import T, DEV

def footprint(M, s, f):
    """Centimetres of wall that one film pixel covers along its worse direction."""
    X, N = M.points(s); d = X; r = d.norm(dim=-1); face = (-(d * N).sum(-1) / r).clamp(min=.02); return 100 * r / (f * face)

def edgewise(M, f, px=20):
    """A wall that the film sees almost exactly from its edge has only a few columns of pixels, whatever its length: that is no picture of it. It counts as unseen. Returns how many walls."""
    n = 0
    for s in range(M.W):
        a, b = M.a[s], M.a[s] + M.d[s] * M.len[s]
        if min(float(a[1]), float(b[1])) < .5 or abs(float(a[0] / a[1] - b[0] / b[1])) * f > px or not bool((M.conf[s] > 0).any()): continue
        M.conf[s].zero_(); M.tex[s].zero_(); n += 1
    return n

def turned(M, s):
    """Is the picture of this wall stored mirrored, as seen from inside the room?"""
    X, N = M.points(s); a = X[0, -1] - X[0, 0]; n = N[0, 0]; right = torch.linalg.cross(torch.tensor([0., 1., 0.], device=X.device), -n); return float((a * right).sum()) < 0

def shift_of(new, base):
    """Small displacement of the painter's picture against its model, in pixels."""
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3); a, b = g(base), g(new); e = lambda x: np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)); (dx, dy), sure = cv2.phaseCorrelate(e(a), e(b), cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)); return (dx, dy) if sure > .08 and abs(dx) < 24 and abs(dy) < 24 else (0., 0.)

def alike(new, base):
    """Do both show the same large shapes?"""
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 7); a, b = g(new).ravel(), g(base).ravel(); return float(np.corrcoef(a, b)[0, 1])

def walls(M, flux, f, grade, sharp, say, size=(1024, 768), fine=1.25, coarse=1.9, seeds=(3, 4), keep=None):
    """`f`: focal length of the film in pixels. Returns how many square metres were drawn again."""
    done = 0.; W0, H0 = size
    for s in range(M.W):
        w, h = [float(x) for x in M.dim[s]]; ppm = float(M.ppm[s]); foot = footprint(M, s, f); film = M.film[s].float(); a = ((foot - fine) / (coarse - fine)).clamp(0, 1) * film; a = a * a * (3 - 2 * a)
        if float(a.sum()) / ppm ** 2 < 1.2: continue
        a = torch.maximum(a, a.amax(0, keepdim=True) * (1 - film)); film = torch.ones_like(film)      # above and below the film picture its smear was only drawn out further: the same wall, one drawing
        cols = torch.where(a.amax(0) > .3)[0]
        if len(cols) < .5 * ppm: continue
        x0, x1 = float(cols[0]) / ppm, float(cols[-1]) / ppm; k = H0 / h; wide = W0 / k; n = max(1, int(np.ceil((x1 - x0 + .2) / (wide * .8)))); mid = np.linspace(x0 + wide * .4 - .1, x1 - wide * .4 + .1, n) if n > 1 else [(x0 + x1) / 2]; mirror = turned(M, s); a = F.avg_pool2d(F.max_pool2d(a[None, None], 2 * int(.06 * ppm) + 1, 1, int(.06 * ppm)), 2 * int(.1 * ppm) + 1, 1, int(.1 * ppm), count_include_pad=False)[0, 0] * F.avg_pool2d(film[None, None], 2 * int(.05 * ppm) + 1, 1, int(.05 * ppm), count_include_pad=False)[0, 0]
        for m in mid:
            wd = min(wide, w); l = float(np.clip(m - wd / 2, 0, max(0., w - wd))); c0, c1 = int(l * ppm), min(M.tex[s].shape[2], int((l + wd) * ppm)); z = (int(round(W0 * wd / wide / 32)) * 32, H0); z = (max(320, z[0]), z[1]); piece = M.tex[s][:, :, c0:c1]; base = F.interpolate(piece[None], z[::-1], mode='area' if piece.shape[1] >= z[1] else 'bilinear')[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(); base = base[:, ::-1].copy() if mirror else base; lift = float(np.clip(105 / max(8., base.mean()), 1, 2.6)); show = np.clip(255 * (base / 255.) ** (1 / (1 + .55 * (lift - 1))), 0, 255).astype(np.uint8); best = None; M.park()
            for q in seeds:
                new = np.asarray(flux('crisp_wall', [Image.fromarray(show)], z, seed=q)); dx, dy = shift_of(new, show); new = cv2.warpAffine(new, np.float32([[1, 0, -dx], [0, 1, -dy]]), z, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); ok = alike(new, show); best = (ok, new) if best is None or ok > best[0] else best
                if ok > .8 or ok < .5: break      # good, or hopeless
            M.park(DEV)
            if keep is not None: keep.append((base, show, best[1], best[0]))
            if best[0] < .72: say(f'  lapos szögből látott fal {s}: a festő mást rajzolt ({best[0]:.2f}), marad a film'); continue
            back = np.clip(255 * (best[1] / 255.) ** (1 + .55 * (lift - 1)), 0, 255).astype(np.uint8); g = grade(back, base, np.ones(base.shape[:2], np.uint8), sig=22, much=1.); M.park(); big = sharp(g); M.park(DEV); big = big[:, ::-1].copy() if mirror else big; new = F.interpolate(T(big).permute(2, 0, 1)[None], (piece.shape[1], c1 - c0), mode='bicubic', align_corners=False)[0].clamp(0, 255); x = torch.arange(c1 - c0, device=DEV) / ppm; e = torch.minimum(x if c0 > 0 else x + 9, (wd - x) if c1 < M.tex[s].shape[2] else 9 + 0 * x); b = a[:, c0:c1] * (e / .4).clamp(0, 1); M.tex[s][:, :, c0:c1] = piece * (1 - b) + new * b; done += float(b.sum()) / ppm ** 2
    return done
