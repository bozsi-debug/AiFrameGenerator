"""The light of the film goes on beyond the edge of its picture: where the film meets a painted part, the painted part takes the film's brightness and colour and returns to its own over some metres."""
import numpy as np, torch, torch.nn.functional as F
from paint import blur

def _spread(r, seam, own, cell, reach, ring, rounds=900):
    """Values given at the seam flow over the painted cells and fade out; film cells take no part."""
    R = r * seam; w = own.clamp(0, 1); k = 1 / (1 + (cell / reach) ** 2 / 4); mode = 'circular' if ring else 'replicate'; pad = lambda x: F.pad(F.pad(x[None], (1, 1, 0, 0), mode=mode), (0, 0, 1, 1), mode='replicate')[0]; W = pad(torch.maximum(w, seam)[None]); N = (W[:, :-2, 1:-1] + W[:, 2:, 1:-1] + W[:, 1:-1, :-2] + W[:, 1:-1, 2:]).clamp(min=1e-3)
    for _ in range(rounds): P = pad(R) * W; R = torch.where(seam > 0, r, k * (P[:, :-2, 1:-1] + P[:, 2:, 1:-1] + P[:, 1:-1, :-2] + P[:, 1:-1, 2:]) / N)
    return R

@torch.inference_mode()
def even(M, film, cell=.1, reach=2.5, most=.9):
    """film: for each surface, what the film itself showed (before painting). Walls are one ring, floor and ceiling stand alone."""
    used = []
    for group in (list(range(M.W)), [M.W], [M.W + 1]):
        ring = len(group) > 1; high = max(4, round(M.dim[group[0]][1] / cell)); wide = [max(2, round(M.dim[s][0] / cell)) for s in group]; small = lambda x, w: F.adaptive_avg_pool2d(x[None], (high, w))[0]; f = [film[s].float()[None] for s in group]
        A = torch.cat([small(M.tex[s] * q, w) for s, q, w in zip(group, f, wide)], 2); wf = torch.cat([small(q, w) for q, w in zip(f, wide)], 2); B = torch.cat([small(M.tex[s] * (1 - q), w) for s, q, w in zip(group, f, wide)], 2); wp = 1 - wf
        C = min(8, A.shape[2] - 1); soft = lambda x: blur(F.pad(x[None], (C, C, 0, 0), mode='circular' if ring else 'replicate')[0], 1.6)[..., C:-C]; nf, np_ = soft(wf), soft(wp); r = torch.log((soft(A) / nf.clamp(min=1e-3) + 4) / (soft(B) / np_.clamp(min=1e-3) + 4)); r = r * torch.exp(-(r.abs().amax(0, keepdim=True) / most) ** 6); seam = ((nf > .15) & (np_ > .15)).float()[0]      # a very large difference is another thing, not other light
        if seam.sum() < 3: used.append(0.); continue
        R = _spread(r, seam, wp[0], cell, reach, ring); at = 0
        for s, q, w in zip(group, f, wide):
            H, W = M.conf[s].shape; g = F.interpolate(R[None, :, :, at:at + w], (H, W), mode='bilinear', align_corners=False)[0]; at += w; M.tex[s] = (M.tex[s] * torch.exp(g * (1 - q))).clamp(0, 255)
        used.append(float((r.abs().mean(0) * seam).sum() / seam.sum()))
    return used
