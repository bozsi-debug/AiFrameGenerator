"""Triangle drawing on the graphics card (or the processor): the same results as skin.raster, much faster."""
import numpy as np, torch
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
def T(x, t=torch.float32): return x.to(DEV, t) if torch.is_tensor(x) else torch.as_tensor(np.ascontiguousarray(x)).to(DEV, t)

@torch.inference_mode()
def draw(P, F, size, budget=24_000_000, box=None):
    """P: x, y in pixels and depth (smaller is nearer). Returns depth, face number (-1: none) and barycentrics as tensors."""
    h, w = size; P, F = T(P), T(F, torch.int64); t = P[F]; a, b, c = t[:, 0], t[:, 1], t[:, 2]; z = torch.full((h * w,), float('inf'), device=DEV); who = torch.full((h * w,), -1, dtype=torch.int64, device=DEV)
    top = torch.tensor([w - 1, h - 1], device=DEV); lo = torch.floor(t[..., :2].amin(1)).clamp(min=0); hi = torch.minimum(torch.ceil(t[..., :2].amax(1)), top)
    if box is not None: lo, hi = torch.maximum(lo, box[:, :2]), torch.minimum(hi, box[:, 2:])      # every triangle stays in its own tile
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); ext = (hi - lo + 1); ok = (ext > 0).all(1) & (area.abs() > 1e-9) & torch.isfinite(t).all(-1).all(-1); n = torch.where(ok, ext.amax(1), torch.zeros_like(area))
    def cover(i, x, y):
        A, B, C, S = a[i], b[i], c[i], area[i]; w0 = ((B[:, 0] - x) * (C[:, 1] - y) - (B[:, 1] - y) * (C[:, 0] - x)) / S; w1 = ((C[:, 0] - x) * (A[:, 1] - y) - (C[:, 1] - y) * (A[:, 0] - x)) / S; return w0, w1, 1 - w0 - w1
    for passno in range(2):                                  # first the nearest depth, then whose it is
        s = 0
        for e in (2, 4, 8, 16, 32, 64, 128, 256, 100000):
            I = torch.where((n > s) & (n <= e))[0]; s = e
            if not len(I): continue
            k = int(n[I].max()); g = torch.arange(k * k, device=DEV); gx, gy = (g % k).float(), (g // k).float(); step = max(1, budget // (k * k))
            for q in range(0, len(I), step):
                i = I[q:q + step]; x = (lo[i, 0, None] + gx).reshape(-1); y = (lo[i, 1, None] + gy).reshape(-1); j = i.repeat_interleave(k * k); m = (x <= hi[j, 0]) & (y <= hi[j, 1]); x, y, j = x[m], y[m], j[m]; w0, w1, w2 = cover(j, x, y); m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                x, y, j, w0, w1, w2 = x[m], y[m], j[m], w0[m], w1[m], w2[m]; d = w0 * a[j, 2] + w1 * b[j, 2] + w2 * c[j, 2]; p = (y * w + x).long()
                if passno == 0: z.scatter_reduce_(0, p, d, 'amin')
                else: e_ = d <= z[p]; who[p[e_]] = j[e_]
    m = who >= 0; bc = torch.zeros(h * w, 3, device=DEV); p = torch.where(m)[0]; w0, w1, w2 = cover(who[p], (p % w).float(), (p // w).float()); bc[p] = torch.stack([w0, w1, w2], 1); return z.view(h, w), who.view(h, w), bc.view(h, w, 3)

def raster(P, F, size, attr=None):
    z, who, bc = draw(P, F, size); return z.cpu().numpy(), who.cpu().numpy().astype(np.int32), bc.cpu().numpy()

if __name__ == '__main__':
    import time, sys; from skin import raster as old
    from pathlib import Path; d = np.load(Path(__file__).resolve().parent.parent / 'out/world_hall/body50.npz'); v, f = d['v'], d['f']; P = np.stack([500 + v[:, 0] * 480, 500 - v[:, 1] * 480, -v[:, 2]], 1).astype(np.float32); raster(P, f, (1000, 1000))
    t = time.perf_counter(); A = old(P, f, (1000, 1000)); t1 = time.perf_counter(); B = raster(P, f, (1000, 1000)); t2 = time.perf_counter(); m = A[1] >= 0
    print(f'old {t1 - t:.2f} s, new {t2 - t1:.3f} s, same outline {((B[1] >= 0) == m).mean():.5f}, depth error {np.abs(A[0][m] - B[0][m]).max():.1e}, same face {(A[1][m] == B[1][m]).mean():.4f}')
