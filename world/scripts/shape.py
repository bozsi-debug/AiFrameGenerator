"""Turns a cut-out person or object into a closed 3D body: the network of TripoSG (weights MIT, our own code in solid.py) and our own search for the surface."""

from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
torch.cuda.is_bf16_supported = lambda *a, **k: False

def rooms(s, plateau=11.2, reach=(.5, 1.5, 2.5, 4.)):
    """The network often answers with a hollow shell instead of a solid body, and where it is unsure the shell is only a dip in the values around it (7 to 9 instead of 12). Air is let in from the border of the grid; dips stop it too. A wide room that it does not reach, or only through slits, belongs to the body. `s` is positive inside; the answer is positive in such rooms and zero on the middle of the wall around them, or None."""
    from scipy import ndimage as ndi
    p = 10; low = np.pad(s, p, constant_values=float(s.min())); wall = low > -plateau; fill = np.zeros_like(wall); body = max(1, int((low > 0).sum())); air = None
    for r in reach:                                          # slits of up to twice `r` cells count as closed
        far = ndi.distance_transform_edt(~wall); lab, n = ndi.label(far > r); own = lab[0, 0, 0]
        if n > 1:
            size = np.bincount(lab.ravel(), minlength=n + 1); deep = np.asarray(ndi.maximum(far, lab, np.arange(n + 1))); keep = (deep > max(2., 1.4 * r)) & (size > .002 * body); keep[[0, own]] = False
            if keep.any(): room = (ndi.distance_transform_edt(~keep[lab]) <= r + .6) & ~wall; fill |= room; wall |= room
    if not fill.any(): return None, 0.
    air = ~wall; df, da = ndi.distance_transform_edt(~fill), ndi.distance_transform_edt(~air); g = np.where(df > 4, -4., np.clip(da - df, -4, 4)); g = ndi.gaussian_filter(g.astype(np.float32), .7); c = slice(p, -p); return g[c, c, c], float(fill.sum() / body)

LEVELS = (0., 2., 4., 6., 7.5)

@torch.no_grad()
def extract(latents, read, bounds=1.005, octree_depth=9, told=None, **k):
    """Surface of a shape. The published search starts on a grid of 63 cells and throws away what it misses there; this one reads every point of a grid of 126, closes hollow bodies and then looks twice (or four times) as fine near the surface only. No cell is ever guessed."""
    from skimage import measure
    F = torch.nn.functional; b = [-bounds] * 3 + [bounds] * 3 if isinstance(bounds, (int, float)) else list(bounds); lo = torch.tensor(b[:3], dtype=torch.float32, device=latents.device); size = torch.tensor(b[3:], dtype=torch.float32, device=latents.device) - lo; n = 126
    ask = lambda idx, n: read(latents, idx.float() / n * size + lo).float().clamp(-12, 12)
    a = torch.arange(n + 1, device=latents.device); first = torch.stack(torch.meshgrid(a[::2], a[::2], a[::2], indexing='ij'), -1); m = first.shape[0]; rough = torch.cat([ask(first[i:i + 16].reshape(-1, 3), n) for i in range(0, m, 16)]).view(m, m, m) > -11.5; s = torch.full((n + 1,) * 3, -12., device=latents.device)      # every second point tells where the body is; the box around it is read point by point
    if not rough.any(): return [(None, None)]
    box = [slice(max(0, 2 * int(q[0]) - 6), min(n, 2 * int(q[-1]) + 6) + 1) for q in (torch.where(rough.any(j).any(k))[0] for j, k in ((2, 1), (2, 0), (1, 0)))]
    for i in range(box[0].start, box[0].stop, 32): r = slice(i, min(i + 32, box[0].stop)); p = torch.stack(torch.meshgrid(a[r], a[box[1]], a[box[2]], indexing='ij'), -1); s[r, box[1], box[2]] = ask(p.reshape(-1, 3), n).view(p.shape[:3])
    s[[0, -1]] = -12.; s[:, [0, -1]] = -12.; s[:, :, [0, -1]] = -12.; extract.grid = s.cpu().numpy().astype(np.float16) if getattr(extract, 'watch', False) else None; g, share = rooms(s.cpu().numpy()); extract.hollow = share; g = None if g is None else torch.from_numpy(g).to(s.device)
    # Where the network is unsure of a whole body, its surface hardly reaches zero and comes out in shreds. Then the level is lowered until the body holds together.
    whole_ = [int(abs(measure.euler_number((s > -q).cpu().numpy(), 1))) for q in LEVELS]; low = next((i for i, e in enumerate(whole_) if e < 60), int(np.argmin(whole_))); extract.level = LEVELS[low]; lift = lambda x: x + LEVELS[low] * (1 - (x / 12.) ** 2) if low else x; s = lift(s)
    s = s.cpu()
    for level in range(max(0, octree_depth - 7)):
        near = 11. if level == 0 else 5.; new = torch.empty((2 * n + 1,) * 3, dtype=torch.float32 if level == 0 else torch.float16); step = 24 if level == 0 else 12
        grow = lambda x: F.interpolate(x[None, None], size=tuple(2 * q - 1 for q in x.shape), mode='trilinear', align_corners=True)[0, 0]
        for i in range(0, n, step):
            j = min(n, i + step); a0, a1 = max(0, i - 1), min(n, j + 1); up = grow(s[a0:a1 + 1].to(latents.device).float()); need = F.max_pool3d((up.abs() < near).half()[None, None], 3, 1, 1)[0, 0] > 0
            if level == 0: need |= F.max_pool3d((up > 0).half()[None, None], 3, 1, 1)[0, 0] != F.max_pool3d((up > 0).half()[None, None], 1)[0, 0]
            if g is not None: G = grow(g[a0:a1 + 1]); need &= G < 1.
            cut = slice(2 * (i - a0), 2 * (j - a0) + 1); need, up = need[cut], up[cut]; idx = torch.nonzero(need); idx[:, 0] += 2 * i
            if len(idx): up[need] = lift(ask(idx, 2 * n)).to(up.dtype)
            if g is not None: up = torch.maximum(up, 3. * G[cut])
            new[2 * i:2 * j + 1] = up.cpu().to(new.dtype)
        n *= 2; s = new
        if g is not None and level + 1 < octree_depth - 7: g = grow(g) if n < 200 else None
    v = s.float().numpy(); v[[0, -1]] = -12; v[:, [0, -1]] = -12; v[:, :, [0, -1]] = -12; on = v > 0
    if not on.any(): return [(None, None)]
    box = [slice(max(0, q[0] - 2), q[-1] + 3) for q in (np.where(on.any(tuple(j for j in range(3) if j != i)))[0] for i in range(3))]; V, T, _, _ = measure.marching_cubes(v[tuple(box)], 0.); V = (V + [q.start for q in box]) / n * size.cpu().numpy() + lo.cpu().numpy(); torch.cuda.empty_cache(); return [(V.astype(np.float32), np.ascontiguousarray(T[:, ::-1]))]

def halves(path):
    """Weights in half precision. The first call stores them, reading one tensor at a time: mapping the full 5.5 GB file can exceed what Windows can commit."""
    from safetensors import safe_open; from safetensors.numpy import save_file
    small = path.with_name('half.safetensors')
    if not small.exists():
        with safe_open(path, 'numpy') as f: out = {k: f.get_tensor(k).astype(np.float16) for k in f.keys()}
        save_file(out, small)
    with safe_open(small, 'numpy') as f: return {k: torch.from_numpy(f.get_tensor(k)) for k in f.keys()}

def merge(v, f, cell):
    """Joins points that share a small cell."""
    k = np.floor((v - v.min(0)) / cell).astype(np.int64); key = k[:, 0] * 4_000_000 + k[:, 1] * 2_000 + k[:, 2]; u, i, n = np.unique(key, return_inverse=True, return_counts=True); w = np.stack([np.bincount(i, v[:, j]) / n for j in range(3)], 1).astype(np.float32); f = i[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; f = f[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]]; return w, f

from vram import patient
class Shaper:
    def __init__(self):
        from solid import Solid
        self.pipe = Solid(ROOT / 'models/triposg', lambda folder: halves(folder / 'diffusion_pytorch_model.safetensors')); self.away = False; self.stage = torch.cuda.is_available() and torch.cuda.mem_get_info()[1] < 6.5 * 2**30; self.pipe.to('cuda' if torch.cuda.is_available() and not self.stage else 'cpu')

    @torch.inference_mode()
    @patient
    def __call__(self, square, steps=20, guidance=7., depth=9, seed=1, faces=40000, thrift=1):
        """`square` is the subject on white. Returns vertices (x right, y up, z towards the camera) and faces."""
        P = self.pipe; card = torch.cuda.is_available()
        if self.away and not self.stage: P.read.memory = None; torch.cuda.empty_cache(); P.net.to('cuda'); P.eye.to('cuda'); self.away = False
        torch.cuda.empty_cache(); P.read.memory = None
        # On a small card only the part at work is on it: first the eye, then the shape network, then the surface search.
        if self.stage: P.net.to('cpu'); P.read.to('cpu'); torch.cuda.empty_cache(); P.eye.to('cuda')
        seen = P.look(square)
        if self.stage: P.eye.to('cpu'); torch.cuda.empty_cache(); P.net.to('cuda')
        z = P.dream(seen, steps, guidance, seed, thrift)
        if self.stage or card and torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < 6 * 2**30: self.away = True; P.net.to('cpu'); P.eye.to('cpu'); torch.cuda.empty_cache(); P.read.to('cuda')
        v, f = extract(z, P.read, octree_depth=depth)[0]
        if v is None: raise ValueError('the network found no solid in this picture')
        v, f = np.asarray(v, np.float32), np.asarray(f, np.int64)
        import fast_simplification
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        lab = connected_components(coo_matrix((np.ones(2 * len(f), bool), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]
        size = np.bincount(lab[f[:, 0]]); f = f[size[lab[f[:, 0]]] > .03 * size.max()]; u, i = np.unique(f, return_inverse=True); v, f = v[u], i.reshape(-1, 3)
        from pose import outward; f = outward(v, f)
        if len(f) > 1_500_000: v, f = merge(v, f, (np.ptp(v, 0).max()) / 420)      # a coarse pass first: the fine one needs a lot of memory
        if len(f) > faces: v, f = fast_simplification.simplify(v, f.astype(np.int32), 1 - faces / len(f))
        return np.asarray(v, np.float32), np.asarray(f, np.int32)

def square(img, mask, soft=1.2, pad=.1):
    """Subject on white in the middle of a square, plus the map from picture pixels to square pixels."""
    import cv2
    y, x = np.where(mask); x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1; s = max(x1 - x0, y1 - y0) * (1 + 2 * pad); k = 1024 / s
    M = np.float32([[k, 0, 512 - k * (x0 + x1) / 2], [0, k, 512 - k * (y0 + y1) / 2]]); a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), soft)[..., None]
    a = np.clip((a - .5) * 2, 0, 1)                     # eats the background fringe
    return Image.fromarray(cv2.warpAffine((np.asarray(img) * a + 255 * (1 - a)).astype(np.float32), M, (1024, 1024), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderValue=(255, 255, 255)).clip(0, 255).astype(np.uint8)), M
