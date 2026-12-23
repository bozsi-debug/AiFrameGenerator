"""Turns one paused frame, plus earlier frames of the same shot, into a walkable layered scene."""
import base64, io, json, sys, time
import cv2, numpy as np
from scipy import ndimage as ndi
from PIL import Image
from da3 import *

def b64(a): return base64.b64encode(a).decode()
def jpg(im, q=90):
    s = io.BytesIO(); Image.fromarray(im).save(s, 'JPEG', quality=q); return b64(s.getvalue())

def rays(K, h, w):
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)

def snap(d):
    """Moves the smeared pixels on a silhouette to the near or the far side."""
    lo, hi = ndi.minimum_filter(d, 5), ndi.maximum_filter(d, 5)
    return np.where(hi / lo > 1.06, np.where(d - lo < hi - d, lo, hi), d).astype(np.float32)

def soften(v, dist, reach):
    """Blurs a nearest-pixel fill more the further it is from real pixels."""
    out = v.astype(np.float32)
    for sigma, start in ((2, 0), (6, .15), (16, .4)):
        t = np.clip((dist / reach - start) * 5, 0, 1)
        b = cv2.GaussianBlur(v.astype(np.float32), (0, 0), sigma)
        if v.ndim == 3: t = t[..., None]
        out = out * (1 - t) + b * t
    return out

LAMA = None
def _patient(f): from vram import patient; return patient(f)
@_patient
def fill(img, mask):
    """Paints the masked part of a picture with LaMa."""
    global LAMA
    if LAMA is None: LAMA = torch.jit.load(str(ROOT / 'models' / 'lama' / 'big-lama.pt'), map_location='cpu').eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; LAMA.to(dev)
    h, w = mask.shape; H, W = -(-h // 8) * 8, -(-w // 8) * 8; pad = ((0, H - h), (0, W - w))
    x = torch.from_numpy(np.pad(img, pad + ((0, 0),), 'edge')).to(dev).permute(2, 0, 1)[None].float() / 255
    m = torch.from_numpy(np.pad(mask, pad, 'edge')).to(dev)[None, None].float()
    with torch.inference_mode(): y = LAMA(x, m)[0, :, :h, :w].permute(1, 2, 0)
    y = (y * 255).clamp(0, 255).byte().cpu().numpy(); LAMA.cpu(); del x, m; torch.cuda.empty_cache()
    return np.where(mask[..., None], y, img)

def matched_depth(model, img, known, target):
    """Depth of a repaired picture, bent to agree with the depth already known around the repair."""
    p = model.inference([img], process_res=max(img.shape[:2])); e = cv2.resize(p.depth[0], img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    A = np.stack([1 / e[known], np.ones(known.sum())], 1); b = 1 / target[known]; wt = np.ones(len(b))
    for _ in range(8):
        c = np.linalg.lstsq(A * wt[:, None], b * wt, rcond=None)[0]; r = np.abs(A @ c - b); wt = 1 / np.sqrt(np.maximum(r, np.median(r) + 1e-6))
    inv = c[0] / e + c[1]; e = 1 / np.clip(inv, b.min() * .5, b.max() * 1.5)
    ratio = np.where(known, target / e, 1).astype(np.float32)
    dist, (iy, ix) = ndi.distance_transform_edt(~known, return_indices=True); reach = .15 * img.shape[1]
    near = soften(ratio[iy, ix], dist, reach); t = np.clip(dist / (2 * reach), 0, 1)
    return (e * (near * (1 - t) + t)).astype(np.float32)

def layer(kind, d, mask, img, K, E, q=90):
    inv = np.where(mask, 1 / np.maximum(d, 1e-6), 0); top = float(inv.max()) or 1
    a = np.where(mask, np.maximum(1, np.round(inv / top * 65535)), 0).astype('<u2')
    return dict(kind=kind, w=d.shape[1], h=d.shape[0], top=top, K=[float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
                E=[float(x) for x in np.asarray(E)[:3, :4].ravel()], depth=b64(a.tobytes()), image=jpg(img, q))

def floor_plane(P, rng):
    """Returns (normal towards the camera, height of the camera over the floor, share of the picture) or None."""
    h, w = P.shape[:2]; Q = P[::3, ::3]
    n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n *= -np.sign((n * Q).sum(-1, keepdims=True))
    ok = (n[..., 1] < -.75); ok[:Q.shape[0] // 2] = False
    C = Q[ok]
    if len(C) < 200: return None
    best = (0, None)
    for _ in range(200):
        a, b, c = C[rng.choice(len(C), 3, replace=False)]
        m = np.cross(b - a, c - a); l = np.linalg.norm(m)
        if l < 1e-9: continue
        m /= l; m = -m if m[1] > 0 else m
        if m[1] > -.8: continue
        inl = np.abs((C - a) @ m) < .02 * C[:, 2]; s = inl.sum()
        if s > best[0]: best = (s, inl)
    if best[0] < .015 * Q.shape[0] * Q.shape[1]: return None
    I = C[best[1]]; c = I.mean(0); m = np.linalg.svd(I - c, full_matrices=False)[2][2]; m = -m if m[1] > 0 else m
    return m, float(-(c @ m)), best[0] / (Q.shape[0] * Q.shape[1])

def build(model, name, title, files, res):
    t0 = time.perf_counter()
    p, t_ai, mem = run(model, files, res)
    k = len(files) - 1                                  # the paused frame is the newest one
    D = np.stack([snap(x) for x in p.depth]); Ks = p.intrinsics
    h, w = D.shape[1:]
    E4 = np.tile(np.eye(4), (len(files), 1, 1)); E4[:, :3, :4] = p.extrinsics[:, :3, :4]
    rel = E4 @ np.linalg.inv(E4[k])                     # paused camera -> camera i
    d, K = D[k], Ks[k]; R = rays(K, h, w); P = R * d[..., None]
    full = np.array(Image.open(files[k]).convert('RGB')); small = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    layers = [layer('photo', d, np.ones_like(d, bool), full, K, np.eye(4), 93)]

    # What the people and furniture hide: paint them out, then measure the depth of the emptied picture.
    n = int(w * .5) | 1; wide = np.pad(d, ((0, 0), (n, n)), 'edge')
    closed = ndi.minimum_filter1d(ndi.maximum_filter1d(wide, n, axis=1), n, axis=1)[:, n:-n]
    around = closed > d * 1.12
    beside = d / ndi.minimum_filter(d, 11) > 1.08; hidden = around.copy()
    if beside.any():
        dist, (iy, ix) = ndi.distance_transform_edt(~beside, return_indices=True); hidden |= (d < d[iy, ix] * .92) & (dist < .1 * w)
    bg, col = d, small
    if hidden.any():
        grown = ndi.binary_dilation(hidden, iterations=max(4, w // 130))
        col = fill(small, grown); bg = np.where(grown, np.maximum(matched_depth(model, col, ~grown, d), d * 1.01), d).astype(np.float32)
        layers.append(layer('filled', bg * 1.02, ndi.binary_dilation(grown, iterations=2), col, K, np.eye(4)))

    # Real detail the earlier frames saw and the paused one does not.
    seen = [(np.eye(4), K, d)]; real = 0
    order = [i for i in np.unique(np.linspace(0, k - 1, min(5, k)).round().astype(int))] if k > 0 else []
    for i in order:
        cam = rel[i]; inv = np.linalg.inv(cam)
        Pi = (rays(Ks[i], h, w) * D[i][..., None]) @ inv[:3, :3].T + inv[:3, 3]
        keep = p.conf[i] > np.percentile(p.conf[i], 12)
        for (Ej, Kj, Dj) in seen:
            q = Pi @ Ej[:3, :3].T + Ej[:3, 3]; z = q[..., 2]; zz = np.maximum(z, 1e-4)
            u = np.round(q[..., 0] / zz * Kj[0, 0] + Kj[0, 2]).astype(int); v = np.round(q[..., 1] / zz * Kj[1, 1] + Kj[1, 2]).astype(int)
            inside = (z > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            Dv = Dj[v.clip(0, h - 1), u.clip(0, w - 1)]
            keep &= ~inside | (z > Dv * 1.06)
        keep = ndi.binary_opening(keep, iterations=2); share = keep.mean()
        if share < .004: continue
        real += share; seen.append((cam, Ks[i], D[i]))
        im = np.array(Image.open(files[i]).convert('RGB').resize((1280, round(1280 * h / w))))
        layers.append(layer('earlier', D[i], ndi.binary_dilation(keep, iterations=2), im, Ks[i], cam))

    fl = floor_plane(P, np.random.default_rng(1))
    med = float(np.median(d)); near = float(np.percentile(d, 1))
    if fl: up, cam_h, share = fl; scale = float(np.clip(1.6 / cam_h, 3 / med, 14 / med))
    else: up, scale, share = np.array([0, -1., 0]), 5 / med, 0; cam_h = 1.6 / scale

    # Beyond the picture's edge there is no information, only a blurred continuation.
    s = w / 504; H, W = round(h / s), 504; px, py = 252, round(H * .45)
    size = (H + 2 * py, W + 2 * px); pad = np.ones(size, bool); pad[py:py + H, px:px + W] = False
    canvas = cv2.copyMakeBorder(cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA), py, py, px, px, cv2.BORDER_REPLICATE)
    target = np.ones(size, np.float32); target[py:py + H, px:px + W] = cv2.resize(bg, (W, H), interpolation=cv2.INTER_NEAREST)
    ci = fill(canvas, pad); cd = matched_depth(model, ci, ~pad, target)
    Kp = np.array([[K[0, 0] / s, 0, K[0, 2] / s + px], [0, K[1, 1] / s, K[1, 2] / s + py], [0, 0, 1]])
    if fl:
        g = rays(Kp, *pad.shape) @ up; zf = np.where(g < -1e-3, -cam_h / np.minimum(g, -1e-3), 1e9)
        cd = np.where(pad, np.minimum(cd, zf * 1.02), cd)
    layers.append(layer('edge', cd.astype(np.float32), ndi.binary_dilation(pad, iterations=2), ci.clip(0, 255).astype('uint8'), Kp, np.eye(4), 80))

    # Walls and people the walker must not pass: the surface, and what is behind it.
    c = 4; walls = dict(w=len(d[0, ::c]), h=len(d[::c, 0]), step=c, front=b64(d[::c, ::c].astype('<f4').tobytes()), back=b64(np.where(around, bg, -1)[::c, ::c].astype('<f4').tobytes()))
    sec = time.perf_counter() - t0; mem = max(mem, torch.cuda.max_memory_allocated() / 2**20)
    info = dict(frames=len(files), ai=round(t_ai, 2), total=round(sec, 2), vram=round(mem), floor=bool(fl), real=round(float(real) * 100, 1), hidden=round(float(hidden.mean()) * 100, 1))
    scene = dict(name=name, title=title, scale=scale, up=[float(x) for x in up], height=cam_h, aspect=w / h, walls=walls, info=info, layers=layers)
    (ROOT / 'viewer' / 'scenes' / f'{name}.js').write_text('addScene(' + json.dumps(scene) + ')', 'utf-8')
    print(name, f'{w}x{h}', info, 'scale', round(scale, 2), 'cam height m', round(cam_h * scale, 2), 'floor share', round(float(share), 3), 'median m', round(med * scale, 2), flush=True)

if __name__ == '__main__':
    m = load('da3-base'); clip = lambda n: sorted((ROOT / 'clips' / n).glob('*.png')); still = lambda n: [ROOT / 'stills' / f'{n}.png']
    run(m, still('room'), 504); fill(np.zeros((420, 1008, 3), 'uint8'), np.eye(420, 1008) > 0)
    for _ in range(2): build(m, 'lobby', '', clip('lobby'), 756)
    build(m, 'lobby', 'Előcsarnok (8 képkocka)', clip('lobby'), 756)
    build(m, 'hall', 'Múzeum (10 képkocka)', clip('hall'), 756)
    for n, t in (('villa', 'Villa (1 kép)'), ('room', 'Szoba (1 kép)'), ('cabin', 'Faház (1 kép)'), ('plaza', 'Tér (1 kép)')): build(m, n, t, still(n), 1008)
