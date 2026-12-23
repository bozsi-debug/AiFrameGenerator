"""Review pictures of the solid bodies: the film camera, a turn around everybody, and the plan and side view of all."""
import cv2, numpy as np, torch, figcard
from pathlib import Path
from draw import draw, T
from sides import Coat, axes
SHEETS = Path(__file__).resolve().parent.parent / 'sheets'
def coat(b):
    c = Coat(b['V'], b['tri'], b['film'], b['uv'], b['col'], b['own']); pics, maps, w = b['sides']; c.pics = [T(p).permute(2, 0, 1)[None] for p in pics]; c.maps = [T(m) for m in maps]; c.wts = [T(w[:, k]) / 255 for k in range(len(pics))]; return c
def shot(coats, project, size, back):
    """project(V) -> picture points and depth."""
    img, zz = back.astype(np.float32).copy(), np.full(size, np.inf, np.float32)
    for c in coats:
        z, who, bc = draw(project(c.V.cpu().numpy()), c.tri, size); m = (who >= 0) & (z < T(zz))
        if m.any(): col = c.paint(who[m], bc[m]).cpu().numpy(); q = m.cpu().numpy(); img[q] = col; zz[q] = z[m].cpu().numpy()
    return img.clip(0, 255).astype(np.uint8)
def lens_view(K, lv, V): X = (V * [1, -1, -1]) @ lv; return np.stack([X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2], X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2], X[:, 2]], 1).astype(np.float32)
def light(img, g=.6): return (255 * (img / 255.) ** g).astype(np.uint8)
def turnaround(c, h=760, step=45, floor=0., ruler=1.72):
    """Eight sides, metres kept: the ruler beside the body is as tall as an adult."""
    V = c.V.cpu().numpy(); top = max(ruler, float(V[:, 1].max() + floor)) * 1.05; k = h * .94 / top; to = -V.mean(0) * [1, 0, 1]; to = to / np.linalg.norm(to); mid = (V.min(0) + V.max(0)) / 2; rad = np.linalg.norm((V - mid)[:, [0, 2]], axis=1).max(); w = int(2 * rad * k) + 50; row = []
    for a in range(0, 360, step):
        r, u, d = axes(a, to); f = lambda V: np.stack([w / 2 + 10 + (V - mid) @ r * k, h * .97 - (V[:, 1] + floor) * k, -(V - mid) @ d], 1).astype(np.float32); im = shot([c], f, (h, w), np.full((h, w, 3), 118, np.uint8)); y1, y0 = int(h * .97), int(h * .97 - ruler * k); cv2.line(im, (8, y0), (8, y1), (255, 210, 0), 3); cv2.line(im, (0, y1), (w, y1), (70, 70, 70), 1); [cv2.line(im, (4, int(y1 - q * .5 * k)), (14, int(y1 - q * .5 * k)), (255, 210, 0), 2) for q in range(4)]; cv2.putText(im, str(a), (w - 50, 22), 0, .6, (255, 255, 255), 1); row.append(im)
    return np.hstack(row)
def review(name, room, m, bodies):
    K, lv, fl = room['K'], m['level'], m['height']; plate = room['plate']; H, W = plate.shape[:2]
    with figcard.card(1.):
        C = [coat(b) for b in bodies]; im = shot(C, lambda V: lens_view(K, lv, V), (H, W), plate); cv2.imwrite(str(SHEETS / f'figures_{name}_film.png'), light(np.vstack([room['full'], im]))[..., ::-1])
        for b, c in zip(bodies, C): cv2.imwrite(str(SHEETS / f"figures_{name}_{b['i']}.png"), light(turnaround(c, floor=fl))[..., ::-1])
        P = np.vstack([b['V'] for b in bodies]); lo, hi = P.min(0), P.max(0); lo = np.minimum(lo, 0) - .5; hi = np.maximum(hi, 0) + .5; k = min(1500 / (hi - lo)[0], 1000 / (hi - lo)[2]); w, h = int((hi - lo)[0] * k), int((hi - lo)[2] * k); top = shot(C, lambda V: np.stack([(V[:, 0] - lo[0]) * k, (V[:, 2] - lo[2]) * k, -V[:, 1]], 1).astype(np.float32), (h, w), np.full((h, w, 3), 118, np.uint8)); hs = int((hi[1] + fl) * k) + 60; side = shot(C, lambda V: np.stack([(V[:, 0] - lo[0]) * k, hs - 30 - (V[:, 1] + fl) * k, -V[:, 2]], 1).astype(np.float32), (hs, w), np.full((hs, w, 3), 118, np.uint8))
        for q in np.arange(np.ceil(lo[0]), hi[0]): cv2.line(top, (int((q - lo[0]) * k), 0), (int((q - lo[0]) * k), h), (135, 135, 135), 1)
        for q in np.arange(np.ceil(lo[2]), hi[2]): cv2.line(top, (0, int((q - lo[2]) * k)), (w, int((q - lo[2]) * k)), (135, 135, 135), 1)
        cv2.circle(top, (int(-lo[0] * k), int(-lo[2] * k)), 7, (255, 210, 0), -1); cv2.line(side, (0, hs - 30), (w, hs - 30), (60, 60, 60), 1); [cv2.line(side, (0, int(hs - 30 - y * k)), (w, int(hs - 30 - y * k)), c_, 1) for y, c_ in ((1.6, (255, 210, 0)), (1.85, (255, 120, 0)))]; cv2.imwrite(str(SHEETS / f'figures_{name}_plan.png'), light(np.vstack([top, np.zeros((12, w, 3), np.uint8), side]))[..., ::-1])
        # Agreement with the film at its own size: each body alone against its outline, where nobody nearer covers it.
        Z = []
        for c in C: z, who, _ = draw(lens_view(K, lv, c.V.cpu().numpy()), c.tri, (H, W)); Z.append(z.cpu().numpy())
        Z = np.stack(Z); top = Z.argmin(0); seen = np.isfinite(Z).any(0); masks = {i: q for i, q in enumerate(room['people'])} | {50 + j: q for j, q in enumerate(room['things'])}
        for k, b in enumerate(bodies):
            m = masks.get(b['i'])
            if m is None: continue
            mine = np.isfinite(Z[k]); free = ~np.any([masks[o['i']] for o in bodies if o['i'] != b['i'] and o['i'] in masks and o['report']['distance'] < b['report']['distance']] or [np.zeros_like(m)], 0); a_, b_ = mine & free, m & free; b['report']['iou_film'] = round(float((a_ & b_).sum() / max(1, (a_ | b_).sum())), 3)
    for b in bodies: print(b['kind'], b['i'], {k: round(v, 3) if isinstance(v, float) else v for k, v in b['report'].items()}, flush=True)
