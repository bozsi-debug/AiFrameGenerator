"""The true shape of the round columns of a room: axis, thickness at every height, square base. Outlines come from SAM on the bare picture; heights and distances from the plan."""
import cv2, numpy as np
from scipy import ndimage as ndi

def project(X, K, lv): q = np.asarray(X, float) @ lv; return np.stack([q[..., 0] / q[..., 2] * K[0, 0] + K[0, 2], q[..., 1] / q[..., 2] * K[1, 1] + K[1, 2]], -1)

def outline(finder, img, pts):
    from PIL import Image; import torch
    with torch.inference_mode():
        i = finder.proc(images=Image.fromarray(img), input_points=[[[list(map(float, p)) for p in pts]]], input_labels=[[[1] * len(pts)]], return_tensors='pt').to('cuda'); i['pixel_values'] = i['pixel_values'].half(); o = finder.sam(**i, multimask_output=True)
        return finder.proc.post_process_masks(o.pred_masks.float().cpu(), i['original_sizes'].cpu(), binarize=False)[0].numpy()[0] > 0, o.iou_scores[0].float().cpu().numpy().ravel()

def simple(y, r, eps=.03):
    """The fewest corners that follow a curve within eps (Douglas and Peucker)."""
    keep = {0, len(y) - 1}; todo = [(0, len(y) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        t = np.interp(y[a:b + 1], [y[a], y[b]], [r[a], r[b]]); e = np.abs(t - r[a:b + 1]); j = int(e.argmax())
        if e[j] > eps: keep.add(a + j); todo += [(a, a + j), (a + j, b)]
    k = sorted(keep); return [(float(y[i]), float(r[i])) for i in k]

def shape(finder, bare, q, L, K, lv, log=print, look=None):
    """One column of the plan -> the same with its measured axis, thickness and outline, or None if the picture shows no column there."""
    h, top = L['height'], L['top']; H, W = bare.shape[:2]; c, r0 = np.asarray(q['c'], float), float(q['r']); d = np.linalg.norm(c); front = d - r0; az = np.arctan2(*c); e = np.array([np.cos(az), -np.sin(az)]); f = np.array([np.sin(az), np.cos(az)])
    ys = np.linspace(top + .02, h - .02, 420); at = lambda s, y: np.stack(np.broadcast_arrays(f[0] * front + s * e[0], y, f[1] * front + s * e[1]), -1)
    P = project(at(np.zeros_like(ys), ys), K, lv); seen = (P[:, 0] > 4) & (P[:, 0] < W - 5) & (P[:, 1] > 4) & (P[:, 1] < H - 5)
    if seen.sum() < 60: return q
    i = np.where(seen)[0]; row = i[(np.array([.18, .32, .46, .6, .74]) * (len(i) - 1)).astype(int)]; s = np.linspace(-1.9 * r0, 1.9 * r0, 381); best = None; offers = []
    for go in (0., -.4, .4, -.75, .75):                      # the plan knows the place of the axis only roughly
        pts = project(at(np.full(5, go * r0), ys[row]), K, lv); offers += [(m, a, go * r0, pts) for m, a in zip(*outline(finder, bare, pts))]
    for m, a, go, pts in offers:
        g = project(at(s[None, :], ys[i][:, None] * np.ones_like(s)[None]), K, lv).astype(np.float32); on = cv2.remap(m.astype(np.float32), g[..., 0], g[..., 1], cv2.INTER_LINEAR) > .5; mid = int(np.abs(s - go).argmin()); use = on[:, mid - 8:mid + 9].any(1); left = np.where(~on[:, :mid][:, ::-1], np.arange(mid), mid).min(1); right = np.where(~on[:, mid + 1:], np.arange(len(s) - mid - 1), len(s) - mid - 1).min(1); st = s[1] - s[0]; l, r = left * st - go, right * st + go; ok = use & (l < 1.85 * r0) & (r < 1.85 * r0); part = (ys[i] > ys[i][0] + .25 * np.ptp(ys[i])) & (ys[i] < ys[i][0] + .8 * np.ptp(ys[i]))
        if (ok & part).sum() < .7 * part.sum(): continue
        wide = l + r; w = float(np.median(wide[ok & part])) / 2; even = float(np.percentile(np.abs(wide[ok & part] / 2 - w), 80) / w)
        if not .3 * r0 < w < 1.3 * r0 or even > .2: continue
        if best is None or a - even > best[0]: best = (a - even, m, l, r, ok, w, float(np.median((r - l)[ok & part])) / 2, pts)
    if best is None: log('  oszlop: nincs ott oszlop alakú dolog, elhagyva'); return None      # an open door leaf or a curtain that stands into the room, not a column; return None
    _, m, l, r, ok, w, off, pts = best; mid_l, mid_r = l + off, r - off; k = np.minimum(np.maximum(mid_l, mid_r), 1.12 * np.minimum(mid_l, mid_r)); k = np.where(ok, k, np.nan)          # the side that something else leans against is not believed
    k = np.where(k < .8 * w, w, k); good = np.isfinite(k); k = np.interp(ys, ys[i][good], k[good]); lowest = ys[i][good].max(); k = ndi.median_filter(k, 9); base = ys > h - max(.8, .16 * (h - top)); foot = float(np.percentile(k[base], 88)); start = np.where(base & (k > .94 * foot))[0]
    if foot > 1.1 * w and len(start): k = np.where(ys >= ys[start[0]], foot, k)           # shadows at the floor eat into the outline: the base goes straight down
    else: k = np.where(base, np.minimum(k, 1.05 * w), k)
    new = np.array([np.sin(az), np.cos(az)]) * (front + w) + off * e; line = simple(ys, k, max(.03, .1 * w)); wide_foot = foot > 1.1 * w; sq = None
    if wide_foot:                                            # a base: the lowest band of one thickness is a square block that stands along the room's main direction
        j = len(ys) - 1
        while j > 0 and abs(k[j - 1] - foot) < .07 * foot: j -= 1
        if h - ys[j] > .15:
            a0 = np.radians(float(L.get('main', 0.))); t = np.arctan2(*new) - a0; sq = float(ys[j]); half = foot / (abs(np.cos(t)) + abs(np.sin(t))); above = [(y, r_) for y, r_ in line if y < sq - 1e-6]; line = above + [(sq, float(np.interp(sq - .02, ys, k))), (sq, half), (h, half)]
    line[0] = (top, line[0][1]); line[-1] = (h, line[-1][1]); out = dict(c=new, r=float(w), line=line, square=sq, turn=float(np.radians(L.get('main', 0.)))); log(f'  oszlop: tengely {np.linalg.norm(new):.1f} m-re, sugár {r0:.2f} -> {w:.2f} m, talp {foot:.2f} m{" szögletes" if sq else ""}, {len(line)} pont')
    if look is not None: look.append((m, pts, out))
    return out

def measure(finder, bare, L, K, lv, log=print, look=None):
    out = [q for q in (shape(finder, bare, q, L, K, lv, log, look) for q in L['columns']) if q]; C = np.asarray(L['corners'], float); keep = []
    for q in out:                                            # what touches a wall is a part of that wall, not a column in the room
        p = np.asarray(q['c'], float); d = min(np.linalg.norm(a + np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1) * (b - a) - p) for a, b in zip(C, np.roll(C, -1, 0)))
        if d < q['r'] + .12: log(f'  oszlop a falnál ({d:.2f} m): a fal része marad')
        else: keep.append(q)
    return behind(dict(L, columns=keep), bare, K, lv, log)

def turned(p, t): c, s = np.cos(t), np.sin(t); return np.array([p[0] * c + p[1] * s, p[1] * c - p[0] * s])      # t radians further to the right

def behind(L, bare, K, lv, log=print, reach=.02):
    """A corner of the room beside a column that shows no upright line of its own is hidden by the column: it stands behind it, not in the middle of a window."""
    import level
    C = [np.asarray(p, float) for p in L['corners']]; n = len(C); H, W = bare.shape[:2]; g = np.log(cv2.GaussianBlur(cv2.cvtColor(bare, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2) + 6); g = np.minimum(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)), .6); ys = np.linspace(L['height'] - .1, L['top'] + .05, 160); told = []
    def line(p):
        """How clear the upright line at p is over its whole height."""
        u = project(np.stack([np.full(160, p[0]), ys, np.full(160, p[1])], 1), K, lv); m = (u[:, 0] > 3) & (u[:, 0] < W - 4) & (u[:, 1] > 2) & (u[:, 1] < H - 3); u = u[m].astype(np.float32)
        return 0. if len(u) < 50 else float(np.mean(np.sort([np.median(x) for x in np.array_split(cv2.remap(g, u[None, :, 0], u[None, :, 1], cv2.INTER_LINEAR)[0], 8)])[:4]))
    for q in L['columns']:
        c = np.asarray(q['c'], float); far = np.linalg.norm(c); mid, half = np.arctan2(*c), np.arcsin(min(.9, q['r'] / far))
        for i in range(n):
            p, a, b = C[i], C[i - 1], C[(i + 1) % n]; az = np.arctan2(*p); off = (az - mid) / half
            if p[1] < 1 or np.linalg.norm(p) < .97 * far or abs(off) < .6 or abs(az - mid) > half + reach: continue
            if abs(off) > 1.1:                               # in view: is there a line?
                near = [line(turned(p, t)) for t in np.linspace(-.003, .003, 7)]; wide = np.median([line(turned(p, t)) for t in np.linspace(-.02, .02, 41)])
                if max(near) > max(.06, 2.5 * wide): continue
            across = lambda e: abs((e - p)[0] * p[1] - (e - p)[1] * p[0]) / max(np.linalg.norm(e - p), 1e-9); end = a if across(a) >= across(b) else b; t = mid + np.sign(off) * .6 * half; new = level.cross(np.zeros(2), np.array([np.sin(t), np.cos(t)]), end, p + (p - end) * .5)
            if new is None or np.linalg.norm(new - p) > 1.5: continue
            C[i] = new; told.append(str(i))
    if told: log('  az oszlop mögött van a sarok: ' + ', '.join(told))
    return dict(L, corners=np.array(C))
