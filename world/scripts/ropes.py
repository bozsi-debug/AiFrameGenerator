"""Thin upright stands on the floor (rope posts, poles, microphone stands) and the ropes between them.
The picture is first turned so that every upright line is a column of pixels; a stand is then a narrow stripe that differs from both of its sides, ends on the floor, and is missing in the picture of the bare room."""
import cv2, numpy as np
from scipy import ndimage as ndi

def upright_view(room, measured, up=2.):
    """Homography film -> turned picture (scaled by `up`), its lens, and its size. Only the zone from a little above the horizon to the lower edge."""
    K, lv = room['K'], np.asarray(measured['level']); H, W = room['full'].shape[:2]; K2 = np.array([[K[0, 0] * up, 0, 0], [0, K[1, 1] * up, 0], [0, 0, 1.]]); G = K2 @ lv @ np.linalg.inv(K); p = G @ np.array([[0, W, W, 0], [0, 0, H, H], [1, 1, 1, 1.]]); p = p[:2] / p[2]; x0, x1 = p[0].min(), p[0].max(); y0, y1 = max(p[1].min(), -2.4 * K[1, 1] * up / 3), min(p[1].max(), 1.6 * K[1, 1] * up); S = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]); return S @ G, S @ K2, (int(x1 - x0), int(y1 - y0))

def stripes(img, w):
    """How much a stripe of width w differs from both of its sides (log colours)."""
    x = np.log(img.astype(np.float32) + 10); x = cv2.blur(x, (1, 9)); c = cv2.blur(x, (w, 1)); s = w // 2 + 2 + max(2, w // 3); side = cv2.blur(x, (max(3, 2 * (w // 3) + 1), 1)); l, r = np.roll(side, s, 1), np.roll(side, -s, 1); a, b = c - l, c - r; na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1); dot = (a * b).sum(-1) / np.maximum(na * nb, 1e-6); return np.minimum(na, nb) * np.clip(dot, 0, 1)

def stands(room, measured, say=lambda *a: None, strong=.09, low=.35, high=2.2, debug=None):
    """Every stand: dict(x, top, foot) in the turned picture, its distance and height in metres."""
    H, W = room['full'].shape[:2]; G, K2, (w2, h2) = upright_view(room, measured); turn = lambda a, how=cv2.INTER_CUBIC: cv2.warpPerspective(a, G, (w2, h2), flags=how, borderMode=cv2.BORDER_REPLICATE); inside = cv2.warpPerspective(np.ones((H, W), np.uint8), G, (w2, h2), flags=cv2.INTER_NEAREST) > 0; img, bare = turn(room['furnished']), turn(room['bare']); wall = cv2.warpPerspective((room['bare_depth'] if room['bare_depth'].shape == (H, W) else cv2.resize(room['bare_depth'], (W, H))).astype(np.float32), G, (w2, h2), flags=cv2.INTER_LINEAR) * measured['bare']
    best = np.zeros((h2, w2), np.float32); wide = np.zeros((h2, w2), np.uint8); widths = sorted({int(round(q)) | 1 for q in np.geomspace(3, .02 * W, 7)})
    for w in widths: r = stripes(img, w) - 1.0 * cv2.dilate(stripes(bare, w), np.ones((9, 9))); r[~inside] = 0; r = cv2.blur(r, (1, 15)); u = r > best; best[u] = r[u]; wide[u] = w
    if debug: cv2.imwrite(debug, np.vstack([img[..., ::-1], cv2.cvtColor((best * 800).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
    hor = K2[1, 2]; h = measured['height']; f = K2[1, 1]; found = []; on = best > strong; on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(9, int(.012 * f)), 3), np.uint8)) > 0
    for x in range(4, w2 - 4):
        l, n = ndi.label(on[:, x])
        for j in range(1, n + 1):
            r = np.where(l == j)[0]; t, b = r[0], r[-1]
            if b <= hor + 2: continue
            z = f * h / (b - hor); tall = (b - t) * z / f
            if not low < tall < high or z > wall[min(h2 - 1, b), x] * 1.25 + .3 or t < 3: continue
            found.append(dict(x=x, top=int(t), foot=int(b), force=float(best[t:b, x].mean()), z=z, tall=tall, wide=int(np.median(wide[t:b, x]))))
    found.sort(key=lambda q: -q['force'] * (q['foot'] - q['top'])); keep = []
    for q in found:
        if all(abs(q['x'] - k['x']) > 1.6 * max(q['wide'], k['wide']) + 4 for k in keep): keep.append(q)
    return keep, (G, K2, img, bare, best)

def ask(finder, img, pts, box=None):
    """SAM 2.1 with some points: its three proposals with their own marks."""
    import torch; from PIL import Image
    with torch.inference_mode():
        inp = finder.proc(images=Image.fromarray(img), input_points=[[pts]], input_labels=[[[1] * len(pts)]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); L = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu(), binarize=False)[0].numpy()[0]
    return list(zip(L, o.iou_scores[0].float().cpu().numpy().ravel()))

def shape_of(m, x):
    """Outline of a stand as half widths per row around its axis, or None if it is not round and thin."""
    l, n = ndi.label(m)
    if not n: return None
    m = l == np.bincount(l.ravel(), minlength=2)[1:].argmax() + 1; ys, xs = np.where(m); t, b = ys.min(), ys.max(); tall, wide = b - t + 1, np.ptp(xs) + 1
    if tall < 24 or wide > .55 * tall: return None
    mid = float(np.median([(np.where(r)[0][0] + np.where(r)[0][-1]) / 2 for r in m[t:b + 1] if r.any()])); xx = np.round(2 * mid - xs).astype(int); ok = (xx >= 0) & (xx < m.shape[1]); mir = np.zeros_like(m); mir[ys[ok], xx[ok]] = True; even = (m & mir).sum() / (m | mir).sum(); half = np.array([r.sum() / 2 for r in m[t:b + 1]]); pole = float(np.median(half[int(.25 * tall):int(.75 * tall)])); return dict(mask=m, top=int(t), foot=int(b), mid=mid, even=float(even), half=half, pole=pole, full=float((half[int(.1 * tall):] > .4 * pole).mean()))

def flat(img, x, pole, y0, y1, f, reach=.32, many=6):
    """The round foot of a stand: a flat lying stripe of one colour, equally long on both sides of the pole. Returns the best few (row, half length, thickness, strength, worth); y0..y1: rows where it may lie, f = pixels per metre there."""
    out = []; r = int(max(10, reach * f)); x = int(round(x)); a, b = max(0, x - 2 * r), min(img.shape[1], x + 2 * r + 1); y0, y1 = max(4, y0), min(img.shape[0] - 5, y1); t0 = max(0, y0 - 60)
    if y1 <= y0 or b - a < 12: return out
    z = cv2.blur(np.log(img[t0:y1 + 60, a:b].astype(np.float32) + 10), (5, 1)); c = x - a; p = int(1.3 * pole) + 2
    if c - p < 3 or c + p + 3 > b - a: return out
    for th in sorted({3, 5, max(3, int(.02 * f)) | 1, max(3, int(.05 * f)) | 1, max(3, int(.09 * f)) | 1}):
        m = cv2.blur(z, (1, th)); s = th // 2 + 3; u, d = m - np.roll(m, s, 0), m - np.roll(m, -s, 0); nu, nd = np.linalg.norm(u, axis=-1), np.linalg.norm(d, axis=-1); q = np.minimum(nu, nd) * np.clip((u * d).sum(-1) / np.maximum(nu * nd, 1e-6), 0, 1)
        for y in range(y0 - t0, min(len(q), y1 - t0 + 1)):
            ref = (m[y, c - p - 2:c - p + 1].mean(0) + m[y, c + p:c + p + 3].mean(0)) / 2; on = (q[y] > .055) & (np.linalg.norm(m[y] - ref, axis=-1) < .55); run = lambda v: int(np.argmin(np.r_[v, False])); lo, hi = sorted((run(on[c - p::-1]) + p, run(on[c + p:]) + p))
            if lo < max(2.2 * pole, .045 * f) or lo < .55 * hi or hi > reach * f * 1.3: continue
            e = float(q[y, c - lo:c + lo + 1].mean()); out.append((y + t0, (lo + hi) / 2, th, e, e * np.sqrt(lo) * (lo / hi) ** .5))
    out.sort(key=lambda o: -o[4]); keep = []
    for o in out:
        if all(abs(o[0] - k[0]) > 6 for k in keep): keep.append(o)
    return keep[:many]

def line(img, x, y, p, l):
    """Strength of a flat stripe on row y left and right of a pole, from p to l pixels away from it."""
    a, b = int(x - l), int(x + l) + 1; z = cv2.blur(np.log(img[max(0, y - 12):y + 13, a:b].astype(np.float32) + 10), (5, 1)); c = min(12, y); out = np.zeros(b - a, np.float32)
    for th in (1, 2, 4):
        if c - th - 4 < 0 or c + th + 4 >= len(z): continue
        m = z[c - th // 2:c + (th + 1) // 2].mean(0) if th > 1 else z[c]; u, d = m - z[c - th - 4:c - th - 1].mean(0), m - z[c + th + 2:c + th + 5].mean(0); nu, nd = np.linalg.norm(u, axis=-1), np.linalg.norm(d, axis=-1); out = np.maximum(out, np.minimum(nu, nd) * np.clip((u * d).sum(-1) / np.maximum(nu * nd, 1e-6), 0, 1))
    n = int(l - p); return float(out[:n].mean()), float(out[-n:].mean())

def find(finder, room, measured, say=lambda *a: None, debug=None):
    """All free-standing thin stands: a pole with a round foot on the floor. Returns a list of dict(mid, z, tall, width, disc, base) in metres and columns / rows of the turned picture, and the turned picture itself."""
    from posts import slender
    S, (G, K2, img, bare, best) = stands(room, measured); hor, f, h = K2[1, 2], K2[1, 1], measured['height']; H, W = room['full'].shape[:2]; h2, w2 = img.shape[:2]; near = cv2.warpPerspective((room['depth_things'] if room['depth_things'].shape == (H, W) else cv2.resize(room['depth_things'], (W, H))).astype(np.float32), G, (w2, h2)) * measured['scale']; own = np.any([m for m in room['things'] if not slender(m)] or [np.zeros((H, W), bool)], 0); own = cv2.warpPerspective(own.astype(np.uint8), G, (w2, h2), flags=cv2.INTER_NEAREST) > 0; got = []; men = np.any([np.asarray(p).astype(bool) for p in room['people']] or [np.zeros((H, W), bool)], 0); men = cv2.warpPerspective(men.astype(np.uint8), G, (w2, h2), flags=cv2.INTER_NEAREST) > 0; S = [q for q in S if men[q['top']:max(q['top'] + 1, min(q['foot'], int(hor + 40))), q['x']].mean() < .4]      # what a person hides was invented
    within = lambda x, y, l: own[int(y) + 5:int(y) + 14, max(0, int(x - .7 * l)):int(x + .7 * l) + 1].mean() > .35 if y + 14 < h2 else False      # the foot would lie inside another thing
    for q in S:
        x = q['x']; t = q['top']; col = near[t:max(t + 5, min(q['foot'], int(hor + f * h / 1.5))), max(0, x - 2):x + 3]; z = float(np.percentile(col, 25)); foot = min(q['foot'], int(hor + f * h / z)); tall = foot - t
        if tall < 30: continue
        s = int(1.25 * tall); a, b = max(0, x - s // 2), max(0, t - int(.15 * tall)); crop = img[b:b + s, a:a + s]; k = 640 / max(crop.shape[:2]); big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); mine = []
        for part in ((.2, .45, .7), (.35, .55), (.12, .3, .5, .8)):
            pts = [[float((x - a) * k), float((t + p * tall - b) * k)] for p in part]
            for L, mark in ask(finder, big, pts):
                o = shape_of(cv2.resize(L, crop.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0, x - a)
                if o is None or o['even'] < .5 or o['full'] < .85 or abs(o['mid'] + a - x) > .1 * tall: continue
                o.update(top=o['top'] + b, foot=o['foot'] + b, mid=o['mid'] + a, at=(a, b), mark=float(mark)); mine.append(o)
        o = max(mine, key=lambda o: o['mark'] + o['even'], default=dict(mid=float(x), pole=q['wide'] / 2, top=t, foot=foot, even=0., mark=0., mask=None)); far = f * h / (z * 1.75), f * h / (z * .8)
        for base in flat(img, o['mid'], o['pole'], int(hor + max(3, far[0])), int(hor + far[1]) + 3, f / z):
            p = dict(o, stripe=q, near=z, base=base, z=f * h / (base[0] - hor), x=x); p['disc'] = base[1] * p['z'] / f; p['width'] = 2 * o['pole'] * p['z'] / f; p['tall'] = (base[0] - o['top']) * p['z'] / f
            if p['width'] < .13 and p['disc'] > max(.06, 1.8 * p['width'] / 2) and not within(o['mid'], base[0], base[1]): got.append(p)
    # Such posts come in sets: the height that most of them share is the true one, also for those that melt into something behind them.
    if debug: [print('  cand', o['x'], {k: round(float(o[k]), 3) for k in ('mid', 'top', 'z', 'near', 'tall', 'width', 'disc', 'even', 'mark')}, [round(float(v), 2) for v in o['base']]) for o in got]
    if not got: return [], (G, K2, img, bare, best)
    good = [o for o in got if .45 < o['tall'] < 1.7 and o['disc'] > max(.1, 1.9 * o['width']) and o['mark'] > .5 and o['even'] > .6 and o['base'][3] > .12 and o['width'] < .1]; votes = {}
    alike = lambda o, t: abs(o['tall'] / t['tall'] - 1) < .06 and abs(np.log(o['width'] / t['width'])) < .72 and abs(np.log(o['disc'] / t['disc'])) < .35      # of one make: as high, as thick, with an equal foot
    for i, t in enumerate(good): votes[i] = sum(max([(o['mark'] + o['even']) * min(1, o['base'][3] / .3) for o in good if o['x'] == x and alike(o, t)] or [0]) for x in {o['x'] for o in good})
    lead = good[max(votes, key=votes.get)] if votes else None; many = [o for o in good if alike(o, lead)] if lead else []; keep = []; members = {round(o['mid'] / 12) for o in many}
    if len(members) > 1:
        set_, disc_, wide_ = (float(np.median([o[k] for o in many])) for k in ('tall', 'disc', 'width')); pool = []
        for o in got:
            top = o['base'][0] - set_ * f / o['z']; c = best[max(0, int(top + .06 * (o['base'][0] - top))):int(o['base'][0] - .05 * (o['base'][0] - top)), max(0, int(o['mid']) - 3):int(o['mid']) + 4]; proof = float((c.max(1) > .05).mean()) if c.size else 0.; same = abs(o['tall'] / set_ - 1) < .07; d_ = np.log(o['disc'] / disc_)
            if d_ > .45 or d_ < (-1.05 if same and proof > .75 else -.5) or o['width'] > (3.1 if abs(d_) < .2 and o['base'][3] > .5 else 2.1) * wide_ or o['base'][3] < .15: continue      # with a foot just like the others' it may look thicker: a rope hangs on it
            if same or proof > .75 and o['top'] < top + .2 * (o['base'][0] - top): pool.append(dict(o, tall=set_, own=o['width'], width=wide_, disc=disc_, top=float(top), group=True, clear=same, worth=o['base'][4] * proof * (1.6 if same else 1)))
        pool.sort(key=lambda o: -o['worth'])
        for o in pool:
            if all(abs(o['mid'] - p['mid']) > max(8, 2 * (o['pole'] + p['pole'])) and (abs(o['mid'] - p['mid']) > o['base'][1] + p['base'][1] or abs(o['base'][0] - p['base'][0]) > 9) for p in keep): keep.append(o)      # nor the foot of its neighbour
        for q in sorted(S, key=lambda q: -q['force'] * (q['foot'] - q['top'])):      # now that their make is known, the rest of the set: also where the foot melts into the floor line
            x = q['x']
            if any(abs(x - p['mid']) < 1.1 * p['base'][1] for p in keep): continue
            z = float(np.median([p['z'] for p in keep])); found = None
            for y in range(int(hor + f * h / (z * 1.5)), min(h2 - 4, int(hor + f * h / (z * .6)))):
                k = f / (f * h / (y - hor)); l, p = disc_ * k, 1.3 * wide_ / 2 * k + 2; top = y - set_ * k
                if top < 2 or l < p + 3 or x - l < 2 or x + l > w2 - 3: continue
                a, b = int(top + .06 * (y - top)), int(y - .05 * (y - top)); c = best[a:b, max(0, x - 3):x + 4]; proof = float((c.max(1) > .05).mean()); above = best[max(0, int(top - .12 * (y - top))):max(1, int(top - .03 * (y - top))), max(0, x - 3):x + 4]; above = float((above.max(1) > .05).mean()) if above.size else 0.
                if proof < .72: continue
                L, R = line(img, x, y, p, l)
                if min(L, R) < .1 or within(x, y, l): continue
                oL, oR = line(img, x, y, 1.25 * l, 1.8 * l) if x - 1.8 * l > 2 and x + 1.8 * l < w2 - 3 else (0., 0.); e = (min(L, R) - .9 * min(oL, oR)) * (1 - .5 * above) * proof      # a line that runs on is the edge of the floor
                if e > .17 and (found is None or e > found['worth']): found = dict(mid=float(x), x=x, base=(y, l, 3, min(L, R), e), z=f * h / (y - hor), tall=set_, top=float(top), width=wide_, disc=disc_, group=True, clear=False, worth=e, mask=None, even=0., mark=proof, near=0., pole=wide_ / 2 * k)
            if found and debug: print('  more', x, round(found['worth'], 3), round(found['base'][3], 3), 'proof', round(found['mark'], 2), 'y', found['base'][0], 'z', round(found['z'], 1))
            if found: keep.append(found)
        if len(keep) > 9: keep = [o for o in keep if o['clear']]
    for o in sorted(good, key=lambda o: -o['base'][4]):
        if o['even'] > .85 and o['mark'] > .8 and o['base'][3] > .3 and all(abs(o['mid'] - p['mid']) > max(8, 2 * (o['pole'] + p['pole'])) for p in keep): keep.append(dict(o, clear=True))
    return keep, (G, K2, img, bare, best)
