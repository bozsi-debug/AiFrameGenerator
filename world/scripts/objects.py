"""Splits what was taken out of a place into single, whole objects: SAM 2.1 is asked at many points and the best whole outline of each object is kept."""
import cv2, numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi

@torch.inference_mode()
def masks_at(F, img, pts, batch=32):
    """All outlines SAM offers for single points: (outline, quality). The picture is looked at only once."""
    im = Image.fromarray(img); first = F.proc(images=im, return_tensors='pt').to('cuda'); emb = F.sam.get_image_embeddings(first['pixel_values'].half()); out = []
    for j in range(0, len(pts), batch):
        p = pts[j:j + batch]; inp = F.proc(images=im, input_points=[[[[float(x), float(y)]] for x, y in p]], input_labels=[[[1]] * len(p)], return_tensors='pt').to('cuda'); r = F.sam(image_embeddings=emb, input_points=inp['input_points'].half(), input_labels=inp['input_labels'], multimask_output=True); m = F.proc.post_process_masks(r.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy() > 0; q = r.iou_scores[0].float().cpu().numpy(); out += [(m[a, b], float(q[a, b]), p[a]) for a in range(len(p)) for b in range(3)]
    return out

def split(F, img, wipe, least=.0012, most=24):
    """wipe = everything that is not part of the building. Returns single object outlines, largest first."""
    H, W = wipe.shape; wipe = wipe > 0; step = max(14, int(.022 * W)); g = np.zeros_like(wipe); g[step // 2::step, step // 2::step] = True; deep = ndi.distance_transform_edt(wipe); pts = [(x, y) for y, x in zip(*np.where(g & (deep > .25 * step)))]
    if not pts: return []
    grown = cv2.dilate(wipe.astype(np.uint8), np.ones((15, 15))) > 0; cand = []
    for m, q, p in masks_at(F, img, pts):
        n = m.sum()
        if n < least * H * W or q < .72: continue
        inside = (m & grown).sum() / n
        if inside < .8: continue
        l, k = ndi.label(m); big = l == (np.bincount(l.ravel())[1:].argmax() + 1)
        if big.sum() < .8 * n: continue
        cand.append((big, q * min(1, inside + .1), int(big.sum())))
    # Whole objects win over their parts; a part is only kept when no good whole contains it.
    cand.sort(key=lambda c: -c[2] * (c[1] > .85) - c[2] * .3 * c[1]); keep = []
    for m, q, n in cand:
        if any((m & k[0]).sum() > .35 * min(n, k[2]) for k in keep): continue
        keep.append((ndi.binary_fill_holes(m), q, n))
        if len(keep) >= most: break
    return [k[0] for k in sorted(keep, key=lambda k: -k[2])]

def vehicles(finder, img, least=.003):
    """Whole cars, vans and buses: the outlines SAM finds by itself are often only their windows and doors."""
    from vram import patient
    look = patient(lambda: finder(Image.fromarray(img), score=.55, wanted=('car', 'truck', 'bus'))); finder.det.cuda(); found = look(); finder.det.cpu(); torch.cuda.empty_cache(); out = []
    for f in sorted(found, key=lambda f: -f['score']):
        m = ndi.binary_fill_holes(f['mask']); l, n = ndi.label(m)
        if not n: continue
        m = l == np.bincount(l.ravel())[1:].argmax() + 1; m = m & ~np.any(out, 0) if out else m
        if m.sum() > least * m.size and m.sum() > .6 * f['mask'].sum(): out.append(m)
    return out

def furniture(img, bare, da3, finder, most=12, wheels=()):
    """Objects that stand in the place: (outlines with their nearness, everything to be wiped from the walls, depth of the picture)."""
    H, W = img.shape[:2]; da, db = (cv2.resize(da3.inference([x], process_res=1008).depth[0], (W, H), interpolation=cv2.INTER_LINEAR) for x in (img, bare)); d = cv2.GaussianBlur(np.abs(np.log((img.astype(np.float32) + 8) / (bare + 8.))).mean(-1), (0, 0), 2); ratio = db / da; ratio /= np.median(ratio[d < np.percentile(d, 45)])
    core = ((ratio > 1.06) & (d > .14)).astype(np.uint8); core = cv2.morphologyEx(cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((15, 15))); wide = cv2.morphologyEx(cv2.morphologyEx((d > .12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((21, 21))); reach = cv2.dilate(core, np.ones((int(.05 * W) | 1,) * 2)); area = wide & reach | core; found, wipe = [], np.zeros((H, W), np.uint8)
    wheels = [m for m in wheels if (d[m] > .1).mean() > .3]  # those the painter took away
    for m in wheels: found.append(dict(mask=m, stand=float(np.median(ratio[m])))); k = max(5, int(.012 * W)); area |= cv2.dilate(m.astype(np.uint8), np.ones((k, k))) | cv2.dilate(m.astype(np.uint8), np.ones((2 * k, k)), anchor=(k // 2, 2 * k - 1))
    for m in split(finder, img, area, most=40):
        if any((m & v).sum() > .4 * m.sum() for v in wheels): continue
        near = float(np.median(ratio[m])); ring = (cv2.dilate(m.astype(np.uint8), np.ones((25, 25))) > 0) & ~m; edge = float(np.median(ratio[ring])) if ring.any() else 1
        far = float(np.median(da[m])) > np.percentile(da, 80); top = m[0].mean() > .02          # what is far away or hangs from the top edge (trees, sky, beams) is no furniture
        if (near > 1.07 and near > edge + .02 or near > 1.2) and not far and not top: found.append(dict(mask=m, stand=near))
    for f in found: wipe |= f['mask'].astype(np.uint8)
    # What belongs to an object but got no outline of its own (shadow, thin parts, things behind each other) goes away with it.
    n, lab, st, _ = cv2.connectedComponentsWithStats(area)
    for i in range(1, n):
        c = lab == i; own = wipe[c].mean()
        if st[i, 4] > 200 and (own > .25 or np.median(ratio[c]) > 1.1): wipe[c] = 1
    return found[:most], wipe, da

if __name__ == '__main__':
    import pickle, sys, time, turns; sys.path.insert(0, 'scripts'); from people import Finder; rows = []
    with turns.card():
        F = Finder(); F.det.cpu()
        for n in sys.argv[1:]:
            r = pickle.load(open(f'out/saved_{n}.pkl', 'rb'))['room']; a, b = r['furnished'], r['plate']; d = cv2.GaussianBlur(np.abs(np.log((a.astype(np.float32) + 8) / (b + 8.))).mean(-1), (0, 0), 2); w = (d > .1).astype(np.uint8); w = cv2.morphologyEx(cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((21, 21))); t = time.time(); M = split(F, a, w); o = a.copy(); rng = np.random.default_rng(4)
            for m in M: c = rng.integers(60, 255, 3); o[m] = o[m] * .45 + c * .55
            print(n, len(M), [f'{m.mean():.2%}' for m in M], round(time.time() - t, 1), 's', flush=True); h = round(800 * a.shape[0] / a.shape[1]); rows.append(np.hstack([cv2.resize(x, (800, h), interpolation=cv2.INTER_AREA) for x in (o, np.repeat(w[..., None] * 255, 3, 2))]))
    cv2.imwrite('sheets/objects.jpg', np.vstack(rows)[..., ::-1], [1, 88])
