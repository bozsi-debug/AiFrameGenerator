"""Clean cut-outs for solid bodies: a sharp enlarged picture of one person or thing and an outline found again at that size."""
import cv2, numpy as np, torch
from blur import wide
from scipy import ndimage as ndi

def square_lens(room):
    """Film pixels are square, so the lens must be too."""
    K = np.array(room['K'], float); K[0, 0] = K[1, 1]; return dict(room, K=K)

class View:
    """A window of the film, enlarged k times. Points and lens are carried along; pixel centres are whole numbers in both."""
    def __init__(self, box, k): self.x0, self.y0, self.x1, self.y1 = [float(v) for v in box]; self.k = k; self.w, self.h = int(round((self.x1 - self.x0) * k)), int(round((self.y1 - self.y0) * k)); self.M = np.float32([[k, 0, -self.x0 * k + (k - 1) / 2], [0, k, -self.y0 * k + (k - 1) / 2]])
    def lens(self, K): k = np.array(K, float); k[:2, :2] *= self.k; k[0, 2] = K[0, 2] * self.k + self.M[0, 2]; k[1, 2] = K[1, 2] * self.k + self.M[1, 2]; return k
    def get(self, img, fill=0, how=None): return cv2.warpAffine(img, self.M, (self.w, self.h), flags=how if how is not None else cv2.INTER_AREA if self.k < 1 else cv2.INTER_CUBIC, borderValue=fill if np.isscalar(fill) else tuple(fill))
    def mask(self, m): return cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32), (0, 0), .7), self.M, (self.w, self.h), flags=cv2.INTER_LINEAR) > .5

def lift(img, mask, goal=105):
    """Brightens a dark subject for the eyes of the networks. Returns the picture and the curve used."""
    y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[mask]; m = max(float(np.median(y)), 3) / 255; g = float(np.clip(np.log(goal / 255) / np.log(m), .38, 1)); 
    if g > .85: return (255 * (img / 255.) ** g).clip(0, 255).astype(np.uint8), g
    # In near black a film file only holds coarse blocks of chance colours; brightened they turn into a blue and red chequer. Light and dark are kept, colour is taken from a wide neighbourhood and trusted less the darker it is.
    x = img.astype(np.float32); l = x @ np.float32([.299, .587, .114]); c = x - l[..., None]; w = l / (l + 8); n = max(img.shape[:2]) / 1100; flat = cv2.bilateralFilter(l, 0, 5, 5 * n); fine = np.clip((l - 6) / 14, 0, 1); l = flat * (1 - fine) + l * fine; k = [wide(q, 14 * n) / np.maximum(wide(w, 14 * n), 1e-3) for q in cv2.split(c * w[..., None])]; dark = np.clip((l - 10) / 30, 0, 1)[..., None]; c = np.dstack(k) * (1 - dark) + c * dark; up = 255 * (np.maximum(l, 0) / 255) ** g; return (up[..., None] + c * (np.minimum((.4 + .6 * g) * up / np.maximum(l, 1), 2.4) * l / (l + 5))[..., None]).clip(0, 255).astype(np.uint8), g

def enlarge(img, box, tall):
    """The window of the film as a sharp picture about `tall` pixels high (or wide)."""
    from sharp import sharpen
    x0, y0, x1, y1 = [int(v) for v in box]; H, W = img.shape[:2]; a, b, c, d = max(0, x0 - 16), max(0, y0 - 16), min(W, x1 + 16), min(H, y1 + 16); part = img[b:d, a:c]; k = tall / max(x1 - x0, y1 - y0); have = 1
    while have < .7 * k and have < 4: part = sharpen(part); have *= 2
    V = View((x0, y0, x1, y1), k); N = np.float32([[k / have, 0, 0], [0, k / have, 0]]); N[0, 2] = -(x0 - a) * k + (k - 1) / 2 - (have - 1) / 2 * k / have; N[1, 2] = -(y0 - b) * k + (k - 1) / 2 - (have - 1) / 2 * k / have
    if k < have: s = have / k * .4; part = cv2.GaussianBlur(part, (0, 0), s) if s > .45 else part
    return cv2.warpAffine(part, N, (V.w, V.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), V

@torch.inference_mode()
def outline(finder, img, rough, wrong=None, points=6):
    """SAM 2.1 looks at the enlarged picture and draws the outline again. `wrong`: what certainly does not belong to it."""
    from PIL import Image
    ys, xs = np.where(rough); inner = ndi.distance_transform_edt(np.pad(rough, 1))[1:-1, 1:-1]; pts, d = [], inner.copy()
    for _ in range(points):                                  # well inside and far from each other
        y, x = np.unravel_index(d.argmax(), d.shape); pts.append([float(x), float(y)]); yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]; d = np.minimum(d, .35 * np.hypot(yy - y, xx - x))
    lab = [1] * len(pts)
    if wrong is not None and wrong.any():
        d = ndi.distance_transform_edt(wrong)
        for _ in range(4): y, x = np.unravel_index(d.argmax(), d.shape); pts.append([float(x), float(y)]); lab.append(0); yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]; d = np.minimum(d, .35 * np.hypot(yy - y, xx - x))
    box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]; inp = finder.proc(images=Image.fromarray(img), input_boxes=[[box]], input_points=[[pts]], input_labels=[[lab]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); L = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu(), binarize=False)[0].numpy()[0]
    q = o.iou_scores[0].float().cpu().numpy().ravel(); like = [((l > 0) & rough).sum() / max(1, ((l > 0) | rough).sum()) for l in L]; return L, like, q

ACCESSORY = ('backpack', 'handbag', 'tie', 'suitcase', 'umbrella', 'book', 'cell phone', 'remote', 'sports ball', 'hat')
@torch.inference_mode()
def seen(finder, img, score=.3):
    """What Mask R-CNN finds in the enlarged picture."""
    from people import NAMES
    x = torch.from_numpy(img).cuda().permute(2, 0, 1).float() / 255
    with torch.autocast('cuda', torch.float16): o = finder.det([x])[0]
    return [(NAMES[o['labels'][j]], float(o['scores'][j]), (o['masks'][j, 0] > .5).cpu().numpy()) for j in range(len(o['scores'])) if o['scores'][j] > score]

def merged(M, agree):
    """SAM offers part, more and all. The larger offers that agree with the first look are taken together, so no sleeve or hole is lost."""
    top = max(agree); return np.max([l for l, a in zip(M, agree) if a > .9 * top], 0)

def tidy(m, r=2, keep=.02):
    """Smooth edge, no holes below a hundredth, no crumbs."""
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), r) > .5; lab, n = ndi.label(m)
    if n > 1: s = np.bincount(lab.ravel()); s[0] = 0; m = np.isin(lab, np.where(s >= keep * s.max())[0]) & m
    lab, n = ndi.label(~m); s = np.bincount(lab.ravel(), minlength=2); small = [j for j in range(1, n + 1) if s[j] < .004 * m.sum()]; return m | np.isin(lab, small)

def person(finder, film, masks, i, tall=1100, foot=None, persons=None):
    """Enlarged picture of person i, a tight outline, the outline of a thing that only leans against them, and who stands in front."""
    m = masks[i]; ys, xs = np.where(m); s = max(np.ptp(ys), np.ptp(xs)); p = .12 * s; box = np.round([xs.min() - p, ys.min() - p, xs.max() + p, ys.max() + p]).astype(int); img, V = enlarge(film, box, tall); known = V.get(np.ones(film.shape[:2], np.float32), how=cv2.INTER_NEAREST) > 0; rough = V.mask(m) & known; L, g = lift(img, rough); others = [q for q in (V.mask(q) for j, q in enumerate(masks) if j != i) if q.sum() > 200]; other = np.any(others or [np.zeros_like(rough)], 0)
    ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); near = lambda q, r: cv2.dilate(q.astype(np.uint8), ball(r)) > 0; far = lambda q, r: cv2.erode(q.astype(np.uint8), ball(r), borderValue=0) > 0; u = max(3, int(.006 * V.h)); like = lambda a, b: (a & b).sum() / max(1, (a | b).sum()); looks = [seen(finder, img), seen(finder, L)]; mine = None
    for f in looks:
        q = max((q for n, sc, q in f if n == 'person' and sc > .5), key=lambda q: like(q, rough), default=None)
        if q is not None and like(q, rough) > .55: mine = q if mine is None else mine & q
    if mine is None: mine = rough
    bag = np.any([q for f in looks for n, sc, q in f if n in ACCESSORY and sc > .5 and (q & rough).sum() > .5 * q.sum() and q.sum() < .3 * rough.sum()] or [np.zeros_like(rough)], 0); extra = np.zeros_like(rough); e = far(rough & ~near(mine, 2 * u) & ~near(bag, 2 * u) & ~near(other, u), u); lab, n = ndi.label(e); c = np.bincount(lab.ravel(), minlength=2); c[0] = 0
    if n:                                                    # a large part that the detector does not take for the person, or a smaller upright one that stands on the floor beside them
        e = lab == c.argmax(); ey, ex = np.where(e); boxy = len(ey) and c.max() > .7 * (np.ptp(ey) + 1) * (np.ptp(ex) + 1) and np.ptp(ey) > .18 * np.ptp(np.where(rough.any(1))[0]) and ey.max() > np.where(rough.any(1))[0][-1] - .2 * np.ptp(np.where(rough.any(1))[0])
        if c.max() > .05 * rough.sum() or boxy and c.max() > .02 * rough.sum(): extra = e
        if persons is not None and extra.any() and V.get(persons.astype(np.float32))[extra].mean() > .7: extra = np.zeros_like(rough)      # a coat over the arm is no box
    core = far((mine | bag) & rough & ~near(extra, u), u) & ~other; wrong = extra | far(other & ~rough, u); M, agree, q = outline(finder, L, core, wrong if wrong.any() else None); l = merged(M, agree); rival = np.full(l.shape, -9., np.float32)
    for q_ in others:                                        # whoever touches this person gets the pixels that fit better there
        c_ = far(q_ & ~rough, u)
        if c_.sum() > 300: M2, a2, q2 = outline(finder, L, c_, core); rival = np.maximum(rival, merged(M2, a2))
    m = ((l > 0) & near(rough, 2 * u) | far(core, 2 * u) & (l > -6)) & known & (l > rival); box_ = None
    if extra.any():
        E, le, qe = outline(finder, L, extra, core); e = E[int(np.argmax(qe * np.array([(e > 0)[extra].mean() for e in E])))]; cut = near(extra, 5 * u) & ~far(mine, u); box_ = (e > 0) & near(rough, u); w = np.where(box_.any(0))[0]; r_ = np.where(box_.any(1))[0]; top = box_[r_[0] + 2 * u:r_[0] + max(3 * u, int(.4 * len(r_)))]; side = lambda q: float(np.median([np.where(t)[0][q] for t in top if t.any()])); a, b = side(0), side(-1); xx = np.arange(V.w)[None]; lean = np.where(m.any(0))[0].mean() < (a + b) / 2      # it is taken for upright: in the dark its lower part runs into the trousers
        solid = tidy(((l > 0) | (e > 0)) & near(rough, u), 2); man = (xx < a) if lean else (xx > b); low = np.arange(V.h)[:, None] >= r_[0]; box_ = solid & low & ~man & (xx <= b + 3 * u) & (xx >= a - 3 * u); m = (m | solid & low) & ~box_ & (man | ~low)
    m = tidy(m)
    if like(m, rough) < .5: m = tidy(far(rough, u // 2))      # the second look failed: keep the first one
    c = dict(i=i, img=img, view=V, mask=m, rough=rough, other=other & ~m, light=g, extra=None if box_ is None else tidy(box_), known=known)
    if foot and foot > ys.max() + .06 * s: c = wider(c, film, [xs.min() - .45 * (foot - ys.min()) + .5 * np.ptp(xs), ys.min() - p, xs.max() + .45 * (foot - ys.min()) - .5 * np.ptp(xs), foot + .08 * (foot - ys.min())], tall)
    return c

def wider(c, film, box, tall):
    """The same cut-out in a larger window, with room for what has to be added."""
    A = c['view']; box = np.round([min(box[0], A.x0), min(box[1], A.y0), max(box[2], A.x1), max(box[3], A.y1)]).astype(int); img, V = enlarge(film, box, tall); N = V.M @ np.vstack([cv2.invertAffineTransform(A.M), [0, 0, 1]]); move = lambda m: None if m is None else cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(.1, .5 / N[0, 0] - .3)), N.astype(np.float32), (V.w, V.h), flags=cv2.INTER_LINEAR) > .5
    return dict(c, img=img, view=V, known=V.get(np.ones(film.shape[:2], np.float32), how=cv2.INTER_NEAREST) > 0, **{k: move(c.get(k)) for k in ('mask', 'rough', 'extra', 'other')})

def foot_line(p, m, K, x):
    """Picture height of the soles of person p (from measure.solve) at picture column x."""
    d = m['level'] @ np.array([(x - K[0, 2]) / K[0, 0], 0, 1.]); e = m['level'][:, 1] / K[1, 1]; lo, hi = K[1, 2] - 3 * K[1, 1], K[1, 2] + 3 * K[1, 1]
    for _ in range(60):
        v = (lo + hi) / 2; q = d + e * (v - K[1, 2]); lo, hi = (v, hi) if q[1] / max(1e-6, np.hypot(q[0], q[2])) < m['height'] / p['D'] else (lo, v)
    return v
