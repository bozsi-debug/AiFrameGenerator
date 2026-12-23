"""What the first cleaning left behind in the bare picture: half a car, a bicycle whose rider was taken away, what somebody held in the hand."""
import numpy as np, cv2
from scipy import ndimage as ndi
from kinds import ORDER
THING, PERSON, GROUND = (ORDER.index(k) for k in ('thing', 'person', 'ground'))
grow = lambda m, n: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(n) + 1,) * 2)) > 0

def same(a, b, s):
    """How much of the fine pattern of both pictures agrees around every pixel (-1 … 1), and how strong it is."""
    f = lambda x: (lambda g: g - cv2.GaussianBlur(g, (0, 0), s))(cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), max(1., s / 6))); a, b = f(a), f(b); m = lambda x: cv2.GaussianBlur(x, (0, 0), s); return m(a * b) / np.sqrt(np.maximum(m(a * a) * m(b * b), 1e-3)), np.sqrt(np.minimum(m(a * a), m(b * b)))

def find(r, group, group_film, depth):
    """Mask of what has to go, all as large as the film picture. Houses, plants and the ground itself are never touched."""
    H, W = r['full'].shape[:2]; big = lambda g: cv2.resize(g.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST); g, gf = big(group), big(group_film); d = cv2.resize(depth.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); T = [np.asarray(m) > 0 for m in r['things']]; P = [np.asarray(m) > 0 for m in r['people']]; out = np.zeros((H, W), bool); like, strong = same(r['full'], r['bare'], W / 160); taken = np.any(T + P + [out], 0)
    for i, m in enumerate(T):                                # taken away as a body of its own, and still in the picture
        if m.sum() < 200 or np.isin(gf[m], (THING, PERSON, GROUND)).mean() < .5: continue
        ghost = ((like > .55) & (strong > 2.) & m).sum() / m.sum(); left = (np.isin(g, (THING, PERSON)) & m).sum() / m.sum()
        if m.mean() < .02 and ((like > .55) | (strong < 2.))[m].mean() > .8 and ghost > .3: r['unseen'] = sorted({*r.get('unseen', []), i})      # small and whole: it stays in the picture and gets no body
        elif ghost > .2 or left > .3: out |= grow(m, W / 110)
    row = np.ones((1, int(.11 * W) | 1), np.uint8); far = cv2.morphologyEx(d, cv2.MORPH_CLOSE, row); stands = (g == GROUND) & (far / np.maximum(d, 1e-6) > 1.05); stands = cv2.morphologyEx(stands.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0; near = grow(taken, .035 * W)
    kept = cv2.morphologyEx(((gf == THING) & (like > .5) & (strong > 1.5) & np.isin(g, (THING, PERSON, GROUND))).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0; whole = np.any([T[i] for i in r.get('unseen', [])] + [out & False], 0); lab, n = ndi.label(grow((np.isin(g, (THING, PERSON)) | stands | kept) & ~grow(whole, 4), 2)); size = np.bincount(lab.ravel(), minlength=n + 1); beside = np.bincount(lab[near], minlength=n + 1) > .5 * size; beside &= (size > 4e-4 * H * W) & (size < .05 * H * W); beside[0] = False; out |= grow(beside[lab], W / 130) & grow(near, W / 100)
    more = (like > .4) & (strong > 1.5) & np.isin(g, (THING, PERSON, GROUND)) & grow(out, .03 * W) & near & ~grow(whole, 4); lab, n = ndi.label(more | out); on = np.zeros(n + 1, bool); on[np.unique(lab[out])] = True; on[0] = False; return out | grow(on[lab] & ~out, W / 260)      # wheels and handles that hang on it

def without(r, own, pool, say=print):
    """The bare picture without a tent or a booth that becomes a body of its own: painted anew as a whole, so that the ground and the row of trees behind it go on, and used only where it stood and close around."""
    from PIL import Image; import horizon; img = r['bare']; H, W = img.shape[:2]; k = min(1., 1280 / W); w, h = (round(x * k / 16) * 16 for x in (W, H)); small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA); hole = grow(own, W / 22); m = cv2.resize(hole.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    new = np.asarray(pool.get('flux')('structure_out', [Image.fromarray(small)], (w, h), seed=3)); new = horizon.fit(new, small.astype(np.float32), m); a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), W / 200)[..., None]; a = np.maximum(a, grow(own, W / 100)[..., None]); say(f'  az építmény ({own.mean():.0%}) kivéve az üres képből'); return (img * (1 - a) + cv2.resize(np.asarray(new, np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * a).clip(0, 255).astype(np.uint8)

def wipe(r, hole, pool, group, say=print):
    """The bare picture without it: small places from their surroundings, large ones painted."""
    from place import lama; from PIL import Image; import horizon; img = r['bare']; H, W = img.shape[:2]; k = min(1., 1280 / W); w, h = (round(x * k / 16) * 16 for x in (W, H)); small, m = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(hole.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; new = lama(small, m); big = hole.mean() > .03
    if big: rim = grow(hole, W / 40) & ~hole & (cv2.resize(group.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) != GROUND); wall = (cv2.resize(group.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)[rim] == ORDER.index('build')).mean() > .5 if rim.any() else False; new = np.asarray(pool.get('flux')('gone_wall' if wall else 'gone_out', [], (w, h), seed=11, base=Image.fromarray(new), mask=Image.fromarray((m * 255).astype(np.uint8)))); new = horizon.fit(new, small.astype(np.float32), m)
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]; say(f'  az üres képről {hole.mean():.1%} maradék eltüntetve' + (', újrafestve' if big else '')); return (img * (1 - a) + cv2.resize(np.asarray(new, np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * a).clip(0, 255).astype(np.uint8)
