"""Solid bodies of the people and things of a paused frame: whole, in their true size, standing on the floor, lying exactly on the film picture.
build(room, measured, pool, say, name) is the only entry; `python figures.py NAME` builds a saved scene and draws review pictures.
Film pixels of people are never repainted. The painter only adds what somebody or something hides, for adults, and the sides the film never shows; never for a child, and never on a picture that shows one."""
import cv2, numpy as np, pickle, sys, time
from pathlib import Path
from scipy import ndimage as ndi
from PIL import Image
import figblock, figcard, measure, post, table
from figblock import BESIDE
from figcut import square_lens, View, lift, enlarge, outline, merged, person, wider, tidy, foot_line
ROOT = Path(__file__).resolve().parent.parent
mult = lambda x, m=16: int(np.ceil(x / m)) * m
ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
grow = lambda m, r: cv2.dilate(m.astype(np.uint8), ball(r)) > 0
less = lambda m, r: cv2.erode(m.astype(np.uint8), ball(r), borderValue=0) > 0

# ---------------------------------------------------------------- whole cut-outs
def on_white(img, m):
    a = cv2.GaussianBlur(less(m, 1).astype(np.float32), (0, 0), 1.)[..., None]; return (img * a + 255 * (1 - a)).clip(0, 255).astype(np.uint8)

def rough_whole(L, m, foot, allow):
    """A crude whole figure from a half hidden one: the seen half mirrored about the middle of the head, the lowest seen clothes led down as two legs to the floor. The painter makes a photo of it, so colours and size come from the film."""
    h, w = m.shape; ys = np.where(m.any(1))[0]; top = ys[0]; foot = int(min(h - 2, foot)); H = foot - top; crown = np.where(m[top:top + max(3, int(.03 * H))].any(0))[0]; mid = float(crown.mean()); x = np.arange(w); right = m[:, x > mid].sum() >= m[:, x <= mid].sum(); s = 1 if right else -1; out = np.full((h, w, 3), 255, np.uint8); d = s * (x - mid); reach = np.array([d[m[y]].max() if m[y].any() else 0. for y in range(h)])
    seen = np.where(reach > .055 * H)[0]; seen = seen[seen < top + .62 * H]; low = seen[-1] if len(seen) else top + int(.5 * H); hip = top + int(.5 * H); band = np.zeros_like(m); band[max(top, low - int(.1 * H)):low + 1] = True; band &= m & (np.arange(h)[:, None] > top + .45 * H); cloth = np.median(L[band], 0) if band.sum() > 50 else np.median(L[m], 0)
    end = reach[max(top, low - 12):low + 1]; end = float(np.clip(np.median(end) if low > hip else np.median(reach[max(top, low - int(.1 * H)):low + 1]) * .9, .07 * H, .105 * H)); start = max(low, hip); core = less(m, 5); core = core if core.sum() > .3 * m.sum() else m
    room, centre = allow | m, np.full(h, mid)                # nothing of the body can be where the film shows what is behind it: the hidden legs stand behind whoever hides them
    for y in range(start, foot + 1):
        lab, n = ndi.label(room[y]); runs = [np.where(lab == j)[0][[0, -1]] for j in range(1, n + 1)]; runs = [q for q in runs if q[1] - q[0] > .06 * H]
        if runs: a, b = min(runs, key=lambda q: max(q[0] - centre[y - 1], centre[y - 1] - q[1], 0)); e = min(.066 * H, (b - a) / 2); centre[y] = np.clip(centre[y - 1], a + e, b - e)
    off = float(np.median(centre[start + (foot - start) // 3:foot + 1] - mid)); centre[start:foot + 1] = mid + off * np.clip((np.arange(start, foot + 1) - start) / (.3 * H), 0, 1)
    for y in range(top, foot + 1):
        t = (y - top) / H; d = s * (x - centre[y]); e = reach[y] if y <= low else 0.
        if t > .5 and not .06 * H < e < .13 * H: e = float(np.interp(y, [start, foot], [end, .062 * H]))          # hips and legs of a grown person
        on = np.abs(d) <= e; line = np.where(core[y])[0]
        if len(line) and y <= low: far = np.clip(np.round(mid + s * np.abs(d)).astype(int), 0, w - 1); j = line[np.clip(np.searchsorted(line, far), 0, len(line) - 1)]; col = L[y, j]
        else: col = np.tile(cloth, (w, 1))
        if t > .56: on &= np.abs(d) > .012 * H * min(1., (t - .56) / .1)
        if t > .955: col = np.tile(np.minimum(cloth, 45), (w, 1))
        out[y, on] = col[on]
    out = cv2.medianBlur(out, 5); out[m] = L[m]; return out

def onto(new, rough):
    """The painter's person at the place and with the height of the rough figure: the same floor line, the same crown, the head over the head."""
    def look(x): m = tidy(x.min(-1) < 225, 2, .3); lab, n = ndi.label(m); m = lab == np.bincount(lab[m]).argmax(); y = np.where(m.any(1))[0]; a, H = y[0], np.ptp(y); return a, H, float(np.median(np.where(m[a:a + int(.1 * H)])[1]))
    (a, H, x), (a2, H2, x2) = look(rough), look(new); k = H / max(H2, 1)
    if not .75 < k < 1.35: return new
    return cv2.warpAffine(new, np.float32([[k, 0, x - k * x2], [0, k, a - k * a2]]), new.shape[1::-1], flags=cv2.INTER_CUBIC, borderValue=(255,) * 3)

def behind(back, room, low, h):
    """Legs that would stand where the film shows the wall move and close up evenly behind whoever hides them, instead of being cut off."""
    whole = back.min(-1) < 228; ys = np.where(whole.any(1))[0]; y0, y1 = int(low - .1 * h), ys[-1]; A, B, C, D = [], [], [], []
    for y in range(int(y1 - .32 * h), y1 - int(.02 * h)):
        p = np.where(whole[y])[0]; lab, n = ndi.label(room[y]); runs = [np.where(lab == j)[0][[0, -1]] for j in range(1, n + 1)]
        if not len(p) or not runs: continue
        mid = (p[0] + p[-1]) / 2; a, b = min((q for q in runs), key=lambda q: max(q[0] - mid, mid - q[1], 0) - .2 * (q[1] - q[0])); A.append(a); B.append(b); C.append(p[0]); D.append(p[-1])
    if len(A) < .1 * h: return back
    a, b = np.percentile(A, 70), np.percentile(B, 30); c, d = np.percentile(C, 20), np.percentile(D, 80); k = float(np.clip((b - a) / max(d - c, 1), .62, 1)); half = k * (d - c) / 2; mid = (c + d) / 2; to = float(np.clip(mid, a + half, b - half)) if b - a > 2 * half else (a + b) / 2
    t = np.clip((np.arange(h) - y0) / (.4 * h), 0, 1); t = (t * t * (3 - 2 * t))[:, None]; x = np.arange(back.shape[1])[None]; xx = mid + (x - mid - t * (to - mid)) / (1 + t * (k - 1)); return cv2.remap(back, xx.astype(np.float32), np.repeat(np.arange(h, dtype=np.float32)[:, None], back.shape[1], 1), cv2.INTER_LINEAR, borderValue=(255,) * 3)

def all_seen(c, J, much=.95):
    """Body and both arms are in the picture down to its lower edge: nobody hides anything of this person, however close somebody else is. Otherwise a second pair of arms was painted."""
    if len(J) < 13 or min(J[k][2] for k in (5, 6, 7, 8)) < 4: return False
    m, V = c['mask'], c['view']; edge = np.where(c['known'].any(1))[0][-1]
    if edge - np.where(m.any(1))[0][-1] > .02 * V.h: return False
    P = np.array([(q[0] * V.k + V.M[0, 2], q[1] * V.k + V.M[1, 2]) for q in J]); body = np.zeros(m.shape, np.uint8); cv2.fillPoly(body, [np.int32(P[[5, 6, 12, 11]])], 1); body = (body > 0) & c['known']
    if not body.any() or (body & m).sum() < much * body.sum(): return False
    near = grow(m, 9)
    for a, b, w in ((5, 7, 9), (6, 8, 10)):
        q = np.concatenate([np.linspace(P[a], P[b], 20)] + ([np.linspace(P[b], P[w], 20)] if J[w][2] > 4 else [])).round().astype(int); q = q[(q[:, 0] >= 0) & (q[:, 0] < V.w) & (q[:, 1] >= 0) & (q[:, 1] <= edge)]
        if not len(q) or near[q[:, 1], q[:, 0]].mean() < much: return False
    return True

def rough_legs(L, m, foot, known, hands=False):
    """A crude lower half for somebody whom the picture's lower edge cuts off: it starts with the width and the direction of the body at the cut, so what the painter makes of it fits the film. Returns the rough picture and the last film row to be trusted."""
    h, w = m.shape; ys = np.where(m.any(1))[0]; top = ys[0]; H = foot - top; edge = np.where(known.any(1))[0][-1]; cut = int(min(ys[-1], edge) - max(4, .012 * H)); y, x = np.mgrid[0:h, 0:w].astype(np.float32); out = np.full((h, w, 3), 255, np.uint8)
    def run(r):                                              # the body itself, not a hand beside it
        lab, n = ndi.label(m[r]); q = [np.where(lab == j)[0][[0, -1]] for j in range(1, n + 1)]
        if not q: return None
        q = [list(v) for v in q]; joined = [q[0]]
        for a, b in q[1:]:
            if a - joined[-1][1] < .025 * H and b - a > .03 * H: joined[-1][1] = b
            else: joined.append([a, b])
        return max(joined, key=lambda v: v[1] - v[0])
    a, b = run(cut); above = [v for r in range(int(cut - .09 * H), int(cut - .02 * H), 3) if (v := run(r))]
    if above:                                                # a stick, a shadow or the gap between the legs may split the body at the cut: its width a little higher decides
        u0, u1 = np.median([v[0] for v in above]), np.median([v[1] for v in above]); q = np.where(m[cut])[0]; q = q[(q >= u0 - .02 * H) & (q <= u1 + .02 * H)]
        if len(q) and b - a < .8 * (u1 - u0): a, b = min(a, q[0]), max(b, q[-1])
    half = (b - a) / 2; mid = (a + b) / 2; back = [(r, sum(v) / 2) for r in range(int(cut - .1 * H), cut, 3) if (v := run(r)) and .7 < (v[1] - v[0]) / (b - a) < 1.4]; lean = float(np.clip(np.polyfit(*np.array(back).T, 1)[0], -.6, .6)) if len(back) > 6 else 0.
    t = lambda r: (r - top) / H; hip = max(cut, top + .5 * H); body = np.where(m)[1].mean(); xh = mid + lean * (hip - cut); xf = float(np.clip(.6 * mid + .4 * body if abs(lean) > .1 else mid, xh - .2 * H, xh + .2 * H)); wide = float(np.clip(half, .068 * H, .115 * H))
    rows = np.arange(h, dtype=np.float32); u = np.clip((rows - hip) / max(1., foot - hip), 0, 1); centre = np.where(rows <= hip, mid + (xh - mid) * np.clip((rows - cut) / max(1., hip - cut), 0, 1), xh + (xf - xh) * u); s = np.clip((rows - cut) / max(1., min(hip - cut, .08 * H) if hip > cut else .08 * H), 0, 1); outer = half + (wide - half) * s; outer = outer * (1 - .14 * u); crotch = top + .53 * H; gap = np.clip((rows - max(crotch, cut)) / max(1., foot - crotch), 0, 1) * .042 * H + (rows > max(crotch, cut)) * .004 * H
    d = np.abs(x - centre[:, None]); legs = (y >= cut) & (y <= foot) & (d <= outer[:, None]) & (d >= gap[:, None]); strip = m & (y > cut - .07 * H) & (y <= cut); cloth = np.median(L[strip], 0); trousers = np.clip(cloth * .9 + 4, 0, 255); shade = (1 - .25 * (d / np.maximum(outer[:, None], 1)) ** 2)[..., None]
    out = np.where(legs[..., None], np.where((y > hip)[..., None], trousers, cloth) * shade, 255).astype(np.uint8); shoe = (y > foot - .032 * H) & (y <= foot) & (d <= outer[:, None] + .012 * H) & (d >= np.maximum(gap[:, None] - .006 * H, 0)); out[shoe] = (38, 36, 36)
    if t(cut) < .41 and not hands:                           # the forearms and hands are missing too
        skin = np.median(L[m & (y < top + .1 * H) & (y > top + .035 * H)], 0); end = top + .455 * H; reach = np.clip((rows - cut) / max(1., end - cut), 0, 1)
        for side in (-1, 1):
            c0 = mid + side * (half - .024 * H); c1 = float(np.clip(xh + side * (wide + .012 * H), c0 - .16 * (end - cut) - .01 * H, c0 + .16 * (end - cut) + .01 * H)); axis = (c0 + (c1 - c0) * reach)[:, None]; arm = (y >= cut) & (y <= end) & (np.abs(x - axis) < .026 * H); hand = ((x - c1) / (.02 * H)) ** 2 + ((y - end - .035 * H) / (.042 * H)) ** 2 < 1; out[hand] = skin; out[arm] = np.clip(cloth * 1.05 + 3, 0, 255)
    out = cv2.GaussianBlur(out, (0, 0), 1.5); keep = m & (y <= cut); out[keep] = L[keep]; beyond = (y > cut - .035 * H) & (y < cut + .16 * H) & (d > (half + .012 * H + .3 * np.maximum(y - cut, 0)))      # nothing sticks out beside the body right at the cut
    return out, cut, beyond & ~m if t(cut) >= .41 else np.zeros_like(m)

def complete(flux, c, allow, foot, prompt, seed=2, tall=1024, wide=False):
    """Paints the hidden part of a cut-out inside `allow` only. Every film pixel stays. `foot`: picture row of the floor under the body, or None."""
    L, g = lift(c['img'], c['mask']); m = c['mask']; cut = None; h, w = m.shape; xs = np.where(m.any(0))[0]; half = w / 2 if wide else min(w / 2, max(.62 * np.ptp(xs), .30 * h)); tall = min(tall, tall * h / w) if wide else tall; x0 = int(np.clip((xs[0] + xs[-1]) / 2 - half, 0, w)); x1 = int(min(w, x0 + 2 * half)); k = tall / h; size = (mult((x1 - x0) * k), mult(tall)); M = np.float32([[size[0] / (x1 - x0), 0, -x0 * size[0] / (x1 - x0)], [0, size[1] / h, 0]])
    warp = lambda x: cv2.warpAffine(x, M, size, flags=cv2.INTER_AREA, borderValue=(255,) * 3); base = warp(on_white(L, m)); hole = cv2.warpAffine((allow & ~m).astype(np.float32), M, size, flags=cv2.INTER_LINEAR) > .3; hole = grow(hole, 5)
    if prompt == 'figure_hidden' and foot is not None:       # the painter turns a rough whole figure into a photo; of a few tries the one whose colours go on best where the film ends stays
        rough = rough_whole(L, m, foot, allow); rows_ = np.where(m.any(1))[0]
        if rows_[-1] - rows_[0] > .6 * (foot - rows_[0]) and rows_[-1] < foot - .03 * h:      # the film shows the body down to the knees: the legs go on where they are, not where a mirrored figure would have them
            low_, cut_, _ = rough_legs(L, m, min(h - 3, foot), c['known'], True); y_ = np.arange(h)[:, None]; rough = np.where((y_ > cut_)[..., None], low_, rough); rough[(y_ > rows_[0] + .45 * (foot - rows_[0])) & (y_ <= cut_) & ~grow(allow | m, 3)] = 255
        rough = warp(rough); rows = np.where(rough.min(-1).min(1) < 200)[0]; a, b = rows[0], np.ptp(rows); tries = []
        def tone(x):                                         # colour of the jacket and of the trousers
            q = cv2.cvtColor(cv2.GaussianBlur(x, (0, 0), .008 * tall), cv2.COLOR_RGB2LAB).astype(np.float32) * [.5, 1, 1]; body = x.min(-1) < 200; return [np.median(q[a + int(u * b):a + int(v * b)][body[a + int(u * b):a + int(v * b)]], 0) for u, v in ((.18, .4), (.58, .92))]
        want = tone(rough)
        for q in (0, 1, 3):                                  # over twelve people the third of these was better by a hair three times, the one left out never
            new = np.asarray(flux('figure_rough', [Image.fromarray(rough)], size, seed=seed + q)); tries.append((float(sum(np.linalg.norm(s - t) for s, t in zip(tone(new), want))), q, new))
            if min(t[0] for t in tries) < (16 if len(tries) < 2 else 33) or not np.isfinite(tries[-1][0]): break
        new = onto(min(tries, key=lambda t: t[:2])[2], rough); c['hidden'] = [round(t[0], 1) for t in tries]
    elif prompt == 'figure_legs' and foot is not None and foot - np.where(m.any(1))[0][0] > 60:
        rough, cut, beyond = rough_legs(L, m, min(h - 3, foot), c['known'], c.get('hands', False)); y_ = np.arange(h)[:, None]; H_ = foot - np.where(m.any(1))[0][0]; over = (y_ > cut - .03 * H_) & (allow | grow(m, int(.02 * H_)) | (y_ > cut)); base = warp(rough); hole = cv2.warpAffine(over.astype(np.float32), M, size, flags=cv2.INTER_LINEAR) > .5; allow = (allow | (y_ > cut)) & ~(m & (y_ <= cut)) & ~beyond; hole &= ~(cv2.warpAffine(beyond.astype(np.float32), M, size) > .5); m = m & (y_ <= cut)
        new = np.asarray(flux('figure_lower' if c.get('hands') else 'figure_rough', [Image.fromarray(base)], size, seed=seed, base=Image.fromarray(base), mask=Image.fromarray((hole * 255).astype(np.uint8))))
    else: new = np.asarray(flux(prompt, [Image.fromarray(base)], size, seed=seed, base=Image.fromarray(base), mask=Image.fromarray((hole * 255).astype(np.uint8))))
    back = cv2.warpAffine(new, cv2.invertAffineTransform(M), (w, h), flags=cv2.INTER_CUBIC, borderValue=(255,) * 3)
    low = np.where(m.any(1))[0][-1]; body = (back.min(-1) < 228) & (allow | (m if prompt == 'figure_hidden' else grow(m, 4))); rows = np.where(body.any(1))[0]
    if foot is not None and len(rows) and rows[-1] > low + 10 and abs(rows[-1] - foot) > 2:      # the shoes come exactly onto the floor line
        y = np.arange(h, dtype=np.float32); s = (rows[-1] - low) / max(1., foot - low); src = np.where(y <= low, y, low + (y - low) * s).astype(np.float32); xx = np.tile(np.arange(w, dtype=np.float32), (h, 1)); yy = np.repeat(src[:, None], w, 1); back = cv2.remap(back, xx, yy, cv2.INTER_LINEAR, borderValue=(255,) * 3); body = (back.min(-1) < 228) & (allow | (m if prompt == 'figure_hidden' else grow(m, 4)))
    if prompt == 'figure_hidden' and body.any(): back = behind(back, allow | m, low, h); body = (back.min(-1) < 228) & (allow | m)
    body = cv2.morphologyEx((body | m).astype(np.uint8), cv2.MORPH_CLOSE, ball(4)); body = cv2.morphologyEx(body, cv2.MORPH_OPEN, ball(3)) > 0; full = tidy(body | m, 1.5, .5); lab, n = ndi.label(full); full = lab == np.bincount(lab[m]).argmax() if n > 1 else full
    lum = lambda x: x.astype(np.float32).mean(-1); cap = float(np.percentile(lum(L)[m], 97)); bright = lum(back); mine = full & ~m; top = float(np.percentile(bright[mine], 99)) if mine.sum() > 50 else 0.; knee = .55 * cap      # no lamp glow painted onto clothes; what is too bright is pressed together, so skin keeps its shading
    if top > cap: back = (back * np.where(full & (bright > knee), (knee + (bright.clip(0, top) - knee) * (cap - knee) / (top - knee)) / np.maximum(bright, 1), 1)[..., None]).astype(np.float32)
    a = cv2.GaussianBlur(less(m, 2).astype(np.float32), (0, 0), 1.5)[..., None]
    if cut is not None: y_ = np.arange(h)[:, None, None]; a = np.where(grow(back.min(-1) < 215, 1)[..., None] | (y_ < cut - .03 * H_), a * np.clip((cut - 1 - y_) / (.024 * H_), 0, 1), a)      # the film fades into the painted part instead of ending in a line
    b_ = np.asarray(back, np.float32).clip(0, 255) / 255; dark = 255 * (b_ * np.maximum(b_.mean(-1, keepdims=True), 1e-3) ** (1 / g - 1)) ** .8 * (b_ ** (1 / g)) ** .2      # darker as a whole: each colour for itself turned painted hands red
    pic = (L * a + back * (1 - a)).clip(0, 255).astype(np.uint8); film = (c['img'] * a + dark * (1 - a)).clip(0, 255).astype(np.uint8); out = dict(c, pic=pic, film=film, full=full, painted=full & ~m)
    whole_ = tidy((cv2.GaussianBlur(back, (0, 0), 1.).min(-1) < 222) & grow(full, int(.3 * half)) | full, 1.5, .5); lab, n = ndi.label(whole_); whole_ = lab == np.bincount(lab[full]).argmax() if n > 1 else whole_
    if not wide and foot is not None and full.sum() * 1.02 < whole_.sum() < 1.6 * full.sum(): out.update(form=pic, form_mask=whole_, front=c['front'] | whole_ & ~full)      # the shape maker sees the whole painted figure, not the ragged edge where the film ends
    return out

def extend_down(c, foot):
    """Furniture cut off by the picture's lower edge: every column that reaches the edge goes on straight down to the floor line, with the film's own surface mirrored at the edge (no painter: straight sides stay straight)."""
    m, img, known = c['mask'], c['img'].copy(), c['known']; h, w = m.shape; edge = np.where(known.any(1))[0][-1]; full = m.copy(); stop = int(min(h - 1, round(foot))); L = lift(img, m)[0]; pic = L.copy()
    last = m[max(0, edge - max(14, h // 70)):edge - 3].mean(0) > .45; last = last if last.any() else m[edge - 2]; last = ndi.binary_closing(np.pad(last, 40), iterations=max(1, int(.2 * last.sum())) if last.any() else 1)[40:-40] | last; cols = np.where(last)[0]; m = m.copy(); m[edge - 8:edge + 1, cols] = True      # the outline is rounded off in the last rows before the picture's edge: they say nothing about the post below
    if post.narrow(cols, m, edge, stop):
        full, img, pic, plate = post.paint(dict(c, img=img, mask=m), L, cols, edge, stop); return dict(c, img=img, pic=pic, film=img, full=full, painted=full & ~m, post=dict(top=edge, stop=stop, width=len(cols), foot=plate))
    for y in range(edge + 1, stop + 1):
        src = max(0, 2 * edge - y); full[y, cols] = m[src, cols] | m[edge - 2, cols]; img[y, cols] = img[src, cols]; pic[y, cols] = L[src, cols]
    full = tidy(full, 1.5); return dict(c, img=img, pic=pic, film=img, full=full, painted=full & ~m)

def on_post(v, f, c):
    y = np.where(c['full'].any(1))[0]; p = c['post']; k = np.ptp(v[:, 1]) / np.ptp(y); return post.column(v, f, v[:, 1].max() - (p['top'] - y[0]) * k, p['foot'] * k, p['width'] * k / 1.2)      # a square post seen from a corner looks a little wider

def plain(c): return dict(c, pic=lift(c['img'], c['mask'])[0], film=c['img'], full=c['mask'], painted=np.zeros_like(c['mask']))

def shadowy(c):
    """A person who is nothing but a black silhouette in the film."""
    return np.percentile(c['img'].astype(np.float32).mean(-1)[c['mask']], 80) < 9

def lit(flux, c, say, tall=1024, seeds=4):
    """A black silhouette holds no form: the shape maker would turn it into a cone with a robe. For the form only, the painter turns the outline into a clothed person in studio light; the film picture itself stays as it is."""
    m = c['full']; h, w = m.shape; k = tall / h; size = (mult(w * k), mult(tall)); grey = Image.fromarray(on_white(np.full((h, w, 3), 52, np.uint8), m)).resize(size, Image.LANCZOS); best = None
    for q in range(seeds):
        new = np.asarray(flux('figure_shade', [grey], size, seed=2 + q).resize((w, h), Image.LANCZOS)); b = tidy(new.min(-1) < 225, 2, .3); lab, n = ndi.label(b)
        if not n: continue
        b = lab == np.bincount(lab.ravel(), minlength=2)[1:].argmax() + 1; iou = float((b & m).sum() / (b | m).sum()); best = (iou, new, b) if best is None or iou > best[0] else best
        if iou > .93: break
    if best is None or best[0] < .8: return c
    say(f"szereplő {c['i']}: a filmen csak árnyék, az alakjához megvilágított minta készült ({best[0]:.0%})"); return dict(c, form=best[1], form_mask=best[2])

def clean(flux, room, m):
    """Takes ropes, posts and other clutter off a monument; everything else of the picture stays the film's."""
    f = room['furnished']; H, W = f.shape[:2]; ys, xs = np.where(m); p = 60; x0, x1, y0, y1 = max(0, xs.min() - p), min(W, xs.max() + p), max(0, ys.min() - p), min(H, ys.max() + p); part = f[y0:y1, x0:x1]; k = min(1.4, 1024 / max(part.shape[:2])); size = (mult(part.shape[1] * k), mult(part.shape[0] * k)); new = np.asarray(flux('figure_clean', [Image.fromarray(part).resize(size, Image.LANCZOS)], size, seed=1).resize((part.shape[1], part.shape[0]), Image.LANCZOS)).astype(np.float32)
    # Colours of the painting follow the film; only what really changed is taken over.
    a = part.astype(np.float32); d0 = np.abs(cv2.GaussianBlur(new, (0, 0), 2) - cv2.GaussianBlur(a, (0, 0), 2)).mean(-1); calm = d0 < np.percentile(d0, 60); wt = calm.astype(np.float32); low = lambda x: cv2.GaussianBlur(x * wt[..., None], (0, 0), 30) / np.maximum(cv2.GaussianBlur(wt, (0, 0), 30), 1e-3)[..., None]; new = (new + low(a) - low(new)).clip(0, 255); d = np.abs(cv2.GaussianBlur(new, (0, 0), 1.5) - cv2.GaussianBlur(a, (0, 0), 1.5)).mean(-1); take = d > 14; rows = np.arange(y0, y1)[:, None] > y0 + .6 * (y1 - y0); take = grow(less(take & rows, 1), 7); t = cv2.GaussianBlur(take.astype(np.float32), (0, 0), 2)[..., None]; out = f.copy(); out[y0:y1, x0:x1] = (new * t + a * (1 - t)).astype(np.uint8); return out

def changed(room):
    """Where the bare picture differs from the furnished one."""
    a, b = room['furnished'].astype(np.float32), room['plate'].astype(np.float32); return cv2.GaussianBlur(np.abs(np.log((a + 8) / (b + 8))).mean(-1), (0, 0), 1.5) > .1

def thing(finder, film, m, tall=1100, around=None):
    """Enlarged picture and a clean outline of a thing."""
    ys, xs = np.where(m if around is None else m | around); s = max(np.ptp(ys), np.ptp(xs)); p = .08 * s; box = np.round([xs.min() - p, ys.min() - p, xs.max() + p, ys.max() + p]).astype(int); img, V = enlarge(film, box, tall); known = V.get(np.ones(film.shape[:2], np.float32), how=cv2.INTER_NEAREST) > 0; rough = V.mask(m) & known; u = max(3, int(.006 * max(V.h, V.w))); core = cv2.morphologyEx(rough.astype(np.uint8), cv2.MORPH_OPEN, ball(4 * u)) > 0; core = core if core.sum() > .5 * rough.sum() else rough; M, agree, q = outline(finder, lift(img, rough)[0], core, points=8); l = merged(M, agree); out = (l > 0) & grow(core, 4 * u) & known
    if (out & rough).sum() < .6 * rough.sum(): out = rough
    # A flat plinth looks like floor to SAM: the first outline keeps it. Thin posts, ropes and scraps go.
    rows = np.where(out.any(1))[0]; low = np.arange(V.h)[:, None] >= rows[0] + .82 * np.ptp(rows); out = out | (rough & low); r_ = max(2, int(.012 * max(V.h, V.w))); out = (out & ~low) | (cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, ball(r_)) > 0) & low; lab, n = ndi.label(out); out = lab == np.bincount(lab.ravel(), minlength=2)[1:].argmax() + 1 if n > 1 else out
    return dict(img=img, view=V, mask=tidy(out, 2), rough=rough, known=known, light=1.)

def wholly(finder, film, m, steps=(0, .1, .2, .3, .4)):
    """The whole of a thing that was only found in parts (the cloth on a table and the dark space under it): the frame SAM is asked with grows until the edges it finds stay where they are. Returns the mask in the film picture, or None."""
    from PIL import Image; import torch; ys, xs = np.where(m); w, h = np.ptp(xs) + 1, np.ptp(ys) + 1; img, V = enlarge(film, np.round([xs.min() - w, ys.min() - 1.2 * h, xs.max() + w, ys.max() + 1.2 * h]).astype(int), 900); rough = V.mask(m); im = Image.fromarray(lift(img, rough)[0]); y, x = np.where(rough); w, h = np.ptp(x), np.ptp(y); last = None
    for e in steps:
        box = [float(max(0, x.min() - e * w)), float(max(0, y.min() - .05 * h)), float(min(V.w - 1, x.max() + e * w)), float(min(V.h - 1, y.max() + .08 * h))]
        with torch.inference_mode(): inp = finder.proc(images=im, input_boxes=[[box]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); M = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy()[0] > 0
        M = [a for a in M if (a & rough).sum() > .9 * rough.sum()]
        if not M: last = None; continue
        a = max(M, key=lambda q: q.sum()); yy, xx = np.where(a); now = np.r_[np.percentile(xx, [.5, 99.5]), np.percentile(yy, [.5, 99.5])]
        if last is not None and np.abs(now - last).max() < .035 * (now[1] - now[0]):
            hull = cv2.convexHull(np.c_[xx, yy].astype(np.int32)); full = np.zeros(a.shape, np.uint8); cv2.fillConvexPoly(full, hull, 1); full[:, :int(now[0])] = 0; full[:, int(now[1]) + 1:] = 0; return cv2.warpAffine(full, np.float32(V.M)[:2], film.shape[1::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        last = now
    return None

def again(finder, c, points=9):
    """The outline once more, now on the cleaned picture: points spread over the whole thing, no frame. Ropes and people had left bites and lumps in the first one."""
    from PIL import Image; import torch; old, img = c['mask'], Image.fromarray(c['img'])
    def spread_(area, n):
        ys, xs = np.where(area); P = np.c_[xs, ys].astype(float); j = int(np.linalg.norm(P - P.mean(0), axis=1).argmin()); D = np.full(len(P), 1e9); pick = []
        for _ in range(n): pick.append(P[j].tolist()); D = np.minimum(D, np.linalg.norm(P - P[j], axis=1)); j = int(D.argmax())
        return pick
    def ask(pts):
        with torch.inference_mode():
            inp = finder.proc(images=img, input_points=[[pts]], input_labels=[[[1] * len(pts)]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); L = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu(), binarize=False)[0].numpy()[0]; return list(zip(L > 0, o.iou_scores[0].float().cpu().numpy().ravel()))
    whole_ = lambda m: (lambda lab, n: lab == np.bincount(lab.ravel(), minlength=2)[1:].argmax() + 1 if n else m)(*ndi.label(m)); r = max(5, int(.055 * max(old.shape))); core = less(old, r); core = core if core.sum() > .3 * old.sum() else less(old, r // 3)
    if core.sum() < 500: return c
    best = max(((a, m) for m, a in ask(spread_(core, points)) if (m & core).sum() > .93 * core.sum() and m.sum() < 1.6 * old.sum() and a > .75), key=lambda q: q[0], default=None)
    if best is None: return c
    new = best[1]
    for _ in range(3):                                       # parts that the first look had and this one lost (a dark step, a base): each asked for by itself
        rest = less(old & ~new, max(4, r // 5)); rest = whole_(rest) if rest.any() else rest
        if rest.sum() < .003 * old.sum(): break
        part = max(((a, m) for m, a in ask(spread_(rest, 4)) if (m & rest).sum() > .8 * rest.sum() and (m & grow(old | new, 8)).sum() > .6 * m.sum() and a > .8), key=lambda q: q[0], default=None); new = new | (part[1] if part else grow(rest, max(4, r // 5)) & old)
    new = whole_(ndi.binary_fill_holes(tidy(cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, ball(max(3, r // 6))) > 0, 2)) & c['known']); return dict(c, mask=new, rough=new)

def vessel(finder, L, x, y, top):
    """The round thing that stands on a table's edge line `top` (row) and holds the point (x, y): of what SAM finds there, only what is the same on both sides of one upright axis and hangs together along it. Light on the wall behind it falls away. Returns (outline, axis, how even) or None."""
    import torch; pts = [[float(x), float(y)], [float(x), float(.5 * (y + top))]]
    with torch.inference_mode(): inp = finder.proc(images=Image.fromarray(L), input_points=[[pts]], input_labels=[[[1, 1]]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); M = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy()[0] > 0; sc = o.iou_scores[0, 0].float().cpu().numpy()
    h, w = L.shape[:2]; best = None
    for S, q in zip(M, sc):
        S = S & (np.arange(h)[:, None] <= top + .01 * h); r = np.where(S.any(1))[0]
        if len(r) < 12 or r[-1] < top - .08 * np.ptp(r): continue
        S = cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(2, (max(3, h // 90) | 1,) * 2)); wide = np.ptp(np.where(S.any(0))[0]) if S.any() else 0; axis = max(np.arange(x - .25 * wide, x + .25 * wide + 1, max(1, wide / 60)), key=lambda a: (S & cv2.warpAffine(S, np.float32([[-1, 0, 2 * a], [0, 1, 0]]), (w, h), flags=cv2.INTER_NEAREST)).sum()); C = S & cv2.warpAffine(S, np.float32([[-1, 0, 2 * axis], [0, 1, 0]]), (w, h), flags=cv2.INTER_NEAREST); a = int(round(axis)); half = np.zeros(h)
        for k in np.where(C[:, min(a, w - 1)])[0]: out = np.where(C[k, a:] == 0)[0]; half[k] = out[0] if len(out) else w - a
        l, n = ndi.label(half > 0)
        if not n: continue
        l = l == 1 + np.argmax(ndi.sum(half > 0, l, range(1, n + 1))); half = np.where(l, ndi.median_filter(half, max(3, h // 60)), 0); T = np.abs(np.arange(w)[None] - axis) < half[:, None]; even = float(T.sum() / max(1, S.sum()))
        g = np.log(L.astype(np.float32).mean(-1) + 8); e_ = max(3, h // 160); up_ = np.arange(h)[:, None] < top - .04 * h; ins, outs = T & ~less(T, 2 * e_) & less(T, e_ // 2) & up_, grow(T, 2 * e_) & ~grow(T, e_ // 2) & up_; clear = abs(float(np.median(g[ins]) - np.median(g[outs]))) if ins.any() and outs.any() else 0.
        if clear < .2: continue                             # a patch of the wall behind has no edge of its own
        if even > .68 and (best is None or q > best[3]): best = (T, float(axis), even, q)
    return best[:3] if best else None

def lamps(finder, room, m, c, others=None):
    """Lamps and other round things that stand on a piece of furniture. The bare picture shows where they were; each is one point in the bulb and one in the stem."""
    ch = changed(room); V = c['view']; L = lift(c['img'], c['rough'])[0]; desk = c['mask']; u = max(3, int(.006 * max(V.w, V.h))); lab, n = ndi.label(less((V.mask(ch) | c['rough']) & ~grow(desk, u) & c['known'], 2 * u)); out = []
    todo = [lab == j for j in range(1, n + 1)]
    if others is not None:                                   # above a table: what was found beside it is something else, and one spot can hold several things
        free = [t & ~others for t in todo]; todo = []
        for t in free:
            for _ in range(3):
                d = ndi.distance_transform_edt(t); y, x = np.unravel_index(d.argmax(), d.shape); yy, xx = np.ogrid[:t.shape[0], :t.shape[1]]; r_ = d[y, x]
                if r_ < 3 * u: break
                near = t & (np.hypot(yy - y, xx - x) < 1.6 * r_); todo.append(near); t = t & ~near
    for q in todo:
        if q.sum() < .0015 * q.size: continue
        d = ndi.distance_transform_edt(q); y, x = np.unravel_index(d.argmax(), d.shape)
        if others is not None:
            edge = np.where(desk[:, x])[0]; f_ = vessel(finder, L, x, y, edge[0]) if len(edge) and edge[0] > y else None
            if f_ and f_[0].sum() > .002 * q.size and not any((f_[0] & o_['shade']).sum() > .3 * f_[0].sum() for o_ in out): out.append(dict(shade=f_[0], mid=f_[1], stem=None, even=f_[2]))
            continue
        M, agree, qual = outline(finder, L, grow(q, 2 * u), points=1); S = (M[0] > 0) if qual[0] > .8 else merged(M, agree) > 0; lb, k = ndi.label(S); S = lb == lb[y, x] if lb[y, x] else S; rows, cols = np.where(S.any(1))[0], np.where(S.any(0))[0]
        if len(rows) < 8 or S.sum() < .002 * S.size: continue
        mid = (cols[0] + cols[-1]) / 2; half = (S.any(0).sum()) / 2; mirror = cv2.warpAffine(S.astype(np.uint8), np.float32([[-1, 0, 2 * mid], [0, 1, 0]]), (V.w, V.h), flags=cv2.INTER_NEAREST) > 0; even = (S & mirror).sum() / (S | mirror).sum()
        if even < .9: continue                              # not round
        top = np.where(desk.any(1))[0]
        if rows[-1] > top[0] + .45 * (top[-1] - top[0]) or rows[0] > top[0]: continue      # it stands on the furniture and rises above it; what lies lower is a reflection in the floor
        # The stem: a narrow upright strip below the middle, down to the furniture.
        col = desk[:, int(round(mid))]; under = np.where(col[rows[-1]:])[0]; end = rows[-1] + (under[0] if len(under) else 0); stem = None
        if end - rows[-1] > 3 * u:
            pts = [[[float(mid), float(rows[-1] + f * (end - rows[-1]))] for f in (.25, .5, .75)]]; import torch
            with torch.inference_mode(): inp = finder.proc(images=Image.fromarray(L), input_points=[pts], input_labels=[[[1, 1, 1]]], return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half(); o = finder.sam(**inp, multimask_output=True); T_ = finder.proc.post_process_masks(o.pred_masks.float().cpu(), inp['original_sizes'].cpu(), binarize=False)[0].numpy()[0]
            w = [np.median((t[rows[-1] + u:end - u] > 0)[:, max(0, int(mid - half)):int(mid + half)].sum(1)) for t in T_]; w = [q_ for q_ in w if 1 < q_ < .5 * half]; stem = dict(width=float(min(w)) if w else .03 * half, end=int(end))
        out.append(dict(shade=S, mid=float(mid), stem=stem, even=float(even)))
    return out

# ---------------------------------------------------------------- meshes
def whole(v, f):
    """The largest connected piece only: nothing loose may float beside a body."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    n, lab = connected_components(coo_matrix((np.ones(2 * len(f), bool), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False); g = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]; u, i = np.unique(g, return_inverse=True); return v[u], i.reshape(-1, 3).astype(np.int32), n

def solid(v, f, n=160):
    """How solid a body looks from above and from four sides: share of its outline box that is really covered; a full block gives about 1, a thin panel or an open shell much less."""
    from skin import raster; c = (v.min(0) + v.max(0)) / 2; q = v - c; r_ = np.abs(q).max(); out = []
    for R in (np.eye(3), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.]])):
        p = q @ R.T; m = raster(np.stack([n / 2 + p[:, 0] * .47 * n / r_, n / 2 - p[:, 1] * .47 * n / r_, -p[:, 2]], 1).astype(np.float32), f, (n, n))[1] >= 0; ys, xs = np.where(m)
        if len(ys): out.append(m.sum() / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1)))
    return float(min(out)) if out else 0.

def taubin(v, f, rounds=12, lam=.5, mu=-.53):
    """Smooths a surface without shrinking it: steps out of a voxel grid vanish, large shapes stay."""
    from scipy.sparse import coo_matrix, diags; e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = len(v); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = A + A.T; A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds):
        for k in (lam, mu): v = v + k * (A @ v - v)
    return v

def closed(v, f, cells=220):
    """A piece of furniture as one closed block: what it covers seen from above, from the front and from the side, taken together. An open back or an inner hollow is filled; the outside stays."""
    from skin import raster; from skimage import measure; import fast_simplification; from pose import outward
    lo, hi = v.min(0), v.max(0); pitch = float((hi - lo).max()) / cells; n = np.ceil((hi - lo) / pitch).astype(int) + 3; q = (v - lo) / pitch + 1
    def view(a, b):
        P = np.stack([q[:, a], q[:, b], np.zeros(len(q))], 1).astype(np.float32); m = raster(P, f, (n[b], n[a]))[1] >= 0; m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ball(2)) > 0; return ndi.binary_fill_holes(m)
    top, front, side = view(0, 2), view(0, 1), view(2, 1); M = front.T[:, :, None] & top.T[:, None, :] & side[None, :, :]; M = np.pad(M, 2)
    a, f2, _, _ = measure.marching_cubes(ndi.gaussian_filter(M.astype(np.float32), 1.2), .5); a = (a - 3) * pitch + lo; a, f2 = fast_simplification.simplify(a.astype(np.float32), f2.astype(np.int32), max(0., 1 - len(f) / max(len(f2), 1))); a = taubin(np.asarray(a, np.float64), np.asarray(f2, np.int64)).astype(np.float32); return a, outward(a, np.asarray(f2, np.int64)).astype(np.int32)

def upright(v, f):
    """Turns a thing so that its level faces are exactly level: it will stand flat."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; n = np.cross(b - a, c - a); s = np.linalg.norm(n, axis=1); n = n / (s[:, None] + 1e-12); up = np.array([0, 1., 0]); k = np.abs(n[:, 1]) > np.cos(np.radians(14))
    if s[k].sum() < .03 * s.sum(): return v
    for _ in range(5): d = n @ up; k = np.abs(d) > np.cos(np.radians(10)); up = (n[k] * (s[k] * np.sign(d[k]))[:, None]).sum(0); up /= np.linalg.norm(up)
    y = np.array([0, 1., 0]); ax = np.cross(up, y); sn = np.linalg.norm(ax); 
    if sn < 1e-6: return v
    ax /= sn; q = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); R = np.eye(3) + sn * q + (1 - up @ y) * q @ q; return (v @ R.T).astype(np.float32)

# ---------------------------------------------------------------- place, size, floor
def down(V, height, edge):
    """What lies below the picture's lower edge is stretched straight down to the floor; the seen part stays."""
    cut = edge * np.hypot(V[:, 0], V[:, 2]); low = V[:, 1].max(); y0 = float(np.percentile(cut, 50)); below = V[:, 1] > y0; V = V.copy()
    if low <= y0 + .02 * np.ptp(V[:, 1]): y0 = low - .12 * np.ptp(V[:, 1]); below = V[:, 1] > y0      # nothing was added below the edge: the lowest seen band goes straight down
    V[below, 1] = y0 + (V[below, 1] - y0) * (height - y0) / (low - y0); return V

def settle(V, height, part=.15):
    """The lowest part of a thing comes down onto the floor; the rest stays where the film shows it."""
    tall = np.ptp(V[:, 1]); gap = height - V[:, 1].max(); t = np.clip((V[:, 1] - (V[:, 1].max() - part * tall)) / (part * tall), 0, 1); V = V.copy(); V[:, 1] += gap * t * t * (3 - 2 * t); return V

def stand(X, lv, height, H=None, tol=.03, far=None, edge=None, f=None, slip=4.):
    """Camera points -> level metres (y down) with the lowest point on the floor.
    Sliding along the lines of sight keeps the film picture exactly; a person then gets the solved height within `tol` (growing from the soles, which moves the picture a little).
    A thing whose lower part is below the picture's edge keeps the measured distance `far` of its seen part and reaches down to the floor below `edge` (level y of that edge, at distance 1)."""
    V = X @ lv.T
    if far is not None and edge is not None:
        return down(V * (far / float(np.median(np.hypot(V[:, 0], V[:, 2])))), height, edge), 0.
    V = V * (height / max(V[:, 1].max(), 1e-3)); grow = 1.
    if H and f: room_ = slip * float(np.median(np.hypot(V[:, 0], V[:, 2]))) / f / height; V = V * float(np.clip(H / np.ptp(V[:, 1]), 1 - room_, 1 + room_))      # seen from close above the floor one picture row at the soles is many centimetres of height: the true height counts, the soles may slip `slip` film pixels
    if H:
        grow = float(np.clip(H / np.ptp(V[:, 1]), 1 - tol, 1 + tol)); foot = V[V[:, 1] > height - .02 * np.ptp(V[:, 1])].mean(0); V = foot + (V - foot) * grow
    drop = height - V[:, 1].max(); V = V.copy(); V[:, 1] += drop; return V, float(grow - 1)

def soles(V, f, height, reach=.05):
    """Both feet of somebody who stands: the higher one comes down softly when it is only a few centimetres up."""
    tall = np.ptp(V[:, 1]); low = height - V[:, 1]; mid = np.median(V[low < .12 * tall], 0) if (low < .12 * tall).sum() > 50 else V.mean(0); from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    k = low[f].max(1) < .07 * tall; g = f[k]
    if not len(g): return V
    n, lab = connected_components(coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), (len(V),) * 2), directed=False); s = np.bincount(lab[g[:, 0]], minlength=n); V = V.copy()
    for j in np.where(s > .1 * s.max())[0]:
        q = lab == j; gap = height - V[q, 1].max()
        if 0 < gap < reach * .6:
            near = np.linalg.norm(V[:, [0, 2]] - np.median(V[q][:, [0, 2]], 0), axis=1) < .16 * tall; t = np.clip((low - .04 * tall) / (.16 * tall), 0, 1); V[:, 1] += gap * (1 - t * t * (3 - 2 * t)) * near
    V[:, 1] = np.minimum(V[:, 1], height); return V

def foot_on(desk, K, Kc, lv, S, mid, end, ray):
    from draw import draw
    X = (desk['V'] * [1, -1, -1]) @ lv; P = np.stack([X[:, 0] / X[:, 2] * Kc[0, 0] + Kc[0, 2], X[:, 1] / X[:, 2] * Kc[1, 1] + Kc[1, 2], X[:, 2]], 1).astype(np.float32); z = draw(P, desk['tri'], S.shape)[0].cpu().numpy(); y0, x0 = min(S.shape[0] - 1, end + 6), int(mid); win = z[max(0, y0 - 8):y0 + 9, max(0, x0 - 8):x0 + 9]; win = win[np.isfinite(win)]
    if not len(win):
        ok = np.isfinite(z)
        if not ok.any(): return None
        i = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); win = np.array([z[i[0][y0, x0], i[1][y0, x0]]])
    return ray(mid, end) * float(np.median(win))


def beneath(desk, x, z, y):
    """The surface of `desk` right under a point (level metres, y down); the point's own y when there is none."""
    T = (desk['V'] * [1, -1, -1])[desk['tri']]; a, b, c = (T[:, k][:, [0, 2]] for k in range(3)); s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); ok = np.abs(s) > 1e-9; s = np.where(ok, s, 1); u = ((b[:, 0] - x) * (c[:, 1] - z) - (b[:, 1] - z) * (c[:, 0] - x)) / s; v = ((c[:, 0] - x) * (a[:, 1] - z) - (c[:, 1] - z) * (a[:, 0] - x)) / s; hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1); h = (u * T[:, 0, 1] + v * T[:, 1, 1] + (1 - u - v) * T[:, 2, 1])[hit]; h = h[h > y - .06]; return float(h.min()) if len(h) else float(y)

def turned(c, lamp, desk, K, lv, height, number, seg=72, stands=None):
    """A lamp as a turned body: its film outline swung around an upright axis. Every side carries the film's own pixels, because all sides look alike."""
    from draw import draw
    V = c['view']; Kc = V.lens(K); S, mid, stem = lamp['shade'], lamp['mid'], lamp['stem']; rows = np.where(S.any(1))[0]; ray = lambda x, y: lv @ np.array([(x - Kc[0, 2]) / Kc[0, 0], (y - Kc[1, 2]) / Kc[1, 1], 1.]); end = stem['end'] if stem else rows[-1]
    # The foot stands where the line of sight meets the furniture, or (stands = distance) on the floor.
    if desk and desk.get('table'): n_, q = desk['table']['n'], ray(mid, end); foot = q * float(desk['table']['mid'] @ n_ / (q[[0, 2]] @ n_))      # in the middle of the table
    elif stands: q = ray(mid, rows[len(rows) // 2]); foot = q * stands / np.hypot(q[0], q[2])
    else: foot = foot_on(desk, K, Kc, lv, S, mid, end, ray)
    if foot is None: return None
    far = np.hypot(foot[0], foot[2]); ax = np.array([foot[0], 0, foot[2]])
    y_of = lambda y: (lambda q: q[1] / np.hypot(q[0], q[2]) * far)(ray(mid, y)); zc = lambda y: (lv.T @ (ax + [0, y_of(y), 0]))[2]; ys = np.linspace(rows[0], rows[-1], 40 if not stands else 90); width = lambda y: S[int(round(y))].sum() / 2 + .5; prof = [(y_of(rows[0]), 1e-4)] + [(y_of(y), max(1e-4, width(y) / Kc[0, 0] * zc(y))) for y in ys]
    if stem: w = max(.004, stem['width'] / 2 / Kc[0, 0] * zc(end)); prof += [(y_of(rows[-1]) + 1e-4, w)] + [(y_of(y), w) for y in np.linspace(rows[-1] + 1, end, 16)]
    if not stands:                                           # below the shade one even stem, down to the very surface it stands on
        w_ = np.array([p[1] for p in prof]); big = w_.max(); under = np.where((w_ < .14 * big) & (np.arange(len(w_)) > w_.argmax()))[0]; low = beneath(desk, foot[0], foot[2], prof[-1][0])
        if len(under): k = int(under[0]); rod = float(np.clip(np.median(w_[k:]), .005, .012)); prof = prof[:k] + [(p[0], rod) for p in prof[k:]]
        if 0 < low - prof[-1][0] < .2: prof += [(y, prof[-1][1]) for y in np.linspace(prof[-1][0] + 1e-3, low + .002, 6)]
    prof += [(prof[-1][0] + 1e-4, 1e-4)]; prof = np.array(prof)
    if stands: prof[:, 0] = np.minimum(prof[:, 0], height) if prof[-1, 0] > height else np.where(prof[:, 0] > prof[-1, 0] - .02, height, prof[:, 0])
    prof[1:-1, 1] = np.maximum(prof[1:-1, 1], 5e-4); n = len(prof); t = np.arange(seg) / seg * 2 * np.pi; Y = np.stack([ax[0] + prof[:, 1:] * np.cos(t), np.repeat(prof[:, :1], seg, 1), ax[2] + prof[:, 1:] * np.sin(t)], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(n - 1), np.arange(seg), indexing='ij'); q = lambda a, b: (a * seg + b % seg).ravel(); f = np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i, j + 1)], 1), np.stack([q(i, j + 1), q(i + 1, j), q(i + 1, j + 1)], 1)]).astype(np.int32)
    from pose import outward; Vw = (Y * [1, -1, -1]).astype(np.float32); f = outward(Vw, f); Xc = Y @ lv; pic = np.stack([Xc[:, 0] / Xc[:, 2] * Kc[0, 0] + Kc[0, 2], Xc[:, 1] / Xc[:, 2] * Kc[1, 1] + Kc[1, 2]], 1); full = S.copy()
    if stem: full[rows[-1]:end, max(0, int(mid - stem['width'] / 2)):int(mid + stem['width'] / 2) + 1] = True
    from skin import spread; ry, rx = np.where(full); a, b = max(0, rx.min() - 6), max(0, ry.min() - 6); wide = float(np.median(full.sum(1)[full.any(1)])); crop = spread(c['img'], full, max(1, round(.1 * wide)) if stands else 1)[b:ry.max() + 7, a:rx.max() + 7]; pull = .97; look = -ax / np.linalg.norm(ax); side = np.cross([0, 1., 0], look); phi = np.arctan2(((Y - ax) * side).sum(1), ((Y - ax) * look).sum(1)); phi = np.where(np.abs(phi) > np.pi / 2, np.sign(phi) * (np.pi - np.abs(phi)), phi); rr = np.hypot(*(Y - ax)[:, [0, 2]].T); pic[:, 0] = mid + np.sin(.8 * phi) * rr / np.maximum(Xc[:, 2], 1e-6) * Kc[0, 0]; uv = (pic - [a, b] + .5) / [crop.shape[1], crop.shape[0]]; near = crop[np.clip(((pic[:, 1] - b)).astype(int), 0, crop.shape[0] - 1), np.clip((pic[:, 0] - a).astype(int), 0, crop.shape[1] - 1)]
    from figfit import agree, silhouette; seen = agree(silhouette(np.c_[Xc[:, 0] / Xc[:, 2] * Kc[0, 0] + Kc[0, 2], Xc[:, 1] / Xc[:, 2] * Kc[1, 1] + Kc[1, 2], Xc[:, 2]].astype(np.float32), f, S.shape), full, c['known']); return dict(kind='thing', i=number, V=Vw, tri=f, film=crop, uv=uv.clip(0, 1).astype(np.float32), col=near.astype(np.float32), own=np.zeros(len(Vw), np.float32), sides=([], [], np.zeros((len(Vw), 0), np.uint8)), report=dict(height=float(np.ptp(Vw[:, 1])), distance=float(far), wanted=float(far), floor_gap=float(Vw[:, 1].min() + height), iou=seen, iou_pose=seen, iou_whole=seen, moved=0., drop=0., turn=0., loose=0, painted=0., faces=len(f), child=False, stands_on=desk['i'] if desk else None))

# ---------------------------------------------------------------- all together
def relief_of(da3, c, K):
    """Surface directions measured on the enlarged picture, in the axes of the film camera: a window at the picture's side looks sideways."""
    from align import relief
    p = da3.inference([c['form'] if 'form' in c else c['pic'] if c['painted'].mean() < .01 else np.where(c['full'][..., None], c['pic'], 235).astype(np.uint8)], process_res=1008); d = p.depth[0].astype(np.float32); n = relief(d, p.intrinsics[0]); h, w = c['mask'].shape; n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR); Kc = c['view'].lens(K); z = np.array([(w / 2 - Kc[0, 2]) / Kc[0, 0], (h / 2 - Kc[1, 2]) / Kc[1, 1], 1.]); z /= np.linalg.norm(z); x = np.cross([0, 1., 0], z); x /= np.linalg.norm(x); n = n @ np.stack([x, np.cross(z, x), z]).astype(np.float32); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)

def awaited():
    """Does another program wait for the card?"""
    import time, turns
    def fresh(f):
        try: return time.time() - f.stat().st_mtime < 15
        except OSError: return False
    return any(fresh(f) for f in turns.LINE.glob('*.ticket'))

def park(pool, but=None):
    """The card belongs to the next model or program; the models wait in main memory, or go when that is short."""
    import torch, gc; from models import spare
    if not set(pool.on) - {but}: return
    for n in list(pool.on):
        if n == but: continue
        pool.on.discard(n); m = pool.have.get(n); keep = spare() > (17 if n in ('flux', 'shaper') else 10)
        if n == 'shaper' and m is not None: m.pipe.read.memory = None      # its remembered decoder state lives on the card
        if keep or m is None:
            if m is not None: pool._move(n, 'cpu')
            continue
        import weakref; left = weakref.ref(m); del pool.have[n], m; gc.collect()      # main memory is short: loading again takes seconds, a full memory takes minutes
        if left() is not None: print(f'  {n} is still held by a name somewhere', flush=True); q = left(); (q.pipe if hasattr(q, 'pipe') else q).to('cpu'); del q
    gc.collect(); torch.cuda.empty_cache()
    if torch.cuda.memory_reserved() > 400 * 2**20: print(f'  still {torch.cuda.memory_reserved() / 2**20:.0f} MB of video memory kept after giving the card back', flush=True)

class On:
    """`with On(pool, 'flux', 3.6) as flux:` takes the card for one piece of work and gives it back."""
    def __init__(self, pool, name, gb): self.pool, self.name, self.gb = pool, name, gb
    def __enter__(self):
        import torch; free = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30; here = self.name in self.pool.on
        if self.name or free < self.gb + .4: park(self.pool, but=self.name)      # a model stays on the card until another one, or another program, needs the room
        self.turn = figcard.card(.3 if here else self.gb, quick=self.name in ('finder', 'da3')); self.turn.__enter__()
        try:
            if self.name == 'flux':                          # only stored prompts: never start the text encoder here
                import flux, torch
                if not hasattr(flux, 'stored'): flux.stored = flux.encode; flux.encode = lambda: torch.load(flux.CACHE, weights_only=True)
            import weakref; return weakref.proxy(self.pool.get(self.name)) if self.name else None      # nobody may keep a large model alive by a name of their own
        except BaseException: self.turn.__exit__(None, None, None); raise
    def __exit__(self, *e):
        m = self.pool.have.get('shaper')
        if m is not None: m.pipe.read.memory = None
        if e[0] is not None or awaited(): park(self.pool)
        return self.turn.__exit__(None, None, None)

def lv_ray(m, K, x, y):
    """Downward slope of the line of sight through a film pixel (level frame)."""
    q = m['level'] @ np.array([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.]); return float(q[1] / np.hypot(q[0], q[2]))

ALIEN = 19.
def theirs(img, m, front, wide=.075):
    """Where two people touch the outline is a guess: a pixel near the border that looks like the clothes of whoever stands in front (their nearest sure pixels) and not like this body's own next ones is given to them."""
    from scipy.spatial import cKDTree; ys = np.where(m.any(1))[0]; H = np.ptp(ys); r = max(4, int(wide * H)); other = front & ~m; d = ndi.distance_transform_edt(~other); band = m & (d < r)
    if band.sum() < 50 or (m & ~band).sum() < 200: return m
    lab = cv2.cvtColor(cv2.GaussianBlur(np.clip(img.astype(np.float32) / max(1., np.percentile(img[m], 90)) * 150, 0, 255).astype(np.uint8), (0, 0), .006 * H), cv2.COLOR_RGB2LAB).astype(np.float32); yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; q = 40. / r; X = np.dstack([lab, xx * q * .5, yy * q]); a = other & (d == 0) & (ndi.distance_transform_edt(~m) < 1.6 * r) & (ndi.distance_transform_edt(~m) > .25 * r); b = m & ~band & (d < 3 * r)
    if a.sum() < 80 or b.sum() < 80: return m
    pick = lambda s, n=6000: X[s][np.random.default_rng(0).permutation(int(s.sum()))[:n]]; da = cKDTree(pick(a)).query(X[band], k=5)[0].mean(1); db = cKDTree(pick(b)).query(X[band], k=5)[0].mean(1); s = np.zeros(m.shape, np.float32); s[band] = np.clip((db - da) / (db + da + 4), -1, 1); s = cv2.GaussianBlur(s, (0, 0), .008 * H); alien = np.zeros(m.shape, np.float32); alien[band] = db; alien = cv2.GaussianBlur(alien, (0, 0), .006 * H); go = band & ((s > .2) & (alien > 12) | (alien > ALIEN) & (d < .8 * r)); lab_, n = ndi.label(go | other); go &= np.isin(lab_, np.unique(lab_[other]))
    return tidy(cv2.morphologyEx((m & ~go).astype(np.uint8), cv2.MORPH_OPEN, ball(max(2, int(.012 * H)))) > 0, 3) if go.sum() < .25 * m.sum() else m

def pieces(m, least=.02):
    """Without the crumbs that show between somebody else's legs."""
    lab, n = ndi.label(m); s = np.bincount(lab.ravel()); s[0] = 0; return np.isin(lab, np.where(s > least * s.sum())[0]) if n > 1 else m

def without_scraps(c, joints, least=.12):
    """What shows of somebody through a roof rack or a fence is cut into scraps with the rack's edges in them: the painter does better without them. A scrap with a hand, a foot or the face stays."""
    m = c['mask']; lab, n = ndi.label(grow(m, 2)); lab = np.where(m, lab, 0)
    if n < 2: return c
    V = c['view']; size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0; drop = size < least * size.max(); drop[0] = False
    for k in (0, 9, 10, 15, 16):
        if k < len(joints) and joints[k][2] > 4:
            x, y = int(joints[k][0] * V.k + V.M[0, 2]), int(joints[k][1] * V.k + V.M[1, 2])
            if 0 <= x < V.w and 0 <= y < V.h: drop[lab[max(0, y - 6):y + 7, max(0, x - 6):x + 7]] = False
    out = drop[lab] & m
    if out.any(): c['mask'] = m & ~out; c['front'] = c['front'] | grow(out, 2) & ~c['mask']
    return c

def apart(c):
    """A box beside somebody: its outline often swallows the legs next to it. What lies straight below the body stays the body's, only what sticks out beside it is the box."""
    e, body = c['extra'], c['mask'] & ~c['extra']; ys, xs = np.where(e); H = np.ptp(np.where(c['mask'].any(1))[0]); y0 = ys.min(); hip = body[max(0, int(y0 - .08 * H)):y0 + 1].any(0)
    if not hip.any(): return c
    a, b = np.where(hip)[0][[0, -1]]; x0, x1 = xs.min(), xs.max(); left, right = a - x0, x1 - b
    if max(left, right) < .12 * (x1 - x0) or min(b, x1) - max(a, x0) < .3 * (x1 - x0): return c
    col = np.arange(e.shape[1])[None]; new = e & (col > b if right > left else col < a); return dict(c, extra=new, mask=tidy((c['mask'] | e) & ~new))

def nearby(c, room, say, i, leap=1.13):
    """The outline without pieces that lie far behind the thing (the capital of a column above a statue's head): the measured distance leaps between them, up to that of the bare room."""
    m = c['mask']; H, W = room['full'].shape[:2]; D = c['view'].get(cv2.resize(room['depth_things'], (W, H)).astype(np.float32), how=cv2.INTER_LINEAR); back = c['view'].get(cv2.resize(room['bare_depth'], (W, H)).astype(np.float32), how=cv2.INTER_LINEAR); back = np.where(back > 0, back, 1e9); u = max(3, int(.006 * max(m.shape))); hi, lo = cv2.dilate(D, ball(u)), cv2.erode(D, ball(u)); lab, n = ndi.label(m & (hi / np.maximum(lo, 1e-6) < leap)); size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0; main = int(size.argmax()); out = m.copy()
    if not n: return m
    part = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True); part = np.where(m, lab[tuple(part)], 0)      # every pixel to its nearest calm piece
    for k in range(1, n + 1):
        q = part == k
        if k == main or size[k] < 60: continue
        edge = grow(q, 5 * u) & (lab == main); own = grow(edge, 5 * u) & (lab == k)
        if edge.any() and np.median((D / back)[lab == k]) > .88 and np.median(D[own if own.any() else lab == k]) > 1.18 * np.median(D[edge]): out &= ~q
    if out.sum() > .995 * m.sum() or out.sum() < .6 * m.sum(): return m
    out = tidy(cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, ball(u)) > 0, 2) & m; lab, n = ndi.label(out); out = lab == np.bincount(lab.ravel(), minlength=2)[1:].argmax() + 1 if n > 1 else out; say(f'tárgy {i}: {1 - out.sum() / m.sum():.1%} messze mögötte van, levágva'); return out

def before(room, q, m, whole):
    """Is thing q in front of person m? Measured on both sides of their common border. What stands behind must not hide the space around a head, or the head may grow into it."""
    near = lambda a, b: a & grow(b, 12) & ~less(b, 1); a, b = near(m & ~q, q), near(q & ~m, m)
    if min(a.sum(), b.sum()) < 30: return False
    D = room['depth_people']; D = D if D.shape == m.shape else cv2.resize(D, m.shape[::-1]); r = float(np.median(D[less(q & ~m, 2) & b]) / np.median(D[less(m & ~q, 2) & a])) if (less(q & ~m, 2) & b).any() and (less(m & ~q, 2) & a).any() else 1.; return r < .96 or r < 1.03 and not whole

def veil(room, c, feet):
    """Scenery in front of somebody (the roof of a car, a gate post, a block of stone): clearly nearer than the body right beside it. The ground before the feet is nearer too, so the last part above them does not count."""
    m = c['mask']; H, W = room['full'].shape[:2]; D = c['view'].get(cv2.resize(room['depth_people'], (W, H)).astype(np.float32), how=cv2.INTER_LINEAR); ys, xs = np.where(m); T = np.ptp(ys); inner = less(m, 5); inner = inner if inner.sum() > .2 * m.sum() else m; y = np.arange(m.shape[0])[:, None]; x = np.arange(m.shape[1])[None]
    own = float(np.median(D[inner])); near = (D < .9 * own) & (D > 0) & c['known'] & ~grow(m, 2) & (y > ys.min() + .05 * T) & (y < ys.max() - (.12 * T if feet else 0)) & (x > xs.min() - .35 * T) & (x < xs.max() + .35 * T); near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, ball(max(2, int(.006 * T)))) > 0; lab, n = ndi.label(near); return np.isin(lab, np.unique(lab[near & grow(m, int(.03 * T) + 4)])) & near if n else near

def vehicle(finder, c):
    """Is this cut-out mostly a car, a bus or a truck?"""
    from figcut import seen; return any(n in ('car', 'truck', 'bus') and s > .6 and (q & c['mask']).sum() > .55 * max(1, min(c['mask'].sum(), q.sum())) and (q & c['mask']).sum() > .4 * c['mask'].sum() for n, s, q in seen(finder, c['img']))

def car_reach(depth, m, near, K, long=4.7, broad=1.8):
    """How many picture columns a car that the picture cuts off goes on beyond its left or right edge. The distances along its side tell which way it stands; from there its true length and width are known. None when that is not clear."""
    H, W = m.shape; left, right = bool(m[:, :4].any()), bool(m[:, -4:].any())
    if left == right: return None
    D = depth * near / float(np.median(depth[m])); ys = np.where(m.any(1))[0]; band = m & (np.arange(H)[:, None] > np.percentile(ys, 35)) & (np.arange(H)[:, None] < np.percentile(ys, 80)); cols = np.where(band.sum(0) > .08 * len(ys))[0]
    if len(cols) < 40: return None
    z = np.array([np.median(D[band[:, x], x]) for x in cols]); P = np.stack([(cols - K[0, 2]) / K[0, 0] * z, z], 1); w = np.ones(len(P))
    for _ in range(8): o = (P * w[:, None]).sum(0) / w.sum(); u = np.linalg.svd((P - o) * np.sqrt(w)[:, None], full_matrices=False)[2][0]; e = np.abs((P - o) @ np.array([-u[1], u[0]])); w = 1 / (1 + (e / .12) ** 2)
    u = u * np.sign(u[0] * (1 if right else -1) or 1); s = (P - o) @ u; good = e < .35
    if good.mean() < .6: return None
    a, b = np.percentile(s[good], [2, 98]); seen = b - a; start = o + a * u; v = np.array([-u[1], u[0]]); v = v * np.sign(v @ o)
    if car_reach.talk: print('seen', round(float(seen), 2), 'good', round(float(good.mean()), 2), 'turned', np.degrees(np.arctan2(u[1], u[0])).round(), 'near end', (o + b * u).round(2))
    if abs(u[1]) > .42 and abs(u[0]) > .1 and len(cols) > .8 * np.ptp(ys): return float(min(1.15 * np.ptp(ys), 99999. if seen < 2.1 else reach_(start, u, v, seen, long, broad, K, W, right)))      # seen at a slant from its back to its front wheel: what is missing is little more than its front, about as wide as the car is high
    if not 2.1 < seen < 6.: return None                       # less than that may be its front or its back
    return reach_(start, u, v, seen, long, broad, K, W, right)

def reach_(start, u, v, seen, long, broad, K, W, right):
    ends = [start + max(long, seen + .15) * u + k * v for k in (0., broad)] + [start + broad * v]; x = [q[0] / q[1] * K[0, 0] + K[0, 2] for q in ends if q[1] > .6]
    return 0. if len(x) < 2 else float(max(x) - W if right else -min(x))

car_reach.talk = False

def whole_car(pool, c, picture, m, near, measured, K, say, i, depth=None, sedan=False):
    """A car that the picture's edge cuts off is painted to its end, with its wheels on the ground; the canvas has room for its true length on the cut sides."""
    H, W = m.shape; ys, xs = np.where(m); metre = K[1, 1] / near; foot = foot_line(dict(D=near), measured, K, float(np.median(xs))); foot = foot if m[-4:].any() else ys.max(); tall = foot - ys.min(); room_ = float(np.clip(4.6 * metre - np.ptp(xs), .25 * np.ptp(xs), 1.6 * np.ptp(xs))); left, right = m[:, :4].any(), m[:, -4:].any(); share = room_ / max(1, left + right); far_ = max(near, 1.42 * K[1, 1] / max(1., np.ptp(ys))) if sedan and not (m[:4].any() or m[-4:].any()) else near; told = car_reach(depth, m, far_, K) if depth is not None else None      # a car seen from its roof to its wheels is 1.4 m high
    if told is not None: share = float(np.clip(told + .04 * tall, .1 * np.ptp(xs), 1.6 * np.ptp(xs))); say(f'tárgy {i}: autó, a kép szélén túl még {told:.0f} képpont (korábbi becslés {room_:.0f})')
    if not tall > 40: return None
    c = wider(c, picture, [xs.min() - (share if left else .06 * tall), ys.min() - .06 * tall, xs.max() + (share if right else .06 * tall), foot + .08 * tall], 1100); V = c['view']; c['front'] = ~c['known']
    with On(pool, 'flux', 3.6) as X: c = complete(X, c, c['front'], foot * V.k + V.M[1, 2] if m[-4:].any() else None, 'car_whole', wide=True)
    gain = c['full'].sum() / max(1, c['mask'].sum()); say(f'tárgy {i}: autó, a kép szélén túl kiegészítve ({gain:.1f}-szer akkora)'); return c

def riders(room):
    """Who sits in a car: {person: car}. They are seen through its windows and stay a part of it."""
    import flush, names; out = {}
    for j, q in flush.things(room, True):
        if names.share(room, j, names.CAR) < .5: continue
        for i, m in enumerate(room['people']):
            m = np.asarray(m) > 0; rim = grow(m, 6) & ~grow(m, 1)
            if m.any() and m.sum() < .15 * q.sum() and q[rim].mean() > .7: out[i] = j
    return out

def closed_car(pool, c, picture, film, others, inside, say, i):
    """A car as one closed body: what is seen through its windows belongs to it, what stood in front of it is painted, and the shape is made after a picture with whole windows."""
    V = c['view']; before_ = V.mask(others) if others.any() else np.zeros_like(c['mask'])
    if inside.any(): a = cv2.GaussianBlur(grow(V.mask(inside), 9).astype(np.float32), (0, 0), 2)[..., None]; c['img'] = (c['img'] * (1 - a) + V.get(film) * a).clip(0, 255).astype(np.uint8); c['mask'] = c['mask'] | V.mask(inside)
    c['mask'] = tidy(ndi.binary_fill_holes(cv2.morphologyEx(c['mask'].astype(np.uint8), cv2.MORPH_CLOSE, ball(max(3, V.w // 90))) > 0) & ~before_); ys, xs = np.where(c['mask']); hull = np.zeros_like(c['mask'], np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1); gap = (hull > 0) & grow(before_, 4) & ~c['mask']; c['front'] = gap | ~c['known']
    with On(pool, 'flux', 3.6) as X:
        if gap.sum() > .01 * c['mask'].sum(): c = complete(X, c, gap, None, 'car_hidden', wide=True); say(f'tárgy {i}: autó, a takart része kiegészítve ({c["painted"].sum() / c["full"].sum():.0%})')
        else: c = plain(c)
        return formed(X, c, say, i)

def formed(X, c, say, i):
    """The picture for the shape maker: the same car with whole, closed windows."""
    m = c['full']; h, w = m.shape; k = 1024 / max(h, w); size = (mult(w * k), mult(h * k)); b = on_white(c['pic'], m); new = cv2.resize(np.asarray(X('car_form', [Image.fromarray(b).resize(size, Image.LANCZOS)], size, seed=2)), (w, h), interpolation=cv2.INTER_AREA); body = tidy(cv2.GaussianBlur(new, (0, 0), 1.).min(-1) < 235); lab, n = ndi.label(body); body = lab == np.bincount(lab[m]).argmax() if n > 1 else body; like = (body & m).sum() / max(1, (body | m).sum()); say(f'tárgy {i}: autó, zárt ablakos kép a formájához, egyezés {like:.0%}'); return dict(c, form=on_white(new, body), form_mask=body) if like > .85 else c

SMALL = 430                            # rows of the film picture: whoever is smaller becomes a smooth doll without hems, collar or hat
def sharpened(X, c, say, behind=False):
    """A clear picture of somebody small and blurry, only for the shape maker; the colours stay those of the film."""
    m = c['full']; h, w = m.shape; k = 1024 / max(h, w); size = (mult(w * k), mult(h * k)); b = on_white(c['pic'], m); new = cv2.resize(np.asarray(X('person_form_back' if behind else 'person_form', [Image.fromarray(b.astype(np.uint8)).resize(size, Image.LANCZOS)], size, seed=2)), (w, h), interpolation=cv2.INTER_AREA); body = tidy(cv2.GaussianBlur(new, (0, 0), 1.).min(-1) < 238); lab, n = ndi.label(body); body = lab == np.bincount(lab[m]).argmax() if n > 1 and lab[m].any() else body; same = (body & m).sum() / max(1, (body | m).sum()); say(f"szereplő {c['i']}: kicsi a filmen, éles kép a formájához, egyezés {same:.0%}{'' if same > .88 else ', nem használom'}"); return dict(c, form=on_white(new, body), form_mask=body) if same > .88 else c

def cutouts(room, measured, pool, say, only=None, taken=None):
    """Stage 1: tight, sharp and whole pictures of everybody and everything."""
    import flush, bones, names; inside = riders(room); J = room['bones'] if 'bones' in room else bones.read(room.get('name', '')); K, film = room['K'], room['full']; P = {p['i']: p for p in measured['people']}; bodies = []
    feet_ = {i: None if P[i]['feet'] else foot_line(P[i], measured, K, (P[i]['box'][0] + P[i]['box'][2]) / 2) for i, m in enumerate(room['people']) if not (only is not None and i not in only or P[i]['side'] or m.sum() < 1200 or P[i]['H'] is None)}; found = {}
    if feet_:                                                # all outlines first, then all painting: moving the models to and fro took longer than the work
        with On(pool, 'finder', 2.) as F: found = {i: person(F, film, room['people'], i, foot=f, persons=room.get('persons')) for i, f in feet_.items() if not (f and P[i]['child']) and i not in inside}
    for i, m in enumerate(room['people']):
        p = P[i]
        if i in inside: say(f'szereplő {i}: a(z) {50 + inside[i]}. tárgyban ül, vele együtt készül'); continue
        if only is not None and i not in only: continue
        if p['side'] or m.sum() < 1200 or p['H'] is None: say(f'szereplő {i} kimarad: a kép széle levágja vagy túl kicsi'); continue
        foot = feet_[i]
        if foot and p['child']: say(f'szereplő {i} kimarad: gyerek, és nem látszik egészben'); continue
        c = found.pop(i)
        front = np.zeros_like(c['mask'])
        for j, q in enumerate(room['people']): front |= c['view'].mask(q) if j != i and P[j]['D'] < p['D'] + .3 else front
        was = c['mask']
        soft = max(3, round(4 * c['view'].k)); c['mask'] = pieces(theirs(c['img'], c['mask'], front) & ~grow(front & ~c['mask'], soft)) if front.any() else c['mask']      # blurred borders carry the colours of whoever stands in front
        front = front | was & ~c['mask']
        for _, q in flush.things(room, True): front |= c['view'].mask(q) if before(room, q, m, p['feet']) else front
        if c.get('extra') is not None and c['extra'].sum() > .03 * c['mask'].sum(): c = apart(c)
        V = c['view']; hides = veil(room, c, p['feet']); ys_ = np.where(c['mask'].any(1))[0]; touch = (grow(hides, int(.03 * np.ptp(ys_)) + 4) & grow(c['mask'], 7)).any(1)[ys_[0]:ys_[-1] + 1].mean(); y_, x_ = np.arange(V.h)[:, None], np.arange(V.w)[None]; xs_ = np.where(c['mask'].any(0))[0]
        if hides.any() and touch > .1: front = front | grow(hides, int(.03 * np.ptp(ys_)) + 4) & ~c['mask']; say(f'szereplő {i}: a sorai {touch:.0%}-án áll előtte valami a tájból')
        if foot: front = front | (y_ > ys_[-1] - 2) & (x_ > xs_[0] - .12 * np.ptp(ys_)) & (x_ < xs_[-1] + .12 * np.ptp(ys_))      # the film does not show the feet, so whatever it shows below the body stands before them
        elif touch > .35 and not p['child']: foot = (ys_[-1] - V.M[1, 2]) / V.k      # half of the body is behind a post: completed with the feet where they are
        c.update(kind='person', child=p['child'], foot=foot, front=grow(front, 3) & ~c['mask'] | ~c['known'], wanted=p['D'], H=p['H'])
        if foot:
            c = without_scraps(c, J[i] if i < len(J) else ())
            c['hands'] = i < len(J) and len(J[i]) > 10 and max(J[i][9][2], J[i][10][2]) > 4 and min(J[i][7][2], J[i][8][2]) > 4      # the hands are seen in the film, or one of them behind the body: none are added
            V = c['view']; ends = np.where(c['mask'].any(1))[0][-1]; top_ = np.where(c['mask'].any(1))[0][0]; sole = foot * V.k + V.M[1, 2]; rows = c['mask'].any(1) & (np.arange(V.h) < ends - .08 * V.h); beside = (c['front'] & grow(c['mask'], 7)).any(1)[rows].mean() > .4 or p['feet'] or ends - top_ < .46 * (sole - top_) and (c['front'] & c['known'] & grow(c['mask'], 7)).any(1)[rows].mean() > .15; under = c['front'] & (np.arange(V.h)[:, None] > ends - .1 * np.ptp(np.where(c['mask'].any(1))[0]))
            if beside and not p['feet'] and all_seen(c, J[i] if i < len(J) else ()): beside = False; c['hands'] = True; say(f'szereplő {i}: a törzse és a karjai végig látszanak, csak a kép széle vágja le')
            with On(pool, 'flux', 3.6) as X: c = complete(X, c, c['front'] if beside else under, sole, 'figure_hidden' if beside else 'figure_legs')
            say(f'szereplő {i}: hiányzó rész kiegészítve ({c["painted"].sum() / c["full"].sum():.0%})')
        else: c = plain(c)
        if not c['child'] and shadowy(c):
            with On(pool, 'flux', 3.6) as X: c = lit(X, c, say)
        if not c['child'] and c['painted'].sum() < .3 * c['full'].sum() and np.ptp(np.where(c['mask'].any(1))[0]) / c['view'].k < SMALL * film.shape[0] / 1080:
            with On(pool, 'flux', 3.6) as X: c = sharpened(X, c, say, ahead(room, i) < 0)
        bodies.append(c)
        if c.get('extra') is not None and c['extra'].sum() > .02 * c['mask'].sum():      # something that only leans against this person is a thing of its own
            e = c['extra']; V = c['view']; ys, xs = np.where(e); row = (ys.max() - V.M[1, 2]) / V.k; col = (np.median(xs) - V.M[0, 2]) / V.k; q = lv_ray(measured, K, col, row)
            t = dict(i=BESIDE + i, img=c['img'], view=V, mask=e, rough=e, known=c['known'], light=c['light'], kind='thing', child=False, foot=None, front=~c['known'] | grow(c['mask'], 2), cut=False, wanted=measured['height'] / max(q, 1e-3), H=None, lamps=[]); bodies.append(plain(t)); say(f'tárgy {BESIDE + i}: a(z) {i}. szereplő mellett álló tárgy külön véve')
    shades = []                                              # every lamp once: it belongs to the largest thing it stands on
    own_things = dict(flush.things(room))
    for j in [j for j, q in own_things.items() if taken is not None and (q & grow(taken, 4)).sum() > .5 * q.sum()]: own_things.pop(j); say(f'tárgy {50 + j}: állvány vagy kötél, külön készült')
    for j in sorted(own_things, key=lambda j: -int(own_things[j].sum())):
        m = own_things[j]
        if any((m & s_).sum() > .45 * m.sum() for s_ in shades): say(f'tárgy {50 + j}: ez egy másik tárgyon álló lámpa'); continue
        if only is not None and 50 + j not in only: continue
        laid = False
        if j in room.get('laid', ()):                        # a table under its cloth: found by its parts, wanted as a whole
            with On(pool, 'finder', 2.) as F: m_ = wholly(F, film, m)
            if m_ is not None: laid = [j, *room.get('joined', {}).get(j, ())]; say(f'tárgy {50 + j}: az egész tárgy a részei alapján, {m_.sum() / m.sum():.1f}-szer akkora'); m = own_things[j] = m_
        alone_ = room.get('whole_of', {}).get(j); picture = room['furnished'] if alone_ is None else alone_; cut = bool(m[-4:].any()); auto = car_like(room, j)      # a tent has a picture of its own, without the people and things in front of it
        if m.mean() > .08 and not cut and not auto and alone_ is None:
            with On(pool, 'flux', 3.6) as X: picture = clean(X, room, m)
        lab, _ = ndi.label(changed(room) | m); own = np.isin(lab, np.unique(lab[m])) & (lab > 0); yy, xx = np.where(m); near = np.zeros_like(m); q = int(.35 * max(np.ptp(yy), np.ptp(xx))); near[max(0, yy.min() - q):yy.max() + 1, xx.min():xx.max() + 1] = True
        with On(pool, 'finder', 2.) as F: c = thing(F, picture, m, around=own & near if alone_ is None else m); c = again(F, c) if picture is not room['furnished'] and alone_ is None else c
        c['mask'] = c['rough'] if laid else c['mask'] if alone_ is not None else nearby(c, room, say, 50 + j)
        if laid: c['parts'] = [c['view'].mask(np.asarray(room.get('things_found', room['things'])[k]) > 0) for k in laid]
        with On(pool, 'finder', 2.) as F: round_ = lamps(F, room, m, c, np.any([c['view'].mask(q) for k, q in own_things.items() if k != j] + [np.zeros_like(c['mask'])], 0) if laid else None)
        back = lambda s_: cv2.warpAffine(s_.astype(np.uint8), np.float32(c['view'].M)[:2], film.shape[1::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0; full_ = max(1, int(c['mask'].sum()))
        round_ = [l for l in round_ if (l['shade'] & c['mask']).sum() < .3 * full_ and l['shade'].sum() < .7 * full_ and not any((back(l['shade']) & s_).sum() > .3 * s_.sum() for s_ in shades)]; shades += [grow(back(l['shade']), 3) for l in round_]      # what is round itself (a bin, a vase) carries no lamp
        if round_:                                           # lamps become bodies of their own; what stays is the furniture alone
            c['mask'] = tidy(c['mask'] & ~grow(np.any([l['shade'] for l in round_], 0), 6)); say(f'tárgy {50 + j}: {len(round_)} lámpa külön véve')
        c.update(i=50 + j, kind='thing', child=False, foot=None, front=~c['known'], cut=cut, wanted=measure.far_of(room, measured, m), H=None, lamps=round_)
        car = None
        if cut or m[:, :4].any() or m[:, -4:].any():
            with On(pool, 'finder', 2.) as F: car = vehicle(F, c)
            car = whole_car(pool, c, picture, m, c['wanted'], measured, K, say, 50 + j, room['depth_things'], names.share(room, j, {'car'}) > .7) if car else None
            if car is not None:
                with On(pool, 'flux', 3.6) as X: car = formed(X, car, say, 50 + j)
        elif auto: near_ = [np.asarray(q) > 0 for k, q in own_things.items() if k != j and measure.far_of(room, measured, q) < .97 * c['wanted']] + [np.asarray(q) > 0 for k, q in enumerate(room['people']) if inside.get(k) != j and P[k]['D'] < c['wanted']]; none = np.zeros(m.shape, bool); car = closed_car(pool, c, picture, film, np.any(near_ + [none], 0), np.any([np.asarray(room['people'][k]) > 0 for k, v in inside.items() if v == j] + [none], 0), say, 50 + j)
        if car is not None: c = dict(car, cut=False)
        elif cut:                                            # goes on below the picture: painted down to the floor
            V = c['view']; near = float(np.percentile(room['depth_things'][m], 8) / np.median(room['depth_things'][m])) * c['wanted']; ys, xs = np.where(m); foot = foot_line(dict(D=near), measured, K, float(np.median(xs))); tall = foot - ys.min(); lamp_view = {k: c[k] for k in ('img', 'view', 'known')}; c = wider(c, picture, [xs.min() - .06 * tall, ys.min() - .06 * tall, xs.max() + .06 * tall, foot + .06 * tall], 1100); c.update(lamp_view=lamp_view, front=~c['known']); V = c['view']
            c = extend_down(c, foot * V.k + V.M[1, 2])
            say(f'tárgy {50 + j}: lefelé a padlóig kiegészítve')
        else: c = plain(c)
        if c['mask'].sum() < 400: say(f'tárgy {50 + j}: nem maradt belőle semmi, kimarad'); continue
        bodies.append(c)
    bodies.sort(key=lambda c: c['i']); say(f'{len(bodies)} kivágás kész'); return bodies

def c_depth(c, room): return room['depth_things'] if 50 <= c['i'] < BESIDE else room['depth_people']

def matches(c, v, f, room, measured):
    """A quick look at how well a shape can cover its film outline."""
    from figfit import solve; th = c['kind'] == 'thing'; valid = c['known'] & ~(c['front'] & ~c['full']); return float(solve(v, f, c['full'], c['view'].lens(room['K']), measured['level'], c['wanted'], None, turn=60 if th else 45, stretch=.22 if th else .1, tilt=2 if th else 10, rounds=8, many=144, valid=valid, fine=False, roam=.5 if th else None)[2])

def lifted(pic, full, want=118.):
    """The same picture with its dark parts lit: the shape maker sees no folds, arms or edges in black cloth. Only for the shape, never for the colours."""
    p = np.asarray(pic).astype(np.float32); l = p.max(-1); v = float(np.median(l[full])) if full.any() else want; g = float(np.clip(np.log(want / 255) / np.log(np.clip(v, 4, 250) / 255), .42, 1.)); n = 255 * (np.maximum(l, 1.) / 255) ** g; out = p * (n / np.maximum(l, 1.))[..., None]; return np.where(full[..., None], out, p).clip(0, 255).astype(np.uint8)

def alone(do, c, say):
    """One body that cannot be made is left out; it must not cost the whole scene. Only a full card is everybody's trouble."""
    try: return do(c)
    except Exception as e:
        if 'out of memory' in str(e).lower() or isinstance(e, MemoryError): raise
        import traceback; f = traceback.extract_tb(e.__traceback__)[-1]; say(f"{'szereplő' if c['kind'] == 'person' else 'tárgy'} {c['i']}: nem készült el, kimarad ({type(e).__name__}: {e}, {Path(f.filename).name}:{f.lineno})"); return None

def extra(do, other, what, say):
    """A step that adds something nice (rope posts, barrels, heaps): when it fails the scene is made without it."""
    try: return do()
    except Exception as e:
        if 'out of memory' in str(e).lower() or isinstance(e, MemoryError): raise
        import traceback; f = traceback.extract_tb(e.__traceback__)[-1]; say(f"{what}: nem sikerült, kimarad ({type(e).__name__}: {e}, {Path(f.filename).name}:{f.lineno})"); return other

def shapes(bodies, room, measured, pool, say, seeds=(1, 2), people=(1, 2)):
    """Stage 2: closed bodies, a few tries each, and the measured relief that judges them."""
    from pose import outward; from shape import square; H, W = room['full'].shape[:2]
    def one(c):
        th = c['kind'] == 'thing'
        if c.get('parts'): c['tries'] = []; say(f"3D test {c['i']}: asztal, mérés után"); return True
        if th and c['i'] >= BESIDE and crate(c, room, measured) is not None: c['tries'] = []; say(f"3D test {c['i']}: álló doboz"); return True
        if th and 'form' not in c and figblock.boxy(c, room, measured, c_depth(c, room))[0] >= .45: c['tries'] = []; say(f"3D test {c['i']}: egyenes falú bútor, tömbökből lesz"); return True
        big = th and c['mask'].sum() / c['view'].k ** 2 > .09 * H * W; small = th and c['mask'].sum() / c['view'].k ** 2 < .012 * H * W; c['tries'] = []; looks = [c['form']] if 'form' in c else [c['pic'], on_white(c['film'], c['full'])] if th and not small else [c['pic']]      # what is small in the film gets one quick try
        good = []
        with On(pool, 'shaper', 4.) as S:
            for look in looks:
                for seed in ((seeds if big else seeds[:1]) if th else people):
                    if good and good[-1] >= (.86 if not th else .87): continue      # a further try costs more than it can still better
                    v, f = S(square(look, c.get('form_mask', c['full']))[0], steps=20 if small else max(30, pool.card.steps), depth=9 if big else 8, seed=seed, faces=90000 if big else 30000 if small else 60000, thrift=3); v, f, n = whole(v, outward(v, f)); v = upright(v, f) if th else v; v, f = on_post(v, f, c) if c.get('post') else (v, f); c['tries'].append((v, f, n, solid(v, f)))
                    good.append(max([*good, matches(c, v, f, room, measured) if c['tries'][-1][3] > (.12 if th else .3) else 0.]))
        say(f"3D test {c['i']}: {len(c['tries'])} változat, tömörség " + ', '.join(f'{t[3]:.2f}' for t in c['tries']) + (f', egyezés {good[-1]:.0%}' if good else ''))
        return True
    return [c for c in bodies if alone(one, c, say)]

POOR = .7                              # a thing that covers its film picture less than this is left out
def crate(c, room, measured):
    """An upright box from an outline that is almost a rectangle: it stands on the floor where its lowest edge is seen and shows its front to the camera. Same result as figblock.fitted, or None."""
    e = c['mask']; ys, xs = np.where(e); x0, x1 = np.percentile(xs, [1, 99]); y0, y1 = np.percentile(ys, [1, 99.5])
    if e.sum() < .82 * (x1 - x0) * (y1 - y0): return None
    lv, h, K = measured['level'], measured['height'], c['view'].lens(room['K']); ray = lambda x, y: lv @ np.array([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], 1.]); r = ray((x0 + x1) / 2, y1); flat = np.hypot(r[0], r[2])
    if r[1] / flat < .008: return None
    near = h / (r[1] / flat); near = float(np.clip(near, .85 * c['wanted'], 1.1 * c['wanted'])); a, b = ray(x0, y1), ray(x1, y1); az = np.arctan2(r[0], r[2]); wide = near * abs(np.arctan2(a[0], a[2]) - np.arctan2(b[0], b[2])); t = ray((x0 + x1) / 2, y0); tall = h - near * t[1] / np.hypot(t[0], t[2])
    if not (.08 < wide < 2.5 and .15 < tall < 2.2): return None
    deep = float(np.clip(wide, .3, .6)); m = np.array([np.sin(az), np.cos(az)]) * (near + deep / 2); B = np.array([[m[0], m[1], -az, wide, deep, tall]]); v, f = figblock.mesh(B, h); return v, f, dict(boxy=1., pieces=1, outline=1., distance_ok=1.), B

def fits(cuts, room, measured, pool, say):
    P = {p['i']: p for p in measured['people']}
    with On(pool, 'da3', 1.5) as D:
        for c in cuts:
            if c['tries']: c['relief'] = relief_of(D, c, room['K'])
            if c['kind'] == 'person': c.update(wanted=P[c['i']]['D'], H=P[c['i']]['H'])
            elif c['i'] < BESIDE: c['wanted'] = measure.far_of(room, measured, np.asarray(room['things'][c['i'] - 50]) > 0)
            else: c['wanted'] = P[c['i'] - BESIDE]['D']
    return [b for b in (alone(lambda c: fit(c, room, measured, pool, say), c, say) for c in cuts) if b]

def whole_view(c, most=640):
    """The cut-out on white, as large as the painter needs it for the other sides."""
    ys, xs = np.where(c['full']); q = 12; y0, x0 = max(0, ys.min() - q), max(0, xs.min() - q); p = on_white(c['film'], c['full'])[y0:ys.max() + q, x0:xs.max() + q]; k = most / max(p.shape[:2]); return cv2.resize(p, (mult(p.shape[1] * k), mult(p.shape[0] * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)

def car_like(room, i): import names; return 0 <= i < BESIDE - 50 and names.share(room, i, names.CAR) > .5

def car_looks(b, pool, to, say):
    import cars; f, vote = cars.ahead(b['V'], to, b['like'], pool.beside('ages')); say(f"tárgy {b['i']}: autó, eleje a kamerához képest {np.degrees(np.arccos(np.clip(f @ np.array([to[0], to[2]]) / np.hypot(to[0], to[2]), -1, 1))):.0f}° ({vote:+.1f})"); return cars.around(f, to)

def on_wheels(V, height, most=.2):
    """A car stands on all four wheels: the plane under them becomes level (V: x right, y down, z away)."""
    m = V.mean(0); q = V[:, [0, 2]] - m[[0, 2]]; e, U = np.linalg.eigh(q.T @ q); q = q @ U; low = []
    for a in (-1, 1):
        for b in (-1, 1):
            k = np.where((q[:, 0] * a > 0) & (q[:, 1] * b > .25 * np.abs(q[:, 1]).max()))[0]
            if len(k) < 20: return V
            k = k[np.argsort(-V[k, 1])[:max(8, len(k) // 150)]]; low.append(np.median(V[k], 0))
    low = np.array(low); A = np.c_[low[:, 0] - m[0], low[:, 2] - m[2], np.ones(4)]; a, b, c = np.linalg.lstsq(A, low[:, 1], rcond=None)[0]
    if np.hypot(a, b) > most: return V
    V = V.copy(); V[:, 1] += height - (a * (V[:, 0] - m[0]) + b * (V[:, 2] - m[2]) + c); return V

def broad(V):
    """Width of a car between its flanks (V: y down)."""
    y = (V[:, 1].max() - V[:, 1]) / np.ptp(V[:, 1]); return float(min(cv2.minAreaRect(V[(y > .12) & (y < .42)][:, [0, 2]].astype(np.float32))[1]))

def parked(V, height, least=1.35, most=2.5, tall=2.2):
    """A car slides along the lines of sight until its wheels meet the ground; if that makes it a toy or a lorry its true width counts. A car a little too wide only says that the whole place was measured a little too large."""
    V = on_wheels(V * (height / max(V[:, 1].max(), 1e-3)), height); w = broad(V); k = float(np.clip(w, least, most)) / max(w, 1e-3); V = V * k; V[:, 1] = height - (height - V[:, 1] + V[:, 1].max() - height) * min(1., tall / np.ptp(V[:, 1])); return V      # tall: with luggage on its roof

def tucked(V, far):
    """Arms or legs that the shape maker stretched towards or away from the camera, where the film cannot show it, are drawn in along the line of sight: from the film's place nothing changes."""
    H = np.ptp(V[:, 1]); r = np.linalg.norm(V[:, [0, 2]], axis=1); mid = np.median(r); most = (.24 if far > 8 else .31) * H; d = r - mid; over = float(np.percentile(np.abs(d), 99.7))
    if H < 1.2 or over <= most: return V, 0.
    start = .55 * most; e = np.abs(d); new = np.where(e > start, start + (e - start) * (most - start) / (over - start), e); return V * ((mid + np.sign(d) * new) / r)[:, None], over / H

def fit(c, room, measured, pool, say):
    """Stage 3: the best try gets its place, its outline, its size and its film colours."""
    from figfit import solve, bend, inside, silhouette, agree; from pose import project; from skin import dress
    lv, height = measured['level'], measured['height']; Kc = c['view'].lens(room['K']); th = c['kind'] == 'thing'; valid = c['known'] & ~(c['front'] & ~c['full']); shown = c['known'] & ~c['front']; best = None
    if c.get('parts'):
        with On(pool, None, 1.):
            if (b := table.body(c, c['parts'], room, measured, Kc, shown, say)) is not None: return b
    if th and c['i'] >= BESIDE and (fb := crate(c, room, measured)) is not None:
        with On(pool, None, 1.): return blocks(c, fb, room, measured, Kc, valid, shown, say)
    if th:                                                   # boxy furniture becomes upright blocks instead
        with On(pool, None, 1.):
            fb = figblock.fitted(c, room, measured, c_depth(c, room), places(measured), say=say) if not c['tries'] else None
            if fb is not None: return blocks(c, fb, room, measured, Kc, valid, shown, say)
    if not th: c['tries'] = [t for t in c['tries'] if np.ptp(np.asarray(t[0])[:, 1]) > .55 * max(np.ptp(np.asarray(t[0])[:, 0]), np.ptp(np.asarray(t[0])[:, 2]))]      # a flat shred instead of somebody who is hardly seen
    if not c['tries']: say(f"{'tárgy' if th else 'szereplő'} {c['i']}: nincs hozzá megbízható alak, kimarad"); return None
    with On(pool, None, 1.5):
        for v, f, n, full_ in c['tries']:
            if th and full_ < .5 and c.get('cut') and not c.get('post'): v, f = closed(v, f); full_ = solid(v, f)      # furniture is a closed block
            how = dict(turn=60 if th else 45, stretch=.22 if th else .1, tilt=2 if th else 10, normal=c['relief'], valid=valid, roam=.5 if th else None); X, pj, ok, pose = solve(v, f, c['full'], Kc, lv, c['wanted'], None, fine=False, **how); score = ok + (.25 * min(1, full_ / .55) if th else 0)
            if best is None or score > best[5]: best = (v, f, ok, pose, n, score)
        v, f, ok, pose, n, _ = best; import torch; X, pj, ok, pose = solve(v, f, c['full'], Kc, lv, c['wanted'], None, rounds=9, many=64, seed=1, res=208, near=torch.as_tensor(pose, device='cuda'), **how)      # only the best try is placed finely
        if th:                                               # no pinholes to look through, and a monument on a straight base
            import mend; Q = X @ lv.T; full_ = solid(X, f); tall_ = np.ptp(Q[:, 1]) > 2.2 and not car_like(room, c['i'] - 50); Q, f, base = mend.pedestal(Q, f) if tall_ else (Q, f, 0.); Q, f = mend.slab(Q, f) if not base and full_ < .75 and tall_ else (Q, f); base and say(f"tárgy {c['i']}: szögletes talapzat, {base:.2f} m magas"); up = np.array([1, -1, -1.]); Q, f = mend.lining(Q * up, np.asarray(f, np.int64)); X = (Q.astype(np.float64) * up) @ lv
        Y, before, after, moved = bend(X, f, Kc, c['full'], valid, rigid=th, extra=inside(Kc, c['full'], c['relief'])); Y, after, moved = (Y, after, moved) if np.isfinite(Y).all() else (X, before, 0.); Pj = project(Y, Kc); seen = agree(silhouette(Pj, f, c['mask'].shape), c['mask'], shown); edge = None if not c.get('cut') else float((lv @ np.array([0, (room['full'].shape[0] - 1 - room['K'][1, 2]) / room['K'][1, 1], 1.]))[1] / np.hypot(*(lv @ np.array([0, (room['full'].shape[0] - 1 - room['K'][1, 2]) / room['K'][1, 1], 1.]))[[0, 2]])); V, drop = stand(Y, lv, height, c['H'], tol=0., far=c['wanted'] if edge is not None else None, edge=edge, f=room['K'][1, 1])
        if not th and not c['child']: V = soles(V, f, height)
        if not th:
            V, deep = tucked(V, c['wanted'])
            if deep: say(f"szereplő {c['i']}: a látósugár mentén kinyújtott végtag ({deep:.0%}) visszahúzva")
        elif car_like(room, c['i'] - 50): import names; V = parked(Y @ lv.T, height, **({} if names.share(room, c['i'] - 50, {'car'}) > .3 else dict(least=1.7, most=2.6, tall=3.6))); say(f"tárgy {c['i']}: négy keréken, {broad(V):.2f} m széles")
        if th: tall_ = np.ptp(V[:, 1]); V[:, 1] = np.where(V[:, 1] > height - .012 * tall_, height, V[:, 1])      # a flat base
        Pf = project(V @ lv, Kc); slip = float(np.percentile(np.linalg.norm(Pf[:, :2] - Pj[:, :2], axis=1), 95) / c['view'].k); last = agree(silhouette(Pf, f, c['mask'].shape), c['mask'], shown); V = (V * [1, -1, -1]).astype(np.float32); film, _, uv, col, own, _ = dress(c['film'], c['full'], Y * [1, -1, -1], f, (np.c_[Pj[:, :2], Pj[:, 2] * Kc[1, 1] / np.median(Pj[:, 2])], after), even=th and c['i'] - 50 in room.get('whole_of', {}))
        if th and car_like(room, c['i'] - 50):               # only what was really filmed stays as it is: the added half of the picture does not know how near the camera stands
            q = cv2.GaussianBlur(cv2.dilate(c['painted'].astype(np.float32), np.ones((9, 9))), (0, 0), 3.); own = np.maximum(own, q[Pj[:, 1].round().astype(int).clip(0, q.shape[0] - 1), Pj[:, 0].round().astype(int).clip(0, q.shape[1] - 1)]).astype(np.float32)
    D = float(np.hypot(*np.median(V, 0)[[0, 2]])); r = dict(height=float(np.ptp(V[:, 1])), distance=D, wanted=float(c['wanted']), floor_gap=float(V[:, 1].min() + height), iou=last, iou_bent=seen, iou_pose=before, iou_whole=after, slip_film_px=slip, moved=moved, grown=drop, turn=float(np.degrees(pose[0])), loose=n - 1, painted=float(c['painted'].sum() / c['full'].sum()), faces=len(f), child=bool(c['child']))
    if not np.isfinite(V).all(): say(f"{'tárgy' if th else 'szereplő'} {c['i']}: hibás alak, kimarad"); return None
    if th and last < POOR:                                   # a wrong thing in the room is worse than none
        with On(pool, None, 1.): fb = figblock.fitted(c, room, measured, c_depth(c, room), places(measured), say=say); b = blocks(c, fb, room, measured, Kc, valid, shown, say) if fb is not None else None
        if b and b['report']['iou'] >= POOR: return b
        say(f"tárgy {c['i']}: nem illik a filmhez ({last:.0%}), kimarad"); return None
    say(f"{'szereplő' if not th else 'tárgy'} {c['i']}: magasság {r['height']:.2f} m, távolság {D:.1f} m, egyezés {before:.1%} -> {seen:.1%}, padlón állva {last:.1%} ({slip:.1f} képpont), elmozdulás {moved:.1%}, elfordulás {r['turn']:.0f}°"); return dict(kind=c['kind'], i=c['i'], like=whole_view(c) if 50 <= c['i'] < BESIDE and car_like(room, c['i'] - 50) else None, V=V, tri=f.astype(np.int32), film=film, uv=uv.astype(np.float32), col=col, own=own, sides=([], [], np.zeros((len(V), 0), np.uint8)), report=r)

pool_of = [None]
def order(bodies, cuts, room, measured, say, gap=.06, fixed=()):
    """Whoever the film shows in front must also be in front in space, with room between. A thing that hides part of a person gets shallower along its own lines of sight, so its film picture stays exactly, and reaches the floor again."""
    from draw import draw; K, lv, height = room['K'], measured['level'], measured['height']; H, W = room['full'].shape[:2]; c_of = {c['i']: c for c in cuts}
    def cam(b): return (b['V'] * [1, -1, -1]) @ lv
    def depth(X, tri, back=False):
        P = np.stack([X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2], X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2], -X[:, 2] if back else X[:, 2]], 1).astype(np.float32); z = draw(P, tri, (H, W))[0].cpu().numpy(); return -z if back else z
    import flush; masks = {i: q for i, q in enumerate(room['people'])} | {50 + j: q for j, q in flush.things(room, True)}
    with On(pool_of[0], None, 1.):
        for t in bodies:                                       # a dog or a suitcase in front of a car must not stand in its bumper
            for car in bodies:
                if t is car or t['kind'] != 'thing' or car['kind'] != 'thing' or not 50 <= t['i'] < BESIDE or not car_like(room, car['i'] - 50) or car_like(room, t['i'] - 50) or masks[t['i']].sum() > .5 * masks[car['i']].sum(): continue
                X = cam(t); z, back = depth(cam(car), car['tri']), depth(X, t['tri'], True); both = np.isfinite(z) & np.isfinite(back) & masks[t['i']]
                if both.sum() < .1 * masks[t['i']].sum(): continue
                k = max(.7, float(np.percentile((z[both] - gap) / back[both], 3)))
                if k < .999: V = (X * k) @ lv.T; V[:, 1] += height - V[:, 1].max(); t['V'] = (V * [1, -1, -1]).astype(np.float32); t['report'].update(distance=float(np.hypot(*np.median(t['V'], 0)[[0, 2]])), height=float(np.ptp(t['V'][:, 1])), floor_gap=float(t['V'][:, 1].min() + height)); say(f"tárgy {t['i']}: {1 - k:.0%}-kal közelebb, a(z) {car['i']}. autó elé")
        for t in bodies:
            if t['kind'] != 'thing' or t['report'].get('box') or t['i'] >= BESIDE: continue      # blocks already leave room for people
            X = cam(t); X0 = X.copy(); people = [cam(p) for p in bodies if p['kind'] == 'person']; zs = [depth(Y, p['tri']) for Y, p in zip(people, [p for p in bodies if p['kind'] == 'person'])]
            car = car_like(room, t['i'] - 50); seen_ = [masks[p['i']] for p in bodies if p['kind'] == 'person']      # beside a car people stand, they are not behind it: only what it really hides counts
            def worst(X):
                near, far = depth(X, t['tri']), depth(X, t['tri'], True); out = []
                for zp, mp in zip(zs, seen_):
                    both = np.isfinite(near) & np.isfinite(zp) & (near < zp); both &= ~mp if car else True
                    if both.sum() > (max(30, .05 * np.isfinite(zp).sum()) if car else 30): out.append((near[both], far[both], zp[both]))
                return out
            mt = masks[t['i']]; push = 1.
            for s in fixed:                                  # posts that the film shows in front of it
                if not 200 <= s['i'] < 240: continue
                ne, zs_ = depth(X, t['tri']), depth(cam(s), s['tri'], True); both = np.isfinite(ne) & np.isfinite(zs_)
                if both.sum() > 40: push = max(push, min(1.25, float(np.percentile((zs_[both] + gap) / ne[both], 90))))
            # Somebody whom the film shows in front of the thing must also stand in front of it: the thing goes back along the lines of sight.
            for p, zp in zip([p for p in bodies if p['kind'] == 'person'], zs):
                ne = depth(X, t['tri']); both = np.isfinite(ne) & np.isfinite(zp) & masks[p['i']]
                if both.sum() > 60 and (ne[both] < zp[both] + gap).mean() > .02 and not c_of[p['i']]['foot']: push = max(push, float(np.percentile((zp[both] + gap + .15) / ne[both], 98)) if t['i'] - 50 not in room.get('whole_of', {}) else min(1.2, float(np.percentile((zp[both] + gap) / ne[both], 85))))      # somebody may sit in the opening of a tent
            if push > 1.001:
                push = min(push, 1.6); V = (X * push) @ lv.T; V[:, 1] = np.minimum(V[:, 1], height); t['V'] = (V * [1, -1, -1]).astype(np.float32); t['report'].update(distance=float(np.hypot(*np.median(t['V'], 0)[[0, 2]])), height=float(np.ptp(t['V'][:, 1])), floor_gap=float(t['V'][:, 1].min() + height), pushed=push); say(f"tárgy {t['i']}: {push - 1:.0%}-kal hátrébb, mert a filmen valaki előtte áll"); continue
            pairs = worst(X); k = min([float(np.percentile((zp - gap) / fa, 1)) for ne, fa, zp in pairs] or [1.])
            if k < .999: X = X * max(k, .72)                 # first nearer as a whole (it gets smaller, its picture stays) ...
            pairs = worst(X); s = 1.
            for ne, fa, zp in pairs: t0 = float(np.percentile(ne, 2)); s = min(s, float(np.percentile((zp - gap - t0) / np.maximum(fa - t0, 1e-3), 1)))
            if s < .999:                                     # ... then shallower along its lines of sight
                s = max(s, .3); t0 = min(float(np.percentile(ne, 2)) for ne, fa, zp in pairs); z = X[:, 2]; X = X * (np.where(z > t0, t0 + (z - t0) * s, z) / np.maximum(z, 1e-6))[:, None]
            if k < .999 or s < .999:
                c = c_of[t['i']]; e = lv @ np.array([0, (H - 1 - K[1, 2]) / K[1, 1], 1.]); V = X @ lv.T; V = down(V, height, float(e[1] / np.hypot(e[0], e[2]))) if c.get('cut') else settle(V, height); t['V'] = (V * [1, -1, -1]).astype(np.float32); t['report'].update(distance=float(np.hypot(*np.median(t['V'], 0)[[0, 2]])), height=float(np.ptp(t['V'][:, 1])), floor_gap=float(t['V'][:, 1].min() + height), nearer=1 - max(k, .72) if k < .999 else 0., shallower=1 - s); say(f"tárgy {t['i']}: {1 - min(1, max(k, .72)):.0%}-kal közelebb és {1 - s:.0%}-kal sekélyebb, hogy a mögötte állóknak legyen helyük")
    return bodies

def places(measured):
    """Where everybody stands: x and z on the floor."""
    out = []
    for p in measured['people']:
        if p['H'] is not None: q = measured['level'] @ p['head']; out.append(q[[0, 2]] / np.hypot(q[0], q[2]) * p['D'])
    return out

def unseen(b, room, measured):
    """1 where the film cannot show a point of this body (its back, or behind its own arm), 0 where it does, however flat the angle."""
    from draw import draw; from scipy.sparse import coo_matrix, diags; K, V, f = room['K'], b['V'], b['tri']; X = (V * [1, -1, -1]) @ measured['level']; z = X[:, 2]; p = np.stack([X[:, 0] / z * K[0, 0], X[:, 1] / z * K[1, 1]], 1); lo = p.min(0); k = 700 / max(np.ptp(p, 0)); P = np.c_[(p - lo) * k + 4, z].astype(np.float32); size = tuple((np.ptp(p, 0)[::-1] * k).astype(int) + 9)
    d = draw(P, f, size)[0].cpu().numpy(); d = ndi.maximum_filter(np.where(np.isfinite(d), d, -1e9), 3); i = P[:, :2].round().astype(int); hid = (z > d[i[:, 1].clip(0, size[0] - 1), i[:, 0].clip(0, size[1] - 1)] + .02 * np.ptp(V[:, 1]) + .005).astype(np.float32)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(V),) * 2).tocsr(); A = A + A.T; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(2): hid = .5 * hid + .5 * (A @ hid)
    return hid.astype(np.float32)

def soften(own, f, steps):
    """The film fades out before the place where it ends, evenly over the surface; it is never shown where it was not before."""
    from scipy.sparse import coo_matrix, diags; e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(own),) * 2).tocsr(); A = A + A.T; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; s = own.astype(np.float32)
    for _ in range(steps): s = .4 * s + .6 * (A @ s)
    return np.maximum(own, np.clip(1.6 * s, 0, 1)).astype(np.float32)

def film_on_blocks(img, mask, real, V, X, W, f, P, B, lv):
    """Film colours for upright blocks: which points the film shows, seen through the real lens, and for all others the material of the same block at the same height. Returns crop, uv, colour and how much the colour replaces the film."""
    from skin import raster, normals, spread; from scipy.spatial import cKDTree; h, w = mask.shape
    n = normals(W, f); view = -X / np.linalg.norm(X, axis=1, keepdims=True); n_cam = (n * [1, -1, -1]) @ lv; facing = (n_cam * view).sum(1)
    z = raster(P.astype(np.float32), f, (h, w))[0]; q = P[:, :2].round().astype(int); away = (q < 0).any(1) | (q[:, 0] >= w) | (q[:, 1] >= h); q = q.clip(0, [w - 1, h - 1]); near = ndi.maximum_filter(np.where(np.isfinite(z), z, -1e9), 5)[q[:, 1], q[:, 0]]; free = P[:, 2] < near + .04
    inner = ndi.distance_transform_edt(np.pad(real, 1))[1:-1, 1:-1][q[:, 1], q[:, 0]]; tall = float(np.ptp(P[:, 1])); good = np.clip((facing - .1) / .12, 0, 1) * free * ~away * np.clip(inner / max(2., .008 * tall), 0, 1); own = (1 - good).astype(np.float32); hid = 1 - free * ~away * (facing > 0) * np.clip(inner, 0, 1)
    F = spread(img, mask & real, 2); blur = cv2.GaussianBlur(F, (0, 0), max(1., .006 * tall)).astype(np.float32)[q[:, 1], q[:, 0]]; seed = good > .6; col = blur.copy(); own = (1 - good * np.clip((facing - .3) / .15, 0, 1)).astype(np.float32); square = seed & (facing > .6)
    own = soften(own, f, 5)
    which = np.argmin([np.maximum(np.maximum(np.abs((V[:, 0] - b[0]) * np.cos(b[2]) + (V[:, 2] - b[1]) * np.sin(b[2])) - b[3] / 2, np.abs(-(V[:, 0] - b[0]) * np.sin(b[2]) + (V[:, 2] - b[1]) * np.cos(b[2])) - b[4] / 2), V[:, 1].max() - b[5] - V[:, 1]) for b in B], 0)
    lum = blur.mean(1); lamp = lum > 2.2 * np.median(lum[seed]) + 12 if seed.any() else np.zeros(len(V), bool)
    turn = [b[2] for b in B]; side = np.array([np.argmax([m_[0] * np.cos(turn[k]) + m_[2] * np.sin(-turn[k]), -m_[0] * np.cos(turn[k]) - m_[2] * np.sin(-turn[k]), m_[0] * np.sin(turn[k]) + m_[2] * np.cos(turn[k]), -m_[0] * np.sin(turn[k]) - m_[2] * np.cos(turn[k]), m_[1] * 1.2]) for m_, k in zip(n, which)])
    own_ = square & ~lamp & (n[:, 1] < .5); own_ = own_ if own_.sum() > 60 else seed & ~lamp; plain = np.median(blur[own_], 0) if own_.any() else np.full(3, 60.)      # what the best seen face is made of
    for k in range(len(B)):
        lid = seed & (side == 4) & ~lamp; lid = np.median(blur[lid & (which == k)] if (lid & (which == k)).sum() > 30 else blur[lid], 0) if lid.sum() > 30 else plain * 1.08
        for j in range(5):
            face = (which == k) & (side == j); todo, have = face & ~seed, face & seed
            if not todo.any(): continue
            if have.sum() < .08 * face.sum(): col[todo] = lid if j == 4 else plain * (.94, .94, .98, .98)[j]; continue       # never filmed: the plain material of this block
            feel = np.c_[4 * V[:, 0], V[:, 1], 4 * V[:, 2]]; d, i = cKDTree(feel[have]).query(feel[todo], k=min(24, int(have.sum()))); g = 1 / (d + .05) ** 2; col[todo] = (blur[have][i] * g[..., None]).sum(1) / g.sum(1, keepdims=True)      # partly filmed: its pattern goes on straight down
    pad = 6; x0, y0 = np.maximum(np.floor([np.where(mask.any(0))[0][0], np.where(mask.any(1))[0][0]]).astype(int) - pad, 0); x1, y1 = min(w, np.where(mask.any(0))[0][-1] + pad), min(h, np.where(mask.any(1))[0][-1] + pad); uv = ((P[:, :2] - [x0, y0] + .5) / [x1 - x0, y1 - y0]).clip(0, 1)
    return F[y0:y1, x0:x1], uv.astype(np.float32), col.clip(0, 255).astype(np.float32), own, float(seed.mean()), hid.astype(np.float32)

def blocks(c, fb, room, measured, Kc, valid, shown, say):
    """Furniture blocks with the film on every face it shows; the rest is painted later, each side seen straight on."""
    from figfit import silhouette, agree; from pose import project; from scipy.ndimage import binary_erosion
    lv, height = measured['level'], measured['height']; V, f, info, B = fb; X = V @ lv; P = project(X, Kc); seen = agree(silhouette(P, f, c['mask'].shape), c['mask'], shown); W = (V * [1, -1, -1]).astype(np.float32); real = binary_erosion(c['mask'], iterations=3) & (ndi.distance_transform_edt(np.pad(c['known'], 1))[1:-1, 1:-1] > 4 + 5 * c['view'].k)      # not the dark last rows of the film picture
    film, uv, col, own, part, hid = film_on_blocks(c['film'], c['full'], real, V, X, W, f, P, B, lv)
    D = float(np.hypot(*np.median(W, 0)[[0, 2]])); r = dict(height=float(np.ptp(W[:, 1])), distance=D, wanted=float(c['wanted']), floor_gap=float(W[:, 1].min() + height), iou=seen, iou_bent=seen, iou_pose=seen, iou_whole=seen, slip_film_px=0., moved=0., grown=0., turn=0., loose=0, painted=float(c['painted'].sum() / c['full'].sum()), faces=len(f), child=False, box=True, shown=part, turns=[float(b[2]) for b in B], **info)
    say(f"tárgy {c['i']}: {info['pieces']} tömb, magasság {r['height']:.2f} m, távolság {D:.1f} m, egyezés {seen:.1%}, a filmen látszik {part:.0%}")
    if part < .15 and seen < .75: say(f"tárgy {c['i']}: alig látszik és bizonytalan az alakja, kimarad"); return None      # better no furniture than a guessed box
    if room.get('open') and (seen < .6 or info['pieces'] == 1 and part < .35 and r['height'] > 2.2 * min(cv2.minAreaRect(W[:, [0, 2]].astype(np.float32))[1])): say(f"tárgy {c['i']}: valami tetején áll, amit a film nem mutat, kimarad"); return None      # a pot on a table below the picture's edge would become a pillar
    return dict(kind='thing', i=c['i'], V=W, tri=f.astype(np.int32), film=film, uv=uv, col=col, own=own, unseen=hid, sides=([], [], np.zeros((len(W), 0), np.uint8)), report=r)

def facing(V, F, to):
    """Where a person looks, in degrees around the upright axis with the film camera at 0. The shoulders give the axis (a body is narrowest from front to back), the chin says which way."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; A = np.linalg.norm(np.cross(b - a, c - a), axis=1); r = np.random.default_rng(0); i = r.choice(len(F), 60000, p=A / A.sum()); u, v = r.random((2, len(i))); k = u + v > 1; u[k], v[k] = 1 - u[k], 1 - v[k]; P = a[i] + u[:, None] * (b - a)[i] + v[:, None] * (c - a)[i]
    t = (P[:, 1] - P[:, 1].min()) / np.ptp(P[:, 1]); X = P[:, [0, 2]]; s = X[(t > .7) & (t < .82)]; az = np.radians(np.arange(0, 180, 3)); w = ndi.uniform_filter1d(np.array([np.ptp(np.percentile(s @ [np.sin(q), np.cos(q)], [4, 96])) for q in az]), 5, mode='wrap'); q = az[int(w.argmin())]; d = np.array([np.sin(q), np.cos(q)])
    chin = (X[(t > .9) & (t < .94)] - X[(t > .845) & (t < .87)].mean(0)) @ d; d = d if np.percentile(chin, 98) + np.percentile(chin, 2) > 0 else -d; return float(np.degrees(np.arctan2(d[0] * to[2] - d[1] * to[0], d[0] * to[0] + d[1] * to[2])))

def small_face(net, picture, m):
    """Is the painted face as small as a face on a body of this size? The painter may take a smooth blurry body for one large head."""
    tall = np.ptp(np.where(m.any(1))[0]); f = [(s, k) for _, s, k in net(picture.clip(0, 255).astype(np.uint8)) if s > .8]
    if not f: return False
    s, k = max(f, key=lambda q: q[0]); return bool(np.linalg.norm(k[1, :2] - k[2, :2]) < .07 * tall and np.linalg.norm(k[5:7, :2].mean(0) - k[11:13, :2].mean(0)) > .15 * tall)

def ahead(room, i, least=.35):
    """1: the film shows this person from the front, -1: from behind, 0: from the side or not known. Seen from the front the left shoulder is on the right of the picture. A smooth body from a small picture does not tell it."""
    import bones; J = room['bones'] if 'bones' in room else bones.read(room.get('name', ''))
    if not 0 <= i < len(J) or len(J[i]) < 13: return 0
    k = np.asarray(J[i], float); long = np.linalg.norm(k[5:7, :2].mean(0) - k[11:13, :2].mean(0)) + 1; s = (k[5, 0] - k[6, 0]) / long; return int(np.sign(s)) if abs(s) > least and k[5:7, 2].min() > 4 else .5 if k[0, 2] > 8 and k[1:3, 2].max() > 8 else 0      # the film shows the face: nobody gets a second one on the other side

def film_nose(room, measured, b):
    """The point of this body where the film shows the nose, or None: no other place of the head may get a face."""
    import bones; J = room['bones'] if 'bones' in room else bones.read(room.get('name', '')); i = b['i']
    if not 0 <= i < len(J) or len(J[i]) < 5 or J[i][0][2] < 5: return None
    K = room['K']; X = (b['V'] * [1, -1, -1]) @ measured['level']; z = np.maximum(X[:, 2], 1e-3); e = np.hypot(X[:, 0] / z * K[0, 0] + K[0, 2] - J[i][0][0], X[:, 1] / z * K[1, 1] + K[1, 2] - J[i][0][1]); r = max(2.5, .015 * K[1, 1] / b['report']['distance']); q = e < r
    if not q.any(): q = e < max(4 * r, 1.05 * e.min())
    return b['V'][int(np.where(q, z, 1e9).argmin())] if q.any() and e.min() < 8 * r else None

def head_look(V, nose, to):
    """Where the head looks, in degrees around the upright axis with the film camera at 0: from the middle of the head to the nose. 0 if the film does not show the nose."""
    if nose is None: return 0.
    q = V[(np.linalg.norm(V - nose, axis=1) < .26) & (V[:, 1] > nose[1] - .05)]; d = (nose - (np.percentile(q, 2, axis=0) + np.percentile(q, 98, axis=0)) / 2) * [1, 0, 1]; return float(np.degrees(np.arctan2(d[0] * to[2] - d[2] * to[0], d[0] * to[0] + d[2] * to[2])))

def sides(b, pool, say):
    """Stage 4: what the film never showed. A child gets it without the painter."""
    if b.get('table'): return b                             # wood and cloth are known on every side
    from sides import Coat; to = -b['V'].mean(0) * [1, 0, 1]; to = to / np.linalg.norm(to); child = b['report']['child']; th = b['kind'] == 'thing'
    with On(pool, None if child else 'flux', 1. if child else 3.6) as X:
        c = Coat(b['V'], b['tri'], b['film'], b['uv'], b['col'], b['own'])
        if not th and not child: look = facing(b['V'], b['tri'], to); look += 180 * (b.get('ahead', 0) * np.cos(np.radians(look)) < (-.25 if b.get('ahead', 0) == .5 else 0)); off = lambda q: abs((q - look + 180) % 360 - 180); seen_as = lambda q: 'figure_front' if off(q) < 50 else 'figure_side' if off(q) < 130 else 'figure_back'
        head_ = head_look(b['V'], b.get('nose'), to) if not th and not child else 0.
        if child:
            if c.crown(b.get('nose')) is not None: b['col'] = c.col.cpu().numpy().astype(b['col'].dtype)
            c.borrow(to, 768)
        elif b['report'].get('box'):                         # every side straight on, so its edges stay straight
            t = b['report']['turns'][0]; own_az = lambda d: float(np.degrees(np.arctan2(d[0] * to[2] - d[2] * to[0], d[0] * to[0] + d[2] * to[2]))); az = sorted([own_az(np.array([np.sin(t + k * np.pi / 2), 0, np.cos(t + k * np.pi / 2)])) for k in range(4)], key=abs); c.refine(X, to, 0, min(768, pool.card.view), plan=[(q, 'refine_thing') for q in (*az, 'top')], same=True)
        elif b.get('like') is not None: c.refine(X, to, 0, min(768, pool.card.view), plan=car_looks(b, pool, to, say), like=b['like'])
        else: c.refine(X, to, 0, min(768, pool.card.view), plan=[(q, 'refine_thing') for q in (180, 95, -95, 'top')] if th else [(q, seen_as(q)) for q in (180, 95, -95)] + ([(head_, 'head:figure_front')] if abs(head_) > 18 else []) + [(q, 'head:figure_side') for q in ((head_ + s_ + 180) % 360 - 180 for s_ in (90, -90)) if abs(head_) > 18 and abs(q) > 45 and not any(abs((q - a + 180) % 360 - 180) < 25 and seen_as(a) == 'figure_side' for a in (180, 95, -95))], hair=not th, near=b['report']['distance'] < 8, check=None if th else lambda p, m_: small_face(pool.beside('joints'), p, m_), face=None if th else (lambda p: pool.beside('joints')(p), b.get('nose'), head_, lambda s: say(f"szereplő {b['i']}: {s}")))
        b['sides'] = c.pack(); del c
    say(f"{'tárgy' if th else 'szereplő'} {b['i']}: {len(b['sides'][0])} oldal"); return b

def stands_on(room, measured, pool, say):
    """Rope posts and other thin round stands with their ropes: exact bodies on the floor (cords.py)."""
    import cords
    with On(pool, 'finder', 2.) as F: return extra(lambda: cords.make(F, room, measured, say), ([], np.zeros(room['full'].shape[:2], bool)), 'állványok, kötelek', say)

def heaps_and_drums(room, measured, pool, say):
    """What needs no shape maker: heaps (mound.py) and round things (figround.py). Returns their bodies and the numbers of the things they stand for."""
    import flush, mound, figround
    heaps = extra(lambda: mound.make(room, measured, say), [], 'halmok', say); gone = {b['i'] - 50 for b in heaps}; T = [(i, q) for i, q in flush.things(room, True) if i not in gone]
    if not T: return heaps, gone
    with On(pool, 'finder', 2.) as F: rounds, done = extra(lambda: figround.make(F, room, measured, T, changed(room), enlarge, say), ([], set()), 'kerek tárgyak', say)
    return heaps + rounds, gone | done

def build(room, measured, pool, say=print, name='', store=None, start=0, only=None):
    """store: a file that keeps the result of every stage, for trials; start: first stage to do again."""
    room = square_lens(room); have = pickle.loads(store.read_bytes()) if store and store.exists() and (start or only is not None) else {}
    def stage(n, key, do):
        if n < start and key in have: return have[key]
        if only is not None and n != 4 and key in have: new = do(); have[key] = sorted([b for b in have[key] if b['i'] not in only | {n['i'] for n in new}] + new, key=lambda b: b['i'])
        else: have[key] = do()
        if store: store.write_bytes(pickle.dumps(have, 4))
        return have[key]
    mine = lambda l: [x for x in l if only is None or x['i'] in only]      # `only`: these bodies anew, all others as they were
    up, taken = stage(1, 'stands', lambda: stands_on(room, measured, pool, say)) if only is None or 'stands' not in have else have['stands']; apart_, gone = stage(1, 'apart', lambda: heaps_and_drums(room, measured, pool, say)) if only is None or 'apart' not in have else have['apart']; room['apart'] = sorted(gone); up = up + apart_; cuts = stage(1, 'cuts', lambda: cutouts(room, measured, pool, say, only, taken)); cuts = stage(2, 'shapes', lambda: shapes(mine(cuts), room, measured, pool, say)); pool_of[0] = pool; bodies = stage(3, 'fit', lambda: fits(mine(cuts), room, measured, pool, say)); bodies = stage(4, 'order', lambda: order([dict(b, V=b['V'].copy(), report=dict(b['report'])) for b in bodies], cuts, room, measured, say, fixed=up)); 
    def lamps_on():
        out = []
        for c, b in [(c, b) for c in mine(cuts) for b in bodies if b['i'] == c['i']]:
            for k, l in enumerate(c.get('lamps') or []):
                with On(pool, None, 1.): t = turned({**c, **c.get('lamp_view', {})}, l, b, room['K'], measured['level'], measured['height'], 100 + 10 * (b['i'] - 50) + k)
                if t: out.append(t); say(f"lámpa {t['i']}: magasság {t['report']['height']:.2f} m, egyezés {t['report']['iou']:.1%}")
        return out
    done = stage(5, 'sides', lambda: [x for x in (alone(lambda b: sides(dict(b, ahead=ahead(room, b['i']) if b['kind'] == 'person' else 0, nose=film_nose(room, measured, b) if b['kind'] == 'person' else None), pool, say), b, say) for b in mine(bodies)) if x] + extra(lamps_on, [], 'lámpák', say) + ([dict(b) for b in up] if only is None else [])); park(pool); return done

if __name__ == '__main__':
    import measure; from gpu import Card; from models import Pool; import torch
    sys.stdout.reconfigure(encoding='utf-8'); t0 = time.time(); say = lambda s: print(f'[{time.time() - t0:5.0f}] {s}', flush=True)
    for name in [a for a in sys.argv[1:] if not a.startswith('--')]:
        room = square_lens(pickle.loads((ROOT / f'out/saved_{name}.pkl').read_bytes())['room']); m = measure.solve(room, measure.CHILDREN.get(name, ()))
        import flush; room['bare'] = flush.give_back(room, cv2.imread(str(ROOT / f'out/bare_{name}.png'))[..., ::-1].copy())
        if '--look' not in sys.argv:
            with figcard.card(1.): pool = Pool(Card(1))
            b = build(room, m, pool, say, name, ROOT / f'out/fig_stage_{name}.pkl', int(next((a[7:] for a in sys.argv if a.startswith('--from=')), 0)), only=next(({int(q) for q in a[7:].split(',')} for a in sys.argv if a.startswith('--only=')), None)); (ROOT / f'out/figures_{name}.pkl').write_bytes(pickle.dumps(b, 4)); say(f'out/figures_{name}.pkl kész: {len(b)} test')
        import figlook2; figlook2.review(name, room, m, pickle.loads((ROOT / f'out/figures_{name}.pkl').read_bytes()))
