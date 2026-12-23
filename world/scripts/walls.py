"""Paints all walls as one long flat picture, unrolled around the room and seen straight on. Mouldings and skirtings then run level and meet at the same height in every corner; no view can bend or shift them."""
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from surfaces import T, DEV
from paint import sketch, WEAK
from plate import meet
AREA = .79e6                            # pixels painted at a time
MELT = 22                               # pixels over which a painted window melts into what is there

def unroll(M, tall, tex=None):
    """The strip at `tall` pixels height: colours, what is finished, and where each wall begins. Walking right along the strip is walking right along the walls."""
    tex = tex or M.tex; k = tall / M.dim[0][1]; w = [max(4, round(M.dim[s][0] * k)) for s in range(M.W)]; at = np.r_[0, np.cumsum(w)]
    pic = torch.cat([F.interpolate(tex[s][None], (tall, w[s]), mode='area')[0] for s in range(M.W)], 2); sure = torch.cat([F.adaptive_avg_pool2d(M.conf[s][None, None], (tall, w[s]))[0, 0] for s in range(M.W)], 1); return pic, sure, at

BAND = 32                               # pixels of real floor and ceiling shown below and above the wall, so that the wall ends exactly there
def bands(M, at, x0, n, k, tex):
    """The floor in front of the wall and the ceiling above it, as thin strips beside the window: (ceiling, floor), each (3, BAND, n)."""
    x = (np.arange(x0, x0 + n) + .5) % at[-1]; s = np.searchsorted(at, x, side='right') - 1; a, d, m, L = (v.cpu().numpy() for v in (M.a, M.d, M.n, M.len)); u = (x - at[s]) / (at[s + 1] - at[s]) * L[s]; far = (np.arange(BAND) + .5) / k + .02
    P = a[s][None] + d[s][None] * u[None, :, None] + m[s][None] * far[:, None, None]; g = T((P - np.asarray(M.lo)) / np.asarray(M.size) * 2 - 1)[None]; f = lambda t: F.grid_sample(t[None], g, mode='bilinear', align_corners=False, padding_mode='border')[0]; return f(tex[M.W + 1]).flip(1), f(tex[M.W])

def put(M, at, x0, big, share, tall, done=.5):
    """Writes a painted window (any sharpness) back onto the walls it covers; the strip is a ring."""
    f = big.shape[0] / tall; pic, a = T(big).permute(2, 0, 1), T(share); n = a.shape[1]; ring = at[-1]
    for turn in (0, ring):
        for s in range(M.W):
            lo, hi = max(at[s] + turn, x0), min(at[s + 1] + turn, x0 + n)
            if hi - lo < 1: continue
            H, W = M.conf[s].shape; e = at[s + 1] - at[s]; i0, i1 = round((lo - turn - at[s]) / e * W), round((hi - turn - at[s]) / e * W)
            if i1 <= i0: continue
            q = F.interpolate(pic[None, :, :, round((lo - x0) * f):max(round((lo - x0) * f) + 1, round((hi - x0) * f))], (H, i1 - i0), mode='bicubic', align_corners=False)[0].clamp(0, 255); b = F.interpolate(a[None, None, :, lo - x0:hi - x0], (H, i1 - i0), mode='bilinear', align_corners=False)[0, 0]
            M.tex[s][:, :, i0:i1] = M.tex[s][:, :, i0:i1] * (1 - b) + q * b; c = M.conf[s][:, i0:i1]; c.copy_(torch.where(b > .5, c.clamp(min=done), c))
            if hasattr(M, 'film'): M.film[s][:, i0:i1] &= b <= .3

def cut(old, new, must, may):
    """Where the painted window ends: inside the band that both know, along the line where old and new look the same, so that no moulding shows twice. `must`: only the new one exists there; `may`: the new one may be used. Returns the share of the new one."""
    A, B = np.ascontiguousarray(old).astype(np.float32), np.ascontiguousarray(new).astype(np.float32); a = ((must == 0) * 255).astype(np.uint8); b = ((may > 0) * 255).astype(np.uint8)
    if not a.any() or a.all(): return (must > 0).astype(np.float32)
    r = cv2.detail_GraphCutSeamFinder('COST_COLOR_GRAD').find([cv2.UMat(A), cv2.UMat(B)], [(0, 0), (0, 0)], [cv2.UMat(a), cv2.UMat(b)]); n = r[1].get() if hasattr(r[1], 'get') else np.asarray(r[1]); n = np.maximum((n > 0).astype(np.uint8), (must > 0).astype(np.uint8)); return np.maximum(cv2.GaussianBlur(cv2.dilate(n, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.6), (must > 0).astype(np.float32))

def slit(out, must, k, reach=.45):
    """The strongest upright line in the painted part close to where the finished part ends (change of brightness over 5 cm, along most of the height)."""
    col = must.mean(0); edge = np.where((col[1:] > .6) != (col[:-1] > .6))[0]; g = np.log(out.astype(np.float32).mean(-1) + 8); d = max(2, int(.025 * k)); s = np.abs(np.median(np.roll(g, -d, 1) - np.roll(g, d, 1), 0)); s[:d] = s[-d:] = 0; x = np.arange(len(col)); near = np.zeros(len(col), bool)
    for e in edge: near |= (np.abs(x - e) < reach * k) & (col > .6)
    return float(s[near].max()) if near.any() else 0.

def foot(pic, cols, tall, reach=.17, thin=0):
    """Row where the painter ended the wall when he drew some floor below it as well: a line across nearly all painted columns, floor without a break from there down into the band of real floor, and nothing of the wall's upright parts below it. None when the wall ends where it should. pic: wall with the bands above and below."""
    if cols.sum() < 60: return None
    g = np.log(cv2.GaussianBlur(pic.astype(np.float32).mean(-1), (0, 0), .8) + 8)[:, cols]; d = np.abs(np.roll(g, -2, 0) - np.roll(g, 2, 0)); end = BAND + tall; d = cv2.dilate(d.astype(np.float32), np.ones((5, 1))); share = (d > .10).mean(1); lo = int(end - reach * tall); r = np.arange(lo, end - 6); s = share[lo:end - 6]
    if not len(s) or s.max() < .55: return None
    k = int(r[np.where(s > .9 * s.max())[0][-1]]) - 1; below, above = g[k + 5:end - 2], g[max(0, k - 5 * (end - k) // 4 - 6):k - 4]
    if (thin and share[end - 3:end + 4].min() > .4) or len(below) < 3 or below.mean(0).std() > .6 * above.mean(0).std() + .01: return None
    if thin and end - k < thin and abs(float(np.median(g[k + 5:end - 2]) - np.median(g[end + 2:end + 14]))) > .2: return None      # low and in another tone than the floor: a skirting
    return k - BAND

def lower(pic, r, tall):
    """The painted wall reaches down to the floor: its lower part is stretched a little."""
    y0 = max(0, int(r - .5 * tall)); y = np.arange(tall, dtype=np.float32); y = np.where(y > y0, y0 + (y - y0) * (r - 1 - y0) / (tall - 1 - y0), y); out = pic.copy(); out[BAND:-BAND] = cv2.remap(pic[BAND:-BAND], np.tile(np.arange(pic.shape[1], dtype=np.float32), (tall, 1)), np.tile(y[:, None].astype(np.float32), (1, pic.shape[1])), cv2.INTER_CUBIC); return out

def ring_of(x, x0, n): i = torch.arange(x0, x0 + n, device=x.device) % x.shape[-1]; return x[..., i]

def windows(open_, n, most):
    """Where to paint next: much that is open, beside enough that is finished."""
    L = open_.shape[1]; c = open_.mean(0); r = np.cumsum(np.r_[c, c, c]); s = np.r_[0, r]; x = np.arange(0, L, 16); o = (s[x + n] - s[x]) / n; left, right = (s[x + n // 4] - s[x]) / (n // 4), (s[x + n] - s[x + n - n // 4]) / (n // 4); known = 1 - np.minimum(left, right); return int(x[np.argmax(o + .5 * np.minimum(known, .8) - 2. * (o < .04))]), float(o.max())

def paint_walls(M, ask, kind, say, grade, sharpen, soft_edge, most=16, seed=11):
    tall_m = M.dim[0][1]; full_ = int(np.clip(tall_m * 110, 448, 768)) // 32 * 32; free = sum(float(M.dim[s][0]) * float((M.conf[s] < WEAK).float().mean()) for s in range(M.W)); done = []
    for tall in range(full_ - 2 * BAND, min(511, full_ - 1) - 2 * BAND, -32):      # a very long hall is painted a little coarser, so that it does not take twice as long
        k = tall / tall_m; ring = sum(max(4, round(M.dim[s][0] * k)) for s in range(M.W)); n = int(min(AREA / (tall + 2 * BAND), 3.2 * tall)) // 32 * 32; n = min(n, max(320, ring // 32 * 32))
        if free * k / (.8 * n) <= getattr(M, 'strips', 8): break
    for q in range(most):
        tex = sketch(M); pic, sure, at = unroll(M, tall, tex); hole = (sure < WEAK).cpu().numpy().astype(np.uint8); three = lambda f, h: f(np.hstack([h] * 3))[:, at[-1]:2 * at[-1]]; hole = three(lambda h: cv2.morphologyEx(cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((9, 9))), cv2.MORPH_OPEN, np.ones((5, 5))), hole); left = hole.mean()
        if left < .012: break
        x0, _ = windows(hole.astype(np.float32), n, most); up, down = bands(M, at, x0, n, k, tex); base = torch.cat([up, ring_of(pic, x0, n), down], 1).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(); del pic, sure, tex, up, down
        # Painted a little into the finished part as well, so that both melt into each other over some decimetres.
        h = three(lambda h: cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MELT + 1,) * 2)), hole)[:, np.arange(x0, x0 + n) % at[-1]]; must = hole[:, np.arange(x0, x0 + n) % at[-1]]; full = np.pad(h, ((BAND, BAND), (0, 0)))
        M.park(); tries = []; lows = 0
        for t in range(2):                                   # nothing may begin exactly where the film ends (half doors, black slits)
            new = np.asarray(ask(Image.fromarray(base), Image.fromarray(full * 255), (n, tall + 2 * BAND), seed + q + 31 * t, kind)); low = foot(new, must.mean(0) > .9, tall, thin=0 if 'works' in kind else .3 * k); new = lower(new, low, tall) if low else new; lows += bool(low); out = grade(new, base, full); out[BAND:-BAND] = meet(out[BAND:-BAND], base[BAND:-BAND], must > 0, .09); tries.append((slit(out[BAND:-BAND], must, k), t, new, out))
            if tries[-1][0] < (.8 if 'hall' in kind else .3): break      # a hall is full of pilasters: upright lines are no fault there
        bad, t, new, out = min(tries, key=lambda v: v[:2]); big = sharpen(out); M.park(DEV); f = big.shape[0] // len(out); share = cut(base[BAND:-BAND], out[BAND:-BAND], must, h)
        put(M, at, x0, big[BAND * f:-BAND * f], share, tall); done.append((base, new, out)); say(f'  falszalag {q + 1}: {x0 / k:.1f}–{(x0 + n) / k:.1f} m a {at[-1] / k:.0f}-ból, eddig nyitott {left:.0%}' + (f', {len(tries)} próbából a {t + 1}. ({bad:.2f})' if len(tries) > 1 else '') + (', a fal lehúzva a padlóig' if lows else ''))
    return done, unroll(M, tall)
