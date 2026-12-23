"""What the pictures before and after the chosen one really show: the place behind people who move, and the place beyond the edge of the picture when the camera turns. Real film pixels go before painted ones."""
import cv2, numpy as np
from scipy import ndimage as ndi

def deep(m): return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)      # pixels to the nearest place outside of m
def grown(m, n): return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) <= n

def grey(x): return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)

def motion(a, b, busy_a, busy_b, long=960):
    """Homography that moves picture `a` onto picture `b`, found on what stands still (busy: people), or None. Also the share of the found points that agree with it."""
    H, W = b.shape[:2]; k = min(1., long / W); small = lambda x: cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); free = lambda m: 255 * (cv2.dilate(cv2.resize(m.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), np.ones((9, 9))) == 0).astype(np.uint8)
    clahe = cv2.createCLAHE(3., (8, 8)); s = cv2.SIFT_create(2500, contrastThreshold=.015); p, d = s.detectAndCompute(clahe.apply(grey(small(a))), free(busy_a)); q, e = s.detectAndCompute(clahe.apply(grey(small(b))), free(busy_b))
    if d is None or e is None or len(p) < 12 or len(q) < 12: return None, 0.
    good = [m for m, n in (x for x in cv2.BFMatcher().knnMatch(d, e, k=2) if len(x) == 2) if m.distance < .78 * n.distance]
    if len(good) < 12: return None, 0.
    P, Q = np.float32([p[m.queryIdx].pt for m in good]), np.float32([q[m.trainIdx].pt for m in good]); h, ok = cv2.findHomography(P, Q, cv2.USAC_MAGSAC, 2.5, maxIters=4000, confidence=.999)
    if h is None or ok.sum() < 12: return None, 0.
    S = np.diag([k, k, 1.]); h = np.linalg.inv(S) @ h @ S; c = cv2.perspectiveTransform(np.float32([[[0, 0], [W, 0], [W, H], [0, H]]]), h)[0]; area = cv2.contourArea(c.astype(np.float32)) / (W * H)
    return (h, float(ok.mean())) if .3 < area < 3 and cv2.isContourConvex(c.astype(np.float32)) else (None, 0.)

def turned(moves, W, H):
    """How far the camera turned or moved during the shot, as a share of the picture's width."""
    c = np.float32([[[0, 0], [W, 0], [W, H], [0, H]]]); return max([float(np.linalg.norm(cv2.perspectiveTransform(c, h)[0] - c[0], axis=1).max()) / W for h, _ in moves if h is not None], default=0.)

def behind(frames, busy, moves, full, want, say=lambda s: None, most=9):
    """Fills `want` (what people and their shadows cover in the chosen picture) from the other pictures, the nearest in time stand last in the list. Returns the picture and how sure each pixel is (0..1)."""
    H, W = full.shape[:2]; out, sure = full.copy(), np.zeros((H, W), np.float32); lab, n = ndi.label(grown(want, 2)); g = max(5, W // 200)
    for i, box in enumerate(ndi.find_objects(lab), 1):
        ys, xs = box; e = max(24, int(.35 * max(ys.stop - ys.start, xs.stop - xs.start))); y0, y1, x0, x1 = max(0, ys.start - e), min(H, ys.stop + e), max(0, xs.start - e), min(W, xs.stop + e); me = lab[y0:y1, x0:x1] == i; here = full[y0:y1, x0:x1].astype(np.float32); still = ~grown(want[y0:y1, x0:x1], g); stack, open_ = [], []
        if me.sum() < 60 or still.sum() < 200: continue
        for f, b, (h, _) in reversed(list(zip(frames, busy, moves))):
            if h is None or len(stack) >= most: continue
            T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ h; size = (x1 - x0, y1 - y0); there = cv2.warpPerspective(np.ones((H, W), np.uint8), T, size, flags=cv2.INTER_NEAREST) > 0; bad = cv2.warpPerspective(cv2.dilate(b.astype(np.uint8), np.ones((2 * g + 1,) * 2)), T, size, flags=cv2.INTER_NEAREST) > 0; ring = still & there & ~bad
            if (me & there & ~bad).sum() < .03 * me.sum() or ring.sum() < 200: continue
            x = cv2.warpPerspective(f, T, size, flags=cv2.INTER_CUBIC)
            try:                                             # what stands nearer or further than the rest moves a little differently
                m = np.array([[1, 0, 0], [0, 1, 0]], np.float32); r, m = cv2.findTransformECC(cv2.GaussianBlur(grey(full[y0:y1, x0:x1]), (0, 0), 1), cv2.GaussianBlur(grey(x), (0, 0), 1), m, cv2.MOTION_TRANSLATION, (3, 25, 1e-4), ring.astype(np.uint8) * 255, 3)
                if np.abs(m[:, 2]).max() < .02 * W: x = cv2.warpAffine(x, m, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            except cv2.error: pass
            x = x.astype(np.float32); a, c = here[ring], x[ring]; gain = np.clip((np.median(a, 0) + 4) / (np.median(c, 0) + 4), .75, 1.33); x = x * gain; low = lambda q: cv2.GaussianBlur(q, (0, 0), 2); u, v = low(here).mean(-1)[ring], low(x).mean(-1)[ring]; off = float(np.abs(u - v).mean()); like = float(np.corrcoef(u, v)[0, 1]) if u.std() > 3 and v.std() > 3 else 1.
            if off > 9 or like < .82: continue               # another light, or not the same place
            stack.append(x); open_.append(there & ~bad)
        if not stack: continue
        X, O = np.stack(stack), np.stack(open_); k = O.sum(0); X[~O] = np.nan
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore', RuntimeWarning); mid = np.nanmedian(X, 0); spread = np.nanmedian(np.abs(X - mid), 0).mean(-1)
        ok = me & (k > 0) & (spread < 14) & np.isfinite(mid).all(-1); other = cv2.GaussianBlur(np.abs(np.nan_to_num(mid) - here).max(-1), (0, 0), max(1.5, g / 3)) > 9; ok &= cv2.morphologyEx(other.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * g + 1,) * 2)) > 0      # what looks the same in all pictures is no background: somebody who stands still, or what he holds
        ok = ndi.binary_opening(ok, iterations=2); soft = np.clip(deep(ok | ~me) / g, 0, 1) * ok      # soft towards what is still painted, not towards the film
        mid[~ok] = 0; out[y0:y1, x0:x1][ok] = mid[ok].clip(0, 255).astype(np.uint8); sure[y0:y1, x0:x1] = np.maximum(sure[y0:y1, x0:x1], soft.astype(np.float32))
    if want.any(): say(f'a szereplők mögött a film saját képe: {float((sure * want).sum() / want.sum()):.0%}')
    return out, sure

def moves(frames, busy, after=0):
    """Where every other picture lies in the chosen one (the last): directly, or over its neighbour in time when the two share too little. after: how many of them come after it; they stand in reverse order, so the neighbour of every picture is the next one."""
    from concurrent.futures import ThreadPoolExecutor
    n = len(frames) - 1; last = n - after - 1; to = lambda i: n if i == last else i + 1
    with ThreadPoolExecutor(4) as p: out = list(p.map(lambda i: motion(frames[i], frames[n], busy[i], busy[n]), range(n)))
    for i in range(n - 1, -1, -1):
        if out[i][0] is not None and out[i][1] > .25: continue
        h, q = motion(frames[i], frames[to(i)], busy[i], busy[to(i)]) if to(i) != n else (None, 0.); g = out[to(i)] if to(i) != n else (None, 0.)
        if h is not None and g[0] is not None and q > .25: out[i] = (g[0] @ h, min(q, g[1]))
        elif out[i][1] < .15: out[i] = (None, 0.)
    return out

def mosaic(frames, busy, ways, full, say=lambda s: None, most=(1.1, .7)):
    """The chosen picture made larger by what the camera saw beside it while it turned: (picture, how sure each pixel is, left and top margin). Its own area stays empty: there the chosen picture itself counts."""
    H, W = full.shape[:2]; c = np.float32([[[0, 0], [W, 0], [W, H], [0, H]]]); box = [cv2.perspectiveTransform(c, h)[0] for h, _ in ways if h is not None]
    if not box: return None
    lo, hi = np.min(box, (0, 1)), np.max(box, (0, 1)); l, t = (int(np.clip(-v, 0, m * q)) for v, m, q in zip(lo, most, (W, H))); r, b = (int(np.clip(v - q, 0, m * q)) for v, m, q in zip(hi, most, (W, H)))
    if max(l, r) < .02 * W and max(t, b) < .02 * H: return None
    w, h_ = W + l + r, H + t + b; out, sure = np.zeros((h_, w, 3), np.float32), np.zeros((h_, w), np.float32); g = max(5, W // 200); film = np.zeros((h_, w), bool); film[t:t + H, l:l + W] = True; base = np.zeros((h_, w, 3), np.float32); base[t:t + H, l:l + W] = full; own = np.zeros((h_, w), bool); own[t:t + H, l:l + W] = ~(cv2.dilate(busy[-1].astype(np.uint8), np.ones((2 * g + 1,) * 2)) > 0); used = 0; low = lambda q: cv2.GaussianBlur(q, (0, 0), 3)
    near = sorted((i for i in range(len(ways)) if ways[i][0] is not None), key=lambda i: float(np.linalg.norm(cv2.perspectiveTransform(c, ways[i][0])[0] - c[0], axis=1).max()))
    for i in near:
        T = np.array([[1, 0, l], [0, 1, t], [0, 0, 1.]]) @ ways[i][0]; e = max(3, W // 300); valid = np.zeros((H, W), np.uint8); valid[e:-e, e:-e] = 1; valid[cv2.dilate(busy[i].astype(np.uint8), np.ones((2 * g + 1,) * 2)) > 0] = 0; m = cv2.warpPerspective(valid, T, (w, h_), flags=cv2.INTER_NEAREST) > 0; new = m & (sure < .02) & ~film
        if new.sum() < .002 * W * H: continue
        x = cv2.warpPerspective(frames[i], T, (w, h_), flags=cv2.INTER_CUBIC).astype(np.float32); have = m & (own | (sure > .9)); ref = np.where((sure > .9)[..., None], out, base)
        if have.sum() < .04 * W * H: continue
        u, v = low(ref).mean(-1)[have], low(x).mean(-1)[have]
        if u.std() > 3 and np.corrcoef(u, v)[0, 1] < .8: continue               # the camera moved past something near: this picture does not fit beside the chosen one
        x *= np.clip((np.median(ref[have], 0) + 4) / (np.median(x[have], 0) + 4), .75, 1.33); a = np.clip(deep(m) / (3 * g), 0, 1); a = np.where(film | (sure > .9), 0, a) ; k = a[..., None] / np.maximum(a + sure, 1e-3)[..., None]; out = out * (1 - k) + x * k; sure = np.where(new | (a > 0), np.maximum(sure, np.where(new, 1., a)), sure); used += 1
    if not used or sure.mean() * w * h_ < .01 * W * H: return None
    seen = grown(deep(sure > .5) > g, g); sure = sure * seen; say(f'a kép szélein túl a film saját képe: +{float(sure.sum()) / (W * H):.0%} ({used} képkockából)'); return out.clip(0, 255).astype(np.uint8), np.clip(deep(sure > .5) / g, 0, 1).astype(np.float32), l, t

ALIVE = {'person', 'backpack', 'handbag', 'suitcase', 'tie', 'umbrella', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'frisbee', 'sports ball', 'kite', 'skateboard', 'surfboard', 'tennis racket'}
WHEELS = {'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'}

def people_of(found, shape): return np.any([q['mask'] for q in found if q['name'] in ALIVE] or [np.zeros(shape, bool)], 0)

def drives(found, busy, ways, W, H):
    """A car that stands in one picture of the shot and is gone from the same place in another one drives: its pixels must not appear a second time beside the chosen picture. Returns `busy` with such cars."""
    c = np.float32([[[0, 0], [W, 0], [W, H], [0, H]]]); box = [cv2.perspectiveTransform(c, h)[0] for h, _ in ways if h is not None] + [c[0]]; lo, hi = np.maximum(np.min(box, (0, 1)), (-1.5 * W, -H)), np.minimum(np.max(box, (0, 1)), (2.5 * W, 2 * H)); k = 480 / W; size = tuple(int(np.ceil(v)) for v in (hi - lo) * k); all_ = list(ways) + [(np.eye(3), 1.)]
    def lay(m, h): return cv2.warpPerspective(m.astype(np.uint8), np.array([[k, 0, -lo[0] * k], [0, k, -lo[1] * k], [0, 0, 1.]]) @ h, size, flags=cv2.INTER_NEAREST) > 0
    cars = [[q['mask'] for q in f if q['name'] in WHEELS] for f in found]; out = [b.copy() for b in busy]
    if not any(cars): return out
    view = [(lay(~b, h), lay(np.any(c_ or [np.zeros((H, W), bool)], 0), h)) if h is not None else None for b, c_, (h, _) in zip(busy, cars, all_)]
    for i, (h, _) in enumerate(all_):
        for m in cars[i]:
            if h is None: out[i] |= m; continue
            a = lay(m, h); n = a.sum()
            for j, v in enumerate(view):
                if j == i or v is None or n < 20: continue
                seen = a & v[0]
                if seen.sum() > .5 * n and (seen & v[1]).sum() < .5 * seen.sum(): out[i] |= m; break
    return out

def view_to(yaw, pitch):
    """Turns directions of the film camera into those of a camera that looks `yaw` to the right and `pitch` down (radians)."""
    a, b, c, d = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch); return np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ np.array([[a, 0, -b], [0, 1, 0], [b, 0, a]])

def frame_of(known, film, most):
    """The largest upright rectangle that holds the film picture, but for its slanting edges, and few unknown pixels. known, film: small masks."""
    a, b = film.sum(1), film.sum(0); ys, xs = np.where(a > .6 * a.max())[0], np.where(b > .6 * b.max())[0]; y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; H, W = known.shape; I = np.pad(known.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); step = lambda a, b, n: np.unique(np.linspace(a, b, n).round().astype(int))
    X0, X1, Y0, Y1 = np.meshgrid(step(0, x0, 16), step(x1, W, 16), step(0, y0, 9), step(y1, H, 9), indexing='ij'); area = (X1 - X0) * (Y1 - Y0); have = I[Y1, X1] - I[Y0, X1] - I[Y1, X0] + I[Y0, X0]; worth = have - 1.7 * (area - have); worth[(X1 - X0 > most[0] * (x1 - x0)) | (Y1 - Y0 > most[1] * (y1 - y0))] = -1e12; i = int(worth.argmax()); return X0.flat[i], Y0.flat[i], X1.flat[i], Y1.flat[i]

def widen(frames, busy, ways, f, fill, say=lambda s: None, long=3072):
    """When the camera turned, the place is built from everything it saw: one wide picture as a camera at the same spot would take it that looks at the middle of it all. f: focal length of the film picture in pixels.
    Returns dict(full, f, R: film directions to wide ones, ways: every picture to the wide one, film: outline of the chosen picture in it) or None."""
    full = frames[-1]; H, W = full.shape[:2]; q = mosaic(frames, busy, ways, full, say)
    if q is None: return None
    pic, sure, l, t = q; h_, w_ = sure.shape; pic[t:t + H, l:l + W] = full; sure[t:t + H, l:l + W] = 1.; K0 = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.]]); back = np.array([[1, 0, -l], [0, 1, -t], [0, 0, 1.]]); yaw = pitch = 0.; k = min(1., 480 / W); film = np.zeros((h_, w_), np.uint8); film[t:t + H, l:l + W] = 1
    for turn in range(6):
        R = view_to(yaw, pitch); w, h = int(w_ * 1.3), int(h_ * 1.3); K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.]]); G = K @ R @ np.linalg.inv(K0) @ back; S = np.diag([k, k, 1.]); size = (int(w * k), int(h * k)); known, inner = (cv2.warpPerspective(m, S @ G, size, flags=cv2.INTER_NEAREST) > 0 for m in ((sure > .5).astype(np.uint8), film)); x0, y0, x1, y1 = (v / k for v in frame_of(known, inner, (1.8, 1.45)))
        c = np.linalg.inv(K @ R) @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.]); c = c / c[2]; new = float(np.arctan(c[0])), float(np.arctan2(c[1], np.hypot(1, c[0]))); moved = abs(new[0] - yaw) + abs(new[1] - pitch); 
        if moved < .006 or turn == 5: break
        yaw, pitch = (.35 * yaw + .65 * new[0], .35 * pitch + .65 * new[1]) if turn else new
    x0, x1, y0, y1 = (w - x1 + x0) / 2, (w + x1 - x0) / 2, (h - y1 + y0) / 2, (h + y1 - y0) / 2      # the lens looks at its middle
    if (x1 - x0) * (y1 - y0) < 1.08 * W * H: return None
    z = min(1., max(long, W) / (x1 - x0)); w, h = (int(round(v * z)) // 2 * 2 for v in (x1 - x0, y1 - y0)); G = np.array([[z, 0, -x0 * z], [0, z, -y0 * z], [0, 0, 1.]]) @ G; big = cv2.warpPerspective(pic, G, (w, h), flags=cv2.INTER_CUBIC if z > .8 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); open_ = cv2.warpPerspective((sure > .5).astype(np.uint8), G, (w, h), flags=cv2.INTER_NEAREST) == 0
    if open_.mean() > .3: return None
    if open_.any(): big = big.copy(); big[open_] = 127; m = grown(open_, max(2, w // 600)); s = min(1., 1280 / w); low = fill(cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(m.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0); a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)[..., None]; big = (big * (1 - a) + cv2.resize(np.asarray(low), (w, h), interpolation=cv2.INTER_CUBIC) * a).clip(0, 255).astype(np.uint8)
    J = G @ np.linalg.inv(back); say(f'a kamera elfordult: a helyszín {w} x {h} képpontos széles képből készül, a filmkép {W * z * H * z / (w * h):.0%}-a, középpontja {np.degrees(yaw):+.0f}, {np.degrees(pitch):+.0f} fokra, kitalált {open_.mean():.0%}')
    return dict(full=big, f=f * z, R=R, ways=[(J @ h if h is not None else None, q) for h, q in ways], film=cv2.perspectiveTransform(np.float32([[[0, 0], [W, 0], [W, H], [0, H]]]), J)[0])
