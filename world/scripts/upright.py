"""Which way is up? From the upright lines of a picture (corners, columns, door frames): they all point at one vanishing point."""
import cv2, numpy as np

def segments(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); d = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD); s = d.detect(g)[0]
    return np.zeros((0, 4)) if s is None else s[:, 0]

def up_from_lines(img, K, guess, most=25.):
    """guess: the up direction (camera axes, y down so up is about (0, -1, 0)). Returns the refined up direction and the number of lines used."""
    s = segments(img); L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]); s, L = s[L > .04 * img.shape[0]], L[L > .04 * img.shape[0]]
    Ki = np.linalg.inv(K); a = np.c_[s[:, :2], np.ones(len(s))] @ Ki.T; b = np.c_[s[:, 2:], np.ones(len(s))] @ Ki.T; n = np.cross(a, b); n /= np.linalg.norm(n, axis=1, keepdims=True)          # plane through the camera and the line
    u = guess / np.linalg.norm(guess)
    for _ in range(6):
        e = np.degrees(np.arcsin(np.clip(np.abs(n @ u), 0, 1))); ok = e < (most if _ == 0 else 3.)          # an upright line's plane contains the up direction
        if ok.sum() < 6: return guess, 0
        w = L[ok]; A = (n[ok] * w[:, None]).T @ n[ok]; val, vec = np.linalg.eigh(A); u2 = vec[:, 0]; u = u2 * np.sign(u2 @ u)
    return u, int(ok.sum())

def of_film(room, guess):
    """The up direction from the film's own upright lines; people and things (which lean) stay out. Returns (up, number of lines that agree within a degree); 0 when they are few or stand too close together to tell."""
    img, K = room['full'], room['K']; H, W = img.shape[:2]; hide = np.zeros((H, W), bool)
    for m in [*room['people'], *room['things']]: hide |= m
    hide = cv2.dilate(hide.astype(np.uint8), np.ones((9, 9))) > 0; s = segments(img); L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]); t = np.linspace(0, 1, 9)[:, None]; x = (s[:, 0] * (1 - t) + s[:, 2] * t).round().astype(int).clip(0, W - 1); y = (s[:, 1] * (1 - t) + s[:, 3] * t).round().astype(int).clip(0, H - 1); ok = (L > .05 * H) & (hide[y, x].mean(0) < .2); s, L = s[ok], L[ok]
    if len(s) < 6: return guess, 0
    Ki = np.linalg.inv(K); a = np.c_[s[:, :2], np.ones(len(s))] @ Ki.T; b = np.c_[s[:, 2:], np.ones(len(s))] @ Ki.T; n = np.cross(a, b); n /= np.linalg.norm(n, axis=1, keepdims=True); u = guess / np.linalg.norm(guess); off = lambda u: np.degrees(np.arcsin(np.clip(np.abs(n @ u), 0, 1)))
    for lim in (20, 6, 3, 2, 1.5, 1., 1.):
        e = off(u); ok = e < lim
        if ok.sum() < 6: return guess, 0
        w = L[ok] * np.exp(-(e[ok] / lim) ** 2); val, vec = np.linalg.eigh((n[ok] * w[:, None]).T @ n[ok]); v = vec[:, 0]; u = v * np.sign(v @ u)
    ok = off(u) < 1; at = (s[ok, 0] + s[ok, 2]) / 2 / K[0, 0]; return u, int(ok.sum()) if ok.sum() >= 6 and np.ptp(np.percentile(at, [10, 90])) > .25 else 0

def like(d, coarse, bare, film):
    """The clean picture's distances in the units of the film picture's: compared only where both pictures show the same thing."""
    import cv2; h, w = d.shape; q = cv2.GaussianBlur(np.abs(bare.astype(np.float32) - film.astype(np.float32)).max(-1), (0, 0), 6); same = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA) < 9; far = cv2.resize(coarse.astype(np.float32), (w, h)) / d; return d * float(np.median(far[same] if same.mean() > .03 else far)), float(same.mean())

def ground(d, K, up, size, least=.06):
    """The floor of the clean picture as a plane: (upward direction in camera axes, camera height in the units of the distances), or None if too little of it is seen or it is not flat."""
    import cv2; h, w = d.shape; H, W = size; f = 3; z = cv2.GaussianBlur(d, (0, 0), 1.5)[::f, ::f]; v, u_ = np.meshgrid(np.arange(0, h, f), np.arange(0, w, f), indexing='ij'); P = np.stack([((u_ + .5) * W / w - .5 - K[0, 2]) / K[0, 0] * z, ((v + .5) * H / h - .5 - K[1, 2]) / K[1, 1] * z, z], -1)
    a, b = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(a, b); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12; n *= -np.sign((n * P).sum(-1, keepdims=True)); tall = -(P @ up); ok = (n @ up > .93) & (tall > 0)
    if ok.mean() < least: return None
    q = P[ok]; far = np.linalg.norm(q, axis=1); x = up / -np.median(tall[ok])          # the plane is x . p = 1
    for _ in range(40): e = q @ x - 1; v = 1 / (1 + (e / .02) ** 2); x = np.linalg.lstsq(q * v[:, None], v, rcond=None)[0]
    e = np.abs(q @ x - 1); high = 1 / np.linalg.norm(x); n = -x * high; return (n, float(high)) if (e < .06).mean() * ok.mean() > least and n @ up > np.cos(np.radians(8)) else None

def shift(room, kids=(), least=40, most=.16, say=lambda *a: None):
    """Films are often cut out of a taller picture, so the middle of the lens need not be the middle of the picture. The floor and the people give the horizon; how much upright lines lean towards each other gives the tilt. When the two do not go together, the middle of the lens has moved up or down by just the difference."""
    import measure; H = room['full'].shape[0]; K = room['K'] = np.array(room['K'], float); mid = K[1, 2]; ang = lambda u: np.arctan2(u[2], -u[1]); room.pop('lines_up', None); room.pop('use_lines', None); m = measure.solve(room, kids); u, k = of_film(room, m['level'].T @ np.array([0, -1., 0]))
    if k < least: return m
    old = m; have = K[1, 2]
    for _ in range(3):
        up = m['level'].T @ np.array([0, -1., 0]); u, k = of_film(room, up)
        if k < least: break
        K[1, 2] = np.clip(K[1, 2] + K[1, 1] * (np.tan(ang(up)) - np.tan(ang(u))), mid - most * H, mid + most * H); u, k = of_film(room, up); room.update(lines_up=(u, k), use_lines=True); m = measure.solve(room, kids)
    if m['cost'] > old['cost'] + 2: K[1, 2] = have; room.pop('lines_up'); room.pop('use_lines'); say(f'  függőleges élek nem illenek az emberekhez ({old["cost"]:.1f} -> {m["cost"]:.1f})'); return old
    say(f'  kamera dőlése {k} függőleges élből: {np.degrees(ang(u)):.1f} fok, a lencse közepe {K[1, 2] - mid:+.0f} képponttal arrébb, hiba {old["cost"]:.1f} -> {m["cost"]:.1f}'); return m

if __name__ == '__main__':
    import pickle, sys, measure, level
    for name in sys.argv[1:]:
        r = pickle.load(open(f'out/saved_{name}.pkl', 'rb'))['room']; K = level.square_lens(r['K']); r['K'] = K; m = measure.solve(r, measure.CHILDREN.get(name, ())); R = m['level']; up0 = R.T @ np.array([0, -1., 0])       # level -> camera: R maps camera rays into level axes
        u, n = up_from_lines(r['plate'], K, up0); ang = np.degrees(np.arccos(np.clip(u @ up0, -1, 1)))
        print(name, 'up from people/floor', up0.round(3), 'from lines', u.round(3), f'{n} lines, {ang:.2f} degrees apart')

def lens_from_lines(img, K, guess_up, fs=None):
    """Focal length that makes the room most right-angled: upright lines meet in one point and level lines run in two directions at 90 degrees."""
    s = segments(img); L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]); keep = L > .03 * img.shape[0]; s, L = s[keep], L[keep]; out = []
    for f in (fs if fs is not None else np.linspace(.6, 1.6, 41) * K[1, 1]):
        k = K.copy(); k[0, 0] = k[1, 1] = f; u, n_up = up_from_lines(img, k, guess_up)
        if n_up < 20: out.append((f, 0., n_up)); continue
        Ki = np.linalg.inv(k); a = np.c_[s[:, :2], np.ones(len(s))] @ Ki.T; b = np.c_[s[:, 2:], np.ones(len(s))] @ Ki.T; n = np.cross(a, b); n /= np.linalg.norm(n, axis=1, keepdims=True); flat = np.degrees(np.arcsin(np.clip(np.abs(n @ u), 0, 1))) > 20
        d = np.cross(n[flat], u); d /= np.linalg.norm(d, axis=1, keepdims=True); x = np.cross(u, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(u, x); ang = np.arctan2(d @ y, d @ x); w = L[flat]
        c = np.abs(np.sum(w * np.exp(4j * ang))) / w.sum(); out.append((f, float(c), n_up))
    return out
