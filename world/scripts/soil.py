"""The ground of an open place as a picture from above: large colours from the film and the painted surroundings, fine structure from a sharp tile of every kind of ground."""
import cv2, numpy as np
from PIL import Image
import pieces as pc
KINDS = dict(grass=('grass', 'field', 'plant'), road=('road', 'runway'), paving=('sidewalk', 'floor', 'path'), earth=('earth', 'sand', 'dirt track', 'land', 'rock'))
WIDE = dict(grass=2.2, road=3., paving=4.5, earth=2.4)          # metres a tile covers

def shares(c, names):
    """Kinds of ground in the picture: (4, h, w), from the shares of the 150 classes."""
    return np.stack([sum(c[i] for i in range(150) if names[i] in w).float().cpu().numpy() for w in KINDS.values()])

def endless(t):
    """A tile that goes on without a seam: its two halves change places and the old borders are laid over each other softly."""
    n = t.shape[0]; t = t.astype(np.float32); flat = np.dstack([cv2.GaussianBlur(t[..., i], (0, 0), n / 9, borderType=cv2.BORDER_REFLECT) for i in range(3)]); t = t - flat + flat.mean((0, 1)); r = np.roll(t, (n // 2, n // 2), (0, 1)); x = np.abs(np.arange(n) - n / 2 + .5) / (n / 2); w = np.clip((x - .72) / .2, 0, 1); a = 1 - (1 - w)[None] * (1 - w)[:, None]          # 1 near the borders: there the rolled picture, whose borders fit
    m = np.minimum(np.abs(np.arange(n) - n / 2 + .5), n / 2) / (n / 2); s = np.clip((np.maximum(m[None], m[:, None]) - .72) / .2, 0, 1)[..., None]; mean = t.mean((0, 1)); k = np.sqrt(s ** 2 + (1 - s) ** 2); return (mean + ((t - mean) * (1 - s) + (r - mean) * s) / k).clip(0, 255)

def tiles(flux, ref, used, size=768, seed=5):
    return {k: endless(np.asarray(flux('tile_' + k, [ref], (size, size), seed=seed))) for k in used}

def bake(look, soil, Y, info, tile, reach, n, h, know, eye_rows=1.):
    """Picture of the ground from above, (n, n, 3), `reach` metres to every side. look: colours by direction; soil: (4, H, W) shares on the map; know: where the ground itself is seen (H, W) on the map; tile: sharp tiles."""
    at = ((np.arange(n) + .5) / n * 2 * reach - reach).astype(np.float32); x, z = np.meshgrid(at, at); y = pc.ground_at(Y, info, x, z).astype(np.float32); rho = np.maximum(np.hypot(x, z), .05); az, el = np.arctan2(x, z), -np.arctan2(y, rho); H, W = know.shape; mx = ((az / np.pi + 1) / 2 * W - .5); my = (pc.UP - np.degrees(el)) / (pc.UP + pc.DOWN) * H - .5
    g = lambda q: cv2.remap(np.concatenate([q[:, -4:], q, q[:, :4]], 1).astype(np.float32), (mx + 4).astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); k = np.clip((g(know) - .6) / .35, 0, 1); img = np.zeros((n, n, 3), np.float32)
    for a in range(0, n, 512): img[a:a + 512] = look(az[a:a + 512], el[a:a + 512])
    S = np.stack([g(s) for s in soil]) * k; px = n / (2 * reach); macro, left = img * k[..., None], k.copy(); f = max(1, n // 1024); lo = lambda q: cv2.resize(q, (n // f, n // f), interpolation=cv2.INTER_AREA); m_, k_, S_ = lo(macro), lo(k), np.stack([lo(s) for s in S]); out, have, Sout = m_.copy(), k_.copy(), S_.copy()
    for s in (1.5, 4, 10, 25, 60, 150, 400):                     # places nobody saw take the colours and the kind of what lies around them
        w = pc.soft(k_, s); q = np.clip(w * 6, 0, 1) * np.clip(1 - have, 0, 1); d = np.maximum(w, 1e-4); out += pc.soft(m_, s) / d[..., None] * q[..., None]; Sout += np.stack([pc.soft(t, s) for t in S_]) / d * q; have = have + q
    up = lambda q: cv2.resize(q, (n, n), interpolation=cv2.INTER_LINEAR); fill = up(out / np.maximum(have, 1e-3)[..., None]); S = np.stack([up(t) for t in Sout]); S = np.maximum(S, 1e-4); S = S ** 2; S /= S.sum(0); base = macro + fill * (1 - k)[..., None]
    # How many picture points a metre of ground still has there (along the line of sight), against what the eye needs.
    own = look.pixels(az, el) * h / rho ** 2; much = np.clip(1 - own / (min(px, 115.) * np.clip(rho / np.maximum(y, .2) / 3, 1, 4)) * 1.1, 0, 1)      # seen very flat, stones become long streaks: then it needs far more points
    much = np.maximum(much, 1 - k); detail = np.zeros_like(base)
    for s, (name, t) in zip(S[[list(KINDS).index(q) for q in tile]], tile.items()):
        w = WIDE[name]; m = t.shape[0]; u, v = (x / w * m) % m, (z / w * m) % m; T = np.concatenate([np.concatenate([t, t[:, :2]], 1), np.concatenate([t[:2], t[:2, :2]], 1)], 0).astype(np.float32); step = m / (w * px); T = cv2.GaussianBlur(T, (0, 0), step * .45) if step > 1.2 else T; d = cv2.remap(T, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) - t.mean((0, 1)); u2, v2 = ((x * .83 + z * .56) / (w * 1.7) * m) % m, ((z * .83 - x * .56) / (w * 1.7) * m) % m; d = d * .75 + (cv2.remap(T, u2.astype(np.float32), v2.astype(np.float32), cv2.INTER_LINEAR) - t.mean((0, 1))) * .55 if name != 'paving' else d; light = np.clip(base.mean(-1) / max(float(t.mean()), 20.), .25, 1.4); detail += d * (s * light)[..., None]
    # Clods, blades and pebbles filmed very flat stand up in the picture; from above they would be long rays. On rough ground only the large colours stay there.
    rough = np.clip(sum(S[list(KINDS).index(q)] for q in KINDS if q in ('grass', 'earth')), 0, 1); b_ = lo(base); fine = np.abs(b_ - pc.soft(b_, max(1., .12 * px / f))).mean(-1); ring = lo(((rho > 3 * np.abs(y)) & (rho < 8 * np.abs(y)) & (k > .9)).astype(np.float32)) > .9; bake.rough = float(np.median(fine[ring]) / max(8., float(b_[ring].mean())) * 100) if ring.sum() > 200 else 0.; rough = np.maximum(rough, np.clip((bake.rough - 4.) / 4., 0, 1)); wide = np.clip(.05 * rho / np.maximum(y, .2), .03, .7) * rough + .03 * (1 - rough); steps = (.03, .08, .2, .45, .7); at_ = np.interp(np.log(wide), np.log(steps), np.arange(len(steps))); smooth = np.zeros_like(base)
    for i, w_ in enumerate(steps): smooth += (cv2.GaussianBlur(base, (0, 0), max(1., w_ * px)) if w_ < .1 else up(pc.soft(lo(base), w_ * px / f))) * np.clip(1 - np.abs(at_ - i), 0, 1)[..., None]
    mix = much[..., None]; return (base * (1 - mix) + smooth * mix + detail * mix).clip(0, 255), S

def seen(Y, info, reach, n, know):
    """Where the ground was seen from the film camera, from above (0..255): there the far ground is drawn straight from the surroundings' picture."""
    at = (np.arange(n) + .5) / n * 2 * reach - reach; x, z = np.meshgrid(at, at); y = pc.ground_at(Y, info, x, z); rho = np.maximum(np.hypot(x, z), .05); H, W = know.shape; mx = (np.arctan2(x, z) / np.pi + 1) / 2 * W - .5; my = (pc.UP + np.degrees(np.arctan2(y, rho))) / (pc.UP + pc.DOWN) * H - .5; k = cv2.blur(cv2.erode(np.concatenate([know[:, -4:], know, know[:, :4]], 1).astype(np.float32), np.ones((3, 3))), (3, 3)); return (cv2.remap(k, (mx + 4).astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR) * 255).clip(0, 255).astype(np.uint8)

def lawn(S, img, n=1024):
    """Where grass grows, from above (0..255): the share of the kind, and green enough to be alive or at least not grey."""
    g = cv2.resize(S[0], (n, n), interpolation=cv2.INTER_AREA); c = cv2.GaussianBlur(cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1.); green = np.clip((c[..., 1] - .5 * (c[..., 0] + c[..., 2]) - 2) / 6, 0, 1); return (255 * np.clip(g * 1.3 - .15, 0, 1) * green).astype(np.uint8)
