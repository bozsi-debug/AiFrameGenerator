"""True sizes of a paused frame: camera height, camera tilt and everybody's distance and height, solved together.
People are the ruler: an adult is about 1.72 m tall and stands on the floor. Known children are given as such."""
import numpy as np
from scipy.optimize import least_squares
HEAD = .185                          # metres, with hair, between front and side view
def kids(name):
    """Numbers of the people (largest first) who are children (ages.py)."""
    import json; from pathlib import Path; f = Path(__file__).resolve().parent.parent / f'out/young_{name}.json'; return json.loads(f.read_text())['young'] if f.exists() else ()
class Kids:
    @staticmethod
    def get(name, other=()): return kids(name)
CHILDREN = Kids()

def level(up):
    d = -np.asarray(up, float); d /= np.linalg.norm(d); z = np.array([0, 0, 1.]) - d[2] * d; z /= np.linalg.norm(z); return np.stack([np.cross(d, z), d, z])

def level_from_up(u):
    """Level frame (x right, y down, z away) from the up direction in camera axes."""
    u = np.asarray(u, float); u = u / np.linalg.norm(u); return level(u if u[1] < 0 else -u)

def people(room, kids=()):
    """Rays to head and feet of everyone, and whether the feet are really seen."""
    K, H, W = room['K'], *room['full'].shape[:2]; masks = room['people']; import bones; J = room['bones'] if 'bones' in room else bones.read(room.get('name', '')); every = np.zeros((H, W), np.int16); out = []
    for i, m in enumerate(masks): every[m] = i + 1
    for m in room['things']: every[m & (every == 0)] = 100
    for i, m in enumerate(masks):
        ys, xs = np.where(m); y0, y1 = np.percentile(ys, .2), ys.max(); top, low = xs[ys <= y0 + 4].mean(), xs[ys >= y1 - 6]; under = every[min(H - 1, y1 + 3):min(H, y1 + 12), int(low.min()):int(low.max()) + 1]
        # Somebody whose lower end touches another person or a thing in front, or the picture's edge, hides the feet.
        blocked = y1 >= H - 5 or (under.size and ((under > 0) & (under != i + 1)).mean() > .3); side = m[:, :3].any() or m[:, -3:].any(); core = m; z = float(np.median(room['depth_people'][m]))
        if not blocked and i < len(J) and len(J[i]) > 16 and max(J[i][15][2], J[i][16][2]) < 2:      # no ankle is found: a head between two others ends in the air as well, far in front of the ground that is seen below it
            q = m & (np.arange(H)[:, None] > y1 - 12); g = np.log(np.median(room['depth_things'][min(H - 2, y1 + 1):min(H, y1 + 7), int(low.min()):int(low.max()) + 1]) / np.median(room['depth_people'][q])); r = (y1 - y0) / max(1, np.ptp(xs)); blocked = r < 1.6 or g > .25 and r < 3
        out.append(dict(i=i, head=np.array([(top - K[0, 2]) / K[0, 0], (y0 - K[1, 2]) / K[1, 1], 1.]), foot=np.array([(low.mean() - K[0, 2]) / K[0, 0], (y1 - K[1, 2]) / K[1, 1], 1.]), feet=not blocked, cut=ys.min() <= 3, side=bool(side), z=z, child=i in kids, area=int(m.sum()), box=(int(xs.min()), int(ys.min()), int(xs.max()), int(y1))))
    return out

def head_width(m, y0):
    """Width of the head in pixels: the outline's width a little below the crown."""
    w = m[y0:].sum(1).astype(float); k = 6.
    for _ in range(12): a, b = int(.35 * k), max(int(.35 * k) + 2, int(.95 * k)); k = float(np.median(w[a:b])) if b < len(w) else k
    return k

def stacked(room, use, pairs):
    """Pairs (front, back) of people who stand one behind the other: the head of the one is above the body of the other. Two bodies need room, however alike their guessed distances are."""
    out = []
    for a, b, gap, w in pairs:
        if w > .1 or abs(gap) < .05: continue
        a, b = (a, b) if gap < 0 else (b, a); x = np.where(room['people'][use[a]['i']])[1]; q = np.where(room['people'][use[b]['i']]); top = q[1][q[0] < q[0].min() + .25 * np.ptp(q[0])]
        if np.percentile(x, 4) < np.median(top) < np.percentile(x, 96): out.append((a, b))
    return out

def touching(room, use):
    """Pairs of people whose outlines touch, with the ratio (log) of their distances on both sides of the common border."""
    import cv2; D, out = room['depth_people'], []; D = D if D.shape == room['full'].shape[:2] else cv2.resize(D, room['full'].shape[1::-1]); wide = [cv2.dilate(room['people'][p['i']].astype(np.uint8), np.ones((25, 25))) > 0 for p in use]
    for a in range(len(use)):
        for b in range(a + 1, len(use)):
            A, B = room['people'][use[a]['i']], room['people'][use[b]['i']]; q, w = A & wide[b] & ~B, B & wide[a] & ~A
            gap = float(np.log(np.median(D[A]) / np.median(D[B])))
            if min(q.sum(), w.sum()) > 400: out.append((a, b, gap, .07))
            elif abs(gap) < .4 and not (use[a]['feet'] and use[b]['feet']): out.append((a, b, gap, .2))      # at about the same depth, but apart: a weaker hint
    return out

def cars(room):
    """Whole cars of the film picture as yardsticks: [(depth in the measured unit, true distance, ray to the wheels)]. A car is about 1.55 m high, far more surely than any guessed distance."""
    import names; H, W = room['full'].shape[:2]; K = room['K']; D = room['depth_things']; N = room['names'] if 'names' in room else names.read(room.get('name', '')); out = []; dh, dw = D.shape
    for i, t in enumerate(room.get('things_found', room['things'])):
        if i >= len(N) or N[i][0][0].split(',')[0] != 'car' or N[i][0][1] < .8: continue
        t = np.asarray(t) > 0; ys, xs = np.where(t); hi = t.sum(0)[xs.min():xs.max() + 1]; tall = float(np.percentile(hi, 92)); long_ = np.ptp(xs) + 1
        if xs.min() < 4 or xs.max() > W - 5 or ys.max() > H - 5 or tall < .025 * W or not 1.05 < long_ / tall < 3.6 or t.sum() < .5 * tall * long_: continue      # cut by the edge, hidden or too far
        u = (xs.min() + xs.max()) / 2; v = np.percentile(ys, 99.5); d = float(np.median(D[(ys * dh // H), (xs * dw // W)])); out.append((d, 1.55 * K[1, 1] / tall, np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.])))
    return out

def far_curve(anchors, floor_, most=1.8):
    """The guessed distances fall short the further away things are. anchors: [(guessed metres, true metres)] of cars and people; returns (pivot, power): from the pivot on, metres = guessed * (guessed / pivot) ** (power - 1)."""
    p = max(4., 3. * floor_); a = [(np.log(g / p), np.log(t / g)) for g, t in anchors if g > 1.4 * p]
    if not a: return p, 1.
    x, y = np.array(a).T; return p, float(np.clip(1 + (x * y).sum() / ((x * x).sum() + .05), 1., most))

def stretched(d, curve): p, b = curve; return d * np.maximum(1., d / p) ** (b - 1)

def solve(room, kids=()):
    P = people(room, kids); L0 = level(room['up']); sure = (np.radians(2.5), np.radians(1.2))
    if room.get('use_lines'):                               # upright lines of the bare plate; tested and not better than people and floor (museum: verticals stand within 1 degree without them)
        import upright; u0 = L0.T @ np.array([0, -1., 0]); u, k = room.get('lines_up') or upright.up_from_lines(room['plate'], room['K'], u0); room['lines_up'] = (u, k)
        if k >= 40 and np.degrees(np.arccos(np.clip(u @ u0, -1, 1))) < 8: L0 = level_from_up(u); sure = (np.radians(.35), np.radians(.25))
    for p in P: ys = np.where(room['people'][p['i']].any(1))[0]; p['wide'] = head_width(room['people'][p['i']], int(np.percentile(np.where(room['people'][p['i']])[0], .2))) if not p['cut'] else 0; p['reach'] = float(room['K'][1, 1] * np.linalg.norm((L0 @ p['head'])[[0, 2]]))
    use = [p for p in P if not p['cut'] and not p['side'] and p['area'] > 1200]; n = len(use)
    def turn(dp, dr): a, b, c, d = np.cos(dp), np.sin(dp), np.cos(dr), np.sin(dr); return np.array([[1, 0, 0], [0, a, b], [0, -b, a]]) @ np.array([[c, d, 0], [-d, c, 0], [0, 0, 1]]) @ L0
    import bones; J = room['bones'] if 'bones' in room else bones.read(room.get('name', '')); pairs = touching(room, use); behind_ = stacked(room, use, pairs); flat = None
    for p in P: q = bones.distance(J[p['i']], room['K'], L0, 1.45 if p['child'] else 1.72) if p['i'] < len(J) else None; p['bones'] = None if q is None else (float(np.log(q[0])), .09 if q[1] >= 8 else .13 if q[1] >= 5 else .2, 1. if q[1] >= 8 else 2.5); p['bent'] = q is not None and bones.straight(J[p['i']], room['K'], L0, q[0]) is False
    for p in P:                                                # the bones and the width of the head tell the same distance: then it is sure, whatever the guessed distances say
        both = p['bones'] is not None and p['wide'] > 5 and abs(np.log(p['reach'] * HEAD / p['wide']) - p['bones'][0]) < .25; p['firm'] = 6. if both else 3.
        if both: p['bones'] = (p['bones'][0], min(p['bones'][1], .13), 1.)
    blind = floorless(room)                                  # the film shows no floor: the one in the clean picture is invented and measures nothing
    if blind and not use:                                    # a head at the picture's edge says nothing about the height, but the arms and the body are as long as ever
        for p in P:
            q = bones.distance(J[p['i']], room['K'], L0, 1.45 if p['child'] else 1.72, sure=1.8) if p['i'] < len(J) and p['bones'] is None else None; p['bones'] = p['bones'] if q is None else (float(np.log(q[0])), .15, 1.3)
        use = [p for p in P if p['bones'] and p['area'] > 1200]; n = len(use)
    if room.get('bare_depth') is not None and not blind:    # the floor as the clean picture's distances show it: the horizon and the camera's height
        import upright; flat = upright.ground(room['bare_depth'], room['K'], L0.T @ np.array([0, -1., 0]), room['full'].shape[:2])
    yard = cars(room) if room.get('outdoor') or room.get('open') else []
    slope = lambda L, r: (lambda q: q[1] / np.hypot(q[0], q[2]))(L @ r)
    def res(x, full=False):
        dp, dr, lh, ls = x[:4]; h, s = np.exp(lh), np.exp(ls); L = turn(dp, dr); e = [dp / sure[0], dr / sure[1]]; rows = []
        if flat: q = L @ flat[0]; e += [2.5 * np.arctan(np.degrees(v) / .8 / 2.5) for v in (q[2], q[0])] + [2. * np.arctan((lh - ls - np.log(flat[1])) / .15 / 2.)]
        elif room['floor'] and not blind: e.append((lh - ls - np.log(room['floor'])) / .8)
        if blind: e.append((lh - np.log(1.5)) / .5)            # a camera at eye level, unless the people say otherwise
        for p, ld in zip(use, x[4:]):
            D = np.exp(ld); H = h - D * slope(L, p['head']); t_ = (np.log(max(H, .05)) - np.log(1.45 if p['child'] else 1.72)) / (.10 if p['child'] or p['cut'] else .035 if not p['bent'] else .055 if H > 1.72 else .15); e.append(t_ if p['feet'] else 2.5 * np.arctan(t_ / 2.5)); x_ = ld - ls - np.log(p['z']); e.append(.7 * np.arctan(x_ / .35) + .35 * x_)      # a head near the horizon says nothing about the distance: then the measured one decides
            e.append(20. * max(0., np.log(max(H, .05) / 2.1)))    # nobody is a giant
            if p['bones']: d_ = ld - p['bones'][0]; e.append(p['firm'] * np.arctan(d_ / (p['bones'][1] * (1. if d_ > 0 else p['bones'][2])) / p['firm']))      # the length of arms, body and legs; whoever bends down is less tall, but not further away
            elif p['wide'] > 5: e.append(np.clip((ld - np.log(p['reach'] * HEAD / p['wide'])) / .22, -3, 3))      # a head is about as wide as any other
            if p['feet']: e.append((D * slope(L, p['foot']) - h) / .03)
            rows.append((p['i'], D, H))
        e += [4. * np.arctan((D_ * slope(L, u_) - h) / .2 / 4.) for _, D_, u_ in yard]      # the street the cars stand on goes on where the people stand
        e += [10. * max(0., .6 - (np.exp(x[4 + b]) - np.exp(x[4 + a]))) for a, b in behind_]
        e += [2.5 * np.arctan((x[4 + a] - x[4 + b] - r_) / w_ / 2.5) for a, b, r_, w_ in pairs]      # two people whose pictures touch: who is in front, and by how much, is seen far better than either distance
        return (L, h, s, rows) if full else np.array(e)
    best = None
    for h0 in (.3, .7, 1.2, 1.6, 2.2):
        s0 = 1.7 / np.median([p['z'] * (slope(L0, p['foot']) - slope(L0, p['head'])) for p in use if p['feet']] or [use[0]['z'] * .4]) if n else 1.62 / (room['floor'] or 1); starts = [[np.log(p['z'] * s0) for p in use]]
        if any(p['bones'] for p in use): starts.append([p['bones'][0] if p['bones'] else np.log(p['z'] * s0) for p in use])      # the guessed distances can be far off for somebody right in front of the camera
        for ld in starts:
            r = least_squares(res, np.r_[0, 0, np.log(h0), np.log(s0), ld], loss='linear')
            if best is None or r.cost < best.cost: best = r
    L, h, s, rows = res(best.x, True); d = {i: (D, H) for i, D, H in rows}; s = s if n or not blind else 3. / float(np.median(room['depth_things']))
    for p in P: p['D'], p['H'] = d.get(p['i'], (p['z'] * s, None))
    s0 = s; s = s if blind else floor_scale(room['depth_things'], room['K'], room['full'].shape[:2], L, h, s); behind(P, room, L, h, s); curve = far_curve([(d_ * s, D_) for d_, D_, _ in yard] + [(p['z'] * s, p['D']) for p in use if p['feet'] or p['bones']], h) if room.get('outdoor') or room.get('open') else (4., 1.); return dict(curve=curve, yard=yard, level=L, height=float(h), scale=float(s), by_people=float(s0), bare=float(h / flat[1]) if flat else float(s), people=P, cost=float(best.cost), tilt=[float(np.degrees(v)) for v in best.x[:2]])

def wall_behind(room, m, d, gap=.7):
    """In a close-up the depth picture often puts a person right onto the wall. Factor for the distances of the empty picture that leaves room for the body and a step behind it."""
    import cv2; k = 1.
    for p in m['people']:
        q = cv2.resize(room['people'][p['i']].astype(np.uint8), d.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        if q.sum() > 50: k = max(k, (p['D'] / np.linalg.norm((m['level'] @ p['head'])[[0, 2]]) + gap) / (float(np.percentile(d[q], 30)) * m['scale']))
    return min(k, 3.)

def floorless(room, least=.015):
    """A room filmed so closely that the picture shows no floor."""
    return room.get('floor_shown') is not None and room['floor_shown'] < least and not (room.get('outdoor') or room.get('open'))

def far_of(room, measured, m):
    """How far a thing is. Where the picture's edge hides its foot and the floor and the people disagree about the distances, the truth lies between the two: it cannot stand further than the floor that shows below it."""
    d = float(np.median(room['depth_things'][m]))
    for d_, D_, _ in measured.get('yard', ()):
        if abs(d_ / d - 1) < 1e-6: return D_                     # a car: its height tells
    if measured.get('curve', (4., 1.))[1] > 1: return float(stretched(d * measured['scale'], measured['curve']))
    s, p = measured['scale'], measured.get('by_people') or measured['scale']; return d * float(np.sqrt(s * p) if s > 1.6 * p and np.where(m.any(1))[0][-1] >= len(m) - 6 or s > 1.5 * p else s)

def floor_scale(D, K, size, L, h, s, least=.012, trust=1.6):
    """Metres per unit of the measured depth, read from the floor of that picture: its distance follows from the camera height alone. People only say how high the camera is."""
    import cv2
    H, W = size; dh, dw = D.shape; f = max(1, round(dw / 640)); D = D[::f, ::f].astype(np.float32); dh, dw = D.shape; u, v = np.meshgrid((np.arange(dw) + .5) * W / dw - .5, (np.arange(dh) + .5) * H / dh - .5); P = (np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) * D[..., None]) @ L.T; Q = cv2.GaussianBlur(P.astype(np.float32), (0, 0), 1.5); n = np.cross(cv2.Sobel(Q, cv2.CV_32F, 0, 1), cv2.Sobel(Q, cv2.CV_32F, 1, 0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; m = (np.abs(n[..., 1]) > .93) & (P[..., 1] > 0)
    if m.mean() < least: return s
    y = P[..., 1][m]; near = P[..., 2][m]; y = y[near <= np.percentile(near, 60)]; g = h / float(np.median(y)); a, b = np.percentile(y, [20, 80]); even = (b - a) / float(np.median(y))
    if even < .22 and g > s: trust = 6.                      # one clean plane under everything: with a long lens the distances around people are often far too short, the floor is not
    return float(np.clip(g, s / trust, s * trust))

def behind(P, room, L, h, s, body=.24, wall=.16):
    """Somebody whose feet a piece of furniture hides stands behind its front, with room for the furniture's wall and the own body. The height follows along the line of sight."""
    for p in P:
        if p['feet'] or p['H'] is None or p['box'][3] >= len(room['full']) - 6: continue      # cut by the picture's edge: nothing says who is in front
        x0, _, x1, y1 = p['box']; low = 0.
        for t in room['things']:
            part = t[min(len(t) - 1, y1 + 4):min(len(t), y1 + 60), x0:x1 + 1]
            if part.mean() > .3:
                rows, near = slice(min(len(t) - 1, y1 + 4), min(len(t), y1 + 60)), lambda D: float(np.percentile(D[rows, x0:x1 + 1][part], 25)); far = near(room['depth_things']) * s * np.linalg.norm((L @ p['foot'])[[0, 2]])
                low = max(low, min(far, p['D'] * near(room['depth_people']) / p['z'] if room['depth_people'].shape == t.shape else far) + wall + body)      # measured in metres, and against the person's own distance: whichever is nearer
        if low > p['D']: k = low / p['D']; p['H'] = h + (p['H'] - h) * k; p['D'] = low

if __name__ == '__main__':
    import pickle, sys; from pathlib import Path; R = Path(__file__).resolve().parent.parent; sys.stdout.reconfigure(encoding='utf-8')
    for n in sys.argv[1:]:
        r = pickle.loads((R / f'out/v3_{n}/saved.pkl').read_bytes())['room']; m = solve(r, kids(n)); print(n, f"camera {m['height']:.2f} m above the floor, tilt correction {m['tilt'][0]:.1f} {m['tilt'][1]:.1f} deg, scale {m['scale']:.2f}, misfit {m['cost']:.2f}")
        for p in m['people']: print('   person', p['i'], 'child' if p['child'] else 'adult', 'feet seen' if p['feet'] else 'feet hidden', 'at the side' if p['side'] else '', f"distance {p['D']:.1f} m, height {p['H'] and round(p['H'], 2)} m, depth model says {p['z'] * m['scale']:.1f} m", p['box'])
