"""Writes one finished room with its people and objects as a file for the viewer."""
import base64, json, cv2, numpy as np
b64 = lambda b: base64.b64encode(b).decode()
def jpg(a, q=92): return b64(cv2.imencode('.jpg', np.asarray(a).clip(0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())

def shadows(bodies, floor, half=10., n=1024):
    """Soft darkening of the floor under and beside every body. floor = its height in world axes (negative)."""
    s = np.zeros((n, n), np.float32); k = n / (2 * half)
    for b in bodies:
        F = b['V'][b['tri']]
        for top, wide, a in ((.12, 2.5, .75), (.6, 9, .5), (2.2, 26, .38)):
            f = F[(F[..., 1].min(1) - floor) < top]; m = np.zeros((n, n), np.uint8)
            if len(f): cv2.fillPoly(m, list(((f[..., [0, 2]] + half) * k).round().astype(np.int32)), 1); s = 1 - (1 - s) * (1 - a * cv2.GaussianBlur(m.astype(np.float32), (0, 0), wide * k / 51.2))
    return (s.clip(0, 1) * 255).astype(np.uint8), half

def mirrors(M, half, n, soft=.35):
    """Where the floor mirrors the room (255): not where the film's own picture lies, which already shows what it mirrors. Seen like the shadows."""
    s = M.W; k = float(M.ppm[s]); lo = np.asarray(M.lo, float); film = (M.conf[s] > .9).float().cpu().numpy(); at = (np.arange(n) + .5) / n * 2 * half - half; x, z = np.meshgrid(at, at); m = cv2.remap(film, ((x - lo[0]) * k).astype(np.float32), ((-z - lo[1]) * k).astype(np.float32), cv2.INTER_LINEAR, borderValue=0); return (255 * (1 - cv2.GaussianBlur(m, (0, 0), soft * n / (2 * half)))).astype(np.uint8)

def people(bodies):
    out = []
    for b in bodies:
        pics, maps, w = b['sides']; w = np.pad(w[:, :7], ((0, 0), (0, 8 - min(7, w.shape[1])))); w[:, 7] = (np.asarray(b.get('unseen', b['own'])) * 255).clip(0, 255).astype(np.uint8)      # the last place says what the film does not show at all
        out.append(dict(thing=b['kind'] != 'person', walk=bool(b.get('walk')), pos=b64(b['V'].astype('<f4').tobytes()), uv=b64((b['uv'] * 65535).clip(0, 65535).astype('<u2').tobytes()), col=b64(np.c_[b['col'], b['own'] * 255].clip(0, 255).astype(np.uint8).tobytes()), idx=b64(b['tri'].astype('<u4').tobytes()), image=jpg(b['film'], 95), sides=[jpg(p, 93) for p in pics], maps=[np.asarray(m).ravel().tolist() for m in maps], wts=b64(w.clip(0, 255).astype(np.uint8).tobytes())))
    return out

def register(path, name, title):
    """The viewer's list of scenes; it loads a scene only when it is picked."""
    f = path.parent / 'list.js'; have = json.loads(f.read_text('utf-8')[5:]) if f.exists() else []; have = [x for x in have if x['name'] != name and (path.parent / f"{x['name']}.js").exists()] + [dict(name=name, title=title)]; f.write_text('LIST=' + json.dumps(have, ensure_ascii=False), 'utf-8')

def write(path, name, title, film, K, level, M, bodies, info, gloss=None):
    """M = the finished Room; bodies as figures.build returns them (world axes: x right, y up, z towards the viewer)."""
    H, W = film.shape[:2]; tex = [t.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy() for t in M.tex]; reach = max([10.] + [float(np.abs(b['V'][:, [0, 2]]).max()) + 1.5 for b in bodies]); rest = isinstance(gloss, dict) and gloss.get('rest'); reach = max(reach, 24.) if rest else reach; dark, half = shadows(bodies, -M.h, reach, n=2048 if reach > 15 else 1024)
    out = people(bodies)
    s = dict(name=name, title=title, height=M.h, top=M.top, corners=M.c.tolist(), lo=np.asarray(M.lo).tolist(), size=np.asarray(M.size).tolist(), columns=[dict(c=c.tolist(), r=r, line=M.line[i], square=M.square[i], turn=M.turn[i], image=jpg(tex[M.W + 2 + i], 94)) for i, (c, r) in enumerate(M.cols)], walls=[jpg(t, 94) for t in tex[:M.W]], floor=jpg(tex[M.W], 94), ceiling=jpg(tex[M.W + 1], 92),
        film=jpg(film, 96), K=[K[0, 0] / W, K[1, 1] / H, (K[0, 2] + .5) / W, (K[1, 2] + .5) / H], aspect=W / H, level=np.asarray(level).ravel().tolist(), shadow=jpg(np.stack([dark, mirrors(M, half, len(dark)) if rest else np.full_like(dark, 255), dark], -1), 94), half=half, gloss=gloss or 0, bodiesData=out, info=info)
    path.parent.mkdir(exist_ok=True, parents=True); path.write_text('addScene(' + json.dumps(s, default=float) + ')', 'utf-8'); register(path, name, title); return path.stat().st_size / 2**20

def grey(a, q=90): return b64(cv2.imencode('.jpg', np.asarray(a).clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())

def open_air(path, name, title, film, K, level, p, bodies, info):
    """A place under the open sky: p as openair.build returns it (level frame, y down); bodies stand on its ground already (world axes)."""
    import pieces; H, W = film.shape[:2]; flip = np.array([1, -1, -1], np.float32); half = 24.
    level_ = [dict(b, V=np.c_[b['V'][:, 0], b['V'][:, 1] + pieces.ground_at(p['ground'], p['info'], b['V'][:, 0], -b['V'][:, 2]), b['V'][:, 2]]) for b in bodies]      # heights above the ground right below
    dark, half = shadows(level_, 0., half, n=2048); cards = [dict(kind=c['kind'], far=c['far'], axis=[c['axis'][0], -c['axis'][1]] if c.get('axis') else None, pos=b64((c['V'] * flip).astype('<f4').tobytes()), uv=b64((c['uv'] * 65535).clip(0, 65535).astype('<u2').tobytes()), idx=b64(c['tri'].astype('<u4').tobytes()), image=jpg(c['image'], 93), alpha=grey(c['alpha']), tufts=b64((c['tufts'] * np.array([1, -1, -1, 1, 1, 1, 1, 1, 1], np.float32)).astype('<f4').tobytes()) if c.get('tufts') is not None and len(c['tufts']) else None) for c in p['cards']]
    s = dict(name=name, title=title, open=True, height=p['height'], top=0, corners=p['area'], columns=[], film=jpg(film, 96), K=[K[0, 0] / W, K[1, 1] / H, (K[0, 2] + .5) / W, (K[1, 2] + .5) / H], aspect=W / H, level=np.asarray(level).ravel().tolist(), shadow=jpg(np.stack([dark, np.full_like(dark, 255), dark], -1), 94), half=half, gloss=0, bodiesData=people(bodies), info=info,
        cards=cards, dome=jpg(p['dome'], 93), up=pieces.UP, down=pieces.DOWN, ground=dict(y=b64(np.asarray(p['ground'], '<f4').tobytes()), n=int(p['ground'].shape[0]), cell=p['info']['cell'], reach=p['info']['reach'], near=jpg(p['near'], 92), nearReach=p['near_reach'], wide=jpg(p['wide'], 90), seen=grey(p['seen']), grass=grey(p['grass']) if p.get('grass') is not None else None))
    path.parent.mkdir(exist_ok=True, parents=True); path.write_text('addScene(' + json.dumps(s, default=float) + ')', 'utf-8'); register(path, name, title); return path.stat().st_size / 2**20
