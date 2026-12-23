"""What every pixel shows: sky, ground, building, plant, thing ... (EoMT-L on DINOv2, ADE20K, MIT; models/eomt, revision aeb262f5)."""
import os; os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
import cv2, json, numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from vram import patient
ROOT = Path(__file__).resolve().parent.parent
GROUPS = dict(sky='sky', ground='floor road grass sidewalk earth field sand rug path runway|dirt track|land', water='water sea river lake swimming pool|waterfall', far='mountain hill', plant='tree plant palm flower', build='wall building windowpane door house skyscraper hovel tower awning canopy bridge step stairs stairway booth screen door|grandstand|pier|ceiling|escalator|bar', thin='fence railing bannister column signboard pole streetlight flag traffic light|rock|ashcan|sculpture|fountain|bench|base|poster|crt screen|bulletin board', person='person animal')
ORDER = ['sky', 'ground', 'water', 'far', 'plant', 'build', 'thin', 'person', 'thing']

def table():
    """Group of each of the 150 classes."""
    names = {int(k): v.strip() for k, v in json.loads((ROOT / 'models/eomt/config.json').read_text())['id2label'].items()}; out = np.full(150, ORDER.index('thing'))
    for g, words in GROUPS.items():
        parts = words.split('|'); ones = [w for p in parts for w in ([p] + p.split())]
        for i, n in names.items():
            if i < 150 and any(n == w or n.split(',')[0].split(';')[0].strip() == w for w in ones): out[i] = ORDER.index(g)
    return out, names

class Kinds(torch.nn.Module):
    def __init__(self):
        super().__init__(); from transformers import EomtForUniversalSegmentation, logging; logging.disable_progress_bar()
        self.net = EomtForUniversalSegmentation.from_pretrained(ROOT / 'models/eomt', dtype=torch.float16).eval(); self.group, self.names = table()
    @torch.inference_mode()
    def classes(self, img, sizes=(512, 896)):
        """Share of each class in every pixel (150, h, w) at a quarter of the largest size, from overlapping square windows at several sizes."""
        H, W = img.shape[:2]; p = next(self.net.parameters()); h, w = (round(x * sizes[-1] / H / 4) for x in (H, W)); total = torch.zeros(150, h, w, device=p.device)
        for s in sizes:
            k = s / min(H, W); a, b = (max(512, round(q * k / 4) * 4) for q in (H, W)); x = cv2.resize(img, (b, a), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC).astype(np.float32) / 255; x = torch.from_numpy(((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)).to(p.device, p.dtype); sums, n = torch.zeros(150, a // 4, b // 4, device=p.device), torch.zeros(1, a // 4, b // 4, device=p.device); g = torch.hann_window(130, periodic=False, device=p.device)[1:-1]; g = g[:, None] * g[None] + .02
            ys, xs = (sorted({round(q / 4) * 4 for q in np.linspace(0, n_ - 512, max(1, int(np.ceil((n_ - 512) / 340)) + 1))}) for n_ in (a, b)); spots = [(y, x_) for y in ys for x_ in xs]
            for i in range(0, len(spots), 4):
                o = self.net(pixel_values=torch.stack([x[:, y:y + 512, q:q + 512] for y, q in spots[i:i + 4]])); c = o.class_queries_logits.float().softmax(-1)[..., :150]; m = F.interpolate(o.masks_queries_logits.float(), (128, 128), mode='bilinear').sigmoid(); r = torch.einsum('bqc,bqhw->bchw', c, m)
                for (y, q), z in zip(spots[i:i + 4], r): u, v = min(y // 4, a // 4 - 128), min(q // 4, b // 4 - 128); sums[:, u:u + 128, v:v + 128] += z * g; n[:, u:u + 128, v:v + 128] += g
            total += F.interpolate((sums / n)[None], (h, w), mode='bilinear')[0] * (1. if s == sizes[0] else .8)
        return total / total.sum(0, keepdim=True).clamp(min=1e-6)
    @patient
    def __call__(self, img, sizes=(512, 896), sharp=True):
        """Group of every pixel (numbers of ORDER) and the shares of the groups (9, H, W), their borders drawn along the borders in the picture."""
        c = self.classes(img, sizes); g = torch.stack([c[torch.as_tensor(self.group == i, device=c.device)].sum(0) for i in range(len(ORDER))]).cpu().numpy(); H, W = img.shape[:2]; k = min(1., 1100 / W); a, b = round(H * k), round(W * k); g = np.stack([cv2.resize(x, (b, a), interpolation=cv2.INTER_LINEAR) for x in g])
        if sharp: small = cv2.resize(img, (b, a), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; g = np.stack([guided(small, x, 8, 2e-4) for x in g]).clip(0, 1)
        g = g / np.maximum(g.sum(0), 1e-6); return cv2.resize(g.argmax(0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), g, self.names, c

def guided(I, p, r, eps):
    """Guided filter with a colour picture as the guide: the mask follows its edges."""
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1)); mi, mp = box(I), box(p); cov = np.stack([box(I[..., i] * p) - mi[..., i] * mp for i in range(3)], -1); S = np.zeros(I.shape[:2] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3): S[..., i, j] = box(I[..., i] * I[..., j]) - mi[..., i] * mi[..., j] + (eps if i == j else 0)
    a = np.linalg.solve(S, cov[..., None])[..., 0]; b = mp - (a * mi).sum(-1); return (np.stack([box(a[..., i]) for i in range(3)], -1) * I).sum(-1) + box(b)

OPEN = 'sky tree road grass sidewalk earth mountain plant sea field sand path river hill palm bridge building house skyscraper rock land runway lake waterfall hovel streetlight pole van truck bus car|dirt track'
SHUT = 'floor ceiling cabinet curtain lamp table chandelier sofa bed shelf rug painting sconce radiator bookcase fireplace mirror armchair desk chair counter windowpane'
GROUND = 'floor|rug|earth|road|sidewalk|path|stairs|step|grass|field|sand|dirt track'
def floor_share(c, names):
    """The part of the picture that shows a floor or ground."""
    t = c.argmax(0); return float(sum((t == k).float().mean() for k in range(150) if names[k] in GROUND.split('|')))

def outside(c, names):
    """Is this an outdoor place? Weighs what only stands outdoors against what only stands in rooms; plain walls and people say nothing."""
    top = torch.bincount(c.argmax(0).ravel(), minlength=150).float(); top = (top / top.sum()).tolist(); a, b = ([w for p in x.split('|') for w in ([p] if ' ' in p and p == 'dirt track' else p.split())] for x in (OPEN, SHUT)); o, i = sum(top[k] for k in range(150) if names[k] in a), sum(top[k] for k in range(150) if names[k] in b); return o / max(o + i, 1e-6), o, i

COLORS = np.array([(120, 190, 255), (150, 130, 90), (30, 90, 200), (150, 150, 190), (40, 150, 50), (190, 90, 60), (240, 220, 40), (255, 0, 160), (0, 230, 230)], np.uint8)
if __name__ == '__main__':
    import sys, time; from pathlib import Path as P_; net = Kinds().cuda(); rows = []
    for n in sys.argv[1:]:
        im = cv2.imread(str(sorted((ROOT / 'clips' / n).glob('*.png'))[-1]))[..., ::-1].copy(); t = time.time(); k, g, names, c = net(im); torch.cuda.synchronize(); top = torch.bincount(c.argmax(0).ravel(), minlength=150).float(); top = top / top.sum(); print(n, 'outside %.2f (%.2f %.2f)' % outside(c, names), f'{time.time() - t:.1f} s', ', '.join(f'{names[int(i)]} {float(top[i]):.0%}' for i in top.argsort(descending=True)[:14] if top[i] > .004)); s = (960, round(960 * im.shape[0] / im.shape[1])); x = cv2.resize((im * .45 + COLORS[k] * .55).astype(np.uint8), s, interpolation=cv2.INTER_AREA); rows.append(np.vstack([x, np.zeros((516 - s[1], 960, 3), np.uint8)]) if s[1] < 516 else x[:516])
    cv2.imwrite('sheets/kinds.jpg', np.vstack([np.hstack((rows + [rows[0] * 0])[i:i + 2]) for i in range(0, len(rows), 2)])[..., ::-1])
