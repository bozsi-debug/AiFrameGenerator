"""What the things of a scene are called (EoMT, ADE20K classes): a covered table is not a heap of sand, and a car is no furniture."""
import json, numpy as np, cv2, torch
from gpu import ROOT
FURNITURE = {'table', 'desk', 'coffee table', 'pool table', 'counter', 'countertop', 'chair', 'armchair', 'swivel chair', 'seat', 'stool', 'sofa', 'ottoman', 'bench', 'bed', 'cradle', 'cabinet', 'chest of drawers', 'wardrobe', 'bookcase', 'shelf', 'buffet', 'case', 'box', 'refrigerator', 'stove', 'oven', 'dishwasher', 'sink', 'bathtub', 'toilet', 'washer', 'computer', 'crt screen', 'monitor', 'television', 'piano', 'fireplace', 'bar', 'kitchen island', 'stage', 'pedestal', 'base', 'lamp', 'vase', 'pot', 'flower', 'plant'}
CAR = {'car', 'bus', 'truck', 'van'}
VEHICLE = {'car', 'bus', 'truck', 'van', 'minibike', 'bicycle', 'boat', 'ship', 'airplane'}

def look(name, r, net):
    """For every thing its three most likely names with their shares; kept in out/names_NAME.json."""
    img = r['furnished']; c = net.classes(img)[:].float(); h, w = c.shape[1:]; out = []
    for m in r['things']:
        q = cv2.resize(np.asarray(m).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); q = torch.from_numpy(q).to(c.device); s = (c * q).sum((1, 2)); s = s / s.sum().clamp(min=1e-6); v, i = s.topk(3); out.append([[net.names[int(k)], round(float(x), 2)] for x, k in zip(v, i)])
    (ROOT / f'out/names_{name}.json').write_text(json.dumps(out), 'utf-8'); return out

def read(name):
    f = ROOT / f'out/names_{name}.json'; return json.loads(f.read_text('utf-8')) if name and f.exists() else []

GROUND = {'road', 'sidewalk', 'grass', 'earth', 'path', 'floor', 'dirt track', 'field', 'sand', 'runway', 'land', 'rug'}
SEAT = {'chair', 'armchair', 'swivel chair', 'seat', 'stool', 'sofa', 'ottoman', 'bench'}

def share(room, i, kinds):
    """How much of thing i is of these kinds (0 when nothing is known)."""
    N = room['names'] if 'names' in room else read(room.get('name', '')); return sum(s for n, s in N[i] if any(x.strip() in kinds for x in n.split(',')) or n.split(',')[0].split(';')[0].strip() in kinds) if i < len(N) else 0.
