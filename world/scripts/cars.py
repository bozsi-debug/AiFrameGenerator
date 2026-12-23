"""Which way a car points. The painter takes the back of a car for a front, and a left side for a right one, unless it is told; SigLIP2 (the same network as in ages.py) tells front from back on the car's whole picture.
python cars.py make = write the finished sentences once."""
import sys, cv2, numpy as np, torch
from gpu import ROOT
FILE = ROOT / 'models/siglip2/car.pt'
FRONT = ['the front of a car with headlights and a radiator grille', 'a photo of a car seen from the front', 'the front end of a car']
REAR = ['the rear of a car with tail lights and a license plate', 'a photo of a car seen from behind', 'the back end of a car with the trunk']

def make():
    from transformers import AutoModel; from tokenizers import Tokenizer
    src = str(ROOT / 'models/siglip2-src'); m = AutoModel.from_pretrained(src, dtype=torch.float32).eval(); t = Tokenizer.from_file(src + '/tokenizer.json'); t.enable_padding(length=64, pad_id=0)
    with torch.no_grad(): e = m.text_model(input_ids=torch.tensor([q.ids for q in t.encode_batch([w.lower() for w in FRONT + REAR])])).pooler_output
    torch.save(e / e.norm(dim=-1, keepdim=True), FILE)

@torch.no_grad()
def fronts(net, pics):
    """For every picture: above zero it shows a front, below a rear."""
    out = []
    for p in pics:
        s = max(p.shape[:2]); q = np.full((s, s, 3), 255, np.uint8); a, b = (s - p.shape[0]) // 2, (s - p.shape[1]) // 2; q[a:a + p.shape[0], b:b + p.shape[1]] = p; out.append(cv2.resize(q, (256, 256), interpolation=cv2.INTER_AREA if s > 256 else cv2.INTER_CUBIC))
    x = torch.tensor(np.stack(out).transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32, device=net.dev); e = net.net(pixel_values=x).pooler_output; e = e / e.norm(dim=-1, keepdim=True); l = e @ torch.load(FILE, weights_only=True).to(e).T * net.scale; n = len(FRONT); return (l[:, :n].max(1).values - l[:, n:].max(1).values).cpu().numpy()

def ahead(V, to, like, net):
    """The direction (x, z) the car points to. V: viewer axes, metres; to: from the car towards the film camera; like: its whole picture."""
    y = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1]); q = V[(y > .12) & (y < .42)][:, [0, 2]].astype(np.float32); box = cv2.boxPoints(cv2.minAreaRect(q)); a, b = box[1] - box[0], box[2] - box[1]; e = a if np.linalg.norm(a) > np.linalg.norm(b) else b; e = e / np.linalg.norm(e); t = np.array([to[0], to[2]]); t = t / np.linalg.norm(t); e = e if e @ t >= 0 else -e
    h = like.shape[1] // 2; whole, left, right = fronts(net, [like, like[:, :h], like[:, h:]]); r = np.array([t[1], -t[0]]); x = float(e @ r)      # the picture's right-hand side
    vote = whole * float(e @ t) + (right - left) / 2 * x; return (e if vote >= 0 else -e), float(vote)

def around(f, to):
    """The five looks at a car, each straight at one face: angle from the film camera and the request."""
    t = np.array([to[0], to[2]]); t = t / np.linalg.norm(t); side = np.array([f[1], -f[0]])      # looking at the front, `side` is at the right of the picture
    az = lambda d: float(np.degrees(np.arctan2(d[0] * t[1] - d[1] * t[0], d @ t))); return [(az(side), 'car_left'), (az(-side), 'car_right'), (az(-f), 'car_rear'), (az(f), 'car_front'), (('top', (float(f[0]), 0., float(f[1]))), 'car_top')]

if __name__ == '__main__' and 'make' in sys.argv: make()
