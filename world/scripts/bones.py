"""How far is somebody whose feet the picture does not show? Shoulders, arms, body and legs have known lengths; a bone turned towards the camera only looks shorter, never longer, so the longest-looking ones tell the distance.
Joints from torchvision's Keypoint R-CNN (BSD-3-Clause; keypointrcnn_resnet50_fpn_coco-fc266e95.pth). python bones.py NAME ..."""
import json, sys, cv2, numpy as np
from gpu import ROOT
FILE = ROOT / 'models/keypoint/keypointrcnn_resnet50_fpn_coco-fc266e95.pth'
# Between two joints, metres, for somebody 1.72 m tall (share of the height after Drillis and Contini). COCO order: nose, eyes, ears, shoulders 5 6, elbows 7 8, wrists 9 10, hips 11 12, knees 13 14, ankles 15 16.
BONES = [(5, 6, .36), (5, 7, .31), (6, 8, .31), (7, 9, .26), (8, 10, .26), (5, 11, .50), (6, 12, .50), (5, 12, .56), (6, 11, .56), (11, 13, .42), (12, 14, .42), (13, 15, .42), (14, 16, .42), (3, 4, .155)]

class Joints:
    def __init__(self):
        import torch, torchvision; self.net = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=1000, max_size=1900, box_detections_per_img=40); self.net.load_state_dict(torch.load(FILE, weights_only=True)); self.net.eval(); self.dev = 'cpu'
    def to(self, dev): self.dev = dev; self.net.to(dev); return self
    def __call__(self, img):
        """All people in a picture: (box, score, joints (17, 3): x, y, how sure)."""
        import torch
        with torch.no_grad(): q = self.net([torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255).to(self.dev)])[0]
        return [(b, float(s), np.concatenate([k[:, :2], z[:, None]], 1)) for b, s, k, z in zip(q['boxes'].cpu().numpy(), q['scores'].cpu().numpy(), q['keypoints'].cpu().numpy(), q['keypoints_scores'].cpu().numpy()) if s > .6]

def look(name, r, net):
    """Joints of every person of a scene, kept as out/bones_NAME.json; joints beside the person's outline are not theirs."""
    found = net(r['full']); H, W = r['full'].shape[:2]; out = []
    for m in r['people']:
        near = cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0; ys, xs = np.where(m); box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float); best = None
        for b, s, k in found:
            w = max(0, min(b[2], box[2]) - max(b[0], box[0])) * max(0, min(b[3], box[3]) - max(b[1], box[1])); same = w / ((b[2] - b[0]) * (b[3] - b[1]) + (box[2] - box[0]) * (box[3] - box[1]) - w); x, y = k[:, 0].astype(int).clip(0, W - 1), k[:, 1].astype(int).clip(0, H - 1); on = near[y, x]; q = same + (on & (k[:, 2] > 3)).mean()
            if same > .4 and (best is None or q > best[0]): best = q, np.where(on[:, None], k, k * [1, 1, 0])
        out.append([] if best is None else np.round(best[1], 1).tolist())
    (ROOT / f'out/bones_{name}.json').write_text(json.dumps(out)); return out

def read(name): f = ROOT / f'out/bones_{name}.json'; return json.loads(f.read_text()) if f.exists() else []

HEAD = [(0, 3, .125), (0, 4, .125), (1, 3, .095), (2, 4, .095)]      # nose and eyes to the ears: they tell the distance of a head seen from the side when the body is hidden
def distance(joints, K, level, tall=1.72, sure=4.):
    """Horizontal distance (metres) that the bones speak for, and how many bones did; None when fewer than three are seen."""
    if not len(joints): return None
    q = np.asarray(joints, float); d = np.stack([(q[:, 0] - K[0, 2]) / K[0, 0], (q[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(q))], -1); d /= np.linalg.norm(d, axis=1, keepdims=True); out = []; hidden = sum(min(q[a, 2], q[b, 2]) >= sure for a, b, _ in BONES) < 3
    for a, b, l in BONES + HEAD * int(hidden):
        if min(q[a, 2], q[b, 2]) < sure: continue
        half = np.arccos(np.clip(d[a] @ d[b], -1, 1)) / 2; e = level @ (d[a] + d[b]); e /= np.linalg.norm(e)
        if half > 1e-4: out.append(l * tall / 1.72 / 2 / np.tan(half) * np.hypot(e[0], e[2]))
    if len(out) < 3: return None
    out = np.sort(out); return float(np.mean(out[:3]) if len(out) < 6 else np.mean(out[1:4])), len(out)

def straight(joints, K, level, dist, sure=4.):
    """Does the body stand upright, as far as it is seen? True, False, or None when shoulders or hips are not seen."""
    if not len(joints): return None
    q = np.asarray(joints, float); mid = lambda a, b: q[a, :2] * (q[a, 2] >= sure) + q[b, :2] * (q[b, 2] >= sure) if (q[a, 2] >= sure) != (q[b, 2] >= sure) else (q[a, :2] + q[b, :2]) / 2 if q[a, 2] >= sure else None
    def part(a, b, length):                                  # seen length against the true one, measured along the upright direction of the place
        ray = lambda p: (lambda v: v / np.hypot(v[0], v[2]))(level @ np.array([(p[0] - K[0, 2]) / K[0, 0], (p[1] - K[1, 2]) / K[1, 1], 1.])) * dist
        return (ray(b)[1] - ray(a)[1]) / length
    a, b, c = mid(5, 6), mid(11, 12), mid(15, 16)
    if a is None or b is None: return None
    return bool(part(a, b, .50) > .84 and (c is None or part(b, c, .84) > .84))

if __name__ == '__main__':
    import pickle; sys.stdout.reconfigure(encoding='utf-8'); net = Joints()
    for n in sys.argv[1:]: r = pickle.loads((ROOT / f'out/saved_{n}.pkl').read_bytes())['room']; b = look(n, r, net); print(n, [sum(k[2] > 4 for k in p) for p in b])
