"""Finds people (and furniture) in a picture: Mask R-CNN for the boxes, SAM 2.1 for clean outlines."""
import numpy as np, torch, torchvision, time
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
torch.cuda.is_bf16_supported = lambda *a, **k: False
NAMES = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta['categories']

class Finder:
    def __init__(self):
        from transformers import Sam2Model, Sam2Processor
        self.det = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_detections_per_img=60)
        self.det.load_state_dict(torch.load(ROOT / 'models/maskrcnn/v2.pth', weights_only=True)); self.det.eval().cuda()
        self.sam = Sam2Model.from_pretrained(ROOT / 'models/sam2', dtype=torch.float16).eval().cuda(); self.proc = Sam2Processor.from_pretrained(ROOT / 'models/sam2')

    @torch.inference_mode()
    def __call__(self, img, score=.6, wanted=('person',)):
        """Returns a list of dict(name, score, box, mask), nearest-looking (largest) first."""
        x = torch.from_numpy(np.array(img)).cuda().permute(2, 0, 1).float() / 255
        with torch.autocast('cuda', torch.float16): r = self.det([x])[0]
        ok = [i for i in range(len(r['scores'])) if r['scores'][i] > score and (wanted is None or NAMES[r['labels'][i]] in wanted)]
        if not ok: return []
        boxes = r['boxes'][ok].float().cpu(); rough = (r['masks'][ok, 0] > .5).cpu().numpy(); found = []
        for j in range(0, len(ok), 8):
            b = boxes[j:j + 8]; inp = self.proc(images=img, input_boxes=[b.tolist()], return_tensors='pt').to('cuda')
            inp['pixel_values'] = inp['pixel_values'].half()
            out = self.sam(**inp, multimask_output=True)
            m = self.proc.post_process_masks(out.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy() > 0
            q = out.iou_scores[0].float().cpu().numpy()
            for i in range(len(b)):
                R = rough[j + i]
                # SAM offers part/whole/more; take the one that agrees with the detector.
                agree = [(a & R).sum() / max(1, (a | R).sum()) for a in m[i]]; k = int(np.argmax(agree))
                mask = m[i][k] if agree[k] > .6 else R
                found.append(dict(name=NAMES[r['labels'][ok[j + i]]], score=float(r['scores'][ok[j + i]]), box=b[i].numpy(), mask=mask, agree=float(agree[k]), quality=float(q[i][k])))
        found.sort(key=lambda f: -f['mask'].sum()); out = []
        for f in found:          # The same person found twice is kept once.
            if all((f['mask'] & g['mask']).sum() < .6 * f['mask'].sum() for g in out if g['name'] == f['name']): out.append(f)
        return out

    @torch.inference_mode()
    def outline(self, img, rough):
        """A clean outline for a roughly known thing."""
        y, x = np.where(rough); box = [[[float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1)]]]; inp = self.proc(images=img, input_boxes=box, return_tensors='pt').to('cuda'); inp['pixel_values'] = inp['pixel_values'].half()
        out = self.sam(**inp, multimask_output=True); m = self.proc.post_process_masks(out.pred_masks.float().cpu(), inp['original_sizes'].cpu())[0].numpy()[0] > 0; like = [(a & rough).sum() / max(1, (a | rough).sum()) for a in m]; k = int(np.argmax(like)); return (m[k], like[k])

if __name__ == '__main__':
    import cv2, sys
    F = Finder(); tiles = []
    for p in sys.argv[1:]:
        im = Image.open(ROOT / p).convert('RGB'); t = time.perf_counter(); f = F(im, wanted=None, score=.5); torch.cuda.synchronize(); dt = time.perf_counter() - t
        print(p, f'{dt:.2f} s', [(g['name'], round(g['score'], 2), round(g['agree'], 2), int(g['mask'].sum())) for g in f], f'{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB', flush=True)
        a = np.array(im); rng = np.random.default_rng(2)
        for g in f:
            c = rng.integers(60, 255, 3); a[g['mask']] = a[g['mask']] * .45 + c * .55
            cv2.putText(a, g['name'], (int(g['box'][0]), int(g['box'][1]) + 24), 0, .9, (255, 255, 255), 2)
        tiles.append(cv2.resize(a, (960, 402)))
    if len(tiles) % 2: tiles.append(tiles[-1] * 0)
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])).save(ROOT / 'sheets/people.jpg', quality=88)
