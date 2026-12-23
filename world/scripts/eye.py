"""Judges how well a painted surrounding belongs to the film picture (DINOv2, Apache-2.0)."""
import numpy as np, torch, cv2
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
class Eye(torch.nn.Module):
    def __init__(self):
        super().__init__(); from transformers import Dinov2Model
        self.net = Dinov2Model.from_pretrained(ROOT / 'models/triposg/image_encoder_dinov2', dtype=torch.float16).eval()
    @torch.inference_mode()
    def __call__(self, img, hole):
        """Mean likeness of the painted patches to the best matching film patches, 0 to 1."""
        n = 37; x = cv2.resize(img, (n * 14, n * 14), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; x = (x - [.485, .456, .406]) / [.229, .224, .225]; p = next(self.net.parameters()); f = self.net(torch.from_numpy(x).to(p.device, p.dtype).permute(2, 0, 1)[None]).last_hidden_state[0, 1:].float(); f = f / f.norm(dim=1, keepdim=True)
        h = torch.from_numpy(cv2.resize(hole.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)).to(p.device).reshape(-1); a, b = f[h > .95], f[h < .05]
        return float((a @ b.T).amax(1).mean()) if len(a) and len(b) else 0.

    @torch.inference_mode()
    def alike(self, a, b):
        """How much two pictures show the same material, 0 to 1: the kinds of patches in one against those in the other, brightness left out."""
        n = 32; out = []
        for img in (a, b): x = cv2.resize(img.astype(np.float32), (n * 14, n * 14), interpolation=cv2.INTER_AREA); x = (x * (110 / max(float(x.mean()), 1))).clip(0, 255) / 255; x = (x - [.485, .456, .406]) / [.229, .224, .225]; p = next(self.net.parameters()); f = self.net(torch.from_numpy(x).to(p.device, p.dtype).permute(2, 0, 1)[None]).last_hidden_state[0, 1:].float(); out.append(f / f.norm(dim=1, keepdim=True))
        s = out[0] @ out[1].T; return float(.5 * s.amax(1).mean() + .5 * s.amax(0).mean())
