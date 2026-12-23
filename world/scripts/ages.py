"""Child or adult? The painter never draws on a child, so the program has to know without being told. SigLIP2 (vision half only) compares the picture of a person with fixed sentences.
python ages.py make = shrink the published model once (vision half in fp16 and the finished sentences); python ages.py NAME ... = what it says about the people of stored scenes."""
import sys, pickle, cv2, numpy as np, torch
from gpu import ROOT
HERE = ROOT / 'models/siglip2'
YOUNG = ['a photo of a child', 'a photo of a little boy', 'a photo of a little girl', 'a photo of a baby', 'a photo of a schoolchild', 'a photo of a teenager', 'a photo of a young boy seen from behind', 'a photo of a young girl seen from behind']
GROWN = ['a photo of an adult', 'a photo of a man', 'a photo of a woman', 'a photo of an old man', 'a photo of an old woman', 'a photo of a man in a suit', 'a photo of a woman in a dress', 'a photo of a man seen from behind', 'a photo of a woman seen from behind', 'a photo of a worker', 'a photo of a soldier']

def make():
    from transformers import AutoModel; from tokenizers import Tokenizer
    src = str(ROOT / 'models/siglip2-src'); m = AutoModel.from_pretrained(src, dtype=torch.float32).eval(); t = Tokenizer.from_file(src + '/tokenizer.json'); t.enable_padding(length=64, pad_id=0); x = torch.tensor([q.ids for q in t.encode_batch([w.lower() for w in YOUNG + GROWN])]); print(x[0, :10].tolist())
    with torch.no_grad(): e = m.text_model(input_ids=x).pooler_output; e = e / e.norm(dim=-1, keepdim=True)
    HERE.mkdir(exist_ok=True); torch.save(dict(config=m.config.vision_config.to_dict(), vision={k: v.half() for k, v in m.vision_model.state_dict().items()}, text=e, scale=float(m.logit_scale.exp()), young=len(YOUNG)), HERE / 'age.pt')

class Ages:
    def __init__(self):
        from transformers import SiglipVisionConfig, SiglipVisionModel
        x = torch.load(HERE / 'age.pt', weights_only=True); self.net = SiglipVisionModel(SiglipVisionConfig(**x['config'])).eval(); self.net.vision_model.load_state_dict(x['vision']); self.text, self.scale, self.young, self.dev = x['text'], x['scale'], x['young'], 'cpu'
    def to(self, dev): self.dev = dev; self.net.to(dev, torch.float32); self.text = self.text.to(dev); return self
    @torch.no_grad()
    def __call__(self, img, mask):
        """Share (0..1) for 'child' of the person under the mask: the whole figure and the upper part, each with and without its surroundings; the most childlike look counts."""
        ys, xs = np.where(mask); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; looks = []
        for low in (y1, min(y1, y0 + max(int(1.1 * (x1 - x0)), (y1 - y0) // 3))):
            for alone in (False, True):
                s = int(1.12 * max(x1 - x0, low - y0)); cx, cy = (x0 + x1) // 2, (y0 + low) // 2; a, b = cx - s // 2, cy - s // 2; c = np.full((s, s, 3), 127, np.float32); u0, v0, u1, v1 = max(a, 0), max(b, 0), min(a + s, img.shape[1]), min(b + s, img.shape[0]); part = img[v0:v1, u0:u1].astype(np.float32)
                if alone: k = cv2.GaussianBlur(mask[v0:v1, u0:u1].astype(np.float32), (0, 0), 1.)[..., None]; part = part * k + 127 * (1 - k)
                c[v0 - b:v1 - b, u0 - a:u1 - a] = part; looks.append(cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA if s > 256 else cv2.INTER_CUBIC))
        x = torch.tensor(np.stack(looks).transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32, device=self.dev); e = self.net(pixel_values=x).pooler_output; e = e / e.norm(dim=-1, keepdim=True); p = (e @ self.text.T * self.scale).softmax(-1)[:, :self.young].sum(-1); return p.cpu().numpy()

def look(name, r, net):
    """Numbers of the people the painter must not touch, kept as out/young_NAME.json. On 41 people of three films every child and pupil got .47 or more, every plain adult .24 or less."""
    import json; score = [round(float(net(r['full'], m).mean()), 3) for m in r['people']]; young = [i for i, s in enumerate(score) if s >= .4]; (ROOT / f'out/young_{name}.json').write_text(json.dumps(dict(young=young, score=score))); return young

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.argv[1] == 'make': make(); sys.exit()
    net = Ages()
    for n in sys.argv[1:]:
        r = pickle.loads((ROOT / f'out/saved_{n}.pkl').read_bytes())['room']; print(n, 'children:', look(n, r, net))
        for i, m in enumerate(r['people']): q = net(r['full'], m); print(n, i, int(m.sum()), np.round(q, 2), flush=True)
