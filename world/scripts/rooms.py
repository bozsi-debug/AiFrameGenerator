"""What kind of room the film shows: SigLIP2 (the same network as in ages.py) compares the whole film picture with fixed sentences. The painter then goes on in that style.
python rooms.py make = write the finished sentences once; python rooms.py NAME ... = what it says about stored scenes."""
import sys, pickle, cv2, numpy as np, torch
from gpu import ROOT
FILE = ROOT / 'models/siglip2/room.pt'
ROOMS = dict(
    spot_home=['a room in a family house', 'a kitchen at home', 'a living room with furniture', 'a bedroom', 'a dining room in a house', 'a hallway of an apartment'],
    spot_hall=['a grand hall of a palace', 'a museum gallery', 'a marble lobby with columns', 'a church interior', 'a stately room with wood panelling', 'a theatre or an opera house'],
    spot_modern=['a modern office', 'a hospital corridor', 'a laboratory', 'an airport terminal', 'a modern conference room', 'a supermarket'],
    spot_works=['a warehouse', 'a factory hall', 'a workshop with machines', 'a hangar', 'a garage', 'an abandoned industrial building'],
    spot_rustic=['an old barn', 'a cellar with stone walls', 'an old tavern', 'a ruined old house', 'a prison cell', 'a room with bare brick walls'])

def make():
    from transformers import AutoModel; from tokenizers import Tokenizer
    src = str(ROOT / 'models/siglip2-src'); m = AutoModel.from_pretrained(src, dtype=torch.float32).eval(); t = Tokenizer.from_file(src + '/tokenizer.json'); t.enable_padding(length=64, pad_id=0)
    with torch.no_grad(): e = m.text_model(input_ids=torch.tensor([q.ids for q in t.encode_batch(['a photo of ' + w for k in ROOMS for w in ROOMS[k]])])).pooler_output
    torch.save(e / e.norm(dim=-1, keepdim=True), FILE)

@torch.no_grad()
def kind(net, pics):
    """Share (0..1) of every kind of room; the pictures (the film, and the same place without its people) count alike."""
    out = []
    for p in pics:                                           # the whole picture and its two halves: a wide film picture shrinks a lot
        h, w = p.shape[:2]; out += [cv2.resize(q, (256, 256), interpolation=cv2.INTER_AREA) for q in (p, p[:, :int(w * .6)], p[:, int(w * .4):])]
    x = torch.tensor(np.stack(out).transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32, device=net.dev); e = net.net(pixel_values=x).pooler_output; e = e / e.norm(dim=-1, keepdim=True); l = (e @ torch.load(FILE, weights_only=True).to(e).T * net.scale).softmax(-1).mean(0).cpu().numpy(); k = 0; r = {}
    for n in ROOMS: r[n] = float(l[k:k + len(ROOMS[n])].sum()); k += len(ROOMS[n])
    return r

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.argv[1] == 'make': make(); sys.exit()
    from ages import Ages; net = Ages()
    for n in sys.argv[1:]:
        r = pickle.loads((ROOT / f'out/saved_{n}.pkl').read_bytes())['room']; b = cv2.imread(str(ROOT / f'out/bare_{n}.png')); print(f'{n:12s}', {k[5:]: round(v, 2) for k, v in kind(net, [r['full']] + ([b[..., ::-1].copy()] if b is not None else [])).items()}, flush=True)
