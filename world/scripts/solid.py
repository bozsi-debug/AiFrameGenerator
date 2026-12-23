"""The network that gives a body its shape: from a picture to 2048 tokens that describe a solid, and from these to inside or outside for any place in space.
Our own code for the published weights of TripoSG (VAST-AI-Research, MIT). The original program is not used, because parts of it stand under licenses that do not apply in the European Union."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class Level(nn.LayerNorm):
    """Layer norm, always computed in full precision."""
    def forward(self, x): return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(x.dtype)

class Attend(nn.Module):
    """Attention to the tokens themselves or, with `source`, to others of that width. even: questions and keys are brought to one length first."""
    def __init__(self, width, heads, source=None, even=False):
        super().__init__(); self.heads = heads; self.q, self.k, self.v = nn.Linear(width, width, False), nn.Linear(source or width, width, False), nn.Linear(source or width, width, False); self.out = nn.Linear(width, width)
        if even: self.gain_q, self.gain_k = nn.Parameter(torch.ones(width // heads)), nn.Parameter(torch.ones(width // heads))
    def forward(self, x, y=None):
        y = x if y is None else y; part = lambda t: t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2); q, k, v = part(self.q(x)), part(self.k(y)), part(self.v(y))
        if hasattr(self, 'gain_q'): one = lambda t, g: (t * torch.rsqrt(t.float().square().mean(-1, keepdim=True) + 1e-6)).to(g.dtype) * g; q, k = one(q, self.gain_q), one(k, self.gain_k)
        return self.out(F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype)).transpose(1, 2).flatten(2).to(x.dtype))

class Think(nn.Sequential):
    def __init__(self, width): super().__init__(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

class Layer(nn.Module):
    """One step: join with an earlier state (back), look at itself, look at the picture (source), think."""
    def __init__(self, width, heads, source=None, even=False, back=False, itself=True, level_source=False):
        super().__init__(); self.think, self.level_think = Think(width), Level(width)
        if itself: self.own, self.level_own = Attend(width, heads, even=even), Level(width)
        if source: self.other, self.level_other = Attend(width, heads, source, even), Level(width)
        if level_source: self.level_source = Level(source)
        if back: self.join, self.level_join = nn.Linear(2 * width, width), Level(width)
    def forward(self, x, y=None, back=None):
        if back is not None: x = self.level_join(self.join(torch.cat([back, x], -1)))
        if hasattr(self, 'own'): x = x + self.own(self.level_own(x))
        if hasattr(self, 'other'): x = x + self.other(self.level_other(x), self.level_source(y) if hasattr(self, 'level_source') else y)
        return x + self.think(self.level_think(x))

class Dream(nn.Module):
    """Leads noise towards the tokens of a solid that looks like the picture. The second half of the layers gets back what the first half had."""
    def __init__(self, width=2048, heads=16, layers=21, tokens=64, picture=1024):
        super().__init__(); self.into, self.time = nn.Linear(tokens, width), nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)); self.layers = nn.ModuleList(Layer(width, heads, picture, True, i > layers // 2) for i in range(layers)); self.level, self.out = Level(width), nn.Linear(width, tokens)
    def forward(self, x, time, picture):
        n = self.into.out_features // 2; a = time.float()[:, None] * torch.exp(-math.log(10000.) / n * torch.arange(n, device=x.device, dtype=torch.float32)); t = self.time(torch.cat([a.sin(), a.cos()], -1).to(x.dtype))[:, None]; h = torch.cat([t, self.into(x)], 1); kept, half = [], len(self.layers) // 2
        for i, layer in enumerate(self.layers):
            h = layer(h, picture, kept.pop() if i > half else None)
            if i < half: kept.append(h)
        return self.out(self.level(h)[:, 1:])

class Read(nn.Module):
    """Says for places in space how far inside or outside of the solid they are. `memory`: what the tokens mean, computed once per solid."""
    def __init__(self, width=1024, heads=8, layers=16, tokens=64, waves=8):
        super().__init__(); self.into, self.place = nn.Linear(tokens, width), nn.Linear(3 + 6 * waves, width); self.layers = nn.ModuleList(Layer(width, heads) for _ in range(layers)); self.last = Layer(width, heads, width, itself=False, level_source=True); self.level, self.out = Level(width), nn.Linear(width, 1); self.waves, self.memory = waves, None
    def understand(self, z):
        h = self.into(z)
        for layer in self.layers: h = layer(h)
        return h
    def forward(self, z, points):
        """z: tokens of one solid, points: (n, 3). Returns n numbers."""
        if self.memory is None: self.memory = self.understand(z[:1])
        free = torch.cuda.mem_get_info()[0] if z.is_cuda else 0; n = 400_000 if free > 6e9 else 160_000 if free > 2e9 else 50_000; out = []
        for p in points.to(z.device, torch.float32).split(n):
            a = (p[..., None] * 2. ** torch.arange(self.waves, device=p.device, dtype=torch.float32)).flatten(-2); h = self.last(self.place(torch.cat([p, a.sin(), a.cos()], -1).to(z.dtype))[None], self.memory); out.append(self.out(self.level(h))[0, :, 0])
        return torch.cat(out)

def shuffled(rows, heads):
    """The published weights keep questions, keys and values of one head next to each other, across the three matrices. Puts them in the usual order."""
    all_ = torch.cat(rows); d = rows[0].shape[0] // heads; return [torch.cat([all_[(h * len(rows) + i) * d:(h * len(rows) + i + 1) * d] for h in range(heads)]) for i in range(len(rows))]

def load(net, weights, names, heads):
    """names: pairs (start of the published name, start of ours). Every number of ours must be there."""
    inner = [('attn1.', 'own.'), ('attn2.norm_cross.', 'level_source.'), ('attn2.', 'other.'), ('norm1.', 'level_own.'), ('norm2.', 'level_other.'), ('norm3.', 'level_think.'), ('ff.net.0.proj.', 'think.0.'), ('ff.net.2.', 'think.2.'), ('skip_linear.', 'join.'), ('skip_norm.', 'level_join.')]
    leaf = {'to_q.weight': 'q.weight', 'to_k.weight': 'k.weight', 'to_v.weight': 'v.weight', 'to_out.0.weight': 'out.weight', 'to_out.0.bias': 'out.bias', 'norm_q.weight': 'gain_q', 'norm_k.weight': 'gain_k'}; mine = {}
    for name, value in weights.items():
        for a, b in names:
            if name.startswith(a): rest = name[len(a):]; break
        else: continue
        if rest.split('.')[0].isdigit(): i, rest = rest.split('.', 1); b += i + '.'
        for c, d in inner:
            if rest.startswith(c): rest = d + leaf.get(rest[len(c):], rest[len(c):]); break
        mine[b + rest] = value
    for n in [n[:-len('q.weight')] for n in mine if n.endswith('.q.weight')]:
        use = ['q', 'k', 'v'] if n.endswith('own.') else ['k', 'v']; [mine.__setitem__(f'{n}{u}.weight', w) for u, w in zip(use, shuffled([mine[f'{n}{u}.weight'] for u in use], heads))]
    net.load_state_dict(mine, assign=True); return net.eval()

class Solid(nn.Module):
    """All three parts: the eye (DINOv2), the dream, the reader."""
    def __init__(self, folder, weights):
        """weights: function that reads the numbers of transformer/ and vae/."""
        super().__init__(); from transformers import BitImageProcessor, Dinov2Model; folder = Path(folder)
        with torch.device('meta'): net, read = Dream(), Read()
        self.net = load(net, weights(folder / 'transformer'), [('blocks.', 'layers.'), ('proj_in.', 'into.'), ('time_proj.linear_1.', 'time.0.'), ('time_proj.linear_2.', 'time.2.'), ('norm_out.', 'level.'), ('proj_out.', 'out.')], 16); self.read = load(read, weights(folder / 'vae'), [('decoder.blocks.16.', 'last.'), ('decoder.blocks.', 'layers.'), ('decoder.proj_query.', 'place.'), ('decoder.norm_out.', 'level.'), ('decoder.proj_out.', 'out.'), ('post_quant.', 'into.')], 8)
        self.eye = Dinov2Model.from_pretrained(folder / 'image_encoder_dinov2', dtype=torch.float16).eval(); self.glasses = BitImageProcessor.from_pretrained(folder / 'feature_extractor_dinov2')
    def look(self, image): d = next(self.eye.parameters()); return self.eye(self.glasses(image, return_tensors='pt').pixel_values.to(d.device, d.dtype)).last_hidden_state
    def dream(self, seen, steps, guidance, seed, every=1, count=2048):
        """From noise to the tokens of a solid. Every step asks twice, with the picture and without; from a quarter of the way on the difference is computed only in every `every`-th step, because it hardly changes."""
        d = next(self.net.parameters()); x = torch.randn((1, count, 64), generator=torch.Generator(d.device).manual_seed(seed), device=d.device, dtype=d.dtype); times = torch.linspace(1, 0, steps + 1); gap = None; first = max(4, round(.25 * steps)) if every > 1 else steps
        for i in range(steps):
            t = times[i:i + 1].to(d.device) * 1000
            if gap is None or i < first or (i - first) % every == every - 1: a, b = self.net(torch.cat([x, x]), t.expand(2), torch.cat([torch.zeros_like(seen), seen])).chunk(2); gap = b - a
            else: b = self.net(x, t, seen)
            x = (x.float() + float(times[i] - times[i + 1]) * (b + (guidance - 1) * gap).float()).to(d.dtype)
        return x
