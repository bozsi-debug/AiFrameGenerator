"""Real-ESRGAN (BSD-3-Clause) in a few lines: turns painted pictures as sharp as the film."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from vram import patient
ROOT = Path(__file__).resolve().parent.parent
class Dense(nn.Module):
    def __init__(s, n=64, g=32): super().__init__(); s.conv1, s.conv2, s.conv3, s.conv4, s.conv5 = (nn.Conv2d(n + i * g, g if i < 4 else n, 3, 1, 1) for i in range(5))
    def forward(s, x):
        a = [x]
        for i in range(4): a.append(F.leaky_relu(getattr(s, f'conv{i + 1}')(torch.cat(a, 1)), .2))
        return s.conv5(torch.cat(a, 1)) * .2 + x
class Block(nn.Module):
    def __init__(s): super().__init__(); s.rdb1, s.rdb2, s.rdb3 = Dense(), Dense(), Dense()
    def forward(s, x): return s.rdb3(s.rdb2(s.rdb1(x))) * .2 + x
class Double(nn.Module):
    """RRDBNet x2plus."""
    def __init__(s):
        super().__init__(); s.conv_first = nn.Conv2d(12, 64, 3, 1, 1); s.body = nn.Sequential(*(Block() for _ in range(23))); s.conv_body, s.conv_up1, s.conv_up2, s.conv_hr = (nn.Conv2d(64, 64, 3, 1, 1) for _ in range(4)); s.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
    def forward(s, x):
        l = lambda y: F.leaky_relu(y, .2); f = s.conv_first(F.pixel_unshuffle(x, 2)); f = f + s.conv_body(s.body(f)); f = l(s.conv_up1(F.interpolate(f, scale_factor=2))); f = l(s.conv_up2(F.interpolate(f, scale_factor=2))); return s.conv_last(l(s.conv_hr(f)))
NET = None
@patient
@torch.inference_mode()
def sharpen(img, tile=512, pad=24, strength=1.):
    """Twice the size, in tiles so that it fits any card."""
    global NET; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; half = dev == 'cuda'
    if NET is None:
        NET = Double(); NET.load_state_dict(torch.load(ROOT / 'models/esrgan/x2plus.pth', weights_only=True)['params_ema']); NET.eval(); NET = NET.half() if half else NET
    NET.to(dev); h, w = img.shape[:2]; x = torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1)[None].float() / 255; H, W = h + h % 2, w + w % 2; x = F.pad(x, (pad, pad + W - w, pad, pad + H - h), mode='reflect'); out = torch.zeros(1, 3, 2 * H, 2 * W, device=dev)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile); t = x[..., y0:y1 + 2 * pad, x0:x1 + 2 * pad]; o = NET(t.half() if half else t).float(); out[..., 2 * y0:2 * y1, 2 * x0:2 * x1] = o[..., 2 * pad:2 * (pad + y1 - y0), 2 * pad:2 * (pad + x1 - x0)]
    out = out[..., :2 * h, :2 * w]
    src = x[..., pad:pad + h, pad:pad + w]
    for _ in range(2): out = out + F.interpolate(src - F.avg_pool2d(out, 2), scale_factor=2, mode='bicubic', align_corners=False)      # made small again it is the picture it came from: grain of stone and cloth stays
    if strength < 1: out = out * strength + F.interpolate(src, scale_factor=2, mode='bicubic') * (1 - strength)
    r = (out[0].permute(1, 2, 0) * 255).clamp(0, 255).byte().cpu().numpy(); NET.cpu(); torch.cuda.empty_cache() if half else None; return r
