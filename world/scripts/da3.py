"""Loads Depth Anything 3 without its export-only dependencies."""
import sys, types, json, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'da3-src' / 'src'))
for name, attrs in {'depth_anything_3.utils.export': ['export'],
                    'depth_anything_3.utils.pose_align': ['align_poses_umeyama']}.items():
    m = types.ModuleType(name)
    for a in attrs: setattr(m, a, None)
    sys.modules[name] = m
# Turing cards only emulate bfloat16, so half precision is the fast path.
torch.cuda.is_bf16_supported = lambda *a, **k: False
from depth_anything_3.api import DepthAnything3
from safetensors.torch import load_file

def familiar(model):
    """Depth Anything 3 only knows pictures up to 16:9. A 2.4:1 film picture came back with a lens too short upright and too long sideways (1294 x 1642 instead of 1625 pixels: a round sign on the wall became an oval, the hall a quarter too short). With black bars both agree. Bars are added here and taken off all results again."""
    ask = model.inference
    def inference(images, *a, **k):
        import cv2; pics = [np.asarray(x) if not isinstance(x, (str, Path)) else cv2.imread(str(x))[..., ::-1] for x in images]; H, W = pics[0].shape[:2]; y, x = max(0, int(np.ceil((W * 9 / 16 - H) / 2))), max(0, int(np.ceil((H * 9 / 16 - W) / 2)))
        if any(q.shape[:2] != (H, W) for q in pics) or max(y / H, x / W) < .02: return ask(images, *a, **k)
        p = ask([np.ascontiguousarray(np.pad(q[..., :3], ((y, y), (x, x), (0, 0)))) for q in pics], *a, **k); h1, w1 = p.depth[0].shape; sy, sx = h1 / (H + 2 * y), w1 / (W + 2 * x); h, w = round(H * sy), round(W * sx); fy, fx = H * sy / h, W * sx / w      # source pixels per kept pixel, almost 1
        u, v = np.meshgrid(((np.arange(w) + .5) * fx + x * sx - .5).astype(np.float32), ((np.arange(h) + .5) * fy + y * sy - .5).astype(np.float32)); cut = lambda t, how: None if t is None else np.stack([cv2.remap(np.asarray(q), u, v, how, borderMode=cv2.BORDER_REPLICATE) for q in t])
        p.sky = cut(None if p.sky is None else np.asarray(p.sky).astype(np.uint8), cv2.INTER_NEAREST); p.sky = None if p.sky is None else p.sky > 0; p.depth, p.conf, p.processed_images = cut(p.depth, cv2.INTER_NEAREST), cut(p.conf, cv2.INTER_NEAREST), cut(p.processed_images, cv2.INTER_LINEAR)
        if p.intrinsics is not None: K = p.intrinsics = np.array(p.intrinsics); K[:, 0, 2] = (K[:, 0, 2] + .5 - x * sx) / fx - .5; K[:, 1, 2] = (K[:, 1, 2] + .5 - y * sy) / fy - .5; K[:, 0, 0] /= fx; K[:, 1, 1] /= fy
        return p
    from vram import patient; model.inference = patient(inference); return model

def load(name):
    d = ROOT / 'models' / name
    model = DepthAnything3(**json.loads((d / 'config.json').read_text()))
    missing, extra = model.load_state_dict(load_file(d / 'model.safetensors'), strict=False)
    # Safetensors stores the shared output layer once; anything else missing is an error.
    assert all('output_conv2_aux' in k for k in missing), missing[:5]
    return familiar(model.cuda().eval())

def run(model, images, res):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
    p = model.inference([str(i) for i in images], process_res=res)
    torch.cuda.synchronize()
    return p, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2**20
