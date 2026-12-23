"""Cuts one person out of a picture and paints the whole body from the front and from behind."""
import cv2, numpy as np
from PIL import Image
ROLE = ('tie', 'backpack', 'handbag', 'cell phone', 'book', 'umbrella', 'suitcase')

def whole(found):
    """Adds worn and carried things to the person they belong to."""
    people = [dict(f) for f in found if f['name'] == 'person']
    for f in found:
        if f['name'] not in ROLE: continue
        near = cv2.dilate(f['mask'].astype(np.uint8), np.ones((9, 9))) > 0; best = max(people, key=lambda p: (p['mask'] & near).sum(), default=None)
        if best is not None and (best['mask'] & near).sum() > .12 * near.sum(): best['mask'] = best['mask'] | f['mask']
    for p in people:
        m = cv2.morphologyEx(p['mask'].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7)))
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); big = max(cv2.contourArea(x) for x in c)
        m[:] = 0; cv2.drawContours(m, [x for x in c if cv2.contourArea(x) > .04 * big], -1, 1, -1); p['mask'] = m > 0
        y, x = np.where(m); p['box'] = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
    return people

def cutout(img, p, size=(768, 1024), fill=.86):
    """The person on white, scaled so that the head keeps its real share of a whole body."""
    a = np.asarray(img).astype(np.float32); soft = cv2.GaussianBlur(p['mask'].astype(np.float32), (0, 0), 1.2)[..., None]
    a = a * soft + 255 * (1 - soft); x0, y0, x1, y1 = p['box']; h, w = y1 - y0, x1 - x0
    cut = y1 >= img.height - 4                          # legs run out of the picture
    body = h if not cut else max(h, min(3.4 * h, w * 2.6))
    s = min(size[1] * fill / body, size[0] * .92 / w); W, H = size; M = np.float32([[s, 0, W / 2 - s * (x0 + x1) / 2], [0, s, (H * (1 - fill) / 2 if cut else (H - s * h) / 2) - s * y0]])
    out = cv2.warpAffine(a, M, size, flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), M, bool(cut)
