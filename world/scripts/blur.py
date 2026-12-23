"""One Gaussian blur for all: with a large radius it is worked out on a smaller picture, the same to the eye and many times faster."""
import cv2

def wide(x, q):
    k = int(q / 4)
    if k < 2: return cv2.GaussianBlur(x, (0, 0), q)
    h, w = x.shape[:2]; small = cv2.resize(x, (max(1, -(-w // k)), max(1, -(-h // k))), interpolation=cv2.INTER_AREA); r = cv2.resize(cv2.GaussianBlur(small, (0, 0), q / k), (w, h), interpolation=cv2.INTER_LINEAR); return r
