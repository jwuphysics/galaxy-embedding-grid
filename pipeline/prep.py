"""HSC flux -> uint8 RGB, following the Platonic Universe preprocessing (pu/preprocess.py).

Bands g, r, z; arcsinh stretch with the paper's global 1st/99th percentiles (alpha=20);
channel order reversed so RGB = (z, r, g).  The only free choice is the crop: the paper's
"match" mode keeps the central 28 px (4.7") so that HSC frames match Legacy Survey frames;
here the crop is a parameter (CROP) and the result is resized to 96 x 96 like the paper.
"""
import numpy as np
from PIL import Image

# platonic-universe data/percentiles.json, "hsc"
P = {"g": (-0.011502762325108051, 2.4385387897491455),
     "r": (-0.009395280852913857, 5.197093963623047),
     "z": (-0.014415506273508072, 10.599109649658203)}
ALPHA = 20.0
SIZE = 96


def stretch(flux_grz: np.ndarray) -> np.ndarray:
    """(..., 3, H, W) float flux -> (..., H, W, 3) float in [0, 1], RGB = (z, r, g)."""
    out = np.empty(flux_grz.shape[:-3] + flux_grz.shape[-2:] + (3,), np.float32)
    for i, b in enumerate("grz"):
        v0, v1 = P[b]
        t = (flux_grz[..., i, :, :].astype(np.float32) - v0) / (v1 - v0)
        out[..., 2 - i] = np.clip(np.arcsinh(ALPHA * t) / np.arcsinh(ALPHA), 0, 1)
    return out


def to_rgb(flux_grz: np.ndarray, crop: int, size: int = SIZE) -> np.ndarray:
    """One cutout (3, 160, 160) -> (size, size, 3) uint8: center crop, stretch, resize."""
    c = flux_grz.shape[-1] // 2
    h = crop // 2
    sub = flux_grz[:, c - h:c - h + crop, c - h:c - h + crop].astype(np.float32)
    if crop != size:  # paper resizes the flux (scipy zoom, order 1) before stretching
        sub = np.stack([np.asarray(Image.fromarray(ch, "F").resize((size, size), Image.BILINEAR))
                        for ch in sub])
    return (stretch(sub) * 255).round().astype(np.uint8)
