"""Embed the HSC cutouts with AstroPT v2.0 (095M) and ViT-B/16 (ImageNet-21k).

Model inputs follow the Platonic Universe code (pu/models/astropt.py, pu/models/hf.py):
  * both models see the same 96 x 96 uint8 RGB image (prep.to_rgb)
  * AstroPT: image -> 16 px patches (spiral order), each patch standardized,
    embedding = mean over tokens of the final layer (generate_embeddings, reduction="mean")
  * ViT: HF image processor (resize 224, normalize), embedding = mean of patch tokens
    of last_hidden_state, CLS token excluded

Outputs (data/):
  rgb96.npy               uint8 (N, 96, 96, 3)  model input
  thumb64.npy             uint8 (N, 64, 64, 3)  native-resolution thumbnails (same pixels, no resize)
  emb_astropt.npy         float32 (N, 768)
  emb_vit.npy             float32 (N, 768)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from prep import to_rgb  # noqa: E402


def make_images(data: Path, crop: int):
    flux = np.load(data / "flux_grz.npy", mmap_mode="r")
    n = len(flux)
    rgb96 = np.empty((n, 96, 96, 3), np.uint8)
    thumb = np.empty((n, crop, crop, 3), np.uint8)
    for i in range(n):
        f = np.asarray(flux[i])
        rgb96[i] = to_rgb(f, crop, 96)
        thumb[i] = to_rgb(f, crop, crop)
    np.save(data / "rgb96.npy", rgb96)
    np.save(data / f"thumb{crop}.npy", thumb)
    return rgb96


def batches(n, bs):
    for s in range(0, n, bs):
        yield slice(s, min(n, s + bs))


def embed_astropt(rgb96, size="095M", bs=128, bf16=False, log=print):
    from astropt.local_datasets import GalaxyImageDataset
    from astropt.model_utils import load_astropt
    from torchvision import transforms

    model = load_astropt("Smith42/astroPT_v2.0", path=f"astropt/{size}").eval()

    def norm(x):  # PreprocessAstropt.normalise_for_astropt: per-patch standardization
        std, mean = torch.std_mean(x, dim=1, keepdim=True)
        return (x - mean) / (std + 1e-8)

    galproc = GalaxyImageDataset(None, spiral=True, transform={"images": transforms.Lambda(norm)},
                                 modality_registry=model.modality_registry)
    out, t0 = [], time.time()
    for sl in batches(len(rgb96), bs):
        # PreprocessAstropt: (H, W, C).swapaxes(0, 2) -> (C, W, H), then patchify + spiral
        ims = torch.stack([galproc.process_galaxy(torch.from_numpy(im.swapaxes(0, 2).copy()).float())
                           for im in rgb96[sl]])
        pos = torch.arange(ims.shape[1]).expand(len(ims), -1)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            e = model.generate_embeddings({"images": ims, "images_positions": pos})["images"]
        out.append(e.float().numpy())
        log(f"astropt {sl.stop}/{len(rgb96)} {time.time() - t0:.0f}s")
    return np.concatenate(out)


def embed_vit(rgb96, name="google/vit-base-patch16-224-in21k", bs=64, bf16=False, log=print):
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    out, t0 = [], time.time()
    for sl in batches(len(rgb96), bs):
        px = proc(list(rgb96[sl]), return_tensors="pt")["pixel_values"]
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            h = model(px).last_hidden_state
        out.append(h[:, 1:].float().mean(dim=1).numpy())
        log(f"vit {sl.stop}/{len(rgb96)} {time.time() - t0:.0f}s")
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--crop", type=int, default=64, help="center crop in HSC pixels (paper 'match' mode: 28)")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (fast on CPUs with AMX)")
    ap.add_argument("--models", default="astropt,vit")
    args = ap.parse_args()
    torch.set_num_threads(torch.get_num_threads())
    data = Path(args.data)

    t0 = time.time()
    rgb96 = make_images(data, args.crop)
    print(f"images ready ({len(rgb96)}) in {time.time() - t0:.0f}s", flush=True)

    def log(msg):
        if "000/" in msg or msg.split()[1].startswith(str(len(rgb96))):
            print(msg, flush=True)

    if "astropt" in args.models:
        np.save(data / "emb_astropt.npy", embed_astropt(rgb96, bf16=args.bf16, log=log))
    if "vit" in args.models:
        np.save(data / "emb_vit.npy", embed_vit(rgb96, bf16=args.bf16, log=log))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
