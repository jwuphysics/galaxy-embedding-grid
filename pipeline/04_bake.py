"""Bake the static viewer payload into site/.

Load order in the viewer (bytes are for 10k galaxies):
  1. manifest.json, grid.json (~120 KB), a16.webp (~0.4 MB)   -> whole map on screen
  2. umap.json, a32_{0..3}.webp (~0.9 MB), meta.json, knn.json -> UMAP view, sharper overview, hover info
  3. t/<model>/<tx>_<ty>.webp (~30 KB each)                    -> native 64 px, only tiles in view

a16 / a32 are indexed by galaxy id, so galaxies can move between layouts; the 64 px tiles
are mosaics in each layout's grid order, so deep zoom needs only the visible tiles.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MODELS = ["astropt", "vit"]
LAYER = 1600  # atlas page size in px


def save_webp(arr, path, q):
    Image.fromarray(arr).save(path, "WEBP", quality=q, method=6)


def mosaic(thumbs, cols):
    n, px = len(thumbs), thumbs.shape[1]
    rows = -(-n // cols)
    pad = np.zeros((rows * cols - n, px, px, 3), np.uint8)
    t = np.concatenate([thumbs, pad])
    return t.reshape(rows, cols, px, px, 3).transpose(0, 2, 1, 3, 4).reshape(rows * px, cols * px, 3)


def resize_all(thumbs, px):
    return np.stack([np.asarray(Image.fromarray(t).resize((px, px), Image.LANCZOS)) for t in thumbs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--site", default="site")
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--tile", type=int, default=10, help="grid cells per hi-res tile side")
    args = ap.parse_args()
    data, site = Path(args.data), Path(args.site)
    q = args.quality

    thumbs = np.load(next(data.glob("thumb*.npy")))
    n, px = len(thumbs), thumbs.shape[1]
    lay = np.load(data / "layout.npz")
    kn = np.load(data / "knn.npz")
    stats = json.loads((data / "stats.json").read_text())
    cat = pd.read_parquet(data / "catalog.parquet")
    side = stats["grid"][0]

    if (site / "t").exists():
        shutil.rmtree(site / "t")
    for m in MODELS:
        (site / "t" / m).mkdir(parents=True, exist_ok=True)

    # 1. 16 px overview atlas: all galaxies in one 1600 x 1600 page (100 columns, gid order).
    s16 = resize_all(thumbs, 16)
    save_webp(mosaic(s16, LAYER // 16), site / "a16.webp", q)
    # 2. 32 px atlas pages: 2500 galaxies per 1600 x 1600 page (50 columns, gid order).
    s32 = resize_all(thumbs, 32)
    per32 = (LAYER // 32) ** 2
    a32 = []
    for p in range(-(-n // per32)):
        f = f"a32_{p}.webp"
        save_webp(mosaic(s32[p * per32:(p + 1) * per32], LAYER // 32), site / f, q)
        a32.append(f)
    # 3. 64 px tiles per layout: tile x tile cells, in that layout's grid order.
    T = args.tile
    nt = -(-side // T)
    for m in MODELS:
        cell = lay[f"cell_{m}"]
        order = np.empty(side * side, np.int64)
        order[cell] = np.arange(n)
        g = thumbs[order].reshape(side, side, px, px, 3)
        for ty in range(nt):
            for tx in range(nt):
                blk = g[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]
                img = blk.transpose(0, 2, 1, 3, 4).reshape(blk.shape[0] * px, blk.shape[1] * px, 3)
                save_webp(img, site / "t" / m / f"{tx}_{ty}.webp", q)

    # Plain JSON (text files stay reviewable for sharing): grid cells (row-major), UMAP
    # positions quantized to 0..9999, and each galaxy's k nearest neighbors per model.
    dump = lambda obj, f: (site / f).write_text(json.dumps(obj, separators=(",", ":")))
    for f in ["layout.bin", "knn.bin"]:
        (site / f).unlink(missing_ok=True)
    dump({m: lay[f"cell_{m}"].astype(int).tolist() for m in MODELS}, "grid.json")
    dump({m: np.round(lay[f"umap_{m}"] * 9999).astype(int).ravel().tolist() for m in MODELS}, "umap.json")
    k = kn["knn_astropt"].shape[1]
    dump({m: kn[f"knn_{m}"].astype(int).ravel().tolist() for m in MODELS}, "knn.json")

    def col(name, nd=2):
        v = cat[name].to_numpy(np.float64)
        return [None if not np.isfinite(x) else round(float(x), nd) for x in v]

    meta = {
        "id": cat["hsc_object_id"].astype(str).tolist(),
        "g": col("g_cmodel_mag"), "r": col("r_cmodel_mag"), "i": col("i_cmodel_mag"),
        "z": col("z_cmodel_mag"), "y": col("y_cmodel_mag"),
        "rh": col("SHAPE_R"),
        "agree": [int(round(a * k)) for a in kn["agree"]],
    }
    (site / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    manifest = {
        "n": int(n), "side": int(side), "k": int(k),
        "atlas16": {"file": "a16.webp", "px": 16, "cols": LAYER // 16},
        "atlas32": {"files": a32, "px": 32, "cols": LAYER // 32, "per": per32},
        "tiles": {"px": int(px), "cells": T, "n": nt, "pattern": "t/{m}/{x}_{y}.webp"},
        "layer": LAYER,
        "models": MODELS,
        "stats": stats,
    }
    (site / "manifest.json").write_text(json.dumps(manifest, indent=1))

    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file() and f.name != "index.html")
    first = sum((site / f).stat().st_size for f in ["manifest.json", "grid.json", "a16.webp"])
    print(f"baked {sum(1 for f in site.rglob('*') if f.is_file())} files, {total / 1e6:.2f} MB; "
          f"first paint {first / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
