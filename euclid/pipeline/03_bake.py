"""Bake the Euclid viewer payload into euclid/site/, in the same format as the HSC viewer
(see pipeline/04_bake.py): a16/a32 WebP atlases in galaxy order, 64 px tiles in each grid's order,
and JSON for grid cells, UMAP positions, neighbors and hover metadata.
"""
import argparse
import json
import shutil
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
hsc = import_module("04_bake")
save_webp, mosaic, resize_all, LAYER = hsc.save_webp, hsc.mosaic, hsc.resize_all, hsc.LAYER

MODELS = ["mae", "zoobot"]
VIS_PX = 0.1  # arcsec per VIS pixel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="euclid/data")
    ap.add_argument("--site", default="euclid/site")
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--tile", type=int, default=10)
    args = ap.parse_args()
    data, site, q, T = Path(args.data), Path(args.site), args.quality, args.tile

    thumbs = np.load(data / "thumb64.npy")
    n, px = len(thumbs), thumbs.shape[1]
    lay, kn = np.load(data / "layout.npz"), np.load(data / "knn.npz")
    stats = json.loads((data / "stats.json").read_text())
    cat = pd.read_parquet(data / "catalog.parquet")
    side = stats["grid"][0]

    shutil.rmtree(site / "t", ignore_errors=True)
    for m in MODELS:
        (site / "t" / m).mkdir(parents=True, exist_ok=True)

    save_webp(mosaic(resize_all(thumbs, 16), LAYER // 16), site / "a16.webp", q)
    s32, per32, a32 = resize_all(thumbs, 32), (LAYER // 32) ** 2, []
    for p in range(-(-n // per32)):
        save_webp(mosaic(s32[p * per32:(p + 1) * per32], LAYER // 32), site / f"a32_{p}.webp", q)
        a32.append(f"a32_{p}.webp")
    nt = -(-side // T)
    for m in MODELS:
        order = np.empty(side * side, np.int64)
        order[lay[f"cell_{m}"]] = np.arange(n)
        g = thumbs[order].reshape(side, side, px, px, 3)
        for ty in range(nt):
            for tx in range(nt):
                blk = g[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]
                save_webp(blk.transpose(0, 2, 1, 3, 4).reshape(blk.shape[0] * px, blk.shape[1] * px, 3),
                          site / "t" / m / f"{tx}_{ty}.webp", q)

    dump = lambda obj, f: (site / f).write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    dump({m: lay[f"cell_{m}"].astype(int).tolist() for m in MODELS}, "grid.json")
    dump({m: np.round(lay[f"umap_{m}"] * 9999).astype(int).ravel().tolist() for m in MODELS}, "umap.json")
    k = kn["knn_mae"].shape[1]
    dump({m: kn[f"knn_{m}"].astype(int).ravel().tolist() for m in MODELS}, "knn.json")

    def col(v, nd=2):
        v = np.asarray(v, np.float64)
        return [None if not np.isfinite(x) else round(float(x), nd) for x in v]

    ab = lambda f: -2.5 * np.log10(np.where(f > 0, f, np.nan)) + 23.9
    fl = lambda c: cat[c].to_numpy(np.float64)
    gz = lambda c: col(cat[f"gzpred_{c}_fraction"], 2)
    meta = {
        "id": cat.id_str.str.removeprefix("Q1_R1_").tolist(),
        "ra": col(cat.ra, 5), "dec": col(cat.dec, 5),
        "vis": col(cat.mag_segmentation),
        "vh": col(ab(fl("flux_vis_1fwhm_aper")) - ab(fl("flux_h_1fwhm_aper"))),
        "rk": col(fl("kron_radius") * VIS_PX),  # Kron radius, arcsec
        "w": col(cat.cutout_width_arcsec, 1),
        "z": col(np.where(fl("phz_median") > 0, fl("phz_median"), np.nan)),
        "sm": gz("smooth-or-featured_smooth"), "pr": gz("smooth-or-featured_problem"),
        "agree": [int(round(a * k)) for a in kn["agree"]],
    }
    dump(meta, "meta.json")
    manifest = {
        "n": int(n), "side": int(side), "k": int(k),
        "atlas16": {"file": "a16.webp", "px": 16, "cols": LAYER // 16},
        "atlas32": {"files": a32, "px": 32, "cols": LAYER // 32, "per": per32},
        "tiles": {"px": int(px), "cells": T, "n": nt, "pattern": "t/{m}/{x}_{y}.webp"},
        "layer": LAYER, "models": MODELS, "stats": stats,
    }
    (site / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file() and f.name != "index.html")
    first = sum((site / f).stat().st_size for f in ["manifest.json", "grid.json", "a16.webp"])
    print(f"baked {total / 1e6:.2f} MB; first paint {first / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
