"""2D layouts for the Euclid sample: UMAP of each embedding, Procrustes-aligned, snapped to a
100 x 100 grid with ShuffleSnap, plus high-dimensional kNN, the per-galaxy neighbor agreement
between the two models, and how well each model's neighbors predict catalog and Galaxy Zoo values.

Models: "mae" = Wu & Walmsley (2025) ViT-S/8 masked autoencoder (block given by --mae-block),
        "zoobot" = Zoobot ConvNeXt-Base fine-tuned on Galaxy Zoo Euclid.

Outputs (euclid/data/):
  layout.npz   umap_<m> (N,2) float32 in [0,1], cell_<m> (N,) int32 row-major cell index
  knn.npz      knn_<m> (N,k) int32 neighbors in embedding space (cosine), self excluded; agree (N,)
  stats.json   kNN R^2 table, MAE block comparison, snap cost / certification, neighborhood preservation
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shufflesnap as ss
import umap
from scipy.linalg import orthogonal_procrustes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from importlib import import_module  # noqa: E402

hsc = import_module("03_layout")  # reuse knn(), overlap(), unit_box() from the HSC pipeline
knn, overlap, unit_box = hsc.knn, hsc.overlap, hsc.unit_box

MODELS = ["mae", "zoobot"]


def mag(f):
    f = f.astype(float)
    return -2.5 * np.log10(f.where(f > 0)) + 23.9  # microjansky -> AB


def properties(cat):
    """Catalog values whose neighbor-average we score. The first group is measured independently of both
    models; the "Zoobot-predicted" group comes from a Zoobot model, so it favors Zoobot by construction."""
    gz = lambda c: cat[f"gzpred_{c}_fraction"].astype(float)
    pos = lambda c: cat[c].astype(float).where(cat[c] > 0)
    return {
        "VIS magnitude": cat.mag_segmentation.astype(float),
        "VIS − H color": mag(cat.flux_vis_1fwhm_aper) - mag(cat.flux_h_1fwhm_aper),
        "Size (log Kron radius)": np.log10(pos("kron_radius")),
        "Ellipticity": cat.ellipticity.astype(float),
        "Sérsic index (log)": np.log10(pos("sersic_sersic_vis_index")),
        "Photo-z": pos("phz_median"),
        "Stellar mass (log M☉)": pos("phz_pp_median_stellarmass"),
        "Smooth (Zoobot-predicted)": gz("smooth-or-featured_smooth"),
        "Edge-on disk (Zoobot-predicted)": gz("disk-edge-on_yes"),
        "Spiral arms (Zoobot-predicted)": gz("has-spiral-arms_yes"),
        "Problem / artifact (Zoobot-predicted)": gz("smooth-or-featured_problem"),
    }


def knn_r2(nbrs, y):
    """R^2 of predicting y from the mean over each galaxy's neighbors that have a value."""
    ok = np.isfinite(y)
    yy = np.where(ok, y, np.nan)
    with np.errstate(all="ignore"):
        pred = np.nanmean(yy[nbrs[ok]], axis=1)
    m = np.isfinite(pred)
    t = y[ok][m]
    return float(1 - np.sum((pred[m] - t) ** 2) / np.sum((t - t.mean()) ** 2)), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="euclid/data")
    ap.add_argument("--mae-block", type=int, default=11)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--neighbors", type=int, default=25)
    ap.add_argument("--min-dist", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data = Path(args.data)

    cat = pd.read_parquet(data / "catalog.parquet")
    props = {k: v.to_numpy(np.float64) for k, v in properties(cat).items()}
    blocks = sorted(int(p.stem.split("_b")[1]) for p in data.glob("emb_mae_b*.npy"))
    emb = {"mae": np.load(data / f"emb_mae_b{args.mae_block}.npy"), "zoobot": np.load(data / "emb_zoobot.npy")}
    n = len(cat)
    side = int(round(np.sqrt(n)))
    assert side * side == n, "expects a square number of galaxies"
    stats = {"n": n, "grid": [side, side], "k": args.k, "mae_block": args.mae_block,
             "dims": {m: int(e.shape[1]) for m, e in emb.items()},
             "umap": {"n_neighbors": args.neighbors, "min_dist": args.min_dist, "metric": "cosine", "seed": args.seed}}

    # MAE block comparison: which layer's neighborhoods carry the most catalog/GZ information?
    stats["mae_blocks"] = {}
    for b in blocks:
        nb = knn(np.load(data / f"emb_mae_b{b}.npy"), args.k)
        stats["mae_blocks"][b] = {name: knn_r2(nb, y)[0] for name, y in props.items()}
    print("MAE blocks:", json.dumps(stats["mae_blocks"], indent=1))

    hd = {m: knn(emb[m], args.k) for m in MODELS}
    agree = overlap(hd["mae"], hd["zoobot"])
    stats["mknn"] = float(agree.mean())
    print(f"MKNN(MAE, Zoobot) k={args.k}: {agree.mean():.4f}")

    stats["knn_r2"], stats["knn_r2_n"] = {}, {}
    for name, y in props.items():
        r = {m: knn_r2(hd[m], y) for m in MODELS}
        stats["knn_r2"][name] = {m: r[m][0] for m in MODELS}
        stats["knn_r2_n"][name] = r[MODELS[0]][1]
    print("kNN R^2:", json.dumps(stats["knn_r2"], indent=1, ensure_ascii=False))

    # Concentration of the embeddings around their mean direction (AstroPT's was 94%).
    for m in MODELS:
        u = emb[m] / np.linalg.norm(emb[m], axis=1, keepdims=True)
        mu = u.mean(0)
        stats.setdefault("mean_direction_sq_norm", {})[m] = float(mu @ mu)

    xy = {}
    for m in MODELS:
        t = time.time()
        red = umap.UMAP(n_neighbors=args.neighbors, min_dist=args.min_dist, metric="cosine", random_state=args.seed)
        xy[m] = unit_box(red.fit_transform(emb[m]).astype(np.float64))
        print(f"umap {m}: {time.time() - t:.0f}s")
    R, _ = orthogonal_procrustes(xy["zoobot"], xy["mae"])
    xy["zoobot"] = xy["zoobot"] @ R

    out, grid = {}, ss.Grid.rectangle(side, side)
    for m in MODELS:
        t = time.time()
        res = ss.assign(xy[m], grid=grid, exact=True)
        col, row = res.xy[:, 0].astype(np.int32), res.xy[:, 1].astype(np.int32)
        cell = row * side + col
        assert len(np.unique(cell)) == n
        g = np.stack([col, row], 1).astype(np.float64)
        jit = lambda s: g + 1e-6 * np.random.default_rng(s).normal(size=g.shape)
        stats[m] = {
            "snap_mean_sq_disp_cells": float(res.cost / n),
            "certified_optimal": bool(getattr(res, "certified", False)),
            "seconds": round(time.time() - t, 2),
            "knn_preserved_umap_to_grid": float(overlap(knn(xy[m], args.k, "euclidean"), knn(jit(0), args.k, "euclidean")).mean()),
            "knn_preserved_highdim_to_umap": float(overlap(hd[m], knn(xy[m], args.k, "euclidean")).mean()),
            "knn_preserved_highdim_to_grid": float(overlap(hd[m], knn(jit(1), args.k, "euclidean")).mean()),
        }
        print(m, stats[m])
        lo, hi = xy[m].min(0), xy[m].max(0)
        out[f"umap_{m}"] = ((xy[m] - lo) / (hi - lo)).astype(np.float32)
        out[f"cell_{m}"] = cell

    np.savez(data / "layout.npz", **out)
    np.savez(data / "knn.npz", **{f"knn_{m}": hd[m].astype(np.int32) for m in MODELS}, agree=agree.astype(np.float32))
    (data / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
