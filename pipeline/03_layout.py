"""2D layouts: UMAP of each embedding, Procrustes-aligned, snapped to a 100 x 100 grid
with ShuffleSnap (certified optimal assignment), plus high-dimensional kNN and the
per-galaxy mutual-kNN agreement between the two models (the Platonic Universe metric).

Outputs (data/):
  layout.npz   umap_<m> (N,2) float32 in [0,1], cell_<m> (N,) int32 row-major cell index
  knn.npz      knn_<m> (N,k) int32 neighbors in the embedding space (cosine), self excluded
  stats.json   snap cost / certification, neighborhood preservation, MKNN
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import shufflesnap as ss
import umap
from scipy.linalg import orthogonal_procrustes
from sklearn.neighbors import NearestNeighbors

MODELS = ["astropt", "vit"]


def knn(x, k, metric="cosine"):
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(x)
    idx = nn.kneighbors(x, return_distance=False)
    return idx[:, 1:]


def overlap(a, b):
    """Per-row |a_i ∩ b_i| / k."""
    k = a.shape[1]
    return np.array([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a, b)]) / k


def unit_box(xy):
    """Center on the median and scale robustly so a few far islands don't squash the bulk."""
    xy = xy - np.median(xy, axis=0)
    return xy / np.percentile(np.abs(xy), 99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--neighbors", type=int, default=25)
    ap.add_argument("--min-dist", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data = Path(args.data)

    emb = {m: np.load(data / f"emb_{m}.npy").astype(np.float32) for m in MODELS}
    n = len(emb[MODELS[0]])
    side = int(round(np.sqrt(n)))
    assert side * side == n, "expects a square number of galaxies"
    stats = {"n": n, "grid": [side, side], "k": args.k, "umap": {"n_neighbors": args.neighbors,
             "min_dist": args.min_dist, "metric": "cosine", "seed": args.seed}}

    # High-dimensional neighbors and the per-galaxy mutual-kNN agreement.
    hd = {m: knn(emb[m], args.k) for m in MODELS}
    agree = overlap(hd["astropt"], hd["vit"])
    stats["mknn_astropt_vit"] = float(agree.mean())
    print(f"MKNN(AstroPT, ViT) k={args.k}: {agree.mean():.4f}")

    # What each embedding's neighborhoods encode: R^2 of predicting a catalog property
    # from the mean of a galaxy's k nearest neighbors (no training, no labels seen).
    import pandas as pd
    cat = pd.read_parquet(data / "catalog.parquet")
    props = {"g − i color": cat.g_cmodel_mag - cat.i_cmodel_mag, "i magnitude": cat.i_cmodel_mag,
             "Size (log r½)": np.log10(cat.SHAPE_R.clip(0.03)),
             "Ellipticity": np.hypot(cat.SHAPE_E1, cat.SHAPE_E2)}
    stats["knn_r2"] = {}
    for name, y in props.items():
        y = y.to_numpy(np.float64)
        ok = np.isfinite(y)
        stats["knn_r2"][name] = {}
        for m in MODELS:
            idx = hd[m][ok]
            pred = np.array([np.nanmean(y[i]) for i in idx])
            stats["knn_r2"][name][m] = float(1 - np.sum((pred - y[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))
    print("kNN R^2:", json.dumps(stats["knn_r2"], indent=1))

    # UMAP per model, then rotate/reflect ViT onto AstroPT so the morph shows real disagreement.
    xy = {}
    for m in MODELS:
        t = time.time()
        red = umap.UMAP(n_neighbors=args.neighbors, min_dist=args.min_dist, metric="cosine",
                        random_state=args.seed)
        xy[m] = unit_box(red.fit_transform(emb[m]).astype(np.float64))
        print(f"umap {m}: {time.time() - t:.0f}s")
    R, _ = orthogonal_procrustes(xy["vit"], xy["astropt"])
    xy["vit"] = xy["vit"] @ R

    out, grid = {}, ss.Grid.rectangle(side, side)
    for m in MODELS:
        t = time.time()
        res = ss.assign(xy[m], grid=grid, exact=True)
        col, row = res.xy[:, 0].astype(np.int32), res.xy[:, 1].astype(np.int32)
        cell = row * side + col
        assert len(np.unique(cell)) == n
        g = np.stack([col, row], 1).astype(np.float64)
        pres = overlap(knn(xy[m], args.k, "euclidean"), knn(g + 1e-6 * np.random.default_rng(0).normal(size=g.shape),
                                                              args.k, "euclidean"))
        hd_umap = overlap(hd[m], knn(xy[m], args.k, "euclidean"))
        hd_grid = overlap(hd[m], knn(g + 1e-6 * np.random.default_rng(1).normal(size=g.shape), args.k, "euclidean"))
        stats[m] = {
            "snap_mean_sq_disp_cells": float(res.cost / n),
            "certified_optimal": bool(getattr(res, "certified", False)),
            "gap": float(getattr(res, "gap", np.nan)),
            "seconds": round(time.time() - t, 2),
            "knn_preserved_umap_to_grid": float(pres.mean()),
            "knn_preserved_highdim_to_umap": float(hd_umap.mean()),
            "knn_preserved_highdim_to_grid": float(hd_grid.mean()),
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
