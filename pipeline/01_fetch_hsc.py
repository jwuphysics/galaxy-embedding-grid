"""Fetch ~10k HSC cutouts (g, r, z flux) from Smith42/legacysurvey_hsc_crossmatched.

Only the columns we need are range-read from the HuggingFace parquet shards, so we
pull ~0.5 MB per galaxy instead of the ~1.7 MB rows (which also carry ivar, masks and
the Legacy Survey cutouts).

Outputs (data/):
  flux_grz.npy  float16 (N, 3, 160, 160)  HSC g, r, z flux (same bands as the paper)
  catalog.parquet                          ids + photometry/shape columns, one row per cutout
"""
import argparse
import concurrent.futures as cf
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/Smith42/legacysurvey_hsc_crossmatched/data"
N_SHARDS = 396
BANDS = [0, 1, 3]  # hsc g, r, z  (paper: pu/preprocess.py flux_to_pil)
META = [
    "hsc_object_id", "legacysurvey_object_id",
    "g_cmodel_mag", "r_cmodel_mag", "i_cmodel_mag", "z_cmodel_mag", "y_cmodel_mag",
    "i_cmodel_magerr", "i_extendedness_value",
    "i_sdssshape_shape11", "i_sdssshape_shape22", "i_sdssshape_shape12",
    "i_sdssshape_psf_shape11", "i_sdssshape_psf_shape22",
    "SHAPE_R", "SHAPE_E1", "SHAPE_E2", "EBV",
    "FLUX_G", "FLUX_R", "FLUX_Z", "FLUX_W1", "FLUX_W2",
]


def flux_to_numpy(col: pa.ChunkedArray) -> np.ndarray:
    """struct<flux: list<list<list<float>>>> column -> (n, 5, 160, 160) float32 without Python loops."""
    arr = col.combine_chunks()
    flux = arr.field("flux")
    n = len(flux)
    vals = flux.flatten().flatten().flatten().to_numpy(zero_copy_only=False)
    return vals.reshape(n, -1, 160, 160)


def read_shard(fs, shard: int):
    path = f"{REPO}/train-{shard:05d}-of-{N_SHARDS:05d}.parquet"
    for attempt in range(5):
        try:
            with fs.open(path, "rb", block_size=16 << 20) as f:
                pf = pq.ParquetFile(f)
                fluxes, metas = [], []
                for rg in range(pf.metadata.num_row_groups):
                    tb = pf.read_row_group(rg, columns=["hsc_image"] + META)
                    fluxes.append(flux_to_numpy(tb.column("hsc_image"))[:, BANDS].astype(np.float16))
                    m = tb.drop(["hsc_image"]).to_pandas()
                    m["shard"] = shard
                    m["row_in_shard"] = np.arange(len(m)) + sum(len(x) for x in metas)
                    metas.append(m)
            return shard, np.concatenate(fluxes), metas
        except Exception as e:  # transient network errors: back off and retry
            print(f"shard {shard} attempt {attempt}: {e!r}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"shard {shard} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--shards", type=int, default=41)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(np.random.default_rng(args.seed).choice(N_SHARDS, args.shards, replace=False).tolist())
    print("shards:", shards, flush=True)

    fs = HfFileSystem()
    t0 = time.time()
    results = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(read_shard, fs, s) for s in shards]
        for i, fut in enumerate(cf.as_completed(futs)):
            s, flux, metas = fut.result()
            results[s] = (flux, metas)
            print(f"[{i + 1}/{len(shards)}] shard {s}: {len(flux)} cutouts, {time.time() - t0:.0f}s", flush=True)

    import pandas as pd
    flux = np.concatenate([results[s][0] for s in shards])
    cat = pd.concat([m for s in shards for m in results[s][1]], ignore_index=True)

    # Quality cuts: finite pixels and a non-empty center in every band.
    f32 = flux.astype(np.float32)
    finite = np.isfinite(f32).all(axis=(1, 2, 3))
    center = f32[:, :, 76:84, 76:84].mean(axis=(2, 3))
    ok = finite & (center > 0).all(axis=1)
    print(f"quality cut keeps {ok.sum()} / {len(ok)}")
    idx = np.nonzero(ok)[0][: args.n]
    flux, cat = flux[idx], cat.iloc[idx].reset_index(drop=True)
    flux = np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)

    np.save(out / "flux_grz.npy", flux)
    cat.insert(0, "gid", np.arange(len(cat), dtype=np.int32))
    cat.to_parquet(out / "catalog.parquet")
    print(f"saved {len(cat)} cutouts -> {out}/flux_grz.npy ({flux.nbytes / 1e9:.2f} GB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
