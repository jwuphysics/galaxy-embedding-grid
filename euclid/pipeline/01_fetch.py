"""Fetch a random sample of Euclid Q1 galaxies with their precomputed foundation-model embeddings.

Sources (all on HuggingFace, joined on id_str):
  * mwalmsley/euclid_q1, config v1-gz_arcsinh_vis_y: 380k Galaxy-Zoo-style JPEG cutouts (VIS + Y),
    each framed to its galaxy's segmentation area
  * mwalmsley/euclid_q1_embeddings, config v1-gz_arcsinh_vis_y (the default, "rr2-mae-encoder"):
    the ViT-S/8 masked autoencoder of Wu & Walmsley (2025), mean-pooled tokens of blocks 0, 9, 10, 11
    (384-d each)
  * mwalmsley/euclid_q1_embeddings, config v1-gz_arcsinh_vis_y___zoobot-encoder-euclid-convnext-base:
    Zoobot ConvNeXt-Base fine-tuned on Galaxy Zoo Euclid, pooled final stage (1024-d)
  * juanpabloalfonzo/euclid-morphology-catalog: the Euclid Q1 MER, photo-z and physical-parameter
    columns for the same 380k galaxies, plus Zoobot-predicted Galaxy Zoo vote fractions. (The
    volunteer labels in mwalmsley/gz_euclid come from other Q1 tiles: none of their galaxies are in
    euclid_q1, so they cannot be joined.)

The image and embedding tables are shuffled independently, so no galaxy's image and embedding sit
in matching row groups. We read every row group's id column (about 30 MB in all), draw a random
set of Zoobot row groups, and keep the image row groups richest in those ids until we have enough
galaxies. Because both orders are random shuffles, the intersection is still a random sample of Q1,
and we download about 1 GB instead of the 11 GB that full columns would take.

Outputs (euclid/data/):
  catalog.parquet   one row per galaxy: ids, position, fluxes, shape, photo-z, mass, predicted GZ fractions
  emb_mae_b{9,10,11}.npy   float32 (N, 384)
  emb_zoobot.npy           float32 (N, 1024)
  thumb64.npy       uint8 (N, 64, 64, 3)  cutouts resized to 64 px
  jpeg.parquet      the original JPEG bytes (not checked in)
"""
import argparse
import concurrent.futures as cf
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

IMG = "datasets/mwalmsley/euclid_q1/v1-gz_arcsinh_vis_y"
EMB = "datasets/mwalmsley/euclid_q1_embeddings"
MAE = f"{EMB}/v1-gz_arcsinh_vis_y"
ZOO = f"{EMB}/v1-gz_arcsinh_vis_y___zoobot-encoder-euclid-convnext-base"
MORPH = "datasets/juanpabloalfonzo/euclid-morphology-catalog/euclid_catalog_with_image_bytes_v2.parquet"
MAE_BLOCKS = [9, 10, 11]
IMG_META = ["id_str", "ra", "dec", "tile_index", "object_id", "flux_vis_1fwhm_aper",
            "segmentation_area", "cutout_width_arcsec"]
# From the Q1 catalog: fluxes (microjansky), shape and structure, photo-z and physical parameters.
MORPH_COLS = ["flux_vis_1fwhm_aper_x", "flux_y_1fwhm_aper", "flux_j_1fwhm_aper", "flux_h_1fwhm_aper",
              "flux_g_ext_decam_1fwhm_aper", "flux_r_ext_decam_1fwhm_aper", "flux_i_ext_decam_1fwhm_aper",
              "flux_z_ext_decam_1fwhm_aper", "mag_segmentation", "mu_max_x", "semimajor_axis", "ellipticity",
              "kron_radius", "position_angle", "concentration", "gini", "asymmetry", "smoothness", "moment_20",
              "sersic_sersic_vis_index", "sersic_visnir_flags", "det_quality_flag", "phz_median", "phz_flags",
              "phz_pp_median_redshift", "phz_pp_median_stellarmass", "phz_pp_median_sfr", "phys_param_flags",
              "warning_galaxy_fails_training_cuts"]

fs = HfFileSystem()


def retry(fn, *a, tries=6):
    for k in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # transient network errors
            if k == tries - 1:
                raise
            print(f"  retry {fn.__name__}{a[:2]}: {e!r}", flush=True)
            time.sleep(2 ** k)


def files(prefix):
    return sorted(f for f in fs.ls(prefix, detail=False) if f.endswith(".parquet"))


def hf_open(path):
    # No read-ahead cache: exact range reads. Any read-ahead block would drag in neighbouring image bytes.
    return fs.open(path, "rb", block_size=1 << 20, cache_type="none")


def n_row_groups(path):
    with hf_open(path) as f:
        return pq.ParquetFile(f).metadata.num_row_groups


def read_cols(path, rgs, cols):
    """Read the given row groups (all if None) of one parquet file, only `cols`."""
    with hf_open(path) as f:
        pf = pq.ParquetFile(f)
        rgs = range(pf.metadata.num_row_groups) if rgs is None else rgs
        out = []
        for rg in rgs:
            t = pf.read_row_group(rg, columns=cols).to_pandas()
            t["_file"], t["_rg"] = path, rg
            out.append(t)
        return pd.concat(out, ignore_index=True)


def pmap(fn, jobs, workers):
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: retry(fn, *j), jobs))


def whole_columns(paths, cols, workers, chunk=25):
    """`cols` of every row group of `paths`, split into small jobs so many range reads run at once."""
    nrg = pmap(n_row_groups, [(p,) for p in paths], workers)
    jobs = [(p, list(range(s, min(n, s + chunk))), cols) for p, n in zip(paths, nrg) for s in range(0, n, chunk)]
    return pd.concat(pmap(read_cols, jobs, workers), ignore_index=True)


def fixed_list(series):
    return np.stack(series.to_numpy()).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--zoo-frac", type=float, default=0.14, help="fraction of embedding row groups to draw")
    ap.add_argument("--slack", type=float, default=1.03, help="extra candidates in case some JPEGs fail")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="euclid/data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    # 1. Ids (and the cheap catalog columns) of every row group in all three tables.
    img_f, mae_f, zoo_f = files(IMG), files(MAE), files(ZOO)
    img = whole_columns(img_f, IMG_META, args.workers)
    mae = whole_columns(mae_f, ["id_str"], args.workers)
    zoo = whole_columns(zoo_f, ["id_str"], args.workers)
    log(f"ids: {len(img)} images, {len(mae)} MAE, {len(zoo)} Zoobot")
    assert img.id_str.is_unique and mae.id_str.is_unique and zoo.id_str.is_unique

    # 2. Random Zoobot row groups -> candidate ids -> image row groups richest in candidates.
    zrg = zoo[["_file", "_rg"]].drop_duplicates()
    pick = zrg.iloc[np.sort(rng.choice(len(zrg), int(round(args.zoo_frac * len(zrg))), replace=False))]
    zoo_sel = zoo.merge(pick, on=["_file", "_rg"])
    cand = img[img.id_str.isin(zoo_sel.id_str) & img.id_str.isin(mae.id_str)]
    counts = cand.groupby(["_file", "_rg"]).size().sample(frac=1, random_state=args.seed)
    counts = counts.sort_values(ascending=False, kind="stable")
    need = int(args.n * args.slack)
    img_rgs = counts.index[: int(np.searchsorted(counts.cumsum().to_numpy(), need)) + 1]
    cand = cand.set_index(["_file", "_rg"]).loc[img_rgs].reset_index()
    log(f"{len(pick)} Zoobot row groups -> {len(zoo_sel)} ids; {len(img_rgs)} image row groups "
        f"hold {len(cand)} of them")

    # 3. Image bytes for those row groups.
    by_file = {}
    for f, rg in img_rgs:
        by_file.setdefault(f, []).append(rg)
    jobs = [(f, [rg], ["id_str", "image"]) for f, rgs in by_file.items() for rg in sorted(rgs)]
    ims = pd.concat(pmap(read_cols, jobs, args.workers), ignore_index=True)
    ims = ims[ims.id_str.isin(cand.id_str)]
    ims["jpeg"] = ims.image.map(lambda d: d["bytes"])
    log(f"read {len(ims)} JPEGs ({ims.jpeg.map(len).sum() / 1e6:.0f} MB)")

    # Decode; keep a random n of those that decode cleanly.
    def decode(b):
        try:
            im = Image.open(io.BytesIO(b)).convert("RGB")
            return im
        except Exception:
            return None
    ims["im"] = [decode(b) for b in ims.jpeg]
    ims = ims[ims.im.notna()].sample(frac=1, random_state=args.seed)
    assert len(ims) >= args.n, f"only {len(ims)} usable cutouts; raise --zoo-frac"
    ims = ims.iloc[: args.n].sort_values("id_str").reset_index(drop=True)
    ids = ims.id_str

    # 4. Embeddings for the chosen ids, reading only the row groups that hold them.
    def gather(table, prefix_cols, file_ids):
        need = table[table.id_str.isin(ids)][["_file", "_rg"]].drop_duplicates()
        jobs = [(f, [rg], ["id_str"] + prefix_cols) for f, rg in need.itertuples(index=False)]
        log(f"  reading {len(jobs)} row groups of {prefix_cols}")
        t = pd.concat(pmap(read_cols, jobs, args.workers), ignore_index=True)
        return t[t.id_str.isin(ids)].set_index("id_str").loc[ids]

    z = gather(zoo, ["pooled_features_block_3"], zoo_f)
    np.save(out / "emb_zoobot.npy", fixed_list(z.pooled_features_block_3))
    m = gather(mae, [f"pooled_features_block_{b}" for b in MAE_BLOCKS], mae_f)
    for b in MAE_BLOCKS:
        np.save(out / f"emb_mae_b{b}.npy", fixed_list(m[f"pooled_features_block_{b}"]))
    log("embeddings saved")

    # 5. Q1 catalog columns, including the Zoobot-predicted Galaxy Zoo fractions (one row group).
    with hf_open(MORPH) as f:
        names = pq.ParquetFile(f).schema_arrow.names
    frac = [c for c in names if c.endswith("_fraction")]
    mc = read_cols(MORPH, None, ["id_str"] + MORPH_COLS + frac)
    mc["id_str"] = mc.id_str.str.replace("_-", "_NEG", regex=False)  # this catalog writes NEG ids as "-"
    mc = mc.drop(columns=["_file", "_rg"]).set_index("id_str")
    mc.columns = [c.removesuffix("_x") for c in mc.columns]
    mc = mc.rename(columns={c: "gzpred_" + c for c in frac})
    log(f"Q1 catalog: {len(mc)} rows, {ids.isin(mc.index).sum()} of our {len(ids)} galaxies")
    assert ids.isin(mc.index).all()

    # 6. Catalog + thumbnails.
    cat = img.drop(columns=["_file", "_rg"]).set_index("id_str").loc[ids].reset_index()
    cat["split"] = np.where(cat.id_str.isin(img.id_str[img._file.str.contains("/test-")]), "test", "train")
    flux = cat.flux_vis_1fwhm_aper.to_numpy(np.float64)  # microjansky
    cat["vis_mag_1fwhm"] = np.where(flux > 0, -2.5 * np.log10(np.where(flux > 0, flux, 1)) + 23.9, np.nan)
    cat["img_px"] = [im.size[0] for im in ims.im]
    cat = cat.join(mc.drop(columns=["flux_vis_1fwhm_aper"]), on="id_str")
    cat.insert(0, "gid", np.arange(len(cat), dtype=np.int32))
    cat.to_parquet(out / "catalog.parquet")
    thumbs = np.stack([np.asarray(im.resize((64, 64), Image.LANCZOS)) for im in ims.im])
    np.save(out / "thumb64.npy", thumbs)
    ims[["id_str", "jpeg"]].to_parquet(out / "jpeg.parquet")
    log(f"saved {len(cat)} galaxies -> {out}; cutout sizes {np.percentile(cat.img_px, [0, 50, 100])} px")


if __name__ == "__main__":
    main()
