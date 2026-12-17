# HSC galaxy embedding grid

We take 10,000 Hyper Suprime-Cam galaxies, embed them with two very different models, and lay each
embedding out as a 100 × 100 grid of images you can pan, zoom, and flip between. The two models are
**AstroPT v2.0** (95M parameters, trained on DESI Legacy Survey galaxies) and **ViT-B/16** (86M, trained on
ImageNet-21k photos). UMAP reduces each embedding to 2D, and ShuffleSnap snaps it onto the grid. In the
viewer, you can switch models and watch every galaxy move to its new spot.

The data and preprocessing follow [The Platonic Universe](https://arxiv.org/abs/2509.19453). The grid uses
[ShuffleSnap](https://github.com/kylemcdonald/shufflesnap), and the viewer takes its cue from
[latent-space](https://github.com/enjalot/latent-space).

**Live viewer:** https://jwuphysics.github.io/galaxy-embedding-grid/

## Running it

You can rebuild everything with `./run_all.sh`, which takes about 15 minutes on 4 CPU cores. Then serve
`site/` with any static file server, for example `(cd site && python3 -m http.server 8000)`.
GitHub Pages serves this repo's `main` branch as-is (the `.nojekyll` file turns off Jekyll), so any change
you push to `site/` goes live in a minute or two. The `index.html` at the top level just forwards to `site/`.

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `pipeline/01_fetch_hsc.py` | Reads 41 random shards of `Smith42/legacysurvey_hsc_crossmatched` with HTTP range requests. We only pull the HSC flux column plus some photometry and shape columns, so the download is about 5 GB instead of the full 178 GB. Fluxes for g, r, z are stored as float16. | 5.5 min |
| 2 | `pipeline/02_embed.py` | Runs the paper's preprocessing (`pipeline/prep.py`): g, r, z bands, an arcsinh stretch (α = 20) with the paper's HSC 1st/99th percentiles, RGB = (z, r, g), and a resize to 96 px. **AstroPT** cuts the image into 16 px patches in spiral order, standardizes each patch, and averages the final-layer tokens. **ViT** goes through the HF image processor, and we average its patch tokens, leaving out CLS. Both run in bf16, which matches fp32 to a mean cosine similarity of at least 0.99997. | 8 min |
| 3 | `pipeline/03_layout.py` | Finds each galaxy's 10 nearest neighbors (cosine, 768-d) and how many of them the two models share. Runs UMAP (cosine, 25 neighbors, min_dist 0.15), rotates the ViT layout to line up with AstroPT's (Procrustes), and calls ShuffleSnap `assign(..., exact=True)` on a 100 × 100 grid. | 1 min |
| 4 | `pipeline/04_bake.py` | Writes the static site to `site/`: WebP atlases, 64 px tiles in each grid's order, and JSON for the layouts and metadata. | 1 min |

### One change from the paper: the crop

The paper's default `resize_mode="match"` keeps only the central **28 px (4.7″)** of each HSC cutout, so
that HSC frames line up with Legacy Survey frames in its cross-survey comparison. We only use one survey
here, so we crop the central **64 px (10.8″)** instead and resize that to the same 96 px input. The bigger
frame keeps large galaxies whole and gives sharp thumbnails. It also puts galaxies at about the same
fraction of the frame as in AstroPT's 256 px training stamps. If you want the paper's framing,
run `02_embed.py --crop 28`.

The viewer's Close-up setting shows just the central 5.4″ of each tile. That only changes the display;
both models always see the full 10.8″.

## What we found (k = 10)

| | AstroPT | ViT (ImageNet) |
|---|---|---|
| kNN R², g − i color | **0.74** | 0.68 |
| kNN R², i magnitude | **0.78** | 0.68 |
| kNN R², size (log r½, Legacy Survey) | **0.56** | 0.52 |
| kNN R², ellipticity | 0.32 | **0.50** |
| 768-d neighbors kept on the grid | 7.2% | 7.1% |
| RMS shift from UMAP to grid | 17.9 cells | 10.2 cells |
| ShuffleSnap assignment | certified optimal | certified optimal |

For kNN R², we predict each galaxy's catalog value from the average of its 10 nearest neighbors. We see
that AstroPT's neighbors are better at predicting color, brightness, and size, while the ViT's neighbors
are better at predicting ellipticity. The two models share 3.5% of each galaxy's 10 nearest neighbors.
That's well above the 0.1% you'd get by chance, but it means they mostly disagree about which galaxies
look alike.

A few things worth knowing:
* AstroPT's embeddings all point in nearly the same direction. The mean vector carries 94% of the
  squared norm, and the median galaxy has a cosine similarity of 0.98 with it. We tried centering,
  z-scoring, and PCA whitening, and none of them improved the R² values above, so we stick with raw cosine
  distance, as the paper does.
* UMAP keeps only about 8% of the exact 768-d neighbor sets, which is normal for embeddings with this
  many effective dimensions. You can still see from the R² values that neighborhoods group physically
  similar galaxies. The grid step is cheap by comparison: it keeps 57–62% of each galaxy's UMAP neighbors.
* The ViT learned from everyday photos, not survey images, and the two models are close in size
  (95M and 86M parameters).

## Euclid version

`euclid/` does the same thing for 10,000 random **Euclid Q1** galaxies, using precomputed embeddings
from two models: the self-supervised **masked autoencoder** of [Wu & Walmsley (2025)](https://arxiv.org/abs/2510.23749)
(ViT-S/8 trained on RR2, final block, 384-d) and **Zoobot** (ConvNeXt-Base fine-tuned on Galaxy Zoo Euclid, 1024-d).
No model runs locally. `euclid/run_all.sh` rebuilds everything in about 5 minutes, and the viewer lives in
`euclid/site/` (on Pages: `/euclid/site/`).

* **Cutouts:** [`mwalmsley/euclid_q1`](https://huggingface.co/datasets/mwalmsley/euclid_q1), `v1-gz_arcsinh_vis_y`
  (VIS + Y JPEGs, each framed to its galaxy's size, so the viewer defaults to the full frame).
* **Embeddings:** [`mwalmsley/euclid_q1_embeddings`](https://huggingface.co/datasets/mwalmsley/euclid_q1_embeddings),
  joined on `id_str`. Images and embeddings are shuffled independently, so the fetch reads every id column
  and pulls only the row groups where a random set of image row groups and embedding row groups intersect
  (about 1 GB in total).
* **Catalog values** (photo-z, mass, Sérsic index, fluxes, Zoobot-predicted GZ fractions) come from
  [`juanpabloalfonzo/euclid-morphology-catalog`](https://huggingface.co/datasets/juanpabloalfonzo/euclid-morphology-catalog).
  The volunteer labels in `mwalmsley/gz_euclid` can't be used, because they come from other Q1 tiles.
* The MAE's neighbors predict brightness, size, color and photo-z better than Zoobot's. Zoobot does
  better on the Galaxy Zoo fractions, but those are its own predictions. The two models share 3.0% of each
  galaxy's 10 nearest neighbors. MAE blocks 9, 10, and 11 give nearly identical results.

## Why it loads fast

* **The first paint is 524 KB:** `manifest.json`, `grid.json` (which cell each galaxy goes in), and
  `a16.webp`, a single 1600 × 1600 WebP with all 10,000 galaxies at 16 px. Locally, with a software GPU,
  you see the full map in about 0.8 s.
* **About 2.6 MB more streams in afterward:** four 32 px atlas pages (0.9 MB), the UMAP positions, hover
  metadata, and neighbor lists.
* **Zooming in pulls 64 px tiles** of 10 × 10 cells (about 30 KB each), stored in each grid's own order.
  The viewer only asks for tiles you can see and keeps up to 40 on the GPU, dropping the least recently
  used ones first.
* **One instanced draw call renders all 10,000 galaxies.** Positions and flags live in float textures, so
  switching models changes a single uniform and the GPU animates the move.
* Thumbnails are powers of two and line up with the atlas grid, so mipmapping never blends neighboring
  galaxies together.
* There are no libraries and no build step. `site/index.html` (about 42 KB) is the whole app.

## What's in the repo

```
pipeline/   the four steps, plus prep.py (the paper's preprocessing)
site/       the finished viewer; serve this folder as-is
data/       catalog.parquet          HSC ids, photometry and shapes for the 10,000 galaxies
            emb_astropt.npy          AstroPT embeddings, float32, 10,000 × 768
            emb_vit.npy              ViT embeddings, float32, 10,000 × 768
            layout.npz knn.npz       UMAP positions, grid cells, nearest neighbors
            stats.json               the numbers in the tables above
```

Row *i* of every file in `data/` is the same galaxy, and it matches galaxy id *i* in the viewer.

Three big intermediates aren't checked in because they're over GitHub's 100 MB file limit:
`data/flux_grz.npy` (1.5 GB), `data/rgb96.npy` (276 MB), and `data/thumb64.npy` (123 MB). You can
rebuild them with `pipeline/01_fetch_hsc.py` and then `pipeline/02_embed.py --models none`, which remakes
the images without rerunning either model (about 6 minutes in total). The fetch uses a fixed seed, so you
get the same 10,000 galaxies in the same order.

`run_all.sh` expects the Python environment at `.venv/`. To use another one, set `PY`, for example
`PY=python ./run_all.sh`, after `pip install -r requirements.txt`.
