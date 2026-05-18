# 🧲 Kernel-Gradient Drifting Models

> Code for the NeurIPS 2026 submission _Kernel-Gradient Drifting Models_.
> Three independent experiment folders reproduce the paper's three empirical sections.

**New here?** Start with [`demo.ipynb`](demo.ipynb) — a short, self-contained
notebook that demonstrates kernel-gradient drifting on a 2-D toy.

## 📁 Layout

```
demo.ipynb  self-contained intro notebook (no data, CPU/MPS)
toy/        synthetic experiments (Tab. 1, Fig. 3, Figs. 4-8 appendix)
  euclidean/    Matérn-ν sweep on R^2 (Fig. 3)
  geometric/    Sphere / hyperboloid drifts (Tab. 1 + Figs. 4-8 appendix)
earth/      Earth-event experiments on S^2 (Tab. 2)
dna/        Promoter DNA experiments (Tab. 3)
qm9/        QM9 molecule generation (Tab. 4) — code not yet released
environment.yml   conda env shared by all folders
```

Each subfolder has its own `README` with reproduction commands.

## ⚙️ Install

```bash
conda env create -f environment.yml
conda activate cat-drift
```

The same environment is used for `toy/`, `earth/`, and `dna/`.

## 📦 Data

The two real-data experiments need datasets that we do **not** redistribute.
Download them from the original sources and place the files where each
experiment expects them.

### 🌍 Earth (`earth/`)

The four Earth-event datasets (`earthquake`, `volcano`, `fire`, `flood`) are
the ones used by Chen & Lipman (2024), available from the Riemannian Flow
Matching repository:

```
https://github.com/facebookresearch/riemannian-fm
```

Follow that repository's data instructions to obtain the four CSVs, then
place them under `earth/data/earth_data/`:

```
earth/data/earth_data/
  earthquake.csv
  volcano.csv
  fire.csv
  flood.csv
```

The path is configurable via `data.data_dir` in `earth/configs/config.yaml`
(default: `data/earth_data`).

### 🧬 DNA (`dna/`)

The promoter dataset is from Stark et al. (2024) and is hosted on Zenodo:

```
https://zenodo.org/records/7943307
```

Download the four files and place them under `dna/data/dna_promoter/`:

```
dna/data/dna_promoter/
  Homo_sapiens.GRCh38.dna.primary_assembly.fa
  FANTOM_CAT.lv3_robust.tss.sortedby_fantomcage.hg38.v4.tsv
  agg.plus.bw.bedgraph.bw
  agg.minus.bw.bedgraph.bw
```

The path is configurable via `data.data_dir` in `dna/configs/config.yaml`
(default: `data/dna_promoter`).

### 🧪 Toy (`toy/`)

No external data — synthetic samplers live in
`toy/euclidean/tasks.py` and `toy/geometric/tasks.py`.

## 📊 Results & reproduction

All numbers below are reproduced from the paper. Each table is followed by
the precise command. Subfolder READMEs document every flag.

### Tab. 1 — Synthetic geometric (Laplace kernel, mean ± std over 3 seeds)

`SW` is sliced Wasserstein-2 (lower is better); `Tile` is black-square
accuracy on checkerboard targets (higher is better). **Bold** = best per row.

| Dataset      | Manifold    | Metric | Eucl. Base    | Eucl. Gradient    | Manif. Original | Manif. Base (ours) |
| ------------ | ----------- | ------ | ------------- | ----------------- | --------------- | ------------------ |
| Checkerboard | Sphere      | SW ↓   | 0.031 ± 0.009 | 0.012 ± 0.000     | 0.032 ± 0.008   | **0.011 ± 0.002**  |
| Checkerboard | Sphere      | Tile ↑ | 0.76 ± 0.03   | 0.86 ± 0.01       | 0.80 ± 0.04     | **0.87 ± 0.01**    |
| Checkerboard | Hyperboloid | SW ↓   | 0.026 ± 0.003 | **0.025 ± 0.001** | 0.063 ± 0.022   | 0.037 ± 0.013      |
| Checkerboard | Hyperboloid | Tile ↑ | 0.79 ± 0.01   | 0.85 ± 0.02       | 0.80 ± 0.02     | **0.90 ± 0.01**    |
| Swissroll    | Sphere      | SW ↓   | 0.018 ± 0.002 | **0.014 ± 0.002** | 0.026 ± 0.000   | **0.014 ± 0.002**  |
| Swissroll    | Hyperboloid | SW ↓   | 0.041 ± 0.001 | **0.030 ± 0.003** | 0.042 ± 0.007   | 0.044 ± 0.015      |

```bash
cd toy/geometric
SEEDS="0 1 2" bash run_all.sh
python make_compare_fig.py            # Fig. 4 (appendix)
python make_compare_fig_main.py       # Tab. 1 numbers
python make_evolution_grid.py         # Figs. 5-8 (appendix)
```

### Fig. 3 — Matérn ν sweep on R² (C2ST ↓)

Sweep over `methods × ν × 3 seeds` on the Euclidean swissroll task; the
figure is the headline output (no companion table in the paper).

```bash
cd toy/euclidean
python run_sweep.py
python make_paper_fig.py              # Fig. 3
```

### Tab. 2 — Earth (S²), MMD ↓

8 formulations × 4 datasets. The first row is the Euclidean Laplace drift
baseline from Deng et al. (2026); remaining rows are our gradient,
spherical, and spectral extensions. Hyperparameters per cell are committed in
`earth/configs/winners.yaml`. **Bold** = best per dataset.

| Formulation                     | Volcano   | Earthquake | Fire      | Flood     |
| ------------------------------- | --------- | ---------- | --------- | --------- |
| Euclidean Laplace (Deng et al.) | 0.146     | 0.044      | 0.036     | 0.064     |
| Euclidean Laplace Gradient      | 0.128     | 0.038      | 0.030     | 0.067     |
| Euclidean Gaussian Gradient     | 0.143     | 0.047      | 0.048     | 0.072     |
| Spherical Laplace               | 0.113     | 0.043      | 0.049     | 0.064     |
| Spherical Laplace Gradient      | 0.113     | 0.056      | 0.047     | **0.053** |
| Spherical Gaussian Gradient     | **0.112** | 0.158      | 0.039     | 0.058     |
| Spectral (ν = 2.5)              | 0.126     | **0.037**  | **0.029** | 0.070     |
| Spectral (ν = ∞)                | 0.137     | 0.046      | 0.035     | 0.074     |

Reproduce a single cell (5 seeds):

```bash
cd earth
python -m src.eval \
  --formulation sphere-laplace-gradient --dataset volcano \
  --seeds 0 1 2 3 4 \
  --save_json results/sphere-laplace-gradient_volcano.json
```

### Tab. 3 — Promoter DNA, k-mer correlation ↑

Drifting hyperparameters per formulation are
committed in `dna/configs/winners.yaml`.

| Method                      | k-mer Corr ↑ |
| --------------------------- | ------------ |
| Spherical Laplace           | 0.879        |
| Spherical Gaussian Gradient | **0.905**    |
| Spherical Laplace Gradient  | 0.888        |

Train a single recipe end-to-end (val/test k-mer correlation is logged
during training):

```bash
cd dna
python -m src.main --formulation sphere-laplace-gradient
```

## 📄 License

This repository is released under the MIT license — see [`LICENSE`](LICENSE).
The Earth and DNA datasets are governed by the licenses set by their
respective hosts.
