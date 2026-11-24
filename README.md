# Aligning Laws, not Distributions — Climate-Invariant Representations under Warming

**CSC2539 final project (University of Toronto, Fall 2026)** — continuation of the CERA study started at
Columbia University (Gentine Lab, 2026; [Columbia repository](https://github.com/TitouanSalin/Climate-Invariant-Representation-Learning)).

Climate-invariant representation learning (CERA, Liu & O'Gorman 2025) aligns the latent *distributions* of a
historical and a warmer climate so that a predictor trained with historical labels can be applied to the
future. Physics, however, guarantees the invariance of **laws**, not of distributions: a warmer climate visits
different states (warmer, moister), while the rules that relate states — conservation, thermodynamics, the
equations of motion — stay the same. This project measures and compares the two notions of invariance in the
latent spaces of CERA variants and of the ClimaX foundation model, using sparse identification of nonlinear
dynamics (SINDy) to make the "law" explicit, and tests a law-alignment objective (CERA-SINDy).

## Research question and hypotheses

> Do representations that align climate *distributions* also make the *dynamical laws* climate-invariant —
> and do they preserve the climate-change signal of the quantity they predict?

Pushforward argument: the CERA predictor reads only the aligned latent `z_a`; if `p_hist(z_a) = p_warm(z_a)`
exactly, the predicted output distribution is *identical* in both climates, so the model cannot predict
e.g. more intense precipitation (Clausius–Clapeyron ≈ 7 %/K). The original CERA aligns per-dimension 1-D
marginals (EMD); the sliced-Wasserstein variants align the *joint* distribution and are closer to this ceiling.

* **H1** — stronger (joint) distribution alignment ⇒ less climate-change signal preserved (D1 vs D3).
* **H2** — what is the relation between distribution invariance and law invariance? (D1 vs D2; decided with
  ground truth on Lorenz-96).
* **H3** — sharing a sparse latent law across climates (CERA-SINDy) improves law invariance and signal
  preservation, possibly at some cost in R².

## Diagnostics

| | What is measured | How |
|---|---|---|
| **D1** distribution invariance | how close the latent distributions of the climates are | normalised sliced-Wasserstein distance (historical centroid/RMS frame, 200 projections), climate classifier (PCA-16 + MLP; lower accuracy = more invariant), RMS dispersion per climate (shrinkage check) — same protocols as the Columbia study |
| **D2** law invariance | whether the *evolution law* of the latent is the same in every climate | per patch, discrete-time SINDy with control (`y_{t+1} − y_t = Θ(y_t, u_t) Ξ`, polynomials ≤ 2 + seasonal cycle) on PCA-reduced, historically standardised latents; transfer R² of the historical law, coefficient change normalised by an internal-variability null (independent ensemble member), bootstrap support Jaccard, e-folding-time spectra of both laws at the same state, Pareto fronts, dense-MLP ablation |
| **D3** signal preservation | whether predictions reproduce the true change of the target distribution | change of precipitation quantiles (50/90/99/99.9 %) between 2010–2014 and 2071–2100, predicted vs true (signal ratio: 1 = preserved, 0 = erased), W1 ratio, per-patch 99th-percentile scaling in %/K of local warming, R²/RMSE/extreme RMSE |

## Models and controls

| Name | Family | Description |
|---|---|---|
| `noalign` | no alignment | CERA autoencoder + predictor, no alignment term |
| `marginal` | distribution | original CERA: per-dimension 1-D Wasserstein (EMD) between climates |
| `swd` | distribution | sliced Wasserstein on the joint aligned latent (Columbia) |
| `swdn` | distribution | normalised SWD, immune to the latent-shrinkage shortcut (Columbia) |
| `sindy` | law | CERA-SINDy: one sparse latent law Ξ shared by both climates (label-free) |
| `sindy_per_climate` | law (ablation) | same capacity, one Ξ per climate (no sharing) |
| `sindy_swdn` | law + distribution | optional: shared law + weak SWDN |
| `climax` | no alignment | pretrained ClimaX (variable aggregation as in the original model), last block + head fine-tuned on historical labels |
| `random_encoder` | control | untrained encoder (architecture prior only) |
| `raw`, `physics` | baselines | normalised input patch; physically motivated features (RH, shear, stability, MSE, …) |

All CERA variants: CNN encoder on 13 × 10 × 7 patches (~1000 km), 64-d latent of which 48 aligned,
5 × 128 predictor of the 70-point precipitation field, weights `(1−λp−λa−λd) L_rec + λp L_pred + λa L_align + λd L_dyn`.

## Data

**CESM2 (CMIP6), member r4i1p1f1, daily**, read lazily from the public Pangeo Google-Cloud archive (no account):

| Period | Experiment | Years | Role |
|---|---|---|---|
| `hist` | historical | 1985–2014 | labelled; train 1985–2006, val 2007–2009, test 2010–2014 |
| `early` | ssp585 | 2015–2044 | unlabelled climate for alignment / law sharing |
| `late` | ssp585 | 2071–2100 | out-of-distribution evaluation |
| `twin` | historical, member r1i1p1f1 | 1985–2014 | independent twin of `hist` (null for D2) |

Inputs: `tas, huss, hus850, hus500, ua850, va850, ua500, va500, zg500, psl, rsds, sfcWind` and the
850–500 hPa layer temperature derived from `zg` (hypsometric equation); target `pr`. Compared with the 16
Columbia variables, `ta850, ta500, wap500` are missing from the cloud archive for ssp585 (verified 2026-11-22).
The tropical band |lat| ≤ 30° is tiled into the same 246 patches as at Columbia. Missing values (850 hPa
below ground over high terrain, ~1.6 % of `zg850`) are imputed with the historical mean.

**Lorenz-96 testbed** (two-scale, K = 36, J = 10): the forcing F plays the climate (F = 10 historical, 12
alignment, 14/16/18 out of distribution, independent F = 10 twin); target = sub-grid coupling term (analogue
of a convective parameterisation, as in the original CERA setting). A single-scale run with known
coefficients validates the SINDy machinery (only the constant term = F may change).

### Storage (all outside the repository, in `$CLIMLAW_ROOT`)

| Item | Size |
|---|---|
| CESM2 band stores (4 periods × 14 fields, float16 with per-variable offsets) | 21.1 GB (from the extraction dry-run) |
| Lorenz-96 runs | < 0.1 GB |
| Analysis files (latent series of 30 patches, D1 samples, D3 histograms), 8 models × 3 seeds | ~6 GB |
| Checkpoints (+ ClimaX pretrained checkpoint, 0.9 GB) | ~1.5 GB |
| **Total** | **~30 GB** |

About 200 GB stream through the network during extraction but nothing raw is written to disk. Note that
`/scratch/scratch-space` on the CSLab cluster is purged automatically after ~15 days: never keep the only copy there.

## Repository layout

```
configs/            YAML configs (common paths, data, cesm2/*, l96/*, diagnostics/*)
scripts/            command-line entry points (extract, simulate, train, extract_latents, diagnostics, figures)
slurm/              CSLab sbatch scripts (cpunodes / gpunodes) and the training-grid submitter
src/climlaw/
  data/             Pangeo catalog + resumable extraction, band stores, patches, normalisation, Lorenz-96
  models/           autoencoders, predictor, alignment losses, sparse latent dynamics, CERA, ClimaX
  training/         resumable training loop
  analysis/         SINDy toolkit, D1/D2/D3, representations, extraction, figures, L96 ground truth
tests/              unit + end-to-end smoke tests on synthetic data (no network)
docs/               research plan
```

## Installation

```bash
conda env create -f environment.yml      # Python 3.12, PyTorch from PyPI (CUDA wheels)
conda activate climlaw
pytest                                   # 27 tests, ~1 min on CPU, synthetic data only
export CLIMLAW_ROOT=/path/to/your/workdir/climlaw   # ~30 GB free
```

Also set `CLIMLAW_ROOT` (and `CONDA_SH` if needed) at the top of `slurm/env.sh`. Submit every job from the
repository root; create `logs/` (kept in git) before the first submission.

## Reproducing the study

```bash
# 0. Data (CPU, network-bound; resumable — re-submit to continue)
python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml --dry-run   # coverage + size, writes nothing
sbatch slurm/extract_cesm2.sbatch
sbatch slurm/simulate_l96.sbatch
python scripts/download_climax.py --out $CLIMLAW_ROOT/pretrained/climax_5.625deg.ckpt   # login node

# 1. SINDy sanity check with known coefficients (CPU, minutes)
python scripts/l96_ground_truth.py --out $CLIMLAW_ROOT/results/l96/ground_truth

# 2. Training: 3 seeds per model (prints the commands; add --submit to submit)
bash slurm/submit_training.sh l96
bash slurm/submit_training.sh cesm2

# 3. Latents and prediction statistics, then D1-D3 + figures
sbatch slurm/extract_latents.sbatch configs/diagnostics/l96.yaml
sbatch slurm/extract_latents.sbatch configs/diagnostics/cesm2.yaml
sbatch slurm/diagnostics.sbatch configs/diagnostics/l96.yaml v1
sbatch slurm/diagnostics.sbatch configs/diagnostics/cesm2.yaml v1

# 4. Lorenz-96 hyper-parameter sweeps (training -> analysis per family -> merge)
bash slurm/submit_sweep_l96.sh --grid sindy_v2 --submit

# 5. Lorenz-96 with two training climates (F=10 labelled, F=16 unlabelled; unseen F=12, 14, 18),
#    incl. the parametric law Xi(F) = Xi0 + (F-10)/6 Xi1 (configs/l96_two/), training + analysis
bash slurm/submit_training.sh l96_two --submit --analysis v1
```

Results land in `$CLIMLAW_ROOT/results/<experiment>/<tag>/` (`d1.csv`, `d2_patches.csv`, `d2_summary.csv`,
`d3.csv`, `coefficients/`, `figures/`). Any config value can be overridden from the command line, e.g.
`python scripts/train.py --config configs/cesm2/sindy.yaml --seed 0 --override model.loss.lambda_dyn=0.2`.

**Nothing is ever deleted.** Training resumes from `last.pt`, completed runs are skipped, extraction resumes
from `progress.json`, and result tags or analysis files are never replaced without `--overwrite`.

Expected cost (estimates, not yet measured): CERA variants should train in tens of minutes on one RTX 4090/A6000 (1000 steps × 1024 samples per
epoch, early stopping); Lorenz-96 models train on CPU; the full CESM2 extraction takes a few hours.

## Changes with respect to the Columbia pipeline

* **Contiguous year splits** (the Columbia code split days at random, so consecutive, autocorrelated days fell in
  both train and test) and **OOD evaluation on 2071–2100** instead of the whole 2015–2100 period.
* Public cloud data instead of NCAR GLADE; 13/16 variables + derived layer temperature; float16 storage with
  offsets (0.01-level precision); missing-value imputation.
* Samples are drawn on the fly from gridded fields (no duplicated sample matrices), and consecutive-day pairs are
  available for the dynamics.
* ClimaX now follows the original encoder (variable aggregation by cross-attention before the Transformer); the
  Columbia variant (all variable tokens through the blocks) remains available with
  `model.climax.variable_aggregation: false`. The 5.625° checkpoint is still applied to ~1° patches (caveat).
* New: `marginal` (original-CERA) alignment, CERA-SINDy and its per-climate ablation, random-encoder and
  physics-feature controls, D2 and D3.

Reused from the Columbia code: CNN/MLP autoencoders, CERA predictor, SWD and SWDN losses, variable-wise
normalisation (log1p precipitation), patch tiling, physical candidate features, ClimaX weight transfer and
geographic positional-embedding interpolation, D1 protocols.

## Limitations

One Earth-system model and one scenario; daily 1000-km patches are open, forced systems, so the identified
laws describe the predictable part of the evolution (the seasonal cycle enters as a control); coefficient
comparisons are only meaningful in a common basis (historical standardisation + PCA), which is why
basis-free quantities (transfer R², e-folding spectra) are reported as well.

## References

* Liu, S. & O'Gorman, P. A. (2025). CERA: A framework for improved generalization of machine learning models to changed climates. arXiv:2509.00010.
* Beucler, T. et al. (2024). Climate-invariant machine learning. *Science Advances* 10, eadj7250.
* Brunton, S. L., Proctor, J. L. & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS* 113, 3932–3937.
* Champion, K., Lusch, B., Kutz, J. N. & Brunton, S. L. (2019). Data-driven discovery of coordinates and governing equations. *PNAS* 116, 22445–22451.
* Fasel, U., Kutz, J. N., Brunton, B. W. & Brunton, S. L. (2022). Ensemble-SINDy. *Proc. R. Soc. A* 478, 20210904.
* Nguyen, T. et al. (2023). ClimaX: A foundation model for weather and climate. *ICML*.
* Lorenz, E. N. (1996). Predictability: a problem partly solved. *ECMWF Seminar on Predictability*.
* Zhao, H., des Combes, R. T., Zhang, K. & Gordon, G. (2019). On learning invariant representations for domain adaptation. *ICML*.
* Arjovsky, M., Bottou, L., Gulrajani, I. & Lopez-Paz, D. (2019). Invariant risk minimization. arXiv:1907.02893.
* Fries, W. D., He, X. & Choi, Y. (2022). LaSDI: Parametric latent space dynamics identification. *CMAME* 399, 115436.
* Yin, Y. et al. (2021). LEADS: Learning dynamical systems that generalize across environments. *NeurIPS*.
