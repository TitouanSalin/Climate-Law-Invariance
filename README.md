# Climate-Invariant Learning using Law Alignment with SINDy

Code for my CSC2539 final project (University of Toronto, Fall 2026). The report is in
[report/final_report.pdf](report/final_report.pdf).

CERA ([Liu & O'Gorman, 2026](https://doi.org/10.1029/2025MS005431)) makes a model generalize to a warmer
climate by aligning the latent distributions of the two climates. If that alignment were perfect, the predicted
distribution could not change between climates, so the model could not predict, for example, more intense
extreme rainfall. This project tests an alternative, CERA-SINDy, in which the latent states of both climates
follow the same sparse dynamical law instead of the same distribution. Both approaches are compared on a
two-scale Lorenz-96 system and on daily tropical precipitation from the CESM2 climate model, with an MLP and a
fine-tuned ClimaX as baselines.

Main findings:

- On Lorenz-96, distribution alignment removes a large part of the signal and degrades extrapolation, while
  CERA-SINDy learns a law that transfers to unseen forcings and keeps most of the signal.
- On CESM2, the autoencoder-based models generalize better than the MLP and ClimaX, with or without alignment.
- On CESM2, distribution alignment gives a small gain in R² but loses most of the projected change in extreme
  precipitation, and law alignment brings no clear benefit.

## Reproduce the figures and tables

The result files behind the report are in [results/](results) (1 MB), so every figure and table can be rebuilt
in under a minute, without data, GPU or PyTorch:

```bash
git clone https://github.com/TitouanSalin/Climate-Law-Invariance.git
cd Climate-Law-Invariance
pip install numpy scipy pandas matplotlib pyyaml
python scripts/report_figures.py          # writes reproduced/figures and reproduced/tables
```

The text of the figures is rendered with LaTeX if `latex`, `dvipng` and the `newtx` fonts are installed, and
with a similar font otherwise.

| In the report | Result files (in `results/`) | Computed by |
|---|---|---|
| Table 1 (Lorenz-96) | `l96_two/v1/` | `run_diagnostics.py` |
| Table 2 (CESM2) | `cesm2w/v1/`, `cesm2w/v1/stats/` | `run_diagnostics.py`, `seed_stats.py` |
| Fig. 1 (overview) | none, illustration | `report_figures.py` |
| Fig. 2 (Lorenz-96 sweep) | `l96/sweep/`, `l96/sweep2/` | `merge_results.py` |
| Fig. 3 (linear probes) | `cesm2w/latent_physics/` | `latent_physics.py` |
| Fig. 4 (alignment sweep) | `cesm2w/sweep_v1/`, `cesm2w/latent_physics_sweep/` | `run_diagnostics.py`, `latent_physics.py` |
| Fig. 5 (temperature scaling) | `cesm2w/apparent_scaling/` | `apparent_scaling.py` |
| Sec. 4.1, SINDy recovers the Lorenz-96 law | `l96/ground_truth/` | `l96_ground_truth.py` |
| Sec. 5.2, distance between latents vs signal | `cesm2w/v1/stats/seed_correlations.csv` | `seed_stats.py` |
| Sec. 5.2, terms of the parametric law | `cesm2w/latent_dynamics/v1/law_terms.csv` | `latent_dynamics.py` |
| Sec. 5.3, linear predictability of the latents | `cesm2w/latent_dynamics/v1/linear_predictability.csv` | `latent_dynamics.py` |
| Sec. 5.4, significance of the trends | `reproduced/tables/sweep_trends.csv` | `report_figures.py` |
| Sec. 5.5, precipitation divided by saturation humidity | `cesm2w/target_normalization/` | `target_invariance_cesm2.py` |

## Repository layout

```
configs/      one YAML file per model: cesm2w/ (CESM2), l96_two/ (Table 1), l96/ (Fig. 2),
              plus data/ (extraction, simulation) and diagnostics/ (evaluation)
src/climlaw/  data pipeline, models and losses, training loop, analyses
scripts/      command-line entry points
slurm/        job scripts used on our cluster
results/      result files behind the report
report/       final report
tests/        unit tests and small end-to-end runs on synthetic data
```

Where to look first: the alignment losses are in
[models/alignment.py](src/climlaw/models/alignment.py), the latent law in
[models/sindy_torch.py](src/climlaw/models/sindy_torch.py), the full training objective in
[models/cera.py](src/climlaw/models/cera.py), and the diagnostics D1, D2 and D3 in
[analysis/](src/climlaw/analysis).

## Run the full pipeline

### Installation

Python 3.12. `requirements.txt` pins the versions used for the analyses.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest                                    # about 2 minutes on CPU, no data needed
export CLIMLAW_ROOT=/path/to/workdir      # data, runs and new results go here, outside the repository
```

The CESM2 models were trained on AMD MI100 GPUs with PyTorch 2.8.0 (ROCm 6.4). The code also runs on NVIDIA GPUs,
and the Lorenz-96 experiments only need a CPU. Runs are seeded (seeds 0, 1 and 2), but retraining on other
hardware will not give bit-identical numbers.

### Lorenz-96

```bash
python scripts/simulate_l96.py --config configs/data/l96.yaml
python scripts/l96_ground_truth.py --out $CLIMLAW_ROOT/results/l96/ground_truth

# Table 1
for m in noalign marginal swd swdn sindy sindy_per_climate sindy_param random_encoder; do
  for s in 0 1 2; do python scripts/train.py --config configs/l96_two/$m.yaml --seed $s --device cpu; done
done
python scripts/extract_latents.py --config configs/diagnostics/l96_two.yaml --device cpu
python scripts/run_diagnostics.py --config configs/diagnostics/l96_two.yaml --tag v1
```

The sweep of Fig. 2 has about 80 configurations with three seeds each, so it is meant for a cluster. Each command
prints its jobs, and submits them with `--submit`. Wait for one to finish before starting the next:

```bash
bash slurm/submit_training.sh l96 --analysis v1
bash slurm/submit_sweep_l96.sh --grid align_sindy_v1
bash slurm/submit_sweep_l96.sh --grid sindy_v2
```

### CESM2

Data come from the public CMIP6 archive on Google Cloud ([Pangeo](https://pangeo-data.github.io/pangeo-cmip6-cloud/)),
without an account. The extraction keeps the tropical band of the variables we use (3 GB for the targets and 18 GB
for the inputs) and can be interrupted and resumed. The ClimaX weights come from
[Hugging Face](https://huggingface.co/tungnd/climax).

```bash
python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml
python scripts/extract_cesm2.py --config configs/data/cesm2_window.yaml
python scripts/download_climax.py --out $CLIMLAW_ROOT/pretrained/climax_1.40625deg.ckpt

# Table 2
for m in noalign marginal swd swdn sindy sindy_per_climate sindy_param mlp climax random_encoder; do
  for s in 0 1 2; do python scripts/train.py --config configs/cesm2w/$m.yaml --seed $s; done
done
python scripts/extract_latents.py --config configs/diagnostics/cesm2w.yaml
python scripts/run_diagnostics.py --config configs/diagnostics/cesm2w.yaml --tag v1
python scripts/seed_stats.py --results $CLIMLAW_ROOT/results/cesm2w/v1

# Fig. 4: alignment weights between NoAlign and CERA-Marginal
for m in marginal_la1e-4 marginal_la1e-3 marginal_la1e-2 marginal_la1e-1; do
  for s in 0 1 2; do python scripts/train.py --config configs/cesm2w/$m.yaml --seed $s; done
done
python scripts/extract_latents.py --config configs/diagnostics/cesm2w_sweep.yaml
python scripts/run_diagnostics.py --config configs/diagnostics/cesm2w_sweep.yaml --tag sweep_v1

# Figs. 3 and 4b: linear probes of the latents
for c in cesm2w cesm2w_sweep; do
  python scripts/latent_physics.py extract --config configs/diagnostics/$c.yaml
  python scripts/latent_physics.py analyse --config configs/diagnostics/$c.yaml --tag v1
done

# Fig. 5 and the remaining checks
R=$CLIMLAW_ROOT/results/cesm2w
python scripts/apparent_scaling.py --samples $R/latent_physics/samples.npz --out $R/apparent_scaling/v1
python scripts/target_invariance_cesm2.py --config configs/cesm2w/noalign.yaml --out $R/target_normalization/v1
python scripts/latent_dynamics.py --runs $CLIMLAW_ROOT/runs/cesm2w --out $R/latent_dynamics/v1
```

Then rebuild the figures and tables from your own runs:

```bash
python scripts/report_figures.py --results $CLIMLAW_ROOT/results
```

Training resumes automatically after an interruption, and finished runs are skipped. On Slurm,
`slurm/submit_training.sh` and `slurm/submit_sweep_cesm2w.sh` submit the same steps with their dependencies; set
your paths in `slurm/env.sh` and adapt the partition names first.

| Training time per run | Hardware | Time |
|---|---|---|
| Lorenz-96 models | 4 CPU cores | 2 to 8 min |
| NoAlign and CERA variants | 1 MI100 | 25 to 60 min |
| CERA-SINDy variants | 1 MI100 | about 2 h |
| MLP | 1 MI100 | 4 min |
| ClimaX | 1 MI100 | 4.3 h |

### Trained models

The [v1.0 release](https://github.com/TitouanSalin/Climate-Law-Invariance/releases/tag/v1.0) has the trained models
of Tables 1 and 2 and Fig. 4, with their configurations and training curves (163 MB). To skip the training steps,
extract the archive into the work directory and continue from `extract_latents.py`:

```bash
tar -xzf climlaw_checkpoints_v1.0.tar.gz -C $CLIMLAW_ROOT
```

The fine-tuned ClimaX models are not included because of their size (1.3 GB); the commands above retrain them.

## License

The code is under the [MIT license](LICENSE). The CESM2 data and the ClimaX weights are not redistributed here and
keep their own licenses. Parts of the code are adapted from my earlier research code.
