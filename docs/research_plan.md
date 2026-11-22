# Research plan — "Aligning laws, not distributions"

Deadline: **15 December 2026** (CVPR template, 6–8 pages including references).

## 1. Question

CERA makes the latent *distribution* of a warm climate match the historical one, so that a predictor trained
with historical labels can be applied out of distribution. Physics only guarantees that the *laws* relating
states are climate-invariant. We ask whether distribution alignment produces law invariance, and whether it
preserves the climate-change signal of the predicted variable.

## 2. Notions of invariance

| Notion | Constraint | Data needed | Status in this project |
|---|---|---|---|
| Distribution (CERA) | `p_hist(z) = p_warm(z)` | warm inputs, no labels | trained (marginal / SWD / SWDN) and measured (D1) |
| Static law (closure) | `E[y \| z]` identical across climates (IRM/ICP principle) | labels in every climate | measured only (D3 uses ssp585 labels for evaluation) |
| Dynamical law | `z_{t+1} = G(z_t, u_t)` with the same `G` | trajectories only, no labels | trained (CERA-SINDy) and measured (D2) |

## 3. Hypotheses and the evidence that decides them

* **H1 (pushforward ceiling)** — signal ratio (D3) decreases as distribution distance (D1) decreases; joint
  alignment (SWD/SWDN) is closer to the ceiling than marginal alignment. Figure `fig_h1_alignment_vs_signal`.
* **H2 (distribution vs law)** — relation between D1 and D2 across models and seeds; on Lorenz-96 the true law
  is known, so we can tell whether a change of the identified law is real or representation-induced.
  Figure `fig_h2_distribution_vs_law`, `fig_d2_law_invariance`.
* **H3 (law alignment)** — `sindy` vs `sindy_per_climate` (same capacity, no sharing) and vs `noalign`: law
  invariance (D2), signal preservation (D3), cost in R². Tables from `d2_summary.csv` and `d3.csv`.
* **Sanity** — SINDy recovers the Lorenz-96 coefficients and only the forcing term changes with F
  (`fig_l96_ground_truth`); random encoder and raw inputs give the floor of D2.

## 4. Experiment matrix

| Experiment | Models | Seeds | Compute |
|---|---|---|---|
| Lorenz-96 | noalign, marginal, swd, swdn, sindy, sindy_per_climate, random_encoder (+ raw) | 3 | CPU |
| CESM2 | the same + climax (+ raw, physics) | 3 | 1 GPU per run |

## 5. Mapping to the report

1. Introduction — invariance of distributions vs laws, pushforward argument, contributions.
2. Related work — climate-invariant ML (Beucler, CERA), equation discovery and latent dynamics (SINDy, SINDy-AE,
   LaSDI, E-SINDy), multi-environment dynamics (LEADS, CoDA), invariant prediction (ICP/IRM, Zhao et al.),
   OOD tests of ML climate/weather models.
3. Method — CERA family and CERA-SINDy losses; D1/D2/D3 definitions; data (CESM2 + Lorenz-96).
4. Experiments — L96 ground truth, L96 study, CESM2 study.
5. Results — H1–H3 figures and tables, ablations (marginal vs joint alignment, shared vs per-climate law,
   sparse vs dense dynamics).
6. Limitations — one ESM, open patches, ClimaX resolution mismatch, imputation of 850 hPa fields.

## 6. Timeline

| Dates | Step |
|---|---|
| 22–25 Nov | environment, CESM2 extraction, L96 simulation, L96 ground truth |
| 26 Nov – 1 Dec | L96 training grid, diagnostics; go/no-go on the metrics |
| 2–7 Dec | CESM2 training grid (3 seeds), extraction, diagnostics |
| 8 Dec | freeze experiments |
| 9–14 Dec | writing, figures, code clean-up |
