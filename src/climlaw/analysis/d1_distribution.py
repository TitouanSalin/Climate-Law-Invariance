"""D1 — distribution invariance of a representation across climates.

Same protocols as the Columbia aggregate notebook:

* normalised sliced Wasserstein distance: both clouds standardised with the historical centroid
  and scalar RMS dispersion, 200 random 1-D projections (scipy W1);
* climate classifier: PCA (16 components, fitted on train) + MLPClassifier (64, 64), balanced
  classes, 70/30 split; reported with its chance level (lower = more invariant);
* RMS dispersion of every climate (raw scale) to detect the latent-shrinkage shortcut.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def _ref_frame(Z_ref: np.ndarray) -> tuple[np.ndarray, float]:
    mu = Z_ref.mean(axis=0)
    s = float(np.sqrt(np.mean(np.sum((Z_ref - mu) ** 2, axis=1))))
    return mu, (s if s > 0 else 1.0)


def normalized_swd(Z_ref: np.ndarray, Z_other: np.ndarray, n_projections: int = 200, seed: int = 0) -> float:
    mu, s = _ref_frame(Z_ref)
    A, B = (Z_ref - mu) / s, (Z_other - mu) / s
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((n_projections, A.shape[1]))
    proj /= np.linalg.norm(proj, axis=1, keepdims=True) + 1e-12
    return float(np.mean([wasserstein_distance(A @ p, B @ p) for p in proj]))


def normalized_centroid_distance(Z_ref: np.ndarray, Z_other: np.ndarray) -> float:
    mu, s = _ref_frame(Z_ref)
    return float(np.linalg.norm(Z_other.mean(axis=0) - mu) / s)


def rms_dispersion(Z: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((Z - Z.mean(axis=0)) ** 2, axis=1))))


def classifier_accuracy(latents: dict[str, np.ndarray], seed: int = 0, pca_dim: int = 16,
                        train_frac: float = 0.7, max_per_class: int = 20000) -> tuple[float, float]:
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPClassifier

    rng = np.random.default_rng(seed)
    names = list(latents)
    n_class = min(min(len(latents[k]) for k in names), max_per_class)
    n_train = int(train_frac * n_class)
    Xtr, ytr, Xte, yte = [], [], [], []
    for label, name in enumerate(names):
        idx = rng.permutation(len(latents[name]))[:n_class]
        Xtr.append(latents[name][idx[:n_train]])
        Xte.append(latents[name][idx[n_train:]])
        ytr.append(np.full(n_train, label))
        yte.append(np.full(n_class - n_train, label))
    Xtr, Xte, ytr, yte = np.vstack(Xtr), np.vstack(Xte), np.concatenate(ytr), np.concatenate(yte)
    n_pca = min(pca_dim, Xtr.shape[1], Xtr.shape[0] - 1)
    pca = PCA(n_components=n_pca, random_state=seed).fit(Xtr)
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), activation="relu", solver="adam", max_iter=500,
                        random_state=seed, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
    clf.fit(pca.transform(Xtr), ytr)
    return float(clf.score(pca.transform(Xte), yte)), 1.0 / len(names)


def run_d1(latents: dict[str, np.ndarray], ref: str = "hist", seed: int = 0, n_projections: int = 200,
           classifier_periods: list[str] | None = None) -> dict:
    out = {"rms_" + k: rms_dispersion(v) for k, v in latents.items()}
    for name, Z in latents.items():
        if name == ref:
            continue
        out[f"swd_{ref}_{name}"] = normalized_swd(latents[ref], Z, n_projections, seed)
        out[f"centroid_{ref}_{name}"] = normalized_centroid_distance(latents[ref], Z)
        acc, chance = classifier_accuracy({ref: latents[ref], name: Z}, seed)
        out[f"clf_acc_{ref}_{name}"], out[f"clf_chance_{ref}_{name}"] = acc, chance
    periods = classifier_periods or list(latents)
    if len(periods) > 2:
        acc, chance = classifier_accuracy({k: latents[k] for k in periods}, seed)
        out["clf_acc_all"], out["clf_chance_all"] = acc, chance
    return out
