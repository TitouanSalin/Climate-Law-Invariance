"""Resumable training loop for the CERA family and the ClimaX baseline.

Files written in the run directory (nothing is ever deleted):

* ``config.yaml``      resolved configuration (+ seed)
* ``normalizer.json``  normalisation statistics fitted on hist/train
* ``train.log``        log
* ``history.csv``      per-epoch train/validation losses
* ``last.pt``          full resume state (weights, optimiser, RNG, early-stopping counters)
* ``best.pt``          weights of the best validation epoch
* ``completed.json``   summary; when present, re-running the same command does nothing.

Sampling: every step draws random (day, patch) pairs on the fly — half from ``hist``/train with
labels, half from ``early``/train without labels (CERA family).  CERA-SINDy draws consecutive-day
pairs instead.  ClimaX only uses labelled historical samples.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import save_config
from ..data.dataset import PatchDataset
from ..data.normalization import Normalizer
from ..models import build_model
from ..utils import ensure_dir, get_device, get_logger, load_json, save_json, set_seed


def run_dir_for(cfg: dict, seed: int) -> Path:
    return Path(cfg["paths"]["runs"]) / cfg["experiment"] / cfg["name"] / f"seed{seed}"


def to_torch(batch: dict, device) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            tensor = torch.from_numpy(np.ascontiguousarray(value))
            if tensor.dtype == torch.float64:
                tensor = tensor.float()
            out[key] = tensor.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def make_scheduler(optimizer, scfg: dict | None, max_epochs: int, steps_per_epoch: int):
    """Per-step learning-rate schedule.  ``{kind: cosine, warmup_epochs: w, min_lr_ratio: r}``: linear
    warm-up over w epochs, then cosine decay to r x the base rate at ``max_epochs``.  None = constant."""
    if not scfg or scfg.get("kind", "constant") == "constant":
        return None
    if scfg["kind"] != "cosine":
        raise ValueError(f"Unknown learning-rate schedule {scfg['kind']!r}")
    import math

    warm = int(float(scfg.get("warmup_epochs", 0)) * steps_per_epoch)
    total = max(1, max_epochs * steps_per_epoch)
    floor = float(scfg.get("min_lr_ratio", 0.0))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_batch(data: PatchDataset, model, rng: np.random.Generator, batch_size: int, split: str = "train") -> dict:
    pairs = bool(getattr(model, "needs_pairs", False))
    if model.uses_unlabeled:
        half = batch_size // 2
        h = data.sample("hist", split, half, rng, pairs=pairs)
        s = data.sample("early", split, half, rng, pairs=pairs)
    else:
        h, s = data.sample("hist", split, batch_size, rng, pairs=False), None
    batch = {"x_h": h["x"], "y_h": h["y"], "u_h": h["u"], "p_h": h["p"]}
    if pairs:
        batch["x_h_next"] = h["x_next"]
    if s is not None:
        batch.update({"x_s": s["x"], "u_s": s["u"], "p_s": s["p"]})
        if pairs:
            batch["x_s_next"] = s["x_next"]
    return batch


@torch.no_grad()
def evaluate(model, batches: list[dict], device) -> dict:
    model.eval()
    acc = defaultdict(list)
    for batch in batches:
        for key, value in model.losses(to_torch(batch, device)).items():
            acc[key].append(float(value))
    model.train()
    return {key: float(np.mean(values)) for key, values in acc.items()}


def train_run(cfg: dict, seed: int, run_dir: str | Path | None = None, device=None, logger=None) -> dict:
    run_dir = ensure_dir(run_dir or run_dir_for(cfg, seed))
    logger = logger or get_logger("climlaw.train", run_dir / "train.log")
    done_path = run_dir / "completed.json"
    if done_path.exists():
        logger.info("Run %s already completed — nothing to do.", run_dir)
        return load_json(done_path)

    tcfg = cfg["train"]
    set_seed(seed)
    device = device or get_device(tcfg.get("device", "auto"))
    if device.type == "cpu":
        torch.set_num_threads(int(tcfg.get("num_threads", 8)))
    logger.info("Run %s | model %s | device %s", run_dir, cfg["model"].get("kind", "cera"), device)

    norm_path = run_dir / "normalizer.json"
    normalizer = Normalizer.load(norm_path) if norm_path.exists() else None
    periods = ["hist"] if cfg["model"].get("kind", "cera") in ("climax", "mlp_baseline") else ["hist", "early"]
    data = PatchDataset(cfg["dataset"], normalizer=normalizer, logger=logger, periods=periods)
    if tcfg.get("data_on_device", False) and device.type == "cuda":
        data.set_storage_device(device)  # batches gathered on the GPU (window protocol: large inputs)
    if normalizer is None:
        data.normalizer.save(norm_path)
    if not (run_dir / "config.yaml").exists():
        save_config({**cfg, "seed": int(seed)}, run_dir / "config.yaml")

    model = build_model(cfg, data).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable parameters: %s", f"{n_params:,}")

    max_epochs = int(tcfg.get("max_epochs", 50))
    best_path, last_path = run_dir / "best.pt", run_dir / "last.pt"
    if max_epochs == 0:  # e.g. the random-encoder control: no data loading needed
        torch.save({"model": model.checkpoint_state(), "epoch": 0}, best_path)
        summary = {"untrained": True, "best_epoch": 0, "seed": int(seed), "name": cfg.get("name")}
        save_json(summary, done_path)
        logger.info("Saved untrained model (max_epochs = 0).")
        return summary
    for period in periods:
        data.load(period)

    lr, wd = float(tcfg.get("lr", 1e-3)), float(tcfg.get("weight_decay", 1e-3))
    optimizer = torch.optim.AdamW(model.optimizer_param_groups(lr, wd))
    scheduler = make_scheduler(optimizer, tcfg.get("schedule"), int(tcfg.get("max_epochs", 50)),
                               int(tcfg.get("steps_per_epoch", 1000)))
    rng = np.random.default_rng(seed)
    start_epoch, best_val, best_epoch, wait, history = 1, float("inf"), 0, 0, []
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_checkpoint_state(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and ck.get("scheduler") is not None:
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best_val, best_epoch = ck["epoch"] + 1, ck["best_val"], ck["best_epoch"]
        wait, history = ck["wait"], ck["history"]
        rng.bit_generator.state = ck["rng_state"]
        logger.info("Resuming from epoch %d (best %.5f at epoch %d)", start_epoch, best_val, best_epoch)

    batch_size = int(tcfg.get("batch_size", 1024))
    steps = int(tcfg.get("steps_per_epoch", 1000))
    patience = int(tcfg.get("patience", 8))
    clip = float(tcfg.get("grad_clip", 0.0) or 0.0)
    thr = tcfg.get("threshold") or {}
    vrng = np.random.default_rng(seed + 10_000)
    val_batches = [make_batch(data, model, vrng, batch_size, split="val") for _ in range(int(tcfg.get("val_batches", 20)))]
    dyn = getattr(model, "dynamics", None)

    stopped = False
    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.time()
        model.train()
        acc = defaultdict(list)
        for _ in range(steps):
            out = model.losses(to_torch(make_batch(data, model, rng, batch_size), device))
            optimizer.zero_grad(set_to_none=True)
            out["total"].backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            for key, value in out.items():
                acc[key].append(float(value.detach()))
        thresholded = False
        if dyn is not None and thr:
            start, every = int(thr.get("start", 10)), int(thr.get("every", 5))
            stop = int(thr.get("stop", max_epochs))
            if start <= epoch <= stop and (epoch - start) % every == 0:
                n_active = dyn.threshold_(float(thr.get("tau", 0.02)))
                thresholded = True
                # Model selection restarts after every thresholding step, so the saved best model always has
                # the final sparsity pattern (otherwise best.pt can be a pre-threshold, non-sparse model).
                best_val, wait = float("inf"), 0
                logger.info("Sequential thresholding: %d active coefficients (model selection restarted)", n_active)
        val = evaluate(model, val_batches, device)
        row = {"epoch": epoch, "time_s": round(time.time() - t0, 2),
               **{f"train_{k}": float(np.mean(v)) for k, v in acc.items()}, **{f"val_{k}": v for k, v in val.items()}}
        if dyn is not None:
            row["n_active_terms"] = dyn.n_active()
            row["thresholded"] = thresholded
        history.append(row)
        if val["total"] < best_val - 1e-7:
            best_val, best_epoch, wait = val["total"], epoch, 0
            torch.save({"model": model.checkpoint_state(), "epoch": epoch, "val": val}, best_path)
        else:
            wait += 1
        torch.save({"model": model.checkpoint_state(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None, "epoch": epoch,
                    "best_val": best_val, "best_epoch": best_epoch, "wait": wait, "history": history,
                    "rng_state": rng.bit_generator.state}, last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        logger.info("epoch %3d | train %.4f | val %.4f (best %.4f @ %d) | %.0fs", epoch, row["train_total"],
                    val["total"], best_val, best_epoch, row["time_s"])
        if wait >= patience:
            logger.info("Early stopping at epoch %d", epoch)
            stopped = True
            break

    summary = {"best_epoch": best_epoch, "best_val": best_val, "epochs_run": len(history),
               "early_stopped": stopped, "seed": int(seed), "name": cfg.get("name"), "untrained": False}
    if dyn is not None:
        summary["n_active_terms"] = dyn.n_active()
    save_json(summary, done_path)
    logger.info("Done: best epoch %d, val %.5f", best_epoch, best_val)
    return summary
