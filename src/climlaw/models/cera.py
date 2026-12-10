"""CERA family: autoencoder + predictor on the aligned latent + optional alignment / law sharing.

Total loss (Columbia convention, weights sum to one with the reconstruction term):

    L = (1 - l_pred - l_align - l_dyn) L_rec + l_pred L_pred + l_align L_align + l_dyn L_dyn + l_l1 |Xi|_1

* L_rec   on historical and warm-climate inputs (both climates are seen by the autoencoder);
* L_pred  on historical labels only, predictor reads only the first ``align_dims`` latent dims;
* L_align between the aligned latents of the two climates (none / marginal / swd / swdn);
* L_dyn   shared sparse latent dynamics on (t, t+1) pairs of both climates (CERA-SINDy).

Variants used in the study: NoAlign, CERA-marginal (original CERA), CERA-SWD, CERA-SWDN,
CERA-SINDy (shared Xi), CERA-SINDy-per-climate (ablation), CERA-SINDy-parametric
(Xi0 + mu Xi1), and an untrained random encoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .alignment import alignment_loss
from .common import HistFrameNorm, OutputBounds
from .encoders import AutoEncoder
from .predictor import CERAPredictor
from .sindy_torch import PolynomialLibrary, SparseDynamics, dynamics_loss


class CERAModel(OutputBounds, nn.Module):
    uses_unlabeled = True

    def __init__(self, in_channels: int, spatial_shape: tuple[int, int], n_out: int, n_control: int,
                 mcfg: dict) -> None:
        super().__init__()
        self.latent_dim = int(mcfg.get("latent_dim", 64))
        self.align_dims = int(mcfg.get("align_dims", 48))
        if self.align_dims > self.latent_dim:
            raise ValueError("align_dims must be <= latent_dim")
        hidden = mcfg.get("ae_hidden")
        self.ae = AutoEncoder(mcfg.get("encoder", "cnn2d"), in_channels, spatial_shape, self.latent_dim,
                              tuple(hidden) if hidden else None, int(mcfg.get("cnn_downsample", 1)))
        # "hist": latents standardised in the historical frame (fixed scale, see HistFrameNorm)
        self.latent_norm = HistFrameNorm(self.latent_dim) if mcfg.get("latent_norm") == "hist" else None
        pc = mcfg.get("predictor", {})
        self.predictor = CERAPredictor(self.align_dims, n_out, int(pc.get("hidden_dim", 128)),
                                       int(pc.get("n_hidden", 5)))
        ac = mcfg.get("alignment", {}) or {}
        self.align_method = ac.get("method", "none") or "none"
        self.n_projections = int(ac.get("n_projections", 64))
        lc = mcfg.get("loss", {}) or {}
        self.lambda_pred = float(lc.get("lambda_pred", 0.1))
        self.lambda_align = float(lc.get("lambda_align", 0.0)) if self.align_method != "none" else 0.0
        dc = mcfg.get("dynamics", {}) or {}
        self.dyn_enabled = bool(dc.get("enabled", False))
        self.lambda_dyn = float(lc.get("lambda_dyn", 0.0)) if self.dyn_enabled else 0.0
        self.lambda_l1 = float(lc.get("lambda_l1", 0.0)) if self.dyn_enabled else 0.0
        if self.lambda_pred + self.lambda_align + self.lambda_dyn >= 1.0:
            raise ValueError("lambda_pred + lambda_align + lambda_dyn must be < 1 (reconstruction weight > 0)")
        self.dynamics: SparseDynamics | None = None
        if self.dyn_enabled:
            self.dyn_dims = int(dc.get("dims", 8))
            if self.dyn_dims > self.align_dims:
                raise ValueError("dynamics.dims must be <= align_dims")
            self.dyn_controls = bool(dc.get("controls", True)) and n_control > 0
            library = PolynomialLibrary(self.dyn_dims, n_control if self.dyn_controls else 0,
                                        degree=int(dc.get("degree", 2)))
            mode = dc.get("mode") or ("shared" if dc.get("shared", True) else "per_climate")
            self.dynamics = SparseDynamics(library, self.dyn_dims, mode=mode)
            # forcing values of the two training climates: mu = (F - F0) / (F1 - F0) for any other climate
            self.dyn_param_values = [float(v) for v in dc.get("param_values", [0.0, 1.0])]
        self.analysis_slice = mcfg.get("analysis_latent", "aligned")

    # ------------------------------------------------------------------ interface
    @property
    def needs_pairs(self) -> bool:
        return self.dynamics is not None and self.lambda_dyn > 0

    def _encode(self, x: torch.Tensor, n_ref: int | None = None) -> torch.Tensor:
        z = self.ae.encoder(x)
        return self.latent_norm(z, n_ref) if self.latent_norm is not None else z

    def encode(self, x: torch.Tensor, p=None, u=None) -> torch.Tensor:
        return self._encode(x)

    def analysis_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z[:, : self.align_dims] if self.analysis_slice == "aligned" else z

    def predict_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.bound(self.predictor(z[:, : self.align_dims]))

    def predict(self, x: torch.Tensor, p=None, u=None) -> torch.Tensor:
        return self.predict_from_latent(self.encode(x))

    def optimizer_param_groups(self, lr: float, weight_decay: float) -> list[dict]:
        return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": lr, "weight_decay": weight_decay}]

    def checkpoint_state(self) -> dict:
        return self.state_dict()

    def load_checkpoint_state(self, state: dict) -> None:
        self.load_state_dict(state)

    # ------------------------------------------------------------------ losses
    def losses(self, batch: dict) -> dict:
        x_h, y_h, x_s = batch["x_h"], batch["y_h"], batch["x_s"]
        nh, ns = x_h.shape[0], x_s.shape[0]
        parts = [x_h, x_s]
        if self.needs_pairs:
            parts += [batch["x_h_next"], batch["x_s_next"]]
        x_all = torch.cat(parts, dim=0)
        z = self._encode(x_all, n_ref=nh)  # historical rows first: they define the latent frame
        x_hat = self.ae.decoder(z)
        rec = F.mse_loss(x_hat, x_all)
        z_h, z_s = z[:nh], z[nh:nh + ns]
        pred = F.mse_loss(self.predict_from_latent(z_h), y_h)
        a = self.align_dims
        align = (alignment_loss(self.align_method, z_h[:, :a], z_s[:, :a], self.n_projections)
                 if self.lambda_align > 0 else z.new_zeros(()))
        if self.needs_pairs:
            d = self.dyn_dims
            z_h1, z_s1 = z[nh + ns:2 * nh + ns], z[2 * nh + ns:]
            u_h = batch.get("u_h") if self.dyn_controls else None
            u_s = batch.get("u_s") if self.dyn_controls else None
            dyn = dynamics_loss(self.dynamics, [(z_h[:, :d], z_h1[:, :d], u_h), (z_s[:, :d], z_s1[:, :d], u_s)])
            l1 = self.dynamics.l1()
        else:
            dyn, l1 = z.new_zeros(()), z.new_zeros(())
        w_rec = 1.0 - self.lambda_pred - self.lambda_align - self.lambda_dyn
        total = w_rec * rec + self.lambda_pred * pred + self.lambda_align * align + self.lambda_dyn * dyn \
            + self.lambda_l1 * l1
        return {"total": total, "rec": rec, "pred": pred, "align": align, "dyn": dyn, "l1": l1}
