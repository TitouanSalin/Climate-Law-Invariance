"""ClimaX baseline (Nguyen et al., ICML 2023) on CESM2 patches, ported from the Columbia notebook
``CMIP_variable_exp5_baseline_ClimaX_enhanced.ipynb``.

* Pretrained weights: ``tungnd/climax`` on HuggingFace (``5.625deg.ckpt`` by default; the patch
  size, width and depth are read from the checkpoint, so ``1.40625deg.ckpt`` also loads).
* Token, variable, variable-aggregation, lead-time embeddings and Transformer blocks are loaded; the
  positional embedding is bilinearly interpolated at the geographic token centres of every patch.
  By default the encoder follows ClimaX (variables aggregated by cross-attention before the
  Transformer).  ``variable_aggregation: false`` reproduces the Columbia variant (all V x L tokens
  through the blocks, mean-pooled over variables), whose blocks see out-of-distribution inputs.
* Frozen backbone except the last block and final norm (fine-tuned with a reduced learning rate);
  a trained head compresses tokens to a 64-d latent (attention pooling) and predicts ``pr``.
* Caveat for the report: the 5.625 degree checkpoint is applied to ~1 degree patches (tokens of ~2
  degrees instead of 11.25 degrees during pre-training).
* Only the trainable parts are saved in run checkpoints (the 880 MB backbone is not duplicated).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .common import HistFrameNorm, OutputBounds

CLIMAX_VARS = [
    "land_sea_mask", "orography", "lattitude",
    "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
    "toa_incident_solar_radiation", "total_precipitation",
    "geopotential_50", "geopotential_250", "geopotential_500", "geopotential_600", "geopotential_700",
    "geopotential_850", "geopotential_925",
    "u_component_of_wind_50", "u_component_of_wind_250", "u_component_of_wind_500",
    "u_component_of_wind_600", "u_component_of_wind_700", "u_component_of_wind_850",
    "u_component_of_wind_925",
    "v_component_of_wind_50", "v_component_of_wind_250", "v_component_of_wind_500",
    "v_component_of_wind_600", "v_component_of_wind_700", "v_component_of_wind_850",
    "v_component_of_wind_925",
    "temperature_50", "temperature_250", "temperature_500", "temperature_600", "temperature_700",
    "temperature_850", "temperature_925",
    "specific_humidity_50", "specific_humidity_250", "specific_humidity_500", "specific_humidity_600",
    "specific_humidity_700", "specific_humidity_850", "specific_humidity_925",
    "vorticity_500", "vorticity_850",
    "mean_sea_level_pressure", "10m_wind_speed", "total_cloud_cover",
]
assert len(CLIMAX_VARS) == 48

# Our channel names -> ClimaX (ERA5) variables.  huss, rsds and tlayer850_500 have no counterpart.
CHANNEL_TO_CLIMAX = {
    "tas": "2m_temperature",
    "hus850": "specific_humidity_850",
    "hus500": "specific_humidity_500",
    "ua850": "u_component_of_wind_850",
    "va850": "v_component_of_wind_850",
    "ua500": "u_component_of_wind_500",
    "va500": "v_component_of_wind_500",
    "zg500": "geopotential_500",
    "zg850": "geopotential_850",
    "psl": "mean_sea_level_pressure",
    "sfcWind": "10m_wind_speed",
}

# Inputs without a pretrained ClimaX variable: in the "analog" mode they get their own (trainable) token and
# variable embeddings, initialised from the physically closest pretrained variable.
CHANNEL_ANALOGS = {
    "huss": "specific_humidity_925",               # 2 m specific humidity  <- lowest humidity level
    "rsds": "toa_incident_solar_radiation",        # surface downwelling shortwave <- top-of-atmosphere solar
    "tlayer850_500": "temperature_700",            # 850-500 hPa layer temperature <- mid-layer temperature
}

CLIMAX_URLS = {
    "5.625deg": "https://huggingface.co/tungnd/climax/resolve/main/5.625deg.ckpt",
    "1.40625deg": "https://huggingface.co/tungnd/climax/resolve/main/1.40625deg.ckpt",
}


class ClimaXMLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class ClimaXAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = self.attn_drop((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B, N, C)))


class ClimaXBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0,
                 attn_drop: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ClimaXAttention(dim, num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = ClimaXMLP(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ClimaXFeatureExtractor(nn.Module):
    """ClimaX encoder.

    ``aggregate=True`` (faithful to ClimaX): per-variable tokens + variable embedding are aggregated
    over variables by cross-attention with a learned query, then the (geographic) positional and
    lead-time embeddings are added and the Transformer runs on L tokens.
    ``aggregate=False`` reproduces the Columbia variant: all V x L tokens (+ positional embedding)
    go through the blocks and are mean-pooled over variables afterwards.
    """

    def __init__(self, n_vars: int, patch_size: int = 2, embed_dim: int = 1024, depth: int = 8,
                 num_heads: int = 16, mlp_ratio: float = 4.0, drop_rate: float = 0.1,
                 attn_drop_rate: float = 0.0, aggregate: bool = True) -> None:
        super().__init__()
        self.n_vars, self.embed_dim, self.patch_size, self.aggregate = n_vars, embed_dim, patch_size, aggregate
        self.token_embeds = nn.ModuleList(
            [nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size) for _ in range(n_vars)])
        self.channel_embed = nn.Parameter(torch.zeros(1, n_vars, 1, embed_dim))
        nn.init.trunc_normal_(self.channel_embed, std=0.02)
        if aggregate:
            self.var_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.var_agg = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
            self.lead_time_embed = nn.Linear(1, embed_dim)
        self.blocks = nn.ModuleList(
            [ClimaXBlock(embed_dim, num_heads, mlp_ratio, drop_rate, attn_drop_rate) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def tokenize(self, x: torch.Tensor, pos_embed: torch.Tensor, lead_time: float = 0.0):
        B, V, _, _ = x.shape
        toks = [self.token_embeds[v](x[:, v:v + 1]).flatten(2).transpose(1, 2) for v in range(V)]
        tokens = torch.stack(toks, dim=1) + self.channel_embed  # (B, V, L, D)
        L, D = tokens.shape[2], self.embed_dim
        if not self.aggregate:
            tokens = tokens + pos_embed.unsqueeze(1)
            return tokens.reshape(B, V * L, D), V, L
        flat = tokens.permute(0, 2, 1, 3).reshape(B * L, V, D)
        query = self.var_query.expand(B * L, -1, -1)
        agg, _ = self.var_agg(query, flat, flat, need_weights=False)
        lead = self.lead_time_embed(torch.full((1, 1), float(lead_time), device=x.device, dtype=agg.dtype))
        return agg.reshape(B, L, D) + pos_embed + lead, 1, L

    def forward_frozen(self, x, pos_embed, lead_time: float = 0.0):
        tokens, V, P = self.tokenize(x, pos_embed, lead_time)
        for blk in self.blocks[:-1]:
            tokens = blk(tokens)
        return tokens, V, P

    def forward_tail(self, tokens, V: int, P: int):
        B = tokens.shape[0]
        tokens = self.norm(self.blocks[-1](tokens)).reshape(B, V, P, self.embed_dim)
        return tokens.mean(dim=1)  # mean over variables -> (B, P, D)


class ClimaXHead(nn.Module):
    """compress (D -> 256 -> latent) per token, attention pooling, CERA-style predictor."""

    def __init__(self, embed_dim: int, latent_dim: int, n_out: int, hidden_dim: int = 128,
                 n_hidden: int = 5, control_dim: int = 2) -> None:
        super().__init__()
        self.control_dim = control_dim
        self.compress = nn.Sequential(nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, latent_dim))
        self.attn_pool = nn.Linear(latent_dim, 1, bias=False)
        layers, d = [], latent_dim + control_dim
        for _ in range(n_hidden):
            layers += [nn.Linear(d, hidden_dim), nn.LeakyReLU(0.1)]
            d = hidden_dim
        layers.append(nn.Linear(d, n_out))
        self.predictor = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def pool(self, agg: torch.Tensor) -> torch.Tensor:
        small = self.compress(agg)
        w = torch.softmax(self.attn_pool(small), dim=1)
        return (w * small).sum(dim=1)

    def predict(self, latent: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        inp = latent if self.control_dim == 0 else torch.cat([latent, u], dim=1)
        return self.predictor(inp)

    def forward(self, agg: torch.Tensor, u: torch.Tensor | None):
        latent = self.pool(agg)
        return latent, self.predict(latent, u)


# ------------------------------------------------------------------------------ checkpoint
def load_climax_state(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"ClimaX checkpoint not found at {path}. Download it once from a login node, e.g.\n"
            f"  python scripts/download_climax.py --out {path}\n(source: {CLIMAX_URLS['5.625deg']})")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw)
    return {(k[4:] if k.startswith("net.") else k): v for k, v in state.items()}


def _first_key(state: dict, *names: str):
    for name in names:
        if name in state:
            return name
    return None


def infer_architecture(state: dict) -> dict:
    var_key = _first_key(state, "channel_embed", "var_embed")
    if var_key is None:
        raise KeyError("ClimaX checkpoint has neither 'channel_embed' nor 'var_embed'")
    embed_dim = int(state[var_key].shape[-1])
    depth = len({k.split(".")[1] for k in state if k.startswith("blocks.") and k.endswith("norm1.weight")})
    patch_size = int(state["token_embeds.0.proj.weight"].shape[-1])
    n_tok = int(state["pos_embed"].shape[1])
    h = int(round(math.sqrt(n_tok / 2)))
    mlp_hidden = int(state["blocks.0.mlp.fc1.weight"].shape[0])
    return {"embed_dim": embed_dim, "depth": depth, "patch_size": patch_size, "grid": (h, 2 * h),
            "mlp_ratio": mlp_hidden / embed_dim, "var_key": var_key}


def transfer_pretrained(extractor: ClimaXFeatureExtractor, state: dict, climax_idx: list[int]) -> int:
    """Copy pretrained tensors.  Pretrained checkpoints name the variable modules ``channel_*``
    (the ClimaX code renames them ``var_*``); both spellings are accepted."""
    ours = extractor.state_dict()
    n = 0
    for key in list(ours):
        if (key.startswith("blocks.") or key.startswith("norm.")) and key in state \
                and ours[key].shape == state[key].shape:
            ours[key].copy_(state[key])
            n += 1
    var_key = infer_architecture(state)["var_key"]
    for v, cidx in enumerate(climax_idx):
        ours["channel_embed"][0, v, 0, :].copy_(state[var_key][0, cidx, :])
        ours[f"token_embeds.{v}.weight"].copy_(state[f"token_embeds.{cidx}.proj.weight"])
        ours[f"token_embeds.{v}.bias"].copy_(state[f"token_embeds.{cidx}.proj.bias"])
    if extractor.aggregate:
        pairs = {"var_query": ("channel_query", "var_query"),
                 "var_agg.in_proj_weight": ("channel_agg.in_proj_weight", "var_agg.in_proj_weight"),
                 "var_agg.in_proj_bias": ("channel_agg.in_proj_bias", "var_agg.in_proj_bias"),
                 "var_agg.out_proj.weight": ("channel_agg.out_proj.weight", "var_agg.out_proj.weight"),
                 "var_agg.out_proj.bias": ("channel_agg.out_proj.bias", "var_agg.out_proj.bias"),
                 "lead_time_embed.weight": ("lead_time_embed.weight",),
                 "lead_time_embed.bias": ("lead_time_embed.bias",)}
        for ours_key, candidates in pairs.items():
            src = _first_key(state, *candidates)
            if src is None or ours[ours_key].shape != state[src].shape:
                raise KeyError(f"Checkpoint lacks a compatible {candidates[0]!r}; set "
                               "model.climax.variable_aggregation: false to use the Columbia variant")
            ours[ours_key].copy_(state[src])
            n += 1
    extractor.load_state_dict(ours)
    return n


def _padded_centers(values: np.ndarray, p: int) -> np.ndarray:
    pad = (-len(values)) % p
    vals = np.concatenate([values, np.repeat(values[-1:], pad)]) if pad else values
    return vals.reshape(-1, p).mean(axis=1)


def geographic_pos_embed(state: dict, patch_lat: np.ndarray, patch_lon: np.ndarray, patch_size: int,
                         lat_descending: bool = False) -> torch.Tensor:
    """Interpolate the pretrained token grid embedding at every patch's token centres -> (P, n_tok, D).

    The pretraining data of ClimaX were regridded with latitudes ascending from -90 + res/2
    (``src/data_preprocessing/regrid.py``), so the first token row is the southernmost one;
    ``lat_descending=True`` (the earlier default, inherited from the Columbia port) flips it.
    """
    from scipy.interpolate import RegularGridInterpolator

    pos = state["pos_embed"].squeeze(0).float().numpy()
    arch = infer_architecture(state)
    h, w = arch["grid"]
    D = pos.shape[-1]
    H, W = h * patch_size, w * patch_size
    res = 360.0 / W
    lats = (90.0 - res * np.arange(H)) if lat_descending else (-90.0 + res / 2 + res * np.arange(H))
    lons = res * np.arange(W)
    tok_lat = lats.reshape(h, patch_size).mean(axis=1)
    tok_lon = lons.reshape(w, patch_size).mean(axis=1)
    grid = pos.reshape(h, w, D)
    order = np.argsort(tok_lat)
    interp = RegularGridInterpolator((tok_lat[order], tok_lon), grid[order], method="linear",
                                     bounds_error=False, fill_value=None)
    out = []
    for lat_row, lon_row in zip(patch_lat, patch_lon):
        plat = _padded_centers(np.asarray(lat_row, dtype=float), patch_size)
        plon = _padded_centers(np.asarray(lon_row, dtype=float), patch_size)
        lat_g, lon_g = np.meshgrid(plat, plon, indexing="ij")
        out.append(interp(np.stack([lat_g.ravel(), lon_g.ravel()], axis=1)).astype(np.float32))
    return torch.from_numpy(np.stack(out))


class ClimaXModel(OutputBounds, nn.Module):
    """ClimaX encoder + attention-pooled 64-d latent + CERA-style predictor, historical labels only.

    ``climax.finetune``: ``last_block`` (frozen backbone except the last block and final norm, the
    original setting) or ``full`` (every parameter trained, with layer-wise learning-rate decay
    ``climax.layer_decay`` from the head down to the embeddings).  ``climax.new_variables: analog``
    also feeds the inputs that have no pretrained ClimaX variable (see ``CHANNEL_ANALOGS``).
    ``model.latent_norm: hist`` standardises the pooled latent (all training rows are historical).
    """

    uses_unlabeled = False
    needs_pairs = False

    def __init__(self, input_names: list[str], grid, n_out: int, n_control: int, mcfg: dict,
                 state: dict | None = None) -> None:
        super().__init__()
        cc = mcfg.get("climax", {})
        state = state if state is not None else load_climax_state(cc["checkpoint"])
        arch = infer_architecture(state)
        mapping = dict(CHANNEL_TO_CLIMAX)
        if cc.get("new_variables") == "analog":
            mapping.update(CHANNEL_ANALOGS)
        self.channel_idx = [i for i, n in enumerate(input_names) if n in mapping]
        if not self.channel_idx:
            raise ValueError("None of the input channels maps to a ClimaX variable")
        climax_idx = [CLIMAX_VARS.index(mapping[input_names[i]]) for i in self.channel_idx]
        self.matched = [input_names[i] for i in self.channel_idx]
        self.patch_size = arch["patch_size"]
        self.depth = arch["depth"]
        self.extractor = ClimaXFeatureExtractor(len(self.channel_idx), self.patch_size, arch["embed_dim"],
                                                arch["depth"], int(cc.get("num_heads", 16)), arch["mlp_ratio"],
                                                float(cc.get("drop_rate", 0.1)), 0.0,
                                                aggregate=bool(cc.get("variable_aggregation", True)))
        self.lead_time = float(cc.get("lead_time", 0.0))
        transfer_pretrained(self.extractor, state, climax_idx)
        if grid.lat is None:
            raise ValueError("ClimaX needs latitude/longitude of the patches (CESM2 only)")
        self.register_buffer("pos_embed", geographic_pos_embed(state, grid.lat, grid.lon, self.patch_size,
                                                               bool(cc.get("lat_descending", False))),
                             persistent=False)
        ph, pw = grid.shape
        self.pad = ((-ph) % self.patch_size, (-pw) % self.patch_size)
        self.finetune = str(cc.get("finetune", "last_block" if cc.get("finetune_last_block", True) else "none"))
        if self.finetune not in ("full", "last_block", "none"):
            raise ValueError(f"climax.finetune must be full, last_block or none, got {self.finetune!r}")
        for prm in self.extractor.parameters():
            prm.requires_grad = self.finetune == "full"
        if self.finetune == "last_block":
            for prm in list(self.extractor.blocks[-1].parameters()) + list(self.extractor.norm.parameters()):
                prm.requires_grad = True
        self.backbone_lr_mult = float(cc.get("backbone_lr_mult", 0.1))
        self.layer_decay = float(cc.get("layer_decay", 0.75))
        self.use_bf16 = bool(cc.get("bf16", True))
        self.head = ClimaXHead(arch["embed_dim"], int(mcfg.get("latent_dim", 64)), n_out,
                               int(mcfg.get("predictor", {}).get("hidden_dim", 128)),
                               int(mcfg.get("predictor", {}).get("n_hidden", 5)), control_dim=n_control)
        self.latent_norm = HistFrameNorm(int(mcfg.get("latent_dim", 64))) if mcfg.get("latent_norm") == "hist" else None

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, self.channel_idx]
        if any(self.pad):
            x = F.pad(x, (0, self.pad[1], 0, self.pad[0]), mode="replicate")
        return x

    def train(self, mode: bool = True):
        """Frozen parts always stay in eval mode (deterministic features, no dropout)."""
        super().train(mode)
        if self.finetune != "full":
            self.extractor.token_embeds.eval()
            if self.extractor.aggregate:
                self.extractor.var_agg.eval()
            for blk in self.extractor.blocks[:-1]:
                blk.eval()
        return self

    def _amp(self, device):
        amp = device.type == "cuda" and self.use_bf16
        # bf16 where supported (Ampere/Ada, AMD MI100+); fp16 on older GPUs (RTX 20xx, GTX 1080 Ti)
        dtype = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
        return amp, dtype

    def features(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        xs = self._prep(x)
        pos = self.pos_embed[p]
        amp, amp_dtype = self._amp(x.device)
        if self.finetune == "full":
            with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp):
                tokens, V, P = self.extractor.forward_frozen(xs, pos, self.lead_time)
                out = self.extractor.forward_tail(tokens, V, P)
            return out.float()
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp):
            tokens, V, P = self.extractor.forward_frozen(xs, pos, self.lead_time)
        tokens = tokens.float()
        if self.finetune == "last_block":  # gradients flow unless the caller disabled them
            return self.extractor.forward_tail(tokens, V, P)
        with torch.no_grad():
            return self.extractor.forward_tail(tokens, V, P)

    def _latent(self, x, p, n_ref: int | None = None):
        latent = self.head.pool(self.features(x, p))
        return self.latent_norm(latent, n_ref) if self.latent_norm is not None else latent

    def encode(self, x, p, u=None):
        return self._latent(x, p)

    def predict(self, x, p, u=None):
        return self.bound(self.head.predict(self._latent(x, p), u))

    def analysis_latent(self, z):
        return z

    def losses(self, batch: dict) -> dict:
        x = batch["x_h"]
        latent = self._latent(x, batch["p_h"], n_ref=x.shape[0])  # every training row is historical
        pred = self.bound(self.head.predict(latent, batch.get("u_h")))
        loss = F.mse_loss(pred, batch["y_h"])
        return {"total": loss, "pred": loss}

    def optimizer_param_groups(self, lr: float, weight_decay: float) -> list[dict]:
        def split(params, scale):  # no weight decay on biases, norms and embeddings (1-D / embedding tensors)
            params = [p for p in params if p.requires_grad]
            decay = [p for p in params if p.ndim > 1 and p is not self.extractor.channel_embed]
            no_decay = [p for p in params if not (p.ndim > 1 and p is not self.extractor.channel_embed)]
            return [g for g in ({"params": decay, "lr": lr * scale, "weight_decay": weight_decay},
                                {"params": no_decay, "lr": lr * scale, "weight_decay": 0.0}) if g["params"]]

        groups = split(list(self.head.parameters()), 1.0)
        if self.finetune == "last_block":
            tail = list(self.extractor.blocks[-1].parameters()) + list(self.extractor.norm.parameters())
            groups += split(tail, self.backbone_lr_mult)
        elif self.finetune == "full":  # layer-wise decay: head 1, last block d, ..., embeddings d^(depth+1)
            ex = self.extractor
            groups += split(list(ex.norm.parameters()) + list(ex.blocks[-1].parameters()), self.layer_decay)
            for i in range(self.depth - 2, -1, -1):
                groups += split(list(ex.blocks[i].parameters()), self.layer_decay ** (self.depth - i))
            emb = list(ex.token_embeds.parameters()) + [ex.channel_embed]
            if ex.aggregate:
                emb += [ex.var_query] + list(ex.var_agg.parameters()) + list(ex.lead_time_embed.parameters())
            groups += split(emb, self.layer_decay ** (self.depth + 1))
        return groups

    def checkpoint_state(self) -> dict:
        state = {"head": self.head.state_dict(), "finetune": self.finetune}
        if self.latent_norm is not None:
            state["latent_norm"] = self.latent_norm.state_dict()
        if self.finetune == "full":
            state["extractor"] = self.extractor.state_dict()
        else:
            state["last_block"] = self.extractor.blocks[-1].state_dict()
            state["norm"] = self.extractor.norm.state_dict()
        return state

    def load_checkpoint_state(self, state: dict) -> None:
        self.head.load_state_dict(state["head"])
        if "latent_norm" in state and self.latent_norm is not None:
            self.latent_norm.load_state_dict(state["latent_norm"])
        if "extractor" in state:
            self.extractor.load_state_dict(state["extractor"])
        else:
            self.extractor.blocks[-1].load_state_dict(state["last_block"])
            self.extractor.norm.load_state_dict(state["norm"])
