import numpy as np
import torch

from climlaw.models.alignment import marginal_wasserstein, normalized_sliced_wasserstein, sliced_wasserstein
from climlaw.models.cera import CERAModel
from climlaw.models.sindy_torch import PolynomialLibrary, SparseDynamics, dynamics_loss
from helpers import model_cfg


def test_alignment_losses_properties():
    torch.manual_seed(0)
    z = torch.randn(256, 8)
    assert sliced_wasserstein(z, z).item() < 1e-6
    assert marginal_wasserstein(z, z).item() < 1e-6
    shifted = z + 1.0
    assert marginal_wasserstein(z, shifted).item() > 0.9
    # SWD shrinks with a global rescaling of both clouds, SWDN does not (the Columbia finding)
    a, b = torch.randn(512, 8), torch.randn(512, 8) + 0.5
    assert sliced_wasserstein(0.1 * a, 0.1 * b).item() < 0.2 * sliced_wasserstein(a, b).item()
    g = torch.Generator().manual_seed(0)
    n1 = normalized_sliced_wasserstein(a, b, generator=g).item()
    g = torch.Generator().manual_seed(0)
    n2 = normalized_sliced_wasserstein(0.1 * a, 0.1 * b, generator=g).item()
    assert abs(n1 - n2) < 1e-4


def test_library_names_and_thresholding():
    lib = PolynomialLibrary(3, n_control=2, degree=2)
    assert lib.n_terms == 1 + 3 + 6 + 2 and lib.names[0] == "1" and "y0*y1" in lib.names
    dyn = SparseDynamics(lib, 3, n_sets=2)
    y, u = torch.randn(10, 3), torch.randn(10, 2)
    assert dyn(y, u, climate=1).shape == (10, 3)
    with torch.no_grad():
        dyn.xi.fill_(0.5)
        dyn.xi[0, 0, 0] = 0.0
    assert dyn.threshold_(0.1) == dyn.mask.numel() - 1


def test_dynamics_loss_is_scale_invariant():
    torch.manual_seed(1)
    lib = PolynomialLibrary(2, degree=2)
    dyn = SparseDynamics(lib, 2)
    z0, z1 = torch.randn(64, 2), torch.randn(64, 2)
    l1 = dynamics_loss(dyn, [(z0, z1, None), (z0 + 1, z1 + 1, None)])
    l2 = dynamics_loss(dyn, [(10 * z0, 10 * z1, None), (10 * (z0 + 1), 10 * (z1 + 1), None)])
    assert torch.isclose(l1, l2, rtol=1e-4)


def _batch(pairs: bool, n=8):
    b = {"x_h": torch.randn(n, 13, 10, 7), "y_h": torch.randn(n, 70), "x_s": torch.randn(n, 13, 10, 7),
         "u_h": torch.randn(n, 2), "u_s": torch.randn(n, 2)}
    if pairs:
        b["x_h_next"], b["x_s_next"] = torch.randn(n, 13, 10, 7), torch.randn(n, 13, 10, 7)
    return b


def test_cera_variants_forward_and_backward():
    for method, dyn in (("none", False), ("marginal", False), ("swd", False), ("swdn", False), ("none", True)):
        lam = 0.3 if method != "none" else 0.0
        model = CERAModel(13, (10, 7), 70, 2, model_cfg(method=method, lam_align=lam, dynamics=dyn))
        out = model.losses(_batch(model.needs_pairs))
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert model.predict(torch.randn(4, 13, 10, 7)).shape == (4, 70)
        assert model.analysis_latent(model.encode(torch.randn(4, 13, 10, 7))).shape == (4, 12)


def test_climax_model_with_fake_checkpoint():
    from climlaw.data.patches import tile_patches
    from climlaw.models.climax import ClimaXFeatureExtractor, ClimaXModel

    ext = ClimaXFeatureExtractor(48, patch_size=2, embed_dim=32, depth=2, num_heads=4, aggregate=True)
    state = {}
    for k, v in ext.state_dict().items():
        if k.startswith("token_embeds."):
            i, rest = k.split(".")[1], k.split(".", 2)[2]
            state[f"token_embeds.{i}.proj.{rest}"] = v
        elif k.startswith("var_"):
            state[k.replace("var_", "channel_", 1)] = v  # pretrained checkpoints use channel_* names
        else:
            state[k] = v
    state["channel_embed"] = torch.randn(1, 48, 32)
    state["pos_embed"] = torch.randn(1, 8, 32)
    lat = np.linspace(-29.7, 29.7, 20)
    lon = np.arange(21) * 1.25
    grid = tile_patches(20, 21, 10, 7, lat, lon)
    inputs = ["tas", "huss", "hus850", "hus500", "ua850", "va850", "ua500", "va500", "zg500", "psl", "rsds",
              "sfcWind", "tlayer850_500"]
    model = ClimaXModel(inputs, grid, 70, 2, {"latent_dim": 16, "predictor": {"hidden_dim": 16, "n_hidden": 2},
                                               "climax": {"num_heads": 4}}, state=state)
    assert model.matched == ["tas", "hus850", "hus500", "ua850", "va850", "ua500", "va500", "zg500", "psl", "sfcWind"]
    x, p, u = torch.randn(3, 13, 10, 7), torch.tensor([0, 3, 5]), torch.randn(3, 2)
    assert model.encode(x, p, u).shape == (3, 16) and model.predict(x, p, u).shape == (3, 70)
    out = model.losses({"x_h": x, "y_h": torch.randn(3, 70), "p_h": p, "u_h": u})
    out["total"].backward()
    frozen = model.extractor.blocks[0].attn.qkv.weight
    assert frozen.grad is None and model.extractor.blocks[-1].attn.qkv.weight.grad is not None
    st = model.checkpoint_state()
    model.load_checkpoint_state(st)
    columbia = ClimaXModel(inputs, grid, 70, 2, {"latent_dim": 16, "predictor": {"hidden_dim": 16, "n_hidden": 2},
                                                  "climax": {"num_heads": 4, "variable_aggregation": False}},
                           state=state)
    assert columbia.predict(x, p, u).shape == (3, 70)
