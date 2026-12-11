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


def test_dynamics_modes_coefficients_at():
    lib = PolynomialLibrary(2, 0, degree=1)
    for mode in ("shared", "per_climate", "parametric"):
        dyn = SparseDynamics(lib, 2, mode=mode)
        c = dyn.coefficients().detach()
        assert c.shape[0] == (1 if mode == "shared" else 2)
        at0, at1, at3 = (dyn.coefficients_at(m).detach() for m in (0.0, 1.0, 3.0))
        if mode == "shared":
            assert torch.equal(at0, at1) and torch.equal(at0, at3)
        elif mode == "per_climate":  # exact laws at the training climates, linear interpolation elsewhere
            assert torch.allclose(at0, c[0]) and torch.allclose(at1, c[1]) and torch.allclose(at3, 3 * c[1] - 2 * c[0])
        else:  # Xi0 + mu Xi1
            assert torch.allclose(at0, c[0]) and torch.allclose(at1, c[0] + c[1]) and torch.allclose(at3, c[0] + 3 * c[1])
    assert SparseDynamics(lib, 2, n_sets=2).mode == "per_climate" and SparseDynamics(lib, 2).mode == "shared"


def test_trained_law_skill_recovers_known_parametric_law():
    import numpy as np

    from climlaw.analysis.extraction import climate_parameters, trained_law_skill

    rng = np.random.default_rng(0)
    lib = PolynomialLibrary(2, 0, degree=1)
    dyn = SparseDynamics(lib, 2, mode="parametric")
    A0, A1 = np.array([[-0.10, 0.05], [-0.05, -0.10]]), np.array([[-0.05, 0.0], [0.0, -0.05]])
    with torch.no_grad():  # library terms: 1, y0, y1  ->  rows 1: of Xi are the linear map
        dyn.xi.zero_()
        dyn.xi[0, 1:] = torch.tensor(A0.T, dtype=torch.float32)
        dyn.xi[1, 1:] = torch.tensor(A1.T, dtype=torch.float32)
    mu = climate_parameters({"periods": {"hist": {"F": 10.0}, "warm": {"F": 16.0}, "hot": {"F": 22.0}}},
                            ["hist", "warm", "hot"], [10.0, 16.0])
    assert mu == {"hist": 0.0, "warm": 1.0, "hot": 2.0}
    sindy = {}
    for period, m in mu.items():  # linear AR(1) latents following the law at mu, observed in 3 patches
        A = np.eye(2) + A0 + m * A1
        z = np.zeros((3000, 3, 2))
        z[0] = rng.standard_normal((3, 2))
        for t in range(1, len(z)):
            z[t] = z[t - 1] @ A.T + 0.1 * rng.standard_normal((3, 2))
        sindy[period] = z.astype(np.float32)
    # standardise hist so that the hist frame used by the skill is (almost) the identity
    sd = sindy["hist"].reshape(-1, 2).std(axis=0)
    sindy = {k: v / sd for k, v in sindy.items()}
    skill = trained_law_skill(dyn, sindy, list(mu), 2, mu)
    for period in ("warm", "hot"):  # the law at the right mu beats the historical law
        assert skill[f"law_skill_{period}"] > skill[f"law_skill_hist_law_{period}"]
    assert skill["law_skill_hist"] == skill["law_skill_hist_law_hist"]


def test_trained_law_skill_with_controls():
    """A law with seasonal controls is evaluated with the stored controls (CESM2 case)."""
    import numpy as np

    from climlaw.analysis.extraction import trained_law_skill

    rng = np.random.default_rng(1)
    lib = PolynomialLibrary(2, 2, degree=1)  # terms: 1, y0, y1, u0, u1
    dyn = SparseDynamics(lib, 2, mode="shared")
    with torch.no_grad():
        dyn.xi.zero_()
        dyn.xi[0, 1:3] = torch.tensor([[-0.1, 0.0], [0.0, -0.1]])
        dyn.xi[0, 3:5] = torch.tensor([[0.3, 0.0], [0.0, 0.3]])
    T, P = 2000, 3
    u = np.stack([np.sin(np.arange(T) / 30.0), np.cos(np.arange(T) / 30.0)], axis=1).astype(np.float32)
    z = np.zeros((T, P, 2))
    for t in range(1, T):
        z[t] = z[t - 1] + z[t - 1] @ np.diag([-0.1, -0.1]) + 0.3 * u[t - 1] + 0.05 * rng.standard_normal((P, 2))
    sd = z.reshape(-1, 2).std(axis=0)
    mean = z.reshape(-1, 2).mean(axis=0)
    # express the true law in the standardised frame used by the skill: y = (z - mean) / sd
    with torch.no_grad():
        dyn.xi[0, 0] = torch.tensor(-0.1 * mean / sd, dtype=torch.float32)
        dyn.xi[0, 3:5] = torch.tensor(np.diag(0.3 / sd), dtype=torch.float32)
    sindy = {"hist": z.astype(np.float32), "hist_u": u}
    skill = trained_law_skill(dyn, sindy, ["hist"], 2, {"hist": 0.0})
    assert skill["law_skill_hist"] > 0.5
    no_u = trained_law_skill(dyn, {"hist": z.astype(np.float32)}, ["hist"], 2, {"hist": 0.0})
    assert no_u == {}  # without stored controls the law is not evaluated



def test_climax_full_finetune_analog_variables_and_layer_decay():
    from climlaw.data.patches import tile_patches
    from climlaw.models.climax import ClimaXFeatureExtractor, ClimaXModel

    ext = ClimaXFeatureExtractor(48, patch_size=2, embed_dim=32, depth=3, num_heads=4, aggregate=True)
    state = {}
    for k, v in ext.state_dict().items():
        if k.startswith("token_embeds."):
            i, rest = k.split(".")[1], k.split(".", 2)[2]
            state[f"token_embeds.{i}.proj.{rest}"] = v
        elif k.startswith("var_"):
            state[k.replace("var_", "channel_", 1)] = v
        else:
            state[k] = v
    state["channel_embed"] = torch.randn(1, 48, 32)
    state["pos_embed"] = torch.randn(1, 8, 32)
    grid = tile_patches(20, 21, 10, 7, np.linspace(-29.7, 29.7, 20), np.arange(21) * 1.25)
    inputs = ["tas", "huss", "hus850", "hus500", "ua850", "va850", "ua500", "va500", "zg500", "psl", "rsds",
              "sfcWind", "tlayer850_500"]
    mcfg = {"latent_dim": 16, "predictor": {"hidden_dim": 16, "n_hidden": 2}, "latent_norm": "hist",
            "climax": {"num_heads": 4, "finetune": "full", "layer_decay": 0.5, "new_variables": "analog"}}
    model = ClimaXModel(inputs, grid, 70, 2, mcfg, state=state)
    assert model.matched == inputs  # all 13 channels, 3 of them through analog embeddings
    x, p, u = torch.randn(4, 13, 10, 7), torch.tensor([0, 3, 5, 1]), torch.randn(4, 2)
    out = model.losses({"x_h": x, "y_h": torch.randn(4, 70), "p_h": p, "u_h": u})
    out["total"].backward()
    assert model.extractor.blocks[0].attn.qkv.weight.grad is not None  # every block is trained
    assert model.extractor.token_embeds[0].weight.grad is not None
    groups = model.optimizer_param_groups(1.0, 0.1)
    lrs = sorted({g["lr"] for g in groups})
    assert lrs == [0.5 ** 4, 0.5 ** 3, 0.5 ** 2, 0.5, 1.0]  # embeddings d^(depth+1) ... head 1
    n_params = sum(p.numel() for g in groups for p in g["params"])
    assert n_params == sum(p.numel() for p in model.parameters() if p.requires_grad)
    st = model.checkpoint_state()
    assert "extractor" in st and "latent_norm" in st
    model.load_checkpoint_state(st)
    model.eval()
    assert model.encode(x, p, u).shape == (4, 16)


def test_warmup_cosine_schedule():
    from climlaw.training.trainer import make_scheduler

    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sch = make_scheduler(opt, {"kind": "cosine", "warmup_epochs": 1, "min_lr_ratio": 0.1}, max_epochs=5, steps_per_epoch=10)
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert np.isclose(lrs[0], 0.1) and np.isclose(lrs[9], 1.0)  # linear warm-up over 10 steps
    assert lrs[10] <= 1.0 and lrs[-1] < 0.2 and all(a >= b - 1e-9 for a, b in zip(lrs[10:], lrs[11:]))
    assert make_scheduler(opt, None, 5, 10) is None
