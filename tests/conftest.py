import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from helpers import build_synthetic_cesm2  # noqa: E402


@pytest.fixture(scope="session")
def cesm2_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cesm2")
    build_synthetic_cesm2(root)
    return root


@pytest.fixture(scope="session")
def l96_root(tmp_path_factory):
    from climlaw.data.l96 import run_from_config

    root = tmp_path_factory.mktemp("l96")
    cfg = {"l96": {"out_dir": str(root / "data" / "l96"), "K": 12, "J": 4, "h": 1.0, "b": 10.0, "c": 10.0,
                   "dt": 0.002, "sample_every": 25, "spinup_mtu": 2.0, "n_samples": 1200,
                   "runs": {"hist": {"F": 10.0, "seed": 1}, "early": {"F": 12.0, "seed": 2},
                            "late": {"F": 16.0, "seed": 3}, "twin": {"F": 10.0, "seed": 4}}}}
    run_from_config(cfg)
    return root
