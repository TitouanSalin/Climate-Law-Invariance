"""pr / q_sat(T) invariance test on synthetic CESM2-like stores."""

import numpy as np
import pytest

from climlaw.analysis.target_invariance_cesm2 import CANDIDATES, QUANTILES, qsat_gkg, run
from helpers import build_synthetic_cesm2, cesm2_dataset_cfg


def test_qsat_reference_values():
    assert qsat_gkg(np.array(300.0)) == pytest.approx(22.0, abs=0.3)
    assert qsat_gkg(np.array(273.15)) == pytest.approx(3.77, abs=0.05)
    T = np.array([290.0, 291.0])
    assert qsat_gkg(T)[1] / qsat_gkg(T)[0] == pytest.approx(1.065, abs=0.01)  # ~6.5 %/K at 290 K


def test_run_outputs(tmp_path):
    ds = cesm2_dataset_cfg(build_synthetic_cesm2(tmp_path))
    domain, tiles, info = run(ds, block_years=2)
    assert set(domain["candidate"]) == set(CANDIDATES) and set(domain["period"]) == {"twin", "early", "late"}
    assert len(domain) == len(CANDIDATES) * 3 * len(QUANTILES)
    late = domain[(domain.period == "late") & (domain.candidate == "raw")]
    assert info["warming_K"]["late"] > info["warming_K"]["hist"] + 1.0
    assert np.isfinite(late["change_pct"]).all() and np.isfinite(late["noise30_pct"]).all()
    assert set(tiles["quantile"]) == {0.99, 0.999} and info["n_tiles"] == 6
