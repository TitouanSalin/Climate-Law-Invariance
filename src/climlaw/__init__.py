"""climlaw — distribution vs. law invariance of learned climate representations.

CSC2539 final project (University of Toronto), continuing the CERA study started at
Columbia University (Gentine Lab).  The package contains:

* ``climlaw.data``      — resumable CESM2 extraction from the Pangeo cloud, local band stores,
                          patch sampling, normalisation and the two-scale Lorenz-96 testbed;
* ``climlaw.models``    — CERA family (NoAlign / marginal-EMD / SWD / SWDN / CERA-SINDy) and ClimaX;
* ``climlaw.training``  — resumable training loop (never deletes outputs);
* ``climlaw.analysis``  — diagnostics D1 (distribution invariance), D2 (law invariance, SINDy)
                          and D3 (climate-change signal preservation), plus figures.
"""

__version__ = "0.1.0"
