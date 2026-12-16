#!/usr/bin/env python
"""Download a pretrained ClimaX checkpoint once (run on a login node: compute nodes may lack internet).

    python scripts/download_climax.py --out $CLIMLAW_ROOT/pretrained/climax_1.40625deg.ckpt

Skips the download if the file already exists.  The file is written to <out>.part and renamed
when complete.
"""

import argparse
import os
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.models.climax import CLIMAX_URLS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="1.40625deg", choices=sorted(CLIMAX_URLS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        print(f"{out} already exists ({out.stat().st_size / 1e6:.0f} MB) — nothing to do")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    url = CLIMAX_URLS[args.variant]
    print(f"Downloading {url} -> {out}")
    urllib.request.urlretrieve(url, part)
    os.replace(part, out)
    print(f"Done ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
