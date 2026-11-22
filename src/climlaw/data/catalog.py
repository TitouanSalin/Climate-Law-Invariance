"""Lookup and lazy opening of CMIP6 zarr stores in the public Pangeo Google-Cloud archive.

Verified on 2026-11-22: for CESM2 ``r4i1p1f1`` (table ``day``) the archive holds complete
historical (1850–2014) and ssp585 (2015–2100) series for ``hus/ua/va/zg`` (8 pressure levels),
``tas, huss, pr, psl, rsds, sfcWind, hurs, hfls, rlut, clt`` and ``prw`` (table ``Eday``);
``ta`` (any level) and ``wap`` (ssp585) are missing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import ensure_dir

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"


def load_catalog(source_id: str = "CESM2", cache_path: str | Path | None = None,
                 url: str = PANGEO_CATALOG_URL) -> pd.DataFrame:
    """Return the catalog rows of one model.  The full CSV is ~80 MB; it is streamed and filtered.

    If ``cache_path`` is given and exists it is used directly; otherwise the filtered rows are
    written there (a small CSV) for later runs.
    """
    if cache_path is not None and Path(cache_path).exists():
        return pd.read_csv(cache_path)
    parts = [chunk[chunk["source_id"] == source_id] for chunk in pd.read_csv(url, chunksize=200_000)]
    df = pd.concat(parts, ignore_index=True)
    if cache_path is not None:
        ensure_dir(Path(cache_path).parent)
        df.to_csv(cache_path, index=False)
    return df


def find_zstore(catalog: pd.DataFrame, experiment_id: str, member_id: str, table_id: str,
                variable_id: str, grid_label: str = "gn") -> str:
    """Return the most recent zstore URL (gs://...) for one dataset, or raise LookupError."""
    sel = catalog[
        (catalog["experiment_id"] == experiment_id)
        & (catalog["member_id"] == member_id)
        & (catalog["table_id"] == table_id)
        & (catalog["variable_id"] == variable_id)
        & (catalog["grid_label"] == grid_label)
    ]
    if sel.empty:
        raise LookupError(
            f"No Pangeo zstore for {variable_id} / {table_id} / {experiment_id} / {member_id} / {grid_label}"
        )
    if "version" in sel.columns:
        sel = sel.sort_values("version")
    return str(sel.iloc[-1]["zstore"])


def _open_mapper(mapper):
    import xarray as xr

    try:  # xarray >= 2025: explicit cftime decoder object
        coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        return xr.open_zarr(mapper, consolidated=True, chunks=None, decode_times=coder)
    except (AttributeError, TypeError):  # older xarray
        return xr.open_zarr(mapper, consolidated=True, chunks=None, use_cftime=True)


def open_zstore(zstore: str, protocol: str = "auto"):
    """Open a zarr store lazily (no dask, nothing downloaded until values are indexed).

    ``protocol``: ``gcs`` (needs gcsfs, anonymous), ``https`` (plain HTTP) or ``auto``.
    """
    import fsspec

    if protocol in ("auto", "gcs"):
        try:
            import gcsfs  # noqa: F401

            return _open_mapper(fsspec.get_mapper(zstore, token="anon"))
        except ImportError:
            if protocol == "gcs":
                raise
    url = zstore.replace("gs://", "https://storage.googleapis.com/")
    return _open_mapper(fsspec.get_mapper(url))
