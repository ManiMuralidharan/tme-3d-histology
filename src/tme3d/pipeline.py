"""End-to-end processing of one sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import TMEParams, tme_features
from .register import register_stack
from .segment import detect_cells, segment_compartment


def run_sample(stack: np.ndarray, channels: dict[str, int], voxel_size, sample_id: str = "sample",
               patient_id: str | None = None, register: bool = True, max_angle: float = 0.0,
               params: TMEParams | None = None, cell_radius_um: float = 4.0,
               cell_threshold_rel: float = 0.25) -> dict:
    """Register, segment and measure one serial-section stack.

    Returns a dict with:
      features      one-row DataFrame (sample_id, patient_id, TME features) ready to stack
                    across a cohort and pass to the fusion / tissue-to-blood repositories
      profile       immune density versus distance to the tumour boundary
      registration  per-section transforms (audit trail)
      masks         tumour / vessel masks and immune cell coordinates
    """
    if register:
        aligned, reg = register_stack(stack, max_angle=max_angle)
    else:
        aligned, reg = stack, pd.DataFrame({"section": range(stack.shape[0])})
    tumor = segment_compartment(aligned[..., channels["tumor"]], voxel_size)
    cells = detect_cells(aligned[..., channels["immune"]], voxel_size, cell_radius_um=cell_radius_um,
                         threshold_rel=cell_threshold_rel)
    vessel = segment_compartment(aligned[..., channels["vessel"]], voxel_size, sigma_um=1.0,
                                 min_volume_um3=200.0) if "vessel" in channels else None
    feats, profile = tme_features(tumor, cells, voxel_size, vessel, params)
    row = {"sample_id": sample_id, "patient_id": patient_id or sample_id, **feats}
    row["registration_min_ncc"] = float(reg["ncc_after"].min()) if "ncc_after" in reg else np.nan
    profile.insert(0, "sample_id", sample_id)
    reg.insert(0, "sample_id", sample_id)
    return {"features": pd.DataFrame([row]), "profile": profile, "registration": reg,
            "masks": {"tumor": tumor, "vessel": vessel, "immune_cells": cells}, "aligned": aligned}


def write_outputs(result: dict, out_dir: str | Path, save_aligned: bool = False) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sid = result["features"]["sample_id"].iloc[0]
    result["features"].to_csv(out / f"{sid}_features.csv", index=False)
    result["profile"].to_csv(out / f"{sid}_infiltration_profile.csv", index=False)
    result["registration"].to_csv(out / f"{sid}_registration.csv", index=False)
    pd.DataFrame(result["masks"]["immune_cells"], columns=["z", "y", "x"]).to_csv(out / f"{sid}_immune_cells.csv", index=False)
    if save_aligned:
        import tifffile
        tifffile.imwrite(str(out / f"{sid}_aligned.tif"), result["aligned"])
    return out
