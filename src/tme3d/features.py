"""Spatial tumour-microenvironment features measured in 3D."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


@dataclass
class TMEParams:
    margin_um: float = 50.0          # half-width of the invasive-margin band around the tumour boundary
    desert_density: float = 2000.0   # immune cells per mm^3 (core + margin) below which a tumour is "desert"
    inflamed_ratio: float = 0.5      # core / margin immune density at or above which a tumour is "inflamed"
    tls_eps_um: float = 30.0         # DBSCAN neighbourhood for tertiary-lymphoid-structure-like clusters
    tls_min_cells: int = 15          # minimum immune cells in such a cluster
    profile_max_um: float = 200.0    # infiltration profile range (+/- around the boundary)
    profile_bin_um: float = 20.0


def signed_distance(mask: np.ndarray, voxel_size) -> np.ndarray:
    """Distance (micrometres) to the mask boundary: negative inside, positive outside."""
    if not mask.any():
        raise ValueError("Tumour mask is empty: check the tumour channel or the segmentation threshold")
    d_out = ndimage.distance_transform_edt(~mask, sampling=voxel_size)
    d_in = ndimage.distance_transform_edt(mask, sampling=voxel_size)
    return np.where(mask, -d_in, d_out)


def _compartments(sd: np.ndarray, margin: float):
    return {"core": sd < -margin, "margin": np.abs(sd) <= margin, "stroma": sd > margin}


def classify_phenotype(core_density: float, margin_density: float, params: TMEParams) -> str:
    """Immune phenotype from compartment densities (cells per mm^3)."""
    if core_density + margin_density < params.desert_density:
        return "desert"
    if margin_density == 0 or core_density / margin_density >= params.inflamed_ratio:
        return "inflamed"
    return "excluded"


def infiltration_profile(sd: np.ndarray, cells_sd: np.ndarray, voxel_size, params: TMEParams) -> pd.DataFrame:
    """Immune density (cells per mm^3) in distance bins around the tumour boundary.

    Negative distance = inside the tumour. Each bin's density divides the cells in that
    shell by the shell's volume, so differently sized tumours are comparable.
    """
    edges = np.arange(-params.profile_max_um, params.profile_max_um + params.profile_bin_um, params.profile_bin_um)
    voxel_mm3 = float(np.prod(voxel_size)) * 1e-9
    vol_counts, _ = np.histogram(sd, bins=edges)
    cell_counts, _ = np.histogram(cells_sd, bins=edges)
    vol_mm3 = vol_counts * voxel_mm3
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.where(vol_mm3 > 0, cell_counts / vol_mm3, np.nan)
    return pd.DataFrame({"distance_um": (edges[:-1] + edges[1:]) / 2, "cells": cell_counts,
                         "volume_mm3": vol_mm3, "density_per_mm3": dens})


def _per_section_phenotypes(tumor: np.ndarray, cells: np.ndarray, voxel_size, params: TMEParams) -> list[str]:
    """Phenotype each section would get if it were analysed alone (2D)."""
    thick = voxel_size[0]
    out = []
    for z in range(tumor.shape[0]):
        m = tumor[z]
        if m.sum() < 10:
            continue
        sd2 = np.where(m, -ndimage.distance_transform_edt(m, sampling=voxel_size[1:]),
                       ndimage.distance_transform_edt(~m, sampling=voxel_size[1:]))
        comp = _compartments(sd2, params.margin_um)
        cz = cells[cells[:, 0] == z]
        csd = sd2[cz[:, 1], cz[:, 2]] if len(cz) else np.array([])
        px_mm3 = voxel_size[1] * voxel_size[2] * thick * 1e-9   # slice treated as a slab of one section thickness
        dens = {}
        for k in ("core", "margin"):
            vol = comp[k].sum() * px_mm3
            n = int(((csd < -params.margin_um) if k == "core" else (np.abs(csd) <= params.margin_um)).sum())
            dens[k] = n / vol if vol > 0 else 0.0
        out.append(classify_phenotype(dens["core"], dens["margin"], params))
    return out


def tme_features(tumor: np.ndarray, cells: np.ndarray, voxel_size, vessel: np.ndarray | None = None,
                 params: TMEParams | None = None) -> tuple[dict, pd.DataFrame]:
    """Measure TME features from a tumour mask (z, y, x), immune cell centroids (n, 3) and an
    optional vessel mask. Returns (one-row feature dict, infiltration profile table)."""
    params = params or TMEParams()
    voxel_size = tuple(float(v) for v in voxel_size)
    voxel_mm3 = float(np.prod(voxel_size)) * 1e-9
    cells = np.asarray(cells, dtype=int).reshape(-1, 3)
    sd = signed_distance(tumor, voxel_size)
    comp = _compartments(sd, params.margin_um)
    cells_sd = sd[cells[:, 0], cells[:, 1], cells[:, 2]] if len(cells) else np.array([])
    cell_comp = {"core": cells_sd < -params.margin_um, "margin": np.abs(cells_sd) <= params.margin_um,
                 "stroma": cells_sd > params.margin_um}

    f: dict = {"tumor_volume_mm3": tumor.sum() * voxel_mm3, "n_immune_cells": int(len(cells))}
    for k in ("core", "margin", "stroma"):
        vol = comp[k].sum() * voxel_mm3
        n = int(cell_comp[k].sum())
        f[f"immune_n_{k}"] = n
        f[f"immune_density_{k}_per_mm3"] = n / vol if vol > 0 else np.nan
    core_d = np.nan_to_num(f["immune_density_core_per_mm3"]); marg_d = np.nan_to_num(f["immune_density_margin_per_mm3"])
    f["core_to_margin_ratio"] = core_d / marg_d if marg_d > 0 else np.nan
    f["median_infiltration_depth_um"] = float(-np.median(cells_sd[cells_sd < 0])) if (cells_sd < 0).any() else 0.0
    f["phenotype_3d"] = classify_phenotype(core_d, marg_d, params)

    secs = _per_section_phenotypes(tumor, cells, voxel_size, params)
    f["sections_with_tumor"] = len(secs)
    f["phenotype_2d_discordance"] = float(np.mean([s != f["phenotype_3d"] for s in secs])) if secs else np.nan
    for ph in ("inflamed", "excluded", "desert"):
        f[f"sections_2d_{ph}"] = int(sum(s == ph for s in secs))

    if vessel is not None and vessel.any():
        f["vessel_fraction_tumor"] = float(vessel[tumor].mean()) if tumor.any() else np.nan
        f["vessel_fraction_stroma"] = float(vessel[comp["stroma"]].mean()) if comp["stroma"].any() else np.nan
        if len(cells):
            dv = ndimage.distance_transform_edt(~vessel, sampling=voxel_size)
            f["median_immune_to_vessel_um"] = float(np.median(dv[cells[:, 0], cells[:, 1], cells[:, 2]]))
    else:
        f["vessel_fraction_tumor"] = f["vessel_fraction_stroma"] = f["median_immune_to_vessel_um"] = np.nan

    f["n_tls_like_clusters"] = 0
    if len(cells) >= params.tls_min_cells:
        xyz = cells * np.asarray(voxel_size)
        lab = DBSCAN(eps=params.tls_eps_um, min_samples=params.tls_min_cells).fit_predict(xyz)
        n = 0
        for c in set(lab) - {-1}:
            if np.median(cells_sd[lab == c]) > -params.margin_um:   # peritumoral, as TLS are
                n += 1
        f["n_tls_like_clusters"] = n
    f.update({f"param_{k}": v for k, v in asdict(params).items()})
    return f, infiltration_profile(sd, cells_sd, voxel_size, params)


def nearest_neighbor_um(points_vox: np.ndarray, voxel_size) -> np.ndarray:
    """Distance of each cell to its nearest neighbouring cell, in micrometres."""
    if len(points_vox) < 2:
        return np.full(len(points_vox), np.nan)
    xyz = points_vox * np.asarray(voxel_size)
    d, _ = cKDTree(xyz).query(xyz, k=2)
    return d[:, 1]
