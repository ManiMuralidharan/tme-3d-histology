"""Compartment segmentation and cell detection in 3D."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu


def _sigma(voxel_size, sigma_um):
    return tuple(max(sigma_um / v, 0.5) for v in voxel_size)


def segment_compartment(volume: np.ndarray, voxel_size=(1.0, 1.0, 1.0), sigma_um: float = 2.0,
                        min_volume_um3: float = 1000.0, threshold: float | None = None) -> np.ndarray:
    """Binary mask of a tissue compartment (e.g. tumour from panCK) in a (z, y, x) volume.

    Smooths anisotropically (sigma given in micrometres, converted per axis), thresholds
    (Otsu on the whole volume unless `threshold` is given), fills holes slice-wise and
    removes objects smaller than `min_volume_um3`.
    """
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), _sigma(voxel_size, sigma_um))
    if smooth.max() <= smooth.min():
        return np.zeros(volume.shape, dtype=bool)
    thr = threshold_otsu(smooth) if threshold is None else threshold
    mask = smooth > thr
    mask = np.stack([ndimage.binary_fill_holes(s) for s in mask])
    voxel_um3 = float(np.prod(voxel_size))
    min_vox = max(1, int(round(min_volume_um3 / voxel_um3)))
    return _remove_small(mask, min_vox)


def _remove_small(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Drop connected components smaller than `min_voxels` (version-independent)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[lab]


def detect_cells(volume: np.ndarray, voxel_size=(1.0, 1.0, 1.0), cell_radius_um: float = 4.0,
                 threshold_rel: float = 0.25, min_distance_um: float | None = None) -> np.ndarray:
    """Centroids (z, y, x, in voxels) of bright cell-sized blobs, e.g. CD8+ cells.

    A Gaussian matched to the cell radius suppresses noise; local maxima above
    `threshold_rel` x the volume maximum, at least `min_distance_um` apart, are returned.
    """
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), _sigma(voxel_size, cell_radius_um / 2))
    if smooth.max() <= 0:
        return np.zeros((0, 3), dtype=int)
    md_um = min_distance_um if min_distance_um is not None else cell_radius_um * 1.5
    # suppression neighbourhood in micrometres per axis (sections are usually much thicker than
    # the in-plane pixel, so a voxel-count distance would over-suppress along z)
    rad = [max(1, int(round(md_um / v))) for v in voxel_size]
    grids = np.meshgrid(*[np.arange(-r, r + 1) * v for r, v in zip(rad, voxel_size)], indexing="ij")
    footprint = sum(g ** 2 for g in grids) <= max(md_um, max(voxel_size)) ** 2
    return peak_local_max(smooth, footprint=footprint, threshold_rel=threshold_rel, exclude_border=False)
