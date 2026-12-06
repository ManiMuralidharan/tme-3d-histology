"""Synthetic multiplex serial-section data with known ground truth, for tests and demos."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def make_synthetic_sample(phenotype: str = "inflamed", shape=(16, 128, 128), voxel_size=(10.0, 4.0, 4.0),
                          tumor_radius_um: float = 160.0, n_cells: int = 400, max_shift_px: float = 6.0,
                          seed: int = 0, infiltration: float | None = None, n_tls: int = 0,
                          tls_cells: int = 80):
    """Build a (z, y, x, 3) stack: channel 0 tumour, 1 immune, 2 vessel.

    phenotype: "inflamed" (immune cells throughout the tumour), "excluded" (immune cells
    held in a shell just outside the boundary) or "desert" (few immune cells).
    Each section after the first is randomly translated (up to `max_shift_px`), as happens
    when sections are mounted. Returns (misaligned_stack, truth) where truth holds the
    applied shifts, the aligned stack and the true phenotype.

    infiltration: optional 0..1 overriding the phenotype's cell placement with a continuum:
    that fraction of the cells goes inside the tumour, the rest into the margin shell.
    n_tls: number of tertiary-lymphoid-structure-like aggregates (`tls_cells` immune cells
    within ~100 um) placed in the peritumoral stroma.
    """
    if phenotype not in {"inflamed", "excluded", "desert"}:
        raise ValueError("phenotype must be inflamed, excluded or desert")
    rng = np.random.default_rng(seed)
    z, y, x = shape
    vs = np.asarray(voxel_size, dtype=float)
    zz, yy, xx = np.meshgrid(*(np.arange(n) * v for n, v in zip(shape, vs)), indexing="ij")
    centre = np.array(shape) * vs / 2
    # elongated in z so the tumour spans every section, with an irregular boundary
    r = np.sqrt(((zz - centre[0]) / 3) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2)
    wobble = 12 * np.sin(yy / 37.0) * np.cos(xx / 29.0)
    sd_true = r - (tumor_radius_um + wobble)                       # negative inside
    tumor = 1 / (1 + np.exp(sd_true / 6.0))

    if phenotype == "desert":
        n = max(5, n_cells // 20)
        band = (sd_true > -tumor_radius_um) & (sd_true < 120)
    elif phenotype == "inflamed":
        n = n_cells
        band = sd_true < -10
    else:
        n = n_cells
        band = (sd_true > 0) & (sd_true < 45)
    if infiltration is not None:
        f = float(np.clip(infiltration, 0, 1))
        pools = [(np.flatnonzero((sd_true < -10).ravel()), int(round(f * n_cells))),
                 (np.flatnonzero(((sd_true > 0) & (sd_true < 45)).ravel()), n_cells - int(round(f * n_cells)))]
    else:
        pools = [(np.flatnonzero(band.ravel()), n)]
    flat = np.concatenate([rng.choice(ix, size=min(k, ix.size), replace=False) for ix, k in pools if k > 0]) \
        if any(k > 0 for _, k in pools) else np.array([], int)
    tls_centres = []
    if n_tls:
        zi = np.arange(z)[:, None, None]
        stroma_ix = np.flatnonzero(((sd_true > 70) & (sd_true < 160) & (zi >= 2) & (zi < z - 2)).ravel())
        extra = []
        for c in rng.choice(stroma_ix, size=n_tls, replace=False):
            cz, cy, cx = np.unravel_index(c, shape)
            tls_centres.append((cz, cy, cx))
            centre_um = np.array([cz, cy, cx]) * vs
            acc: list[np.ndarray] = []
            for _ in range(tls_cells * 20):                         # cells >= 10 um apart, like real lymphocytes
                if len(acc) == tls_cells:
                    break
                q = centre_um + rng.normal(0, 1, 3) * np.array([15.0, 25.0, 25.0])
                if np.any(q < 0) or np.any(q >= np.array(shape) * vs):
                    continue
                if acc and np.min(np.linalg.norm(np.array(acc) - q, axis=1)) < 10.0:
                    continue
                acc.append(q)
            pts = np.clip(np.round(np.array(acc) / vs).astype(int).reshape(-1, 3), 0, np.array(shape) - 1)
            extra.append(np.ravel_multi_index(pts.T, shape))
        flat = np.concatenate([flat] + extra)
    pick = np.unravel_index(np.unique(flat.astype(int)), shape)
    spikes = np.zeros(shape, dtype=np.float32)
    spikes[pick] = 1.0
    sig = (0.6, 1.2, 1.2)
    immune = ndimage.gaussian_filter(spikes, sigma=sig)
    delta = np.zeros((9, 9, 9), np.float32); delta[4, 4, 4] = 1
    immune = np.clip(immune / ndimage.gaussian_filter(delta, sigma=sig).max(), 0, 1)   # one cell peaks at 1

    vessel = np.zeros(shape, dtype=np.float32)
    for _ in range(6):                                              # tubes running through the stack
        cy, cx = rng.uniform(0.15, 0.85, 2) * np.array([y, x])
        dy, dx = rng.uniform(-0.6, 0.6, 2)
        for k in range(z):
            vessel[k, int(np.clip(cy + dy * k, 0, y - 1)), int(np.clip(cx + dx * k, 0, x - 1))] = 1
    vessel = ndimage.gaussian_filter(vessel, sigma=(0.5, 2.0, 2.0)); vessel /= vessel.max()

    aligned = np.stack([tumor, immune, vessel], axis=-1).astype(np.float32)
    aligned += rng.normal(0, 0.02, aligned.shape).astype(np.float32)

    shifts = np.zeros((z, 2))
    shifts[1:] = rng.uniform(-max_shift_px, max_shift_px, (z - 1, 2))
    stack = np.empty_like(aligned)
    for k in range(z):
        for c in range(3):
            stack[k, ..., c] = ndimage.shift(aligned[k, ..., c], shifts[k], order=1, mode="constant")
    truth = {"phenotype": phenotype, "applied_shifts": shifts, "aligned": aligned,
             "voxel_size": tuple(voxel_size), "n_cells_placed": int(len(pick[0])),
             "infiltration": infiltration, "tls_centres": tls_centres}
    return stack, truth
