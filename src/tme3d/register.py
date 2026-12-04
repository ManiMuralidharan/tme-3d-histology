"""Rigid alignment of consecutive serial sections into a 3D volume."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.transform import rotate


def _pcc(ref: np.ndarray, mov: np.ndarray, upsample: int) -> np.ndarray:
    """Translation aligning `mov` to `ref`, by mean-subtracted, unwhitened cross-correlation.

    Phase-only correlation (scikit-image's default) weights every frequency equally, so
    section-to-section noise and fine detail swamp the shared tissue outline; a fixed
    apodisation window biases the peak towards zero shift. Removing the mean avoids the
    large DC peak without either problem (sub-pixel accuracy on the synthetic benchmark).
    """
    shift, _, _ = phase_cross_correlation(ref - ref.mean(), mov - mov.mean(),
                                          upsample_factor=upsample, normalization=None)
    return shift


def _registration_image(section: np.ndarray, channels: list[int] | None) -> np.ndarray:
    """Collapse a section to one image: sum of per-channel min-max normalised intensities."""
    sel = section if channels is None else section[..., channels]
    img = np.zeros(sel.shape[:2], dtype=np.float32)
    for c in range(sel.shape[-1]):
        ch = sel[..., c]
        lo, hi = np.percentile(ch, [1, 99.5])
        if hi > lo:
            img += np.clip((ch - lo) / (hi - lo), 0, 1)
    return ndimage.gaussian_filter(img, 1.0)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _best_rotation(ref: np.ndarray, mov: np.ndarray, max_angle: float, step: float) -> float:
    """Coarse search for the in-plane rotation (degrees) that best matches `ref`."""
    if max_angle <= 0:
        return 0.0
    best, best_score = 0.0, -np.inf
    for ang in np.arange(-max_angle, max_angle + 1e-9, step):
        rot = rotate(mov, ang, preserve_range=True, order=1)
        shift = _pcc(ref, rot, 1)
        score = _ncc(ref, ndimage.shift(rot, shift, order=1))
        if score > best_score:
            best, best_score = float(ang), score
    return best


def register_stack(stack: np.ndarray, channels: list[int] | None = None, max_angle: float = 0.0,
                   angle_step: float = 2.0, upsample: int = 10) -> tuple[np.ndarray, pd.DataFrame]:
    """Align each section to the previously aligned one (rigid: rotation + translation).

    Parameters
    ----------
    stack : (z, y, x, c) array
    channels : channel indices used to compute the alignment (default: all)
    max_angle : search in-plane rotations within +/- this many degrees (0 = translation only)

    Returns the aligned stack and a table of the transform applied to every section, so
    the alignment can be audited (large jumps usually mean a torn or missing section).
    """
    if stack.ndim != 4:
        raise ValueError("stack must be (z, y, x, c)")
    aligned = np.empty_like(stack)
    aligned[0] = stack[0]
    rows = [{"section": 0, "rotation_deg": 0.0, "shift_y": 0.0, "shift_x": 0.0, "ncc_after": 1.0}]
    prev = _registration_image(aligned[0], channels)
    for z in range(1, stack.shape[0]):
        mov = _registration_image(stack[z], channels)
        ang = _best_rotation(prev, mov, max_angle, angle_step)
        mov_r = rotate(mov, ang, preserve_range=True, order=1) if ang else mov
        shift = _pcc(prev, mov_r, upsample)
        out = np.empty_like(stack[z])
        for c in range(stack.shape[-1]):
            ch = stack[z, ..., c]
            if ang:
                ch = rotate(ch, ang, preserve_range=True, order=1)
            out[..., c] = ndimage.shift(ch, shift, order=1, mode="constant", cval=0.0)
        aligned[z] = out
        cur = _registration_image(out, channels)
        rows.append({"section": z, "rotation_deg": ang, "shift_y": float(shift[0]),
                     "shift_x": float(shift[1]), "ncc_after": _ncc(prev, cur)})
        prev = cur
    return aligned, pd.DataFrame(rows)
