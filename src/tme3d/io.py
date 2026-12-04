"""Loading serial-section image stacks."""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def _read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        return tifffile.imread(str(path))
    from skimage.io import imread
    return imread(str(path))


def load_stack(path: str | Path) -> np.ndarray:
    """Load serial sections as an array of shape (z, y, x, channels).

    `path` is either a folder of single-section images (sorted by file name, one file per
    section, each (y, x) or (y, x, c)) or one multi-page TIFF of shape (z, y, x) or
    (z, y, x, c). Channel-first TIFFs (z, c, y, x) with few channels are transposed.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No section images ({', '.join(sorted(IMAGE_SUFFIXES))}) in {path}")
        sections = [_read_image(f) for f in files]
        shapes = {s.shape for s in sections}
        if len(shapes) != 1:
            raise ValueError(f"Sections differ in size: {sorted(shapes)}; pad or crop them to one size first")
        stack = np.stack(sections, axis=0)
    elif path.is_file():
        stack = _read_image(path)
    else:
        raise FileNotFoundError(path)

    stack = np.asarray(stack)
    if stack.ndim == 3:                       # (z, y, x): single channel
        stack = stack[..., None]
    elif stack.ndim == 4 and stack.shape[1] <= 8 and stack.shape[-1] > 8:
        stack = np.moveaxis(stack, 1, -1)     # (z, c, y, x) -> (z, y, x, c)
    if stack.ndim != 4:
        raise ValueError(f"Expected (z, y, x[, c]) data, got shape {stack.shape}")
    if stack.shape[0] < 2:
        raise ValueError("A 3D reconstruction needs at least 2 sections")
    return stack.astype(np.float32)


def parse_channels(spec: str) -> dict[str, int]:
    """Parse 'tumor=0,immune=1,vessel=2' into {'tumor': 0, 'immune': 1, 'vessel': 2}.

    `tumor` and `immune` are required; `vessel` is optional. Typical multiplex IF markers:
    tumor = panCK / SOX10, immune = CD45 or CD8, vessel = CD31.
    """
    out: dict[str, int] = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"Channel spec '{part}' must look like name=index")
        name, idx = part.split("=", 1)
        out[name.strip().lower()] = int(idx)
    missing = {"tumor", "immune"} - set(out)
    if missing:
        raise ValueError(f"Channel spec needs {sorted(missing)}")
    return out
