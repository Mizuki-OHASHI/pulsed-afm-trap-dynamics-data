"""Nanonispy 1.1.0 readers with its legacy NumPy aliases restored."""

from pathlib import Path

import numpy as np
from nanonispy.read import Scan, Spec
from numpy.typing import NDArray

# nanonispy's SXM header reader still uses these removed NumPy aliases.
setattr(np, "float", np.float64)
setattr(np, "int", np.int64)


def load_spec(path: Path) -> Spec:
    return Spec(str(path))


def load_scan(
    path: Path,
    signal: str = "OC_M1_Excitation",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return x/y in nm and a forward channel in its native unit, with ascending y."""
    scan = Scan(str(path))
    image = scan.signals[signal]["forward"].astype(float)
    cx, cy = scan.header["scan_offset"]
    width, height = scan.header["scan_range"]
    nx, ny = scan.header["scan_pixels"]
    x = np.linspace(cx - width / 2, cx + width / 2, nx) * 1e9
    y = np.linspace(cy - height / 2, cy + height / 2, ny) * 1e9
    if scan.header["scan_dir"] == "down":
        image = np.flipud(image)
    return x, y, image
