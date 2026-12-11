"""Prepare corrected scan maps and profiles; run from the repository root."""

import csv
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from scripts.nanonis_io import load_scan

RAW_DIR = Path("data/raw/20251126")
ANNOTATION_DIR = Path("data/annotations/20251126")
OUTPUT_PATH = Path("data/derived/scans/figure_scans.npz")
BACKGROUND_PATH = Path("data/derived/scans/background_excitation.csv")
SCAN_STEMS = {
    0: "SiC_t20251125_1st_0015",
    10: "SiC_t20251125_1st_0018",
    30: "SiC_t20251128_1st_0031",
    100: "SiC_t20251125_1st_0013",
    200: "SiC_t20251128_1st_0038",
}
PULSE_WIDTHS_NS = (10, 30, 100, 200)
RING_INDEX = 36  # One-based index in the original center annotations.
MAGNIFY_SIZE_NM = 250.0
LINEPROFILE_WIDTH_NM = 10.0
Y_CORRECTION_DEGREE = 2
MIN_LOCAL_SCALE = 0.2  # Lower bound in the original geometric correction.
CANTILEVER_K_NM = 36.0384
CANTILEVER_Q = 13784.0
CANTILEVER_A_M = 6.3e-10
DRIVE_V0_MV = 3.48
EV_TO_J = 1.602176634e-19

FloatArray = NDArray[np.float64]


def points_to_nm(points: FloatArray, x: FloatArray, y: FloatArray) -> FloatArray:
    """Annotations use image pixels with the origin at the upper left."""
    result = np.empty_like(points)
    result[:, 0] = x[0] + (points[:, 0] + 0.5) * (x[-1] - x[0]) / len(x)
    result[:, 1] = y[-1] - (points[:, 1] + 0.5) * (y[-1] - y[0]) / len(y)
    return result


def load_centers(stem: str, x: FloatArray, y: FloatArray) -> FloatArray:
    pixels = np.asarray(
        json.loads((ANNOTATION_DIR / f"{stem}_center.json").read_text()), dtype=float
    )
    return points_to_nm(pixels, x, y)


def correct_reference(
    x: FloatArray,
    y: FloatArray,
    image: FloatArray,
    centers: FloatArray,
    ellipses: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Integrate 1/(ry/rx), anchored at y=0, and resample with cubic splines."""
    ratio = ellipses[:, 3] / ellipses[:, 2]
    polynomial = Polynomial.fit(ellipses[:, 1], ratio, Y_CORRECTION_DEGREE)
    slope = 1 / np.clip(polynomial(y), MIN_LOCAL_SCALE, None)
    integral = np.r_[0, np.cumsum(0.5 * (slope[:-1] + slope[1:]) * np.diff(y))]
    corrected_for_raw = integral - np.interp(0.0, y, integral)
    corrected_y = np.linspace(corrected_for_raw[0], corrected_for_raw[-1], len(y))
    raw_y = np.interp(corrected_y, corrected_for_raw, y)
    row = (raw_y - y[0]) / (y[-1] - y[0]) * (len(y) - 1)
    rows, cols = np.meshgrid(row, np.arange(len(x)), indexing="ij")
    corrected_image = map_coordinates(
        image, [rows.ravel(), cols.ravel()], order=3, mode="constant", cval=np.nan
    ).reshape(image.shape)
    corrected_centers = centers.copy()
    corrected_centers[:, 1] = np.interp(centers[:, 1], y, corrected_for_raw)
    return corrected_y, corrected_image, corrected_centers


def y_features(y: FloatArray) -> FloatArray:
    return np.column_stack((y**2, y, np.ones_like(y)))


def warp_scan(
    image: FloatArray,
    source_x: FloatArray,
    source_y: FloatArray,
    target_x: FloatArray,
    target_y: FloatArray,
    y_coefficients: FloatArray,
    x_shift: float,
) -> FloatArray:
    """Sample a raw scan using the fitted target-to-source coordinate map."""
    xx, yy = np.meshgrid(target_x, target_y)
    raw_x = xx.ravel() + x_shift
    raw_y = yy.ravel() + y_features(yy.ravel()) @ y_coefficients
    rows = (raw_y - source_y[0]) / (source_y[-1] - source_y[0]) * (len(source_y) - 1)
    cols = (raw_x - source_x[0]) / (source_x[-1] - source_x[0]) * (len(source_x) - 1)
    return map_coordinates(
        image, [rows, cols], order=3, mode="constant", cval=np.nan
    ).reshape(len(target_y), len(target_x))


def dissipation(exc_mv: FloatArray) -> FloatArray:
    """Excitation or its difference in mV -> dissipation in meV/cycle."""
    intrinsic = np.pi * CANTILEVER_K_NM * CANTILEVER_A_M**2 / CANTILEVER_Q
    return intrinsic / EV_TO_J * 1e3 * (exc_mv / DRIVE_V0_MV)


def load_background_excitation() -> dict[int, float]:
    """Read the measured mean excitation outside the annotated rings, in mV."""
    with BACKGROUND_PATH.open(newline="") as handle:
        return {
            int(row["pw"]): float(row["avg_excitation_mV"])
            for row in csv.DictReader(handle)
        }


def main() -> None:
    stem = SCAN_STEMS[0]
    x, raw_y, raw_image = load_scan(RAW_DIR / f"{stem}.sxm")
    centers = load_centers(stem, x, raw_y)
    ellipses_px = np.asarray(
        json.loads((ANNOTATION_DIR / f"{stem}_ellipse.json").read_text()), dtype=float
    )
    ellipses = np.column_stack(
        (
            points_to_nm(ellipses_px[:, :2], x, raw_y),
            ellipses_px[:, 2:4]
            * np.array([(x[-1] - x[0]) / len(x), (raw_y[-1] - raw_y[0]) / len(raw_y)]),
        )
    )
    y, reference, centers = correct_reference(x, raw_y, raw_image, centers, ellipses)
    center = centers[RING_INDEX - 1]
    overview_limits = np.array([x[0], x[-1], y[-1] - (x[-1] - x[0]), y[-1]])
    half = MAGNIFY_SIZE_NM / 2
    roi_limits = np.array(
        [center[0] - half, center[0] + half, center[1] - half, center[1] + half]
    )
    local_centers = np.all(np.abs(centers - center) <= half, axis=1)
    x_mask = (x >= roi_limits[0]) & (x <= roi_limits[1])
    y_mask = np.abs(y - center[1]) <= LINEPROFILE_WIDTH_NM / 2
    backgrounds_mv = load_background_excitation()
    overview = dissipation(reference * 1e3 - backgrounds_mv[0])
    background = float(dissipation(np.asarray(backgrounds_mv[0])))
    overviews = [overview]
    overview_backgrounds = [background]
    magnified = []
    magnified_backgrounds = []
    profiles = []
    for pw in PULSE_WIDTHS_NS:
        stem = SCAN_STEMS[pw]
        source_x, source_y, image = load_scan(RAW_DIR / f"{stem}.sxm")
        source_centers = load_centers(stem, source_x, source_y)
        differences = source_centers - centers
        coefficients, _, rank, _ = np.linalg.lstsq(
            y_features(centers[:, 1]), differences[:, 1], rcond=None
        )
        if rank != 3:
            raise ValueError(f"Rank-deficient y registration at {pw} ns")
        # Overview preserves x. Magnification translates x using centers in the ROI.
        if pw == 10:
            warped = warp_scan(image, source_x, source_y, x, y, coefficients, 0.0)
            overview = dissipation(warped * 1e3 - backgrounds_mv[pw])
            background = float(dissipation(np.asarray(backgrounds_mv[pw])))
            overviews.append(overview)
            overview_backgrounds.append(background)
        shift = float(np.mean(differences[local_centers, 0]))
        warped = warp_scan(image, source_x, source_y, x, y, coefficients, shift)
        magnification = dissipation(warped * 1e3 - backgrounds_mv[pw])
        background = float(dissipation(np.asarray(backgrounds_mv[pw])))
        magnified.append(magnification)
        magnified_backgrounds.append(background)
        profile_v = np.nanmean(warped[np.ix_(y_mask, x_mask)], axis=0)
        profiles.append(dissipation(profile_v * 1e3 - backgrounds_mv[pw]))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        allow_pickle=False,
        x_nm=x,
        y_nm=y,
        center_nm=center,
        overview_limits_nm=overview_limits,
        roi_limits_nm=roi_limits,
        pulse_widths_ns=np.array(PULSE_WIDTHS_NS),
        overview_mev=np.array(overviews),
        overview_background_mev=np.array(overview_backgrounds),
        magnified_mev=np.array(magnified),
        magnified_background_mev=np.array(magnified_backgrounds),
        profile_x_nm=x[x_mask],
        profiles_mev=np.array(profiles),
    )
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
