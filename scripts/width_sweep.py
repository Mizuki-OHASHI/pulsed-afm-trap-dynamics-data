"""Extract sweeps and fit a shared capture time per ring.

Run from the repository root:
    uv run -m scripts.width_sweep extract fit
    uv run -m scripts.width_sweep extract
    uv run -m scripts.width_sweep fit
"""

import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit, lsq_linear, minimize_scalar

from scripts.args import parse_args
from scripts.nanonis_io import Spec, load_scan, load_spec

FloatArray = NDArray[np.float64]

# Input names are retained verbatim; their dates are not interpreted.
DATA_DIR = Path("data/raw/20260325")
FILE_PREFIX = "SiC_generic20260325_1st"
ELLIPSE_CSV = Path("data/annotations/ellipses_20260325.gen1.csv")
SCAN_ELLIPSE_CSV = Path("data/annotations/20260325/SiC_t20260325_1st_0004_ellipses.csv")
SCAN_PATH = DATA_DIR / "SiC_t20260325_1st_0004.sxm"
OUTPUT_DIR = Path("data/derived/width_sweep")
GEN_START = 1
GEN_END = 5625
GEN_BACKGROUND = 99999
# 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5,
# 40, 45, 50, 55, 60, 65, 70, 75,
# 80, 90, 100, 110, 120, 130, 140, 150, 160
WIDTHS_NS = np.r_[2.5:40:2.5, 40:80:5, 80:170:10]
DELAY_RANGE = (-8.818, 8.788)
BACKGROUND_DELAY_RANGE = (-8.985, 8.613)
START_MASK, END_MASK = 0.625, 0.25

# Order: a, b, c, d, tau_c. These are the source TOML's actual values:
# despite its "baseline_c0" label/comment, it does NOT constrain c <= 0.
BOUNDS_LOWER = np.array([-1000, -1000, -1000, -1000, 0.01])
BOUNDS_UPPER = np.array([1000, 1000, 1000, 1000, 100])
N_COARSE = 40
MIN_PIXELS = 3
# Pixels covered by multiple rings are excluded from every ring.

# Calibration and numerical preparation for the global fit figure.
CANTILEVER_A_M = 500e-12 * 1.19
CANTILEVER_K_NM = 19
CANTILEVER_Q = 14363
DRIVE_V0_MV = 15
EV_TO_J = 1.602176634e-19
Y_CORRECTION_DEGREE = 2
REPRESENTATIVE_RINGS = (1, 14)  # zero-based rows of the ellipse CSV
HIST_MIN_NS, HIST_MAX_NS = 1.0, 95.0
HIST_N_BINS = 19  # source: round((95 - 1) / 5), with logarithmic edges
HIST_MU0_NS = 15.0
HIST_SIGMA0_LOG = np.log(2.0)


def boundary_shift(df: FloatArray, out2: FloatArray, boundaries: FloatArray) -> float:
    """Original end-of-sweep calibration; accept shifts of at most one step."""
    df_rev, out2_rev = df[::-1], out2[::-1]
    signal_range = np.ptp(df)
    if signal_range < 1e-10:
        return 0.0
    base_std = np.std(df_rev[: max(50, len(df) // 10)])
    threshold = max(10 * base_std, signal_range * 0.02)
    step_size = np.diff(boundaries).mean()
    for i in range(len(df) - 20):
        if np.std(df_rev[i : i + 20]) > threshold:
            shift = out2_rev[i + 20] - boundaries[-1]
            return float(shift) if abs(shift) <= step_size else 0.0
    return 0.0


def extract_step_values(
    spec: Spec,
    delay_range: tuple[float, float],
    signal: str = "OC M1 Excitation (V)",
    scale: float = 1e3,
) -> tuple[list[FloatArray], FloatArray]:
    """Return the averaging windows and trailing baseline of signal * scale.

    The default is the excitation in mV.
    """
    out2 = spec.signals["Output 2 Setp. (V)"]
    exc = scale * spec.signals[signal]
    df = spec.signals["OC M1 Freq. Shift (Hz)"]
    boundaries = np.linspace(*delay_range, len(WIDTHS_NS) + 1)
    boundaries += boundary_shift(df, out2, boundaries)
    windows = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        step = hi - lo
        values = exc[(out2 >= lo + step * START_MASK) & (out2 <= hi - step * END_MASK)]
        if values.size == 0:
            raise ValueError(f"Empty sweep window in {spec.fname}: {lo}, {hi}")
        windows.append(values)
    step = boundaries[-1] - boundaries[-2]
    baseline = exc[out2 > boundaries[-1] + step]
    if baseline.size == 0:
        raise ValueError(f"Empty baseline window in {spec.fname}")
    if not (all(np.isfinite(v).all() for v in windows) and np.isfinite(baseline).all()):
        raise ValueError(f"Non-finite excitation in {spec.fname}")
    return windows, baseline


def extract_step_means(
    spec: Spec, delay_range: tuple[float, float]
) -> tuple[FloatArray, float]:
    windows, baseline = extract_step_values(spec, delay_range)
    means = np.array([values.mean() for values in windows])
    base = baseline.mean()
    if not (np.isfinite(means).all() and np.isfinite(base)):
        raise ValueError(f"Non-finite excitation in {spec.fname}")
    return means, float(base)


def extract_sweeps() -> None:
    background = load_spec(DATA_DIR / f"{FILE_PREFIX}_{GEN_BACKGROUND:05d}.dat")
    bg_means, bg_base = extract_step_means(background, BACKGROUND_DELAY_RANGE)
    positions = []
    traces = []
    bases = []
    for gen in range(GEN_START, GEN_END + 1):
        spec = load_spec(DATA_DIR / f"{FILE_PREFIX}_{gen:05d}.dat")
        means, base = extract_step_means(spec, DELAY_RANGE)
        positions.append(
            [float(spec.header["X (m)"]) * 1e9, float(spec.header["Y (m)"]) * 1e9]
        )
        traces.append((means - base) - (bg_means - bg_base))
        bases.append(base)
        if gen % 500 == 0 or gen == GEN_END:
            print(
                f"extracted {gen - GEN_START + 1}/{GEN_END - GEN_START + 1}", flush=True
            )
    positions = np.asarray(positions)
    if len(np.unique(positions, axis=0)) != len(positions):
        raise ValueError("Duplicate spectroscopy positions would overwrite grid pixels")
    x, y = np.unique(positions[:, 0]), np.unique(positions[:, 1])
    ix, iy = np.searchsorted(x, positions[:, 0]), np.searchsorted(y, positions[:, 1])
    excitation = np.full((len(x), len(y), len(WIDTHS_NS)), np.nan)
    baseline = np.full((len(x), len(y)), np.nan)
    excitation[ix, iy] = traces
    baseline[ix, iy] = bases
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_DIR / "excitation.npz",
        widths=WIDTHS_NS,
        x=x,
        y=y,
        exc_means=excitation,
        base_means=baseline,
    )
    print(f"wrote {OUTPUT_DIR / 'excitation.npz'}")


def model(
    t: FloatArray, a: float, b: float, c: float, d: float, tau: float
) -> FloatArray:
    return a * t + b - (c * t + d) * np.exp(-t / tau)


def ring_residual(
    tau: float, widths: FloatArray, values: FloatArray
) -> tuple[float, FloatArray]:
    """Solve pixel coefficients at fixed tau, enforcing coefficient bounds."""
    exp = np.exp(-widths / tau)
    design = np.column_stack([widths, np.ones_like(widths), -widths * exp, -exp])
    theta = np.linalg.lstsq(design, values.T, rcond=None)[0]
    lower, upper = BOUNDS_LOWER[:4], BOUNDS_UPPER[:4]
    outside = np.any((theta < lower[:, None]) | (theta > upper[:, None]), axis=0)
    for index in np.flatnonzero(outside):
        # Four dense linear coefficients: BVLS solves the same bounded problem
        # without TRF's nonconvergence encountered on the coarse tau grid.
        result = lsq_linear(design, values[index], bounds=(lower, upper), method="bvls")
        if not result.success:
            raise RuntimeError(f"tau={tau:g} ns, pixel={index}: {result.message}")
        theta[:, index] = result.x
    return float(np.sum((values.T - design @ theta) ** 2)), theta


def fit_ring(
    widths: FloatArray, values: FloatArray
) -> tuple[float, FloatArray, float, bool]:
    lower, upper = BOUNDS_LOWER[4], BOUNDS_UPPER[4]
    grid = np.logspace(np.log10(lower), np.log10(upper), N_COARSE)
    residuals = [ring_residual(tau, widths, values)[0] for tau in grid]
    best = int(np.argmin(residuals))
    result = minimize_scalar(
        lambda tau: ring_residual(tau, widths, values)[0],
        bounds=(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-4},
    )
    if not result.success:
        raise RuntimeError(result.message)
    ssr, theta = ring_residual(result.x, widths, values)
    hit = np.isclose(result.x, lower, rtol=1e-2) or np.isclose(
        result.x, upper, rtol=1e-2
    )
    return float(result.x), theta, float(np.sqrt(ssr / values.size)), bool(hit)


def fit_global() -> None:
    # Reading directly also gives a FileNotFoundError when extraction is missing.
    with np.load(OUTPUT_DIR / "excitation.npz") as data:
        widths = data["widths"]
        x = data["x"]
        y = data["y"]
        excitation = data["exc_means"]
    ellipses = np.loadtxt(ELLIPSE_CSV, delimiter=",", skiprows=1, ndmin=2)
    masks = np.array(
        [
            ((x[:, None] - cx) / rx) ** 2 + ((y[None, :] - cy) / ry) ** 2 <= 1
            for cx, cy, rx, ry in ellipses
        ]
    )
    coverage = masks.sum(axis=0)
    masks &= coverage == 1
    print(f"excluded {np.count_nonzero(coverage > 1)} overlapping pixels")
    ring_indices = []
    taus = []
    counts = []
    rmses = []
    hits = []
    coefficients = []
    pixels = []
    residual_blocks = []
    for ring_index, mask in enumerate(masks):
        ix, iy = np.where(mask)
        values = excitation[ix, iy]
        finite = np.isfinite(values).all(axis=1)
        values = values[finite]
        if len(values) < MIN_PIXELS:
            print(
                f"skip ring {ring_index}: {len(values)} finite exclusive pixels (< {MIN_PIXELS})"
            )
            continue
        tau, theta, rmse, hit = fit_ring(widths, values)
        ring_indices.append(ring_index)
        taus.append(tau)
        counts.append(len(values))
        rmses.append(rmse)
        hits.append(hit)
        coefficients.append(theta)
        pixels.append(np.column_stack([ix[finite], iy[finite]]))
        predicted = np.array([model(widths, a, b, c, d, tau) for a, b, c, d in theta.T])
        residual_blocks.append(values - predicted)
    # Concatenation naturally fails if no ring could be fitted.
    theta = np.concatenate(coefficients, axis=1)
    pixel_xy = np.concatenate(pixels)
    ring_idx = np.array(ring_indices, dtype=int)
    residual = np.concatenate(residual_blocks)
    residual_rms_all = np.sqrt(np.mean(residual**2))
    residual_rms_by_width = np.sqrt(np.mean(residual**2, axis=0))
    residual_mean_by_width = residual.mean(axis=0)
    residual_std_by_width = residual.std(axis=0)
    np.savez(
        OUTPUT_DIR / "fit_global.npz",
        ring_idx=ring_idx,
        tau_c=taus,
        n_pixels=counts,
        rmse=rmses,
        bounds_hit=np.array(hits, dtype=bool),
        widths=widths,
        theta=theta,
        pixel_xy=pixel_xy,
        ring_offsets=np.r_[0, np.cumsum(counts)],
        ellipses_all=ellipses,
        residual_mV=residual,
        residual_rms_all_mV=residual_rms_all,
        residual_rms_by_width_mV=residual_rms_by_width,
        residual_mean_by_width_mV=residual_mean_by_width,
        residual_std_by_width_mV=residual_std_by_width,
    )
    with (OUTPUT_DIR / "fit_global.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ring_idx",
                "cx_nm",
                "cy_nm",
                "rx_nm",
                "ry_nm",
                "tau_c_ns",
                "n_pixels",
                "rmse",
                "bounds_hit",
            ]
        )
        for i, ring in enumerate(ring_idx):
            writer.writerow(
                [ring, *ellipses[ring], taus[i], counts[i], rmses[i], int(hits[i])]
            )
    print(f"fitted {len(taus)}/{len(ellipses)} rings; {sum(hits)} tau bounds hits")
    print(f"residual RMS: {residual_rms_all:.6f} mV")
    print("width_ns  residual_mean_mV  residual_std_mV  residual_rms_mV")
    for width, mean, std, rms in zip(
        widths, residual_mean_by_width, residual_std_by_width, residual_rms_by_width
    ):
        print(f"{width:8g}  {mean:16.6f}  {std:15.6f}  {rms:15.6f}")
    prepare_figure_data()


def dissipation(exc_mv: FloatArray) -> FloatArray:
    """Excitation difference in mV to dissipation difference in meV/cycle."""
    return (
        np.pi
        * CANTILEVER_K_NM
        * CANTILEVER_A_M**2
        / CANTILEVER_Q
        * (exc_mv / DRIVE_V0_MV)
        / EV_TO_J
        * 1e3
    )


def load_scan_ellipses() -> tuple[NDArray[np.int64], FloatArray]:
    with SCAN_ELLIPSE_CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = np.array([int(row["id"]) for row in rows], dtype=np.int64)
    ellipses = np.array(
        [[float(row[key]) for key in ("cx", "cy", "rx", "ry")] for row in rows]
    )
    if not len(ids) or np.any(ids < 1) or len(np.unique(ids)) != len(ids):
        raise ValueError("Scan ellipse IDs must be positive, unique, and nonempty")
    if not np.isfinite(ellipses).all() or np.any(ellipses[:, 2:] <= 0):
        raise ValueError("Scan ellipse coordinates must be finite with positive radii")
    return ids, ellipses


def outside_ellipse_mask(
    x: FloatArray, y: FloatArray, ellipses: FloatArray
) -> NDArray[np.bool_]:
    """Keep pixels outside the union of all annotated ellipse interiors."""
    outside = np.ones((len(y), len(x)), dtype=bool)
    for cx, cy, rx, ry in ellipses:
        outside &= ((x[None, :] - cx) / rx) ** 2 + ((y[:, None] - cy) / ry) ** 2 > 1
    if not outside.any():
        raise ValueError("No pixels remain outside the scan ellipses")
    return outside


def scan_y_mapping(
    y: FloatArray, ellipses: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Integrate the inverse of the degree-2 fit to annotated ry/rx."""
    _, cy, rx, ry = ellipses.T
    ratio = ry / rx
    polynomial = Polynomial.fit(cy, ratio, Y_CORRECTION_DEGREE).convert()
    ratio_fit = polynomial(y)
    # This lower bound belongs to the original geometric correction model.
    ratio_fit = np.clip(ratio_fit, max(np.percentile(ratio, 1) * 0.25, 1e-6), None)
    scale = 1 / ratio_fit
    integral = np.r_[0, np.cumsum(0.5 * (scale[:-1] + scale[1:]) * np.diff(y))]
    return y[0] + integral, scale


def transform_ellipses_y(
    ellipses: FloatArray, y: FloatArray, corrected_y: FloatArray, scale: FloatArray
) -> FloatArray:
    corrected = ellipses.copy()
    corrected[:, 1] = np.interp(ellipses[:, 1], y, corrected_y)
    corrected[:, 3] *= np.interp(ellipses[:, 1], y, scale)
    return corrected


def correct_scan_y(
    x: FloatArray, y: FloatArray, image: FloatArray, ellipses: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Correct the scan using ellipses annotated on this same raw scan."""
    corrected_y, scale = scan_y_mapping(y, ellipses)
    size = int(round((corrected_y[-1] - corrected_y[0]) / (y[1] - y[0]))) + 1
    y_out = np.linspace(corrected_y[0], corrected_y[-1], size)
    raw_y = np.interp(y_out, corrected_y, y)
    raw_rows = (raw_y - y[0]) / (y[-1] - y[0]) * (len(y) - 1)
    rows, cols = np.meshgrid(raw_rows, np.arange(len(x), dtype=float), indexing="ij")
    corrected_image = map_coordinates(image, [rows, cols], order=3, mode="nearest")
    corrected_ellipses = transform_ellipses_y(ellipses, y, corrected_y, scale)
    return y_out, corrected_image, corrected_ellipses


def log_gaussian(
    tau: FloatArray, amplitude: float, mu: float, sigma: float
) -> FloatArray:
    return amplitude * np.exp(-0.5 * ((np.log(tau) - np.log(mu)) / sigma) ** 2)


def prepare_figure_data() -> None:
    """Save all numerical inputs for the global fit figure."""
    with np.load(OUTPUT_DIR / "excitation.npz") as data:
        widths, excitation = data["widths"], data["exc_means"]
        sweep_x, sweep_y = data["x"], data["y"]
    with np.load(OUTPUT_DIR / "fit_global.npz") as data:
        fit = dict(data)
    x, raw_y, scan_v = load_scan(SCAN_PATH)
    scan_ids, scan_ellipses = load_scan_ellipses()
    outside = outside_ellipse_mask(x, raw_y, scan_ellipses)
    background_mv = float(np.mean(scan_v[outside] * 1e3))
    image = dissipation(scan_v * 1e3 - background_mv)
    y, image, corrected_scan_ellipses = correct_scan_y(x, raw_y, image, scan_ellipses)
    representative_rows = [list(scan_ids).index(i + 1) for i in REPRESENTATIVE_RINGS]
    representatives = corrected_scan_ellipses[representative_rows]
    points, radii = representatives[:, :2], representatives[:, 2:]
    # Preserve the existing sweep-coordinate field used by spatial statistics.
    # It is separate from the scan annotations and is not used to warp the scan.
    grid_ellipses = fit["ellipses_all"]
    grid_inside = (grid_ellipses[:, 1] >= raw_y[0]) & (grid_ellipses[:, 1] <= raw_y[-1])
    grid_y, grid_scale = scan_y_mapping(raw_y, grid_ellipses[grid_inside])
    grid_ellipses = transform_ellipses_y(grid_ellipses, raw_y, grid_y, grid_scale)
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    extent = np.array([x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy])
    width = extent[1] - extent[0]
    ring_bottom = np.min(points[:, 1] - radii[:, 1])
    ring_top = np.max(points[:, 1] + radii[:, 1])
    y_bottom = np.clip(
        (ring_bottom + ring_top - width) / 2, extent[2], extent[3] - width
    )
    limits = np.array([extent[0], extent[1], y_bottom, y_bottom + width])
    figure: dict[str, np.ndarray] = dict(
        x_nm=x,
        y_nm=y,
        image_extent_nm=extent,
        display_limits_nm=limits,
        dissipation_mev=image,
        ellipses_nm=grid_ellipses,
        scan_ellipse_ids=scan_ids,
        scan_ellipses_raw_nm=scan_ellipses,
        scan_ellipses_nm=corrected_scan_ellipses,
        scan_background_mv=np.asarray(background_mv),
        scan_background_mask_raw=outside,
        representative_points_nm=points,
        representative_radii_nm=radii,
        representative_ring_idx=np.array(REPRESENTATIVE_RINGS),
        widths_ns=widths,
    )
    dense_widths = np.linspace(0, widths[-1], 200)
    figure["curve_widths_ns"] = dense_widths
    for rep, ring_index in enumerate(REPRESENTATIVE_RINGS):
        index = list(fit["ring_idx"]).index(ring_index)
        start, end = fit["ring_offsets"][index : index + 2]
        ix, iy = fit["pixel_xy"][start:end].T
        cx, cy, rx, ry = fit["ellipses_all"][ring_index]
        figure[f"rep_{rep}_normalized_radius"] = np.hypot(
            (sweep_x[ix] - cx) / rx, (sweep_y[iy] - cy) / ry
        )
        tau = fit["tau_c"][index]
        curves = [
            model(dense_widths, a, b, c, d, tau)
            for a, b, c, d in fit["theta"][:, start:end].T
        ]
        figure[f"rep_{rep}_data_mev"] = dissipation(excitation[ix, iy])
        figure[f"rep_{rep}_curves_mev"] = dissipation(np.array(curves))
        figure[f"rep_{rep}_tau_ns"] = np.asarray(tau)
    tau_values = fit["tau_c"][~fit["bounds_hit"]]
    edges = np.geomspace(HIST_MIN_NS, HIST_MAX_NS, HIST_N_BINS + 1)
    counts = np.histogram(tau_values, bins=edges)[0]
    centers = np.sqrt(edges[:-1] * edges[1:])
    z = (np.log(centers) - np.log(HIST_MU0_NS)) / HIST_SIGMA0_LOG
    selected = np.abs(z) <= 1
    amplitude = max(
        float(np.mean(counts[selected] / np.exp(-0.5 * z[selected] ** 2))), 1
    )
    parameters, _ = curve_fit(
        log_gaussian,
        centers,
        counts,
        p0=(amplitude, HIST_MU0_NS, HIST_SIGMA0_LOG),
        bounds=([0, edges[0], 1e-3], [np.inf, np.inf, 10]),
        maxfev=10000,
    )
    hist_x = np.geomspace(edges[0], edges[-1], 400)
    amplitude, mu, sigma = parameters
    figure.update(
        tau_ns=tau_values,
        hist_edges_ns=edges,
        hist_counts=counts,
        hist_curve_x_ns=hist_x,
        hist_curve_y=log_gaussian(hist_x, amplitude, mu, sigma),
        hist_parameters=parameters,
    )
    np.savez(OUTPUT_DIR / "figure_global.npz", allow_pickle=False, **figure)
    print(f"wrote {OUTPUT_DIR / 'figure_global.npz'}")
    print(f"Scan background: {background_mv:.8f} mV from {outside.sum()} pixels")


def main(args: Sequence[str] | None = None) -> None:
    options = parse_args(
        sys.argv[1:] if args is None else args, ("extract", "fit", "figure")
    )
    if unknown := options.keys() - {"extract", "fit", "figure"}:
        raise ValueError(f"Unknown width_sweep arguments: {sorted(unknown)}")
    if options["extract"]:
        extract_sweeps()
    if options["fit"]:
        fit_global()
    elif options["figure"]:
        prepare_figure_data()


if __name__ == "__main__":
    main()
