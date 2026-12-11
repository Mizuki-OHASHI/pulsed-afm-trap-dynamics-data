"""Render the global fit figure from saved arrays. Run from the repo root."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from scripts import plot_scans
from scripts.plot_style import DISSIPATION_COLORBAR_LABEL, PUB_RC

INPUT_PATH = Path("data/derived/width_sweep/figure_global.npz")
OUTPUT_DIR = Path("outputs/width_sweep")
CMAP = plot_scans.CMAP
FORMATS = ("png", "pdf", "eps")
DPI = 300
FIGURE_WIDTH_IN = 5.58
MAP_SIZE_IN = 1.70
COLORBAR_WIDTH_IN = 0.12
COLORBAR_GAP_IN = 0.02
REP_COLORS = ("red", "blue")
SHADE_BY_RADIUS = True  # False restores black data points and single-color fit lines.
REP_COLORMAPS = ("Reds", "Blues")
SHADE_AT_CENTER = 0.97
SHADE_AT_EDGE = 0.32
REP_LINESTYLES = ("solid", "solid")
REP_DISPLAY_ORDER = (1, 0)
RING_LABELS = {14: "#1", 1: "#2", 57: "#3"}  # paper labels for zero-based CSV rows
HIST_YLIM = (0, 18)
HIST_YTICKS = (0, 5, 10, 15)
HIST_CURVE_COLOR = "crimson"


def add_scalebar(
    ax: Axes, x: NDArray[np.float64], y_window: tuple[float, float]
) -> None:
    width = x[-1] - x[0]
    length = max(v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500) if v <= width * 0.35)
    padding = (y_window[1] - y_window[0]) * 0.07
    left = x[-1] - width * 0.07 - length
    bottom = y_window[0] + padding
    height = padding * 0.3
    ax.add_patch(
        patches.Rectangle(
            (left, bottom),
            length,
            height,
            facecolor="black",
            edgecolor="white",
            linewidth=1,
            zorder=10,
        )
    )
    ax.text(
        left + length / 2,
        bottom + height + padding * 0.2,
        f"{length} nm",
        ha="center",
        va="bottom",
        fontsize=8,
        zorder=10,
        path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
    )
    ax.set_xticks([])
    ax.set_yticks([])


def make_figure(data: Mapping[str, np.ndarray]) -> Figure:
    figure_height = MAP_SIZE_IN + 0.28 + 0.07
    fit_width, hist_width = MAP_SIZE_IN * 0.92, MAP_SIZE_IN * 0.95
    map_group_width = MAP_SIZE_IN + COLORBAR_GAP_IN + COLORBAR_WIDTH_IN
    gap = (FIGURE_WIDTH_IN - map_group_width - fit_width - hist_width) / 4
    x_a = gap
    x_b = 2 * gap + map_group_width
    x_c = 3 * gap + map_group_width + fit_width
    bottom = 0.07
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, figure_height))

    def add_axes(left: float, lower: float, width: float, height: float) -> Axes:
        return fig.add_axes(
            (
                left / FIGURE_WIDTH_IN,
                lower / figure_height,
                width / FIGURE_WIDTH_IN,
                height / figure_height,
            )
        )

    # (a) Already corrected dissipation map. Only display limits/styles live here.
    ax_map = add_axes(x_a, bottom, MAP_SIZE_IN, MAP_SIZE_IN)
    x, y = data["x_nm"], data["y_nm"]
    image = data["dissipation_mev"]
    limits = data["display_limits_nm"]
    color_max = plot_scans.color_limit(image[None, ...], x, y, limits)
    mesh = ax_map.pcolormesh(
        x,
        y,
        image,
        cmap=CMAP,
        shading="auto",
        rasterized=True,
        vmin=-color_max,
        vmax=color_max,
    )
    cax = add_axes(
        x_a + MAP_SIZE_IN + COLORBAR_GAP_IN, bottom, COLORBAR_WIDTH_IN, MAP_SIZE_IN
    )
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_ticks([])
    bar.outline.set_linewidth(0.4)
    for position, text, alignment in (
        (0.025, f"{-color_max:.1f}", "left"),
        (0.5, DISSIPATION_COLORBAR_LABEL, "center"),
        (0.975, f"{color_max:.1f}", "right"),
    ):
        cax.text(
            0.5,
            position,
            text,
            transform=cax.transAxes,
            rotation=90,
            rotation_mode="anchor",
            ha=alignment,
            va="center",
            fontsize=5 if position == 0.5 else 6,
            path_effects=[path_effects.withStroke(linewidth=1.2, foreground="white")],
        )
    points, radii = data["representative_points_nm"], data["representative_radii_nm"]
    y_window = (limits[2], limits[3])
    ax_map.set_xlim(*limits[:2])
    ax_map.set_ylim(*y_window)
    ax_map.set_aspect("equal")
    ax_map.set_title("(a) Dissipation", loc="left", pad=5)
    add_scalebar(ax_map, x, y_window)
    for point, (rx, ry), color, style in zip(points, radii, REP_COLORS, REP_LINESTYLES):
        ax_map.add_patch(
            patches.Circle(
                point,
                radius=(rx + ry) / 2,
                facecolor="none",
                edgecolor=color,
                linestyle=style,
                linewidth=0.74,
                zorder=5,
            )
        )

    # (b) Stored measurements and fitted curves for the two representative rings.
    fit_height = (MAP_SIZE_IN - 0.30 - 0.10) / 2
    fig.text(
        x_b / FIGURE_WIDTH_IN,
        (bottom + MAP_SIZE_IN + 0.07) / figure_height,
        "(b) Representative fit",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    fig.text(
        (x_b + 0.08 - 7 / 72) / FIGURE_WIDTH_IN,
        (bottom + (MAP_SIZE_IN + 0.30) / 2) / figure_height,
        r"$\Delta E^\mathrm{diss}$ / meV",
        rotation=90,
        fontsize=7,
        ha="center",
        va="center",
    )
    for row, rep in enumerate(REP_DISPLAY_ORDER):
        ax = add_axes(
            x_b + 0.34,
            bottom + 0.30 + (1 - row) * (fit_height + 0.10),
            fit_width - 0.34,
            fit_height,
        )
        measured = data[f"rep_{rep}_data_mev"]
        curves = data[f"rep_{rep}_curves_mev"]
        measurements = ax.plot(
            data["widths_ns"],
            measured.T,
            marker="o",
            linestyle="none",
            ms=1.4,
            color="black",
            markeredgewidth=0,
        )
        fits = ax.plot(
            data["curve_widths_ns"],
            curves.T,
            color=REP_COLORS[rep],
            linestyle=REP_LINESTYLES[rep],
            lw=0.28,
        )
        if SHADE_BY_RADIUS:
            radius = data[f"rep_{rep}_normalized_radius"]
            shades = np.interp(radius, [0, 1], [SHADE_AT_CENTER, SHADE_AT_EDGE])
            colors = plt.get_cmap(REP_COLORMAPS[rep])(shades)
            for points_line, fit_line, color in zip(
                measurements, fits, colors, strict=True
            ):
                points_line.set_color(color)
                fit_line.set_color(color)
        ax.text(
            0.98,
            0.92,
            rf"$\tau_\mathrm{{cap}} = {data[f'rep_{rep}_tau_ns']:.1f}$ ns",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
        ring = int(data["representative_ring_idx"][rep])
        ax.text(
            0.10,
            0.92,
            f"Trap {RING_LABELS[ring]}",
            transform=ax.transAxes,
            color=REP_COLORS[rep],
            ha="left",
            va="top",
            fontsize=7,
        )
        lo, hi = min(measured.min(), curves.min()), max(measured.max(), curves.max())
        pad = max((hi - lo) * 0.08, 1e-9)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, data["widths_ns"][-1])
        ax.tick_params(labelsize=7)
        ax.locator_params(axis="x", nbins=4)
        ax.locator_params(axis="y", nbins=3)
        if row == 0:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(r"$t_\mathrm{pulse}$ / ns", fontsize=7)

    # (c) Stored bin counts and stored log-Gaussian fit, with no refitting.
    ax_hist = add_axes(x_c + 0.36, bottom + 0.35, hist_width - 0.36, MAP_SIZE_IN - 0.35)
    edges, counts = data["hist_edges_ns"], data["hist_counts"]
    ax_hist.bar(
        edges[:-1],
        counts,
        width=np.diff(edges),
        align="edge",
        color="0.7",
        edgecolor="black",
        linewidth=0.4,
    )
    center = data["hist_parameters"][1]
    ax_hist.plot(
        data["hist_curve_x_ns"],
        data["hist_curve_y"],
        color=HIST_CURVE_COLOR,
        linestyle="--",
        linewidth=1,
        label=r"log-normal" + "\n" + rf"(center $\approx$ {center:.0f} ns)",
    )
    ax_hist.legend(
        fontsize=7,
        frameon=False,
        loc="upper left",
        borderpad=0.2,
        borderaxespad=0.3,
        handlelength=1.44,
        handletextpad=0.5,
    )
    ax_hist.set_xscale("log")
    first, last = np.flatnonzero(counts)[[0, -1]]
    lo = edges[first] - (edges[first + 1] - edges[first])
    hi = edges[last + 1] + (edges[last + 1] - edges[last])
    ax_hist.set_xlim(lo, hi)
    ticks = [
        multiple * 10.0**power
        for power in range(-3, 5)
        for multiple in (1, 2, 5)
        if lo <= multiple * 10.0**power <= hi
    ]
    ax_hist.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    ax_hist.set_ylim(*HIST_YLIM)
    ax_hist.set_yticks(HIST_YTICKS)
    ax_hist.set_title(r"(c) Per-trap $\tau_\mathrm{cap}$", loc="left", pad=5)
    ax_hist.set_xlabel(r"$\tau_\mathrm{cap}$ / ns", fontsize=7)
    ax_hist.set_ylabel("Count", fontsize=7)
    ax_hist.tick_params(labelsize=7)
    return fig


def main() -> None:
    with np.load(INPUT_PATH) as data, plt.rc_context(PUB_RC):
        figure = make_figure(data)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for extension in FORMATS:
            path = OUTPUT_DIR / f"fit_global.{extension}"
            figure.savefig(path, dpi=DPI)
            print(f"wrote {path}")
        plt.close(figure)


if __name__ == "__main__":
    main()
