"""Render the diverging scan figure from saved numerical arrays."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.path import Path as MarkerPath
from matplotlib.transforms import ScaledTranslation
from numpy.typing import NDArray

from scripts.plot_style import DISSIPATION_COLORBAR_LABEL, PUB_RC

INPUT_PATH = Path("data/derived/scans/figure_scans.npz")
OUTPUT_DIR = Path("outputs/scans")
OUTPUT_STEM = "scans"
FORMATS = ("png", "pdf", "eps")
DPI = 300
FIGURE_WIDTH_IN = 5.58
TOP_MARGIN_IN = 0.6 * 8 / 72
COLORBAR_WIDTH_IN = 0.14
COLORBAR_GAP_IN = 0.02
COLOR_PERCENTILES = (1, 99)
CMAP = "RdBu_r"
SCALEBAR_NM = 200
PROFILE_COLOR = "#1f3fc0"
CUT_COLOR = "#7f9fff"
PROFILE_YTICKS = (-20, -10, 0)
ANNOTATE_PULSE_WIDTH_NS = 100
ARROW_X_FRACTION = 0.18
ARROW_HEAD_PT = 3.5
ANNOTATION_LINEWIDTH = 0.5

FloatArray = NDArray[np.float64]


def color_limit(
    images: FloatArray, x: FloatArray, y: FloatArray, limits: FloatArray
) -> float:
    """Symmetric percentile range; share it across the four magnifications."""
    x_mask = (x >= limits[0]) & (x <= limits[1])
    y_mask = (y >= limits[2]) & (y <= limits[3])
    ranges = [
        np.nanpercentile(image[np.ix_(y_mask, x_mask)], COLOR_PERCENTILES)
        for image in images
    ]
    return float(np.round(np.max(np.abs(ranges)), 2))


def plot_image(
    ax: Axes,
    image: FloatArray,
    x: FloatArray,
    y: FloatArray,
    limits: FloatArray,
    color_max: float,
) -> AxesImage:
    artist = ax.imshow(
        image,
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        interpolation="nearest",
        cmap=CMAP,
        vmin=-color_max,
        vmax=color_max,
        rasterized=True,
    )
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    return artist


def style_colorbar(ax: Axes, color_max: float) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for y, text, alignment in (
        (0.02, f"{-color_max:g}", "bottom"),
        (0.98, f"{color_max:g}", "top"),
        (0.5, DISSIPATION_COLORBAR_LABEL, "center"),
    ):
        ax.text(
            0.5,
            y,
            text,
            transform=ax.transAxes,
            fontsize=7,
            rotation=90,
            ha="center",
            va=alignment,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )


def add_scalebar(ax: Axes, limits: FloatArray) -> None:
    dx = (limits[1] - limits[0]) * 0.06
    dy = (limits[3] - limits[2]) * 0.06
    left = limits[1] - dx - SCALEBAR_NM
    bottom = limits[2] + dy
    height = dy * 0.25
    ax.add_patch(
        patches.Rectangle(
            (left, bottom),
            SCALEBAR_NM,
            height,
            facecolor="black",
            edgecolor="white",
            linewidth=0.8,
            zorder=12,
        )
    )
    ax.text(
        left + SCALEBAR_NM / 2,
        bottom + height + dy * 0.2,
        f"{SCALEBAR_NM} nm",
        fontsize=8,
        ha="center",
        va="bottom",
        zorder=12,
        path_effects=[pe.withStroke(linewidth=2, foreground="white")],
    )


def make_layout() -> tuple[Figure, dict[str, Axes]]:
    # Preserve the reference figure's map/profile proportions.
    map_width = 7.0
    row_gap = 0.3
    magnified_width = 2 * map_width / (2.8 + row_gap)
    group_gap = 1.0
    colorbar_width = (
        COLORBAR_WIDTH_IN
        * (4 * map_width + 2 * magnified_width + group_gap)
        / (FIGURE_WIDTH_IN - 2 * COLORBAR_WIDTH_IN)
    )
    total_width = 4 * map_width + 2 * colorbar_width + 2 * magnified_width + group_gap
    base_height = 2 * map_width / total_width * FIGURE_WIDTH_IN
    figure_height = base_height + TOP_MARGIN_IN
    figure = plt.figure(figsize=(FIGURE_WIDTH_IN, figure_height))
    grid = figure.add_gridspec(
        5,
        9,
        width_ratios=[
            map_width,
            map_width,
            colorbar_width,
            map_width,
            map_width,
            colorbar_width,
            group_gap,
            magnified_width,
            magnified_width,
        ],
        height_ratios=[1, 0.4, row_gap, 1, 0.4],
        hspace=0.05,
        wspace=0.05,
    )
    axes = {
        "a": figure.add_subplot(grid[:, :2]),
        "cba": figure.add_subplot(grid[:, 2]),
        "b": figure.add_subplot(grid[:, 3:5]),
        "cbb": figure.add_subplot(grid[:, 5]),
    }
    for i, (row, col) in enumerate(((0, 7), (0, 8), (3, 7), (3, 8)), start=1):
        axes[f"mag_{i}"] = figure.add_subplot(grid[row, col])
        axes[f"lin_{i}"] = figure.add_subplot(grid[row + 1, col])
    # Restore the exact export size after the GUI backend creates its window.
    figure.set_size_inches(FIGURE_WIDTH_IN, figure_height)
    figure.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.93 * base_height / figure_height,
        bottom=0.02 * base_height / figure_height,
        hspace=0.5,
        wspace=0.05,
    )
    return figure, axes


def annotate_dip(
    ax: Axes, x: FloatArray, profile: FloatArray, limits: FloatArray
) -> None:
    minimum = int(np.nanargmin(profile))
    depth = profile[minimum]
    width = limits[1] - limits[0]
    arrow_x = limits[0] + ARROW_X_FRACTION * width
    ax.plot(
        [arrow_x - 0.10 * width, x[minimum] + 0.18 * width],
        [depth, depth],
        "--",
        color="black",
        linewidth=ANNOTATION_LINEWIDTH,
    )
    shrink = 0.7 * 0.5 * ARROW_HEAD_PT * 0.9
    ax.annotate(
        "",
        xy=(arrow_x, depth),
        xytext=(arrow_x, 0),
        arrowprops={
            "arrowstyle": "-",
            "color": "black",
            "lw": ANNOTATION_LINEWIDTH,
            "shrinkA": shrink,
            "shrinkB": shrink,
        },
        zorder=4,
    )
    codes = [
        MarkerPath.MOVETO,
        MarkerPath.LINETO,
        MarkerPath.LINETO,
        MarkerPath.LINETO,
        MarkerPath.CLOSEPOLY,
    ]
    for tip, direction in ((0, -1), (depth, 1)):
        head = MarkerPath(
            [
                (0, 0),
                (-0.55, direction * 0.7),
                (0, direction * 0.45),
                (0.55, direction * 0.7),
                (0, 0),
            ],
            codes,
        )
        ax.plot(
            [arrow_x],
            [tip],
            linestyle="none",
            marker=head,
            markersize=ARROW_HEAD_PT,
            color="black",
            markeredgewidth=0,
            zorder=5,
        )


def make_figure(data: Mapping[str, np.ndarray]) -> Figure:
    fig, axes = make_layout()
    x, y = data["x_nm"], data["y_nm"]
    overview_limits = data["overview_limits_nm"]
    roi_limits = data["roi_limits_nm"]
    for i, (key, title) in enumerate(
        (
            ("a", r"No pulse ($t_{\mathrm{pulse}} = 0$)"),
            ("b", r"$t_{\mathrm{pulse}} = 10$ ns"),
        )
    ):
        ax = axes[key]
        ax.set_title(f"({key}) {title}", loc="left", pad=5)
        image = data["overview_mev"][i]
        limit = color_limit(image[None], x, y, overview_limits)
        artist = plot_image(ax, image, x, y, overview_limits, limit)
        fig.colorbar(artist, cax=axes[f"cb{key}"])
        style_colorbar(axes[f"cb{key}"], limit)
        ax.add_patch(
            patches.Rectangle(
                (roi_limits[0], roi_limits[2]),
                roi_limits[1] - roi_limits[0],
                roi_limits[3] - roi_limits[2],
                edgecolor="blue",
                facecolor="none",
                linewidth=0.8,
                linestyle="--",
            )
        )
        add_scalebar(ax, overview_limits)

    limit = color_limit(data["magnified_mev"], x, y, roi_limits)
    profiles = data["profiles_mev"]
    low, high = np.nanmin(profiles), np.nanmax(profiles)
    padding = (high - low) * 0.08
    for i, pw in enumerate(data["pulse_widths_ns"]):
        ax_map = axes[f"mag_{i + 1}"]
        ax_map.set_title(f"({chr(ord('c') + i)}) {pw} ns", loc="left", pad=5)
        plot_image(ax_map, data["magnified_mev"][i], x, y, roi_limits, limit)
        ax_map.axhline(
            data["center_nm"][1], color=CUT_COLOR, linewidth=0.8, linestyle="--"
        )
        ax = axes[f"lin_{i + 1}"]
        ax.plot(data["profile_x_nm"], profiles[i], color=PROFILE_COLOR, linewidth=0.8)
        if pw == ANNOTATE_PULSE_WIDTH_NS:
            annotate_dip(ax, data["profile_x_nm"], profiles[i], roi_limits)
        ax.set_xlim(roi_limits[0], roi_limits[1])
        ax.set_ylim(low - padding, high + padding)
        ax.set_xticks([])
        ax.set_yticks(PROFILE_YTICKS)
        ax.tick_params(
            axis="y",
            length=2,
            width=0.6,
            pad=1,
            labelsize=7,
            left=i % 2 == 0,
            labelleft=i % 2 == 0,
        )
        if i % 2 == 0:
            ax.text(
                0,
                1,
                r"$\Delta E^\mathrm{diss}$" + "\n/meV",
                transform=ax.transAxes
                + ScaledTranslation(-0.2 * 7 / 72, 0, fig.dpi_scale_trans),
                ha="right",
                va="bottom",
                multialignment="right",
                fontsize=7,
                linespacing=1,
                clip_on=False,
            )

    # Align colorbars to the square maps and profiles directly below each inset.
    fig.canvas.draw()
    for key in ("a", "b"):
        position = axes[key].get_position()
        axes[f"cb{key}"].set_position(
            (
                position.x1 + COLORBAR_GAP_IN / FIGURE_WIDTH_IN,
                position.y0,
                COLORBAR_WIDTH_IN / FIGURE_WIDTH_IN,
                position.height,
            )
        )
    for i in range(1, 5):
        position = axes[f"mag_{i}"].get_position()
        line = axes[f"lin_{i}"]
        height = line.get_position().height
        line.set_position(
            (position.x0, position.y0 - height - 0.01, position.width, height)
        )
    for key, ax in axes.items():
        position = ax.get_position()
        shift = -0.01 if key in ("a", "b", "cba", "cbb") else 0.01
        ax.set_position(
            (position.x0 + shift, position.y0, position.width, position.height)
        )
    return fig


def main() -> None:
    with np.load(INPUT_PATH) as data, plt.rc_context(PUB_RC):
        figure = make_figure(data)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for extension in FORMATS:
            path = OUTPUT_DIR / f"{OUTPUT_STEM}.{extension}"
            figure.savefig(path, dpi=DPI)
            print(f"wrote {path}")
        plt.close(figure)


if __name__ == "__main__":
    main()
