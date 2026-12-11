"""Plot capture-time differences and the nearest-neighbor test in Fig. 4.

Run from the repository root: uv run -m scripts.plot_capture_time_distance
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from scripts.plot_style import PUB_RC

DATA = Path("data/derived/width_sweep")
OUTPUT_DIR = Path("outputs/width_sweep")
OUTPUT_STEM = "spatial"
FORMATS = ("png", "pdf", "eps")
FIGSIZE = (5.58, 2.28)
N_HISTOGRAM_BINS = 45
OBSERVED_COLOR = "#b2182b"


def plot_permutation_histogram(ax: Axes, shuffled: np.ndarray, observed: float) -> None:
    counts, edges = np.histogram(shuffled, bins=N_HISTOGRAM_BINS)
    ax.stairs(
        counts,
        edges,
        fill=True,
        facecolor="0.7",
        edgecolor="black",
        linewidth=0.4,
        rasterized=True,
        label="Shuffled",
    )
    ax.axvline(observed, color=OBSERVED_COLOR, lw=1.25, label="Observed")


def main() -> None:
    bins = np.genfromtxt(DATA / "capture_time_distance.csv", delimiter=",", names=True)
    with np.load(DATA / "spatial_nearest.npz") as data:
        shuffled = data["permuted_mean"]
        observed = data["observed_mean"].item()

    with plt.rc_context(PUB_RC):
        fig = plt.figure(figsize=FIGSIZE)
        distance = fig.add_axes((0.095, 0.19, 0.375, 0.72))
        hist = fig.add_axes((0.575, 0.19, 0.406, 0.72))
        distance.errorbar(
            bins["center_nm"],
            bins["mean_abs_log10_ratio"],
            yerr=bins["ring_model_se"],
            fmt="o",
            linestyle="none",
            color="black",
            markersize=3,
            elinewidth=0.75,
            capsize=1.8,
            capthick=0.75,
        )
        distance.set_xticks(np.arange(0, 501, 100))
        distance.set_xlim(bins["lower_nm"][0], bins["upper_nm"][-1])
        distance.set_ylim(0, 0.4)
        distance.set_yticks(np.arange(0, 0.41, 0.1))
        distance.set_xlabel(r"$\sqrt{(\Delta x)^2+(\Delta y)^2}$ / nm")
        distance.set_ylabel(r"Mean $|\log_{10}(\tau_i/\tau_j)|$")
        distance.set_title("(a) Capture-time differences", loc="left")

        plot_permutation_histogram(hist, shuffled, observed)
        hist.set_title("(b) Nearest-neighbor test", loc="left")
        hist.set_ylabel("Permutation count")
        hist.set_xlabel(r"$\langle[\log_{10}(\tau_i/\tau_j)]^2\rangle_{\mathrm{NN}}$")
        hist.set_xticks([0.10, 0.15, 0.20, 0.25])
        hist.legend(loc="upper right", frameon=False, handlelength=1.2)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for extension in FORMATS:
            fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.{extension}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
