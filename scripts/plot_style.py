"""Publication style shared by the figure scripts."""

from typing import Any

from matplotlib.typing import RcKeyType

DISSIPATION_COLORBAR_LABEL = r"$\Delta E^\mathrm{diss}$ / (meV/cycle)"

PUB_RC: dict[RcKeyType, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
