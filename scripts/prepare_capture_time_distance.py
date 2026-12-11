"""Prepare the distance-binned mean capture-time differences in Fig. 4(a).

Run from the repository root: uv run -m scripts.prepare_capture_time_distance
"""

import csv
from pathlib import Path

import numpy as np

DATA = Path("data/derived/width_sweep")
BIN_WIDTH_NM = 50
MAX_DISTANCE_NM = 500


def main() -> None:
    with np.load(DATA / "spatial_nearest.npz") as data:
        xy = data["xy_nm"]
        log_tau = np.log10(data["tau_ns"])
    i, j = np.triu_indices(len(log_tau), k=1)
    distance = np.linalg.norm(xy[i] - xy[j], axis=1)
    difference = np.abs(log_tau[:, None] - log_tau)

    # Draw ring values independently from their empirical distribution.
    # Two pairs sharing one ring are independent conditional on its value.
    pair_variance = difference.var()
    shared_covariance = difference.mean(axis=1).var()
    rows = []
    for lower in range(0, MAX_DISTANCE_NM, BIN_WIDTH_NM):
        upper = lower + BIN_WIDTH_NM
        selected = (lower <= distance) & (distance < upper)
        first, second = i[selected], j[selected]
        count = len(first)
        if count == 0:
            raise ValueError(f"No trap pairs in [{lower}, {upper}) nm")
        degree = np.bincount(np.concatenate((first, second)), minlength=len(log_tau))
        shared = np.sum(degree * (degree - 1)) // 2
        mean = difference[first, second].mean()
        se = np.sqrt(count * pair_variance + 2 * shared * shared_covariance) / count
        rows.append((lower, upper, (lower + upper) / 2, count, shared, mean, se))

    with (DATA / "capture_time_distance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "lower_nm",
                "upper_nm",
                "center_nm",
                "pairs",
                "shared_pair_pairs",
                "mean_abs_log10_ratio",
                "ring_model_se",
            )
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
