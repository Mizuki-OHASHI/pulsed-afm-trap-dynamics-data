"""Test nearest-neighbor similarity of capture times for Fig. 4(b).

Run from the repository root:
    uv run -m scripts.prepare_capture_time_neighbors

Use the traps retained in Fig. 3(c) and their distortion-corrected centers on
the pulse-width-sweep grid.
Each trap selects its nearest neighbor. Count reciprocal pairs once and weight
all unique pairs equally in D_NN = mean_NN[(log10(tau_i / tau_j))**2].
Keep the positions and pairs fixed, and permute the capture times without
replacement. The lower-tail p value is (count(D_perm <= D_obs) + 1) / (B + 1).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SOURCE = Path("data/derived/width_sweep")
N_PERMUTATIONS = 10000
SEED = 20261015


@dataclass
class Measurement:
    stem: str
    key: str
    values: NDArray[np.float64]
    difference_name: str
    statistic_values: NDArray[np.float64]


def permutation_statistics(
    values: NDArray[np.float64],
    pair_i: NDArray[np.int64],
    pair_j: NDArray[np.int64],
    permutations: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Test squared differences of the supplied values, without transforming them."""
    assert np.all(np.isfinite(values))
    squared_difference = (values[pair_i] - values[pair_j]) ** 2
    # The all-pair mean is the exact random-label expectation for the fixed graph.
    all_i, all_j = np.triu_indices(len(values), k=1)
    all_pairs_mean = float(np.mean((values[all_i] - values[all_j]) ** 2))
    np.testing.assert_allclose(all_pairs_mean, 2 * values.var(ddof=1))
    shuffled = values[permutations]
    permuted = np.mean((shuffled[:, pair_i] - shuffled[:, pair_j]) ** 2, axis=1)
    return squared_difference, permuted, all_pairs_mean


def load_capture_times(
    source: Path,
) -> tuple[NDArray[np.int64], NDArray[np.float64], Measurement]:
    with np.load(source / "fit_global.npz") as fit:
        keep = ~fit["bounds_hit"]
        trap_ids = fit["ring_idx"][keep]
        tau = fit["tau_c"][keep]
    with np.load(source / "figure_global.npz") as figure:
        xy = figure["ellipses_nm"][trap_ids, :2]
        np.testing.assert_array_equal(tau, figure["tau_ns"])
    assert np.all(np.isfinite(tau)) and np.all(tau > 0)
    capture_time = Measurement(
        stem="spatial_nearest",
        key="tau_ns",
        values=tau,
        difference_name="squared_log10_difference",
        statistic_values=np.log10(tau),
    )
    return trap_ids, xy, capture_time


def run_neighbor_tests(
    source: Path,
    n_permutations: int,
    seed: int,
    trap_ids: NDArray[np.int64],
    xy: NDArray[np.float64],
    *measurements: Measurement,
) -> None:
    """Use the same nearest-neighbor graph and permutations for each measurement."""
    n = len(trap_ids)
    assert n >= 3 and len(np.unique(trap_ids)) == n
    assert np.all(np.isfinite(xy))
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argmin(distances, axis=1)
    nearest_distances = distances[np.arange(n), nearest]
    assert np.all(nearest_distances > 0)
    # Stop on ties rather than silently selecting an arbitrary neighbor.
    np.testing.assert_array_equal(
        np.sum(distances == nearest_distances[:, None], axis=1), np.ones(n, dtype=int)
    )
    directed = np.zeros((n, n), dtype=bool)
    directed[np.arange(n), nearest] = True
    weights = directed | directed.T
    i, j = np.where(np.triu(weights, k=1))
    n_pairs = len(i)
    n_mutual_pairs = int(np.count_nonzero(directed[i, j] & directed[j, i]))
    assert n_pairs == n - n_mutual_pairs
    assert np.all(weights.sum(axis=1) > 0)
    pair_distances = distances[i, j]
    rng = np.random.default_rng(seed)
    permutations = np.array([rng.permutation(n) for _ in range(n_permutations)])
    distance_summary = np.percentile(pair_distances, [0, 50, 100])
    print(f"{n} traps; {n_pairs} unique nearest-neighbor pairs")
    print(f"Pair distances, min/median/max (nm): {distance_summary}")
    print(f"Permutations: {n_permutations}; seed: {seed}")
    for measurement in measurements:
        squared_difference, permuted, all_pairs_mean = permutation_statistics(
            measurement.statistic_values, i, j, permutations
        )
        observed = float(squared_difference.mean())
        extreme_count = int(np.count_nonzero(permuted <= observed))
        p_lower = (extreme_count + 1) / (n_permutations + 1)
        null_percentiles = np.percentile(permuted, [2.5, 50, 97.5])
        difference_name = measurement.difference_name
        output_path = source / f"{measurement.stem}.npz"
        summary_path = source / f"{measurement.stem}_summary.csv"
        np.savez_compressed(
            output_path,
            allow_pickle=False,
            trap_ids=trap_ids,
            xy_nm=xy,
            **{measurement.key: measurement.values},
            nearest_neighbor=nearest,
            pair_i=i,
            pair_j=j,
            pair_distance_nm=pair_distances,
            **{f"pair_{difference_name}": squared_difference},
            n_traps=n,
            n_pairs=n_pairs,
            n_mutual_pairs=n_mutual_pairs,
            n_permutations=n_permutations,
            seed=seed,
            observed_mean=observed,
            permuted_mean=permuted,
            null_percentiles=null_percentiles,
            p_lower=p_lower,
            extreme_count=extreme_count,
            all_pairs_mean=all_pairs_mean,
        )
        with summary_path.open("w") as handle:
            handle.write(
                "n_traps,n_pairs,distance_min_nm,distance_median_nm,distance_max_nm,"
                f"mean_{difference_name},all_pairs_mean,p_lower_unadjusted,"
                "extreme_count,n_permutations,seed,"
                "null_p025,null_p50,null_p975\n"
            )
            handle.write(
                f"{n},{n_pairs},{distance_summary[0]:.9g},{distance_summary[1]:.9g},"
                f"{distance_summary[2]:.9g},{observed:.9g},{all_pairs_mean:.9g},"
                f"{p_lower:.9g},{extreme_count},"
                f"{n_permutations},{seed},{null_percentiles[0]:.9g},"
                f"{null_percentiles[1]:.9g},{null_percentiles[2]:.9g}\n"
            )
        print(f"{measurement.key}: mean_{difference_name} = {observed:.9f}")
        print(f"All-pair mean = {all_pairs_mean:.9f}")
        print(f"Lower-tail p = {p_lower:.9f} (unadjusted)")
        print(f"Saved {output_path} and {summary_path}")


def main() -> None:
    trap_ids, xy, capture_time = load_capture_times(SOURCE)
    run_neighbor_tests(SOURCE, N_PERMUTATIONS, SEED, trap_ids, xy, capture_time)


if __name__ == "__main__":
    main()
