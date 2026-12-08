"""Multidimensional sampling quality metrics for PhysicaAI P02."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scipy.stats import qmc


SUPPORTED_DISCREPANCIES = (
    "CD",
    "WD",
    "MD",
    "L2-star",
)

DEFAULT_GRID_RESOLUTIONS = (
    2,
    4,
    8,
    16,
)

MAX_GRID_CELLS = 1_000_000


def validate_quality_samples(
    samples: np.ndarray,
) -> np.ndarray:
    """Validate real-valued unit-hypercube samples."""

    array = np.asarray(samples)

    if array.ndim != 2:
        raise ValueError(
            "Samples must be a two-dimensional array"
        )

    if np.iscomplexobj(array):
        raise ValueError("Samples must be real-valued")

    if array.dtype.kind not in "iuf":
        raise ValueError("Samples must be numeric")

    array = np.asarray(
        array,
        dtype=np.float64,
    )

    sample_count, dimensions = array.shape

    if sample_count < 2:
        raise ValueError(
            "At least two samples are required"
        )

    if dimensions < 1:
        raise ValueError(
            "At least one dimension is required"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Samples contain nonfinite values"
        )

    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(
            "Samples must lie in the unit hypercube"
        )

    if np.unique(array, axis=0).shape[0] != sample_count:
        raise ValueError(
            "Duplicate sampling coordinates detected"
        )

    return array


def validate_grid_resolution(
    bins_per_dimension: int,
    dimensions: int,
) -> int:
    """Validate grid resolution and memory requirements."""

    if (
        isinstance(
            bins_per_dimension,
            (bool, np.bool_),
        )
        or not isinstance(
            bins_per_dimension,
            (int, np.integer),
        )
        or bins_per_dimension < 2
    ):
        raise ValueError(
            "Grid resolution must be an integer >= 2"
        )

    bins_per_dimension = int(bins_per_dimension)

    total_cells = bins_per_dimension ** dimensions

    if total_cells > MAX_GRID_CELLS:
        raise ValueError(
            "Grid exceeds maximum supported cell count"
        )

    return bins_per_dimension


def discrepancy_metrics(
    samples: np.ndarray,
) -> dict:
    """Calculate four complementary discrepancy metrics."""

    array = validate_quality_samples(samples)

    results = {}

    metric_names = {
        "CD": "centered_discrepancy",
        "WD": "wrap_around_discrepancy",
        "MD": "mixture_discrepancy",
        "L2-star": "l2_star_discrepancy",
    }

    for method in SUPPORTED_DISCREPANCIES:
        value = float(
            qmc.discrepancy(
                array,
                method=method,
                workers=1,
            )
        )

        if not np.isfinite(value):
            raise ValueError(
                f"Nonfinite discrepancy: {method}"
            )

        # Permit only negligible floating-point roundoff.
        if value < -1e-12:
            raise ValueError(
                f"Negative discrepancy: {method}"
            )

        results[metric_names[method]] = max(
            value,
            0.0,
        )

    return results


def grid_coverage_metrics(
    samples: np.ndarray,
    bins_per_dimension: int,
) -> dict:
    """Measure occupancy of a regular multidimensional grid."""

    array = validate_quality_samples(samples)

    sample_count, dimensions = array.shape

    bins = validate_grid_resolution(
        bins_per_dimension,
        dimensions,
    )

    total_cells = bins ** dimensions

    # Coordinates equal to one belong to the final cell.
    coordinates = np.minimum(
        np.floor(array * bins).astype(np.int64),
        bins - 1,
    )

    cell_indices = np.ravel_multi_index(
        coordinates.T,
        dims=(bins,) * dimensions,
    )

    occupancy = np.bincount(
        cell_indices,
        minlength=total_cells,
    )

    if int(np.sum(occupancy)) != sample_count:
        raise RuntimeError(
            "Grid occupancy does not preserve sample count"
        )

    occupied_cells = int(
        np.count_nonzero(occupancy)
    )

    empty_cells = total_cells - occupied_cells

    expected_occupancy = (
        sample_count / total_cells
    )

    empirical_probability = (
        occupancy.astype(np.float64)
        / sample_count
    )

    uniform_probability = 1.0 / total_cells

    total_variation = 0.5 * float(
        np.sum(
            np.abs(
                empirical_probability
                - uniform_probability
            )
        )
    )

    nonzero_probabilities = empirical_probability[
        empirical_probability > 0.0
    ]

    entropy = -float(
        np.sum(
            nonzero_probabilities
            * np.log(nonzero_probabilities)
        )
    )

    normalized_entropy = (
        entropy / np.log(total_cells)
    )

    occupancy_rmse = float(
        np.sqrt(
            np.mean(
                (
                    occupancy.astype(np.float64)
                    - expected_occupancy
                ) ** 2
            )
        )
    )

    occupancy_cv = float(
        np.std(occupancy)
        / expected_occupancy
    )

    maximum_possible_occupied = min(
        sample_count,
        total_cells,
    )

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "bins_per_dimension": bins,
        "total_cells": int(total_cells),
        "occupied_cells": occupied_cells,
        "empty_cells": int(empty_cells),
        "coverage_ratio": float(
            occupied_cells / total_cells
        ),
        "empty_cell_ratio": float(
            empty_cells / total_cells
        ),
        "maximum_possible_coverage_ratio": float(
            maximum_possible_occupied / total_cells
        ),
        "relative_coverage_efficiency": float(
            occupied_cells / maximum_possible_occupied
        ),
        "expected_cell_occupancy": float(
            expected_occupancy
        ),
        "minimum_cell_occupancy": int(
            np.min(occupancy)
        ),
        "maximum_cell_occupancy": int(
            np.max(occupancy)
        ),
        "occupancy_rmse": occupancy_rmse,
        "occupancy_coefficient_of_variation": (
            occupancy_cv
        ),
        "occupancy_total_variation": float(
            np.clip(total_variation, 0.0, 1.0)
        ),
        "occupancy_entropy": entropy,
        "normalized_occupancy_entropy": float(
            np.clip(normalized_entropy, 0.0, 1.0)
        ),
        "sample_count_preserved": True,
    }


def marginal_uniformity_metrics(
    samples: np.ndarray,
) -> dict:
    """Measure empirical marginal uniformity."""

    array = validate_quality_samples(samples)

    sample_count, dimensions = array.shape

    ordered = np.sort(
        array,
        axis=0,
    )

    upper_ecdf = (
        np.arange(1, sample_count + 1)
        / sample_count
    )[:, None]

    lower_ecdf = (
        np.arange(sample_count)
        / sample_count
    )[:, None]

    d_plus = np.max(
        upper_ecdf - ordered,
        axis=0,
    )

    d_minus = np.max(
        ordered - lower_ecdf,
        axis=0,
    )

    ks_distances = np.maximum(
        d_plus,
        d_minus,
    )

    marginal_means = np.mean(
        array,
        axis=0,
    )

    marginal_variances = np.var(
        array,
        axis=0,
        ddof=0,
    )

    expected_mean = 0.5
    expected_variance = 1.0 / 12.0

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "expected_uniform_mean": expected_mean,
        "expected_uniform_variance": expected_variance,
        "marginal_means": marginal_means.tolist(),
        "marginal_variances": (
            marginal_variances.tolist()
        ),
        "absolute_mean_error_per_dimension": (
            np.abs(
                marginal_means - expected_mean
            ).tolist()
        ),
        "absolute_variance_error_per_dimension": (
            np.abs(
                marginal_variances - expected_variance
            ).tolist()
        ),
        "ks_distance_per_dimension": (
            ks_distances.tolist()
        ),
        "mean_marginal_ks_distance": float(
            np.mean(ks_distances)
        ),
        "maximum_marginal_ks_distance": float(
            np.max(ks_distances)
        ),
    }


def parameter_correlation_metrics(
    samples: np.ndarray,
) -> dict:
    """Measure linear dependence between dimensions."""

    array = validate_quality_samples(samples)

    _, dimensions = array.shape

    if dimensions == 1:
        return {
            "dimensions": 1,
            "pair_count": 0,
            "correlation_matrix": [[1.0]],
            "pairwise_correlations": [],
            "mean_absolute_correlation": None,
            "maximum_absolute_correlation": None,
        }

    standard_deviations = np.std(
        array,
        axis=0,
    )

    if np.any(standard_deviations == 0.0):
        raise ValueError(
            "Correlation is undefined for constant dimensions"
        )

    correlation = np.corrcoef(
        array,
        rowvar=False,
    )

    if not np.all(np.isfinite(correlation)):
        raise ValueError(
            "Nonfinite parameter correlations"
        )

    correlation = np.clip(
        correlation,
        -1.0,
        1.0,
    )

    records = []

    for first, second in combinations(
        range(dimensions),
        2,
    ):
        value = float(
            correlation[first, second]
        )

        records.append(
            {
                "first_dimension": first,
                "second_dimension": second,
                "correlation": value,
                "absolute_correlation": abs(value),
            }
        )

    absolute_values = [
        record["absolute_correlation"]
        for record in records
    ]

    return {
        "dimensions": int(dimensions),
        "pair_count": len(records),
        "correlation_matrix": correlation.tolist(),
        "pairwise_correlations": records,
        "mean_absolute_correlation": float(
            np.mean(absolute_values)
        ),
        "maximum_absolute_correlation": float(
            np.max(absolute_values)
        ),
    }


def evaluate_sampling_quality(
    samples: np.ndarray,
    grid_resolutions: tuple[int, ...] = (
        DEFAULT_GRID_RESOLUTIONS
    ),
) -> dict:
    """Evaluate complementary sampling quality metrics."""

    array = validate_quality_samples(samples)

    sample_count, dimensions = array.shape

    resolutions = tuple(grid_resolutions)

    if not resolutions:
        raise ValueError(
            "At least one grid resolution is required"
        )

    resolutions = tuple(
        validate_grid_resolution(
            resolution,
            dimensions,
        )
        for resolution in resolutions
    )

    if len(set(resolutions)) != len(resolutions):
        raise ValueError(
            "Duplicate grid resolutions"
        )

    resolutions = tuple(sorted(resolutions))

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "coordinate_space": "unit_hypercube",
        "primary_metric": "centered_discrepancy",
        "grid_resolutions": list(resolutions),
        "discrepancy": discrepancy_metrics(array),
        "grid_coverage": {
            str(resolution): grid_coverage_metrics(
                array,
                resolution,
            )
            for resolution in resolutions
        },
        "marginal_uniformity": (
            marginal_uniformity_metrics(array)
        ),
        "parameter_correlation": (
            parameter_correlation_metrics(array)
        ),
    }
