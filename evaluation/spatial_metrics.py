"""Spatial sampling quality metrics for PhysicaAI P02."""

from __future__ import annotations

import numpy as np

from scipy.spatial import cKDTree
from scipy.stats import qmc

from evaluation.sampling_quality import (
    validate_quality_samples,
)


DEFAULT_PROBE_COUNT = 16384
DEFAULT_PROBE_SEED = 2026
PILOT_PROBE_COUNT = 1024


def validate_positive_integer(
    name: str,
    value: int,
    minimum: int = 1,
) -> int:
    """Validate integer configuration values."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer >= {minimum}"
        )

    return int(value)


def validate_probe_coordinates(
    probes: np.ndarray,
    dimensions: int,
) -> np.ndarray:
    """Validate coverage probe coordinates."""

    array = np.asarray(probes)

    if array.ndim != 2:
        raise ValueError(
            "Probe coordinates must be two-dimensional"
        )

    if array.dtype.kind not in "iuf":
        raise ValueError(
            "Probe coordinates must be real numeric values"
        )

    array = np.asarray(
        array,
        dtype=np.float64,
    )

    if array.shape[0] < 1:
        raise ValueError(
            "At least one probe is required"
        )

    if array.shape[1] != dimensions:
        raise ValueError(
            "Probe dimensionality does not match samples"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Probe coordinates contain nonfinite values"
        )

    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(
            "Probe coordinates must lie in [0, 1]"
        )

    if np.unique(array, axis=0).shape[0] != array.shape[0]:
        raise ValueError(
            "Duplicate probe coordinates detected"
        )

    return array


def generate_coverage_probes(
    dimensions: int,
    probe_count: int = DEFAULT_PROBE_COUNT,
    seed: int = DEFAULT_PROBE_SEED,
) -> np.ndarray:
    """Generate a reproducible scrambled Sobol probe set."""

    dimensions = validate_positive_integer(
        "dimensions",
        dimensions,
    )

    probe_count = validate_positive_integer(
        "probe_count",
        probe_count,
        minimum=2,
    )

    seed = validate_positive_integer(
        "seed",
        seed,
        minimum=0,
    )

    if probe_count & (probe_count - 1):
        raise ValueError(
            "Sobol probe count must be a power of two"
        )

    exponent = probe_count.bit_length() - 1

    sampler = qmc.Sobol(
        d=dimensions,
        scramble=True,
        seed=seed,
    )

    probes = sampler.random_base2(
        m=exponent,
    )

    return validate_probe_coordinates(
        probes,
        dimensions,
    )


def validate_distance_array(
    distances: np.ndarray,
    expected_count: int,
    allow_zero: bool,
) -> np.ndarray:
    """Validate computed Euclidean distances."""

    array = np.asarray(
        distances,
        dtype=np.float64,
    )

    if array.shape != (expected_count,):
        raise ValueError(
            "Unexpected distance array shape"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Nonfinite spatial distances detected"
        )

    if np.any(array < 0.0):
        raise ValueError(
            "Negative spatial distances detected"
        )

    if not allow_zero and np.any(array == 0.0):
        raise ValueError(
            "Zero nearest-neighbor distance detected"
        )

    return array


def summarize_distances(
    distances: np.ndarray,
) -> dict:
    """Calculate descriptive spatial distance statistics."""

    array = np.asarray(
        distances,
        dtype=np.float64,
    )

    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            "Distances must be a nonempty one-dimensional array"
        )

    array = validate_distance_array(
        array,
        expected_count=array.size,
        allow_zero=True,
    )

    mean = float(np.mean(array))
    standard_deviation = float(
        np.std(array, ddof=0)
    )

    return {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "mean": mean,
        "median": float(np.median(array)),
        "standard_deviation": standard_deviation,
        "coefficient_of_variation": (
            standard_deviation / mean
            if mean > 0.0
            else None
        ),
        "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "root_mean_squared_distance": float(
            np.sqrt(np.mean(array ** 2))
        ),
    }


def nearest_neighbor_distances(
    samples: np.ndarray,
) -> np.ndarray:
    """Find each sample's nearest distinct neighbor."""

    array = validate_quality_samples(samples)

    tree = cKDTree(array)

    distances, _ = tree.query(
        array,
        k=2,
        p=2,
        eps=0.0,
        workers=1,
    )

    # The first neighbor is the sample itself.
    # The second neighbor is the nearest distinct sample.
    nearest = distances[:, 1]

    return validate_distance_array(
        nearest,
        expected_count=array.shape[0],
        allow_zero=False,
    )


def nearest_neighbor_metrics(
    samples: np.ndarray,
) -> dict:
    """Measure sample separation and spacing variability."""

    array = validate_quality_samples(samples)

    sample_count, dimensions = array.shape

    distances = nearest_neighbor_distances(array)

    summary = summarize_distances(distances)

    minimum_distance = summary["minimum"]

    # Characteristic spacing in a unit-volume domain.
    characteristic_spacing = (
        sample_count ** (-1.0 / dimensions)
    )

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "distance_metric": "euclidean",
        "coordinate_space": "unit_hypercube",
        "minimum_nearest_neighbor_distance": (
            minimum_distance
        ),
        "maximum_nearest_neighbor_distance": (
            summary["maximum"]
        ),
        "mean_nearest_neighbor_distance": (
            summary["mean"]
        ),
        "median_nearest_neighbor_distance": (
            summary["median"]
        ),
        "nearest_neighbor_distance_std": (
            summary["standard_deviation"]
        ),
        "nearest_neighbor_distance_cv": (
            summary["coefficient_of_variation"]
        ),
        "p05_nearest_neighbor_distance": (
            summary["p05"]
        ),
        "p95_nearest_neighbor_distance": (
            summary["p95"]
        ),
        "separation_radius": (
            minimum_distance / 2.0
        ),
        "characteristic_spacing": float(
            characteristic_spacing
        ),
        "normalized_minimum_distance": float(
            minimum_distance
            / characteristic_spacing
        ),
        "normalized_mean_distance": float(
            summary["mean"]
            / characteristic_spacing
        ),
        "distance_distribution": summary,
    }


def probe_coverage_distances(
    samples: np.ndarray,
    probes: np.ndarray,
) -> np.ndarray:
    """Find the nearest design sample for each probe."""

    array = validate_quality_samples(samples)

    probes = validate_probe_coordinates(
        probes,
        dimensions=array.shape[1],
    )

    tree = cKDTree(array)

    distances, _ = tree.query(
        probes,
        k=1,
        p=2,
        eps=0.0,
        workers=1,
    )

    return validate_distance_array(
        distances,
        expected_count=probes.shape[0],
        allow_zero=True,
    )


def probe_coverage_metrics(
    samples: np.ndarray,
    probes: np.ndarray,
) -> dict:
    """Measure uncovered distances using fixed spatial probes."""

    array = validate_quality_samples(samples)

    probes = validate_probe_coordinates(
        probes,
        dimensions=array.shape[1],
    )

    distances = probe_coverage_distances(
        array,
        probes,
    )

    summary = summarize_distances(distances)

    sample_count, dimensions = array.shape

    characteristic_spacing = (
        sample_count ** (-1.0 / dimensions)
    )

    farthest_probe_index = int(
        np.argmax(distances)
    )

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "probe_count": int(probes.shape[0]),
        "distance_metric": "euclidean",
        "coordinate_space": "unit_hypercube",
        "minimum_probe_distance": (
            summary["minimum"]
        ),
        "maximum_probe_distance": (
            summary["maximum"]
        ),
        "mean_probe_distance": (
            summary["mean"]
        ),
        "median_probe_distance": (
            summary["median"]
        ),
        "probe_distance_std": (
            summary["standard_deviation"]
        ),
        "p95_probe_distance": summary["p95"],
        "p99_probe_distance": summary["p99"],
        "root_mean_squared_probe_distance": (
            summary["root_mean_squared_distance"]
        ),
        "approximate_fill_distance": (
            summary["maximum"]
        ),
        "normalized_mean_probe_distance": float(
            summary["mean"]
            / characteristic_spacing
        ),
        "normalized_maximum_probe_distance": float(
            summary["maximum"]
            / characteristic_spacing
        ),
        "farthest_probe_index": (
            farthest_probe_index
        ),
        "farthest_probe_coordinates": (
            probes[farthest_probe_index].tolist()
        ),
        "distance_distribution": summary,
    }


def evaluate_spatial_quality(
    samples: np.ndarray,
    probes: np.ndarray,
) -> dict:
    """Evaluate sample separation and approximate coverage."""

    array = validate_quality_samples(samples)

    probes = validate_probe_coordinates(
        probes,
        dimensions=array.shape[1],
    )

    separation = nearest_neighbor_metrics(
        array
    )

    coverage = probe_coverage_metrics(
        array,
        probes,
    )

    separation_radius = separation[
        "separation_radius"
    ]

    approximate_fill_distance = coverage[
        "approximate_fill_distance"
    ]

    approximate_mesh_ratio = (
        approximate_fill_distance
        / separation_radius
    )

    if not np.isfinite(approximate_mesh_ratio):
        raise ValueError(
            "Nonfinite approximate mesh ratio"
        )

    return {
        "sample_count": int(array.shape[0]),
        "dimensions": int(array.shape[1]),
        "probe_count": int(probes.shape[0]),
        "coordinate_space": "unit_hypercube",
        "distance_metric": "euclidean",
        "nearest_neighbor": separation,
        "probe_coverage": coverage,
        "approximate_mesh_ratio": float(
            approximate_mesh_ratio
        ),
        "fill_distance_is_approximate": True,
    }
