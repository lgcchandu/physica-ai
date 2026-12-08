"""Controlled parameter sampling infrastructure for PhysicaAI P02."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from datasets.sampling import (
    ParameterSpec,
    sample_unit_hypercube,
    scale_samples,
    sampling_metrics,
)


SUPPORTED_METHODS = (
    "uniform",
    "latin_hypercube",
    "sobol",
)


def is_power_of_two(value: int) -> bool:
    """Return whether a positive integer is a power of two."""

    if isinstance(value, (bool, np.bool_)):
        return False

    if not isinstance(value, (int, np.integer)):
        return False

    value = int(value)

    return value > 0 and (value & (value - 1)) == 0


@dataclass(frozen=True)
class SamplingRun:
    """One controlled parameter sampling configuration."""

    method: str
    sample_count: int
    dimensions: int
    seed: int
    scramble: bool = True

    def __post_init__(self) -> None:
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported sampling method: {self.method}"
            )

        for name, value, minimum in (
            ("sample_count", self.sample_count, 2),
            ("dimensions", self.dimensions, 1),
            ("seed", self.seed, 0),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(
                    f"{name} must be an integer >= {minimum}"
                )

        if not isinstance(self.scramble, bool):
            raise ValueError("scramble must be boolean")

        if (
            self.method == "sobol"
            and not is_power_of_two(self.sample_count)
        ):
            raise ValueError(
                "Sobol sampling requires a power-of-two "
                "sample count for P02"
            )

    @property
    def run_id(self) -> str:
        return (
            f"{self.method}"
            f"_n{self.sample_count}"
            f"_d{self.dimensions}"
            f"_seed{self.seed}"
            f"_scramble{int(self.scramble)}"
        )

    def snapshot(self) -> dict:
        return {
            "run_id": self.run_id,
            "method": self.method,
            "sample_count": int(self.sample_count),
            "dimensions": int(self.dimensions),
            "seed": int(self.seed),
            "scramble": self.scramble,
        }


def validate_unit_samples(
    samples: np.ndarray,
    sample_count: int,
    dimensions: int,
) -> np.ndarray:
    """Validate sampling coordinates and experimental coverage."""

    array = np.asarray(samples)

    if np.iscomplexobj(array):
        raise ValueError("Sampling coordinates must be real")

    array = np.asarray(array, dtype=np.float64)

    expected_shape = (sample_count, dimensions)

    if array.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"received {array.shape}"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError("Sampling coordinates must be finite")

    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(
            "Sampling coordinates must lie in [0, 1]"
        )

    unique_count = np.unique(array, axis=0).shape[0]

    if unique_count != sample_count:
        raise ValueError("Duplicate parameter samples detected")

    return array


def marginal_stratification_metrics(
    samples: np.ndarray,
) -> dict:
    """Measure occupancy of equal-width marginal strata."""

    array = np.asarray(samples)

    if array.ndim != 2:
        raise ValueError("Samples must be a two-dimensional array")

    sample_count, dimensions = array.shape

    if sample_count < 2 or dimensions < 1:
        raise ValueError("Insufficient samples or dimensions")

    array = validate_unit_samples(
        samples=array,
        sample_count=sample_count,
        dimensions=dimensions,
    )

    occupancy = np.zeros(
        (dimensions, sample_count),
        dtype=np.int64,
    )

    strata = np.minimum(
        np.floor(array * sample_count).astype(np.int64),
        sample_count - 1,
    )

    for dimension in range(dimensions):
        occupancy[dimension] = np.bincount(
            strata[:, dimension],
            minlength=sample_count,
        )

    empty_counts = np.sum(occupancy == 0, axis=1)
    multiple_counts = np.sum(occupancy > 1, axis=1)

    absolute_deviation = np.abs(occupancy - 1)

    dimension_errors = np.mean(
        absolute_deviation,
        axis=1,
    )

    return {
        "sample_count": int(sample_count),
        "dimensions": int(dimensions),
        "strata_per_dimension": int(sample_count),
        "expected_samples_per_stratum": 1,
        "empty_strata_per_dimension": empty_counts.tolist(),
        "multiply_occupied_strata_per_dimension": (
            multiple_counts.tolist()
        ),
        "total_empty_strata": int(np.sum(empty_counts)),
        "total_multiply_occupied_strata": int(
            np.sum(multiple_counts)
        ),
        "maximum_stratum_occupancy": int(
            np.max(occupancy)
        ),
        "stratification_error_per_dimension": (
            dimension_errors.tolist()
        ),
        "marginal_stratification_error": float(
            np.mean(absolute_deviation)
        ),
        "perfect_marginal_stratification": bool(
            np.all(occupancy == 1)
        ),
    }


def sampling_fingerprint(
    samples: np.ndarray,
) -> str:
    """Compute a canonical SHA-256 coordinate fingerprint."""

    array = np.ascontiguousarray(
        samples,
        dtype=np.dtype("<f8"),
    )

    descriptor = {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "byte_count": array.nbytes,
    }

    metadata = json.dumps(
        descriptor,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    digest = hashlib.sha256()

    digest.update(
        len(metadata).to_bytes(8, byteorder="little")
    )

    digest.update(metadata)
    digest.update(array.tobytes(order="C"))

    return digest.hexdigest()


def generate_sampling_run(
    configuration: SamplingRun,
) -> np.ndarray:
    """Generate validated coordinates using Stage 5 samplers."""

    samples = sample_unit_hypercube(
        sample_count=configuration.sample_count,
        dimensions=configuration.dimensions,
        method=configuration.method,
        seed=configuration.seed,
        scramble=configuration.scramble,
    )

    samples = validate_unit_samples(
        samples=samples,
        sample_count=configuration.sample_count,
        dimensions=configuration.dimensions,
    )

    if configuration.method == "latin_hypercube":
        stratification = marginal_stratification_metrics(
            samples
        )

        if not stratification[
            "perfect_marginal_stratification"
        ]:
            raise ValueError(
                "Latin hypercube marginal stratification failed"
            )

    return samples


def evaluate_sampling_run(
    configuration: SamplingRun,
    specifications: list[ParameterSpec] | None = None,
) -> dict:
    """Generate one sampling run and record its provenance."""

    unit_samples = generate_sampling_run(configuration)

    metrics = sampling_metrics(unit_samples)

    metrics.update(
        marginal_stratification_metrics(unit_samples)
    )

    result = {
        "configuration": configuration.snapshot(),
        "unit_samples": unit_samples,
        "unit_samples_sha256": sampling_fingerprint(
            unit_samples
        ),
        "metrics": metrics,
    }

    if specifications is not None:
        if len(specifications) != configuration.dimensions:
            raise ValueError(
                "Parameter specification count must match "
                "sampling dimensions"
            )

        physical_samples = scale_samples(
            unit_samples,
            specifications,
        )

        if not np.all(np.isfinite(physical_samples)):
            raise ValueError(
                "Nonfinite physical parameter values"
            )

        if (
            np.unique(physical_samples, axis=0).shape[0]
            != configuration.sample_count
        ):
            raise ValueError(
                "Duplicate scaled physical parameter sets"
            )

        result["physical_samples"] = physical_samples

        result["physical_samples_sha256"] = (
            sampling_fingerprint(physical_samples)
        )

        result["parameter_names"] = [
            specification.name
            for specification in specifications
        ]

    return result


def verify_sampling_reproducibility(
    configuration: SamplingRun,
) -> dict:
    """Repeat a configuration and verify exact reproducibility."""

    first = generate_sampling_run(configuration)
    second = generate_sampling_run(configuration)

    first_hash = sampling_fingerprint(first)
    second_hash = sampling_fingerprint(second)

    exact_match = bool(np.array_equal(first, second))

    return {
        "run_id": configuration.run_id,
        "first_sha256": first_hash,
        "second_sha256": second_hash,
        "exact_array_match": exact_match,
        "fingerprint_match": first_hash == second_hash,
        "passed": exact_match and first_hash == second_hash,
    }


def verify_sobol_nested_prefix(
    configuration: SamplingRun,
) -> dict:
    """Check nested Sobol sequences at consecutive dyadic budgets."""

    if configuration.method != "sobol":
        raise ValueError(
            "Nested-prefix verification requires Sobol sampling"
        )

    smaller_samples = generate_sampling_run(configuration)

    larger_configuration = SamplingRun(
        method="sobol",
        sample_count=configuration.sample_count * 2,
        dimensions=configuration.dimensions,
        seed=configuration.seed,
        scramble=configuration.scramble,
    )

    larger_samples = generate_sampling_run(
        larger_configuration
    )

    prefix = larger_samples[
        :configuration.sample_count
    ]

    smaller_hash = sampling_fingerprint(smaller_samples)
    prefix_hash = sampling_fingerprint(prefix)

    exact_match = bool(
        np.array_equal(smaller_samples, prefix)
    )

    return {
        "method": "sobol",
        "seed": int(configuration.seed),
        "dimensions": int(configuration.dimensions),
        "scramble": configuration.scramble,
        "smaller_sample_count": int(
            configuration.sample_count
        ),
        "larger_sample_count": int(
            larger_configuration.sample_count
        ),
        "smaller_sha256": smaller_hash,
        "larger_prefix_sha256": prefix_hash,
        "exact_prefix_match": exact_match,
        "fingerprint_match": smaller_hash == prefix_hash,
        "passed": (
            exact_match
            and smaller_hash == prefix_hash
        ),
    }
