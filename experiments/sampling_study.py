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


SUPPORTED_METHODS = ("uniform",)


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
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(
                    f"{name} must be an integer >= {minimum}"
                )

        if not isinstance(self.scramble, bool):
            raise ValueError("scramble must be boolean")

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

    return validate_unit_samples(
        samples=samples,
        sample_count=configuration.sample_count,
        dimensions=configuration.dimensions,
    )


def evaluate_sampling_run(
    configuration: SamplingRun,
    specifications: list[ParameterSpec] | None = None,
) -> dict:
    """Generate one sampling run and record its provenance."""

    unit_samples = generate_sampling_run(configuration)

    result = {
        "configuration": configuration.snapshot(),
        "unit_samples": unit_samples,
        "unit_samples_sha256": sampling_fingerprint(
            unit_samples
        ),
        "metrics": sampling_metrics(unit_samples),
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
