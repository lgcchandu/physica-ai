"""Reproducible physical parameter sampling."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc


SUPPORTED_METHODS = (
    "uniform",
    "latin_hypercube",
    "sobol",
)


@dataclass(frozen=True)
class ParameterSpec:
    """Physical parameter definition."""

    name: str
    minimum: float
    maximum: float
    scale: str = "linear"
    unit: str = "dimensionless"

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Parameter name cannot be empty.")

        for value in (self.minimum, self.maximum):

            if isinstance(value, (bool, np.bool_)):
                raise TypeError("Bounds cannot be Boolean.")

            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError("Bounds must be real numbers.")

            if not np.isfinite(value):
                raise ValueError("Bounds must be finite.")

        if self.maximum <= self.minimum:
            raise ValueError("Maximum must exceed minimum.")

        if self.scale not in ("linear", "log"):
            raise ValueError("Unsupported parameter scale.")

        if self.scale == "log" and self.minimum <= 0:
            raise ValueError(
                "Logarithmic bounds must be positive."
            )

        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Parameter unit cannot be empty.")

    def snapshot(self):

        return {
            "name": self.name,
            "minimum": float(self.minimum),
            "maximum": float(self.maximum),
            "scale": self.scale,
            "unit": self.unit,
        }


def validate_integer(name, value, minimum=0):

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} cannot be Boolean.")

    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )

    return int(value)


def sample_unit_hypercube(
    sample_count,
    dimensions,
    method="sobol",
    seed=42,
    scramble=True,
):
    """Generate samples in the unit hypercube."""

    sample_count = validate_integer(
        "Sample count",
        sample_count,
        minimum=1,
    )

    dimensions = validate_integer(
        "Dimensions",
        dimensions,
        minimum=1,
    )

    seed = validate_integer("Seed", seed)

    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported sampling method: {method}"
        )

    if not isinstance(scramble, (bool, np.bool_)):
        raise TypeError("Scramble must be Boolean.")

    if method == "uniform":

        rng = np.random.default_rng(seed)

        samples = rng.random(
            (sample_count, dimensions)
        )

    elif method == "latin_hypercube":

        sampler = qmc.LatinHypercube(
            d=dimensions,
            scramble=scramble,
            seed=seed,
        )

        samples = sampler.random(
            n=sample_count
        )

    else:

        if sample_count & (sample_count - 1):
            raise ValueError(
                "Sobol sample count must be a power of two."
            )

        exponent = sample_count.bit_length() - 1

        sampler = qmc.Sobol(
            d=dimensions,
            scramble=scramble,
            seed=seed,
        )

        samples = sampler.random_base2(
            m=exponent
        )

    if samples.shape != (
        sample_count,
        dimensions,
    ):
        raise RuntimeError(
            "Unexpected sampling output shape."
        )

    if not np.all(np.isfinite(samples)):
        raise RuntimeError(
            "Sampling produced invalid values."
        )

    if np.any(samples < 0) or np.any(samples > 1):
        raise RuntimeError(
            "Samples exceed unit hypercube bounds."
        )

    return samples.astype(
        np.float64,
        copy=False,
    )


def scale_samples(unit_samples, specifications):
    """Transform unit samples into physical parameters."""

    specifications = tuple(specifications)

    if not specifications:
        raise ValueError(
            "Parameter specifications cannot be empty."
        )

    if not all(
        isinstance(spec, ParameterSpec)
        for spec in specifications
    ):
        raise TypeError(
            "Expected ParameterSpec objects."
        )

    names = [
        spec.name
        for spec in specifications
    ]

    if len(set(names)) != len(names):
        raise ValueError(
            "Parameter names must be unique."
        )

    samples = np.asarray(
        unit_samples,
        dtype=np.float64,
    )

    if (
        samples.ndim != 2
        or samples.shape[0] == 0
        or samples.shape[1] != len(specifications)
    ):
        raise ValueError(
            "Sample dimensions do not match specifications."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError(
            "Samples must contain finite values."
        )

    if np.any(samples < 0) or np.any(samples > 1):
        raise ValueError(
            "Unit samples must lie between zero and one."
        )

    physical = np.empty_like(samples)

    for index, spec in enumerate(specifications):

        column = samples[:, index]

        if spec.scale == "linear":

            physical[:, index] = (
                spec.minimum
                + column
                * (spec.maximum - spec.minimum)
            )

        else:

            lower = np.log(spec.minimum)
            upper = np.log(spec.maximum)

            physical[:, index] = np.exp(
                lower + column * (upper - lower)
            )

        physical[:, index] = np.clip(
            physical[:, index],
            spec.minimum,
            spec.maximum,
        )

    if not np.all(np.isfinite(physical)):
        raise ValueError(
            "Physical scaling produced invalid values."
        )

    return physical


def sample_parameters(
    specifications,
    sample_count,
    method="sobol",
    seed=42,
    scramble=True,
):
    """Generate reproducible physical parameter samples."""

    specifications = tuple(specifications)

    unit_samples = sample_unit_hypercube(
        sample_count=sample_count,
        dimensions=len(specifications),
        method=method,
        seed=seed,
        scramble=scramble,
    )

    return scale_samples(
        unit_samples,
        specifications,
    )


def sampling_metrics(unit_samples):
    """Calculate coverage metrics in normalized space."""

    samples = np.asarray(
        unit_samples,
        dtype=np.float64,
    )

    if (
        samples.ndim != 2
        or samples.shape[0] == 0
        or samples.shape[1] == 0
    ):
        raise ValueError(
            "Expected a nonempty sample matrix."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError(
            "Samples must be finite."
        )

    if np.any(samples < 0) or np.any(samples > 1):
        raise ValueError(
            "Samples must lie inside the unit hypercube."
        )

    unique_count = np.unique(
        samples,
        axis=0,
    ).shape[0]

    return {
        "sample_count": int(samples.shape[0]),
        "dimensions": int(samples.shape[1]),
        "unique_sample_count": int(unique_count),
        "duplicate_count": int(
            samples.shape[0] - unique_count
        ),
        "centered_discrepancy": float(
            qmc.discrepancy(
                samples,
                method="CD",
            )
        ),
        "minimum_per_dimension": (
            samples.min(axis=0).tolist()
        ),
        "maximum_per_dimension": (
            samples.max(axis=0).tolist()
        ),
        "mean_per_dimension": (
            samples.mean(axis=0).tolist()
        ),
        "standard_deviation_per_dimension": (
            samples.std(axis=0).tolist()
        ),
    }
