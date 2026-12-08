"""Controlled frequency convergence experiment for PhysicaAI P02."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from datasets.sampling import (
    ParameterSpec,
    sample_unit_hypercube,
    scale_samples,
)

from evaluation.frequency_convergence import (
    DEFAULT_FREQUENCY_BUDGETS,
    DEFAULT_REFERENCE_POINTS,
    SUPPORTED_TOPOLOGIES,
    evaluate_frequency_convergence,
    validate_frequency_budgets,
    validate_point_count,
)

from experiments.sampling_study import (
    is_power_of_two,
    sampling_fingerprint,
)

from experiments.sampling_protocol import (
    validate_integer_sequence,
    validate_parameter_specifications,
)


DEFAULT_SEEDS = (
    42,
    43,
    44,
    45,
    46,
)

# Separate diagnostic sampling from the frozen RF benchmark.
DIAGNOSTIC_SEED_OFFSET = 10000

PARAMETER_NAMES = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)


@dataclass(frozen=True)
class FrequencyConvergenceProtocol:
    """Matched-design frequency convergence configuration."""

    seeds: tuple[int, ...] = DEFAULT_SEEDS

    design_count_per_seed: int = 16

    topologies: tuple[str, ...] = (
        SUPPORTED_TOPOLOGIES
    )

    frequency_budgets: tuple[int, ...] = (
        DEFAULT_FREQUENCY_BUDGETS
    )

    reference_points: int = (
        DEFAULT_REFERENCE_POINTS
    )

    minimum_hz: float = 1e6

    maximum_hz: float = 1e9

    reference_impedance_ohm: float = 50.0

    diagnostic_seed_offset: int = (
        DIAGNOSTIC_SEED_OFFSET
    )

    def __post_init__(self) -> None:

        seeds = validate_integer_sequence(
            "seeds",
            tuple(self.seeds),
            minimum=0,
        )

        design_count = validate_point_count(
            "design_count_per_seed",
            self.design_count_per_seed,
        )

        if not is_power_of_two(design_count):
            raise ValueError(
                "Sobol design count must be a power of two"
            )

        topologies = tuple(self.topologies)

        if not topologies:
            raise ValueError(
                "Topologies cannot be empty"
            )

        if len(set(topologies)) != len(topologies):
            raise ValueError(
                "Duplicate circuit topologies"
            )

        if any(
            topology not in SUPPORTED_TOPOLOGIES
            for topology in topologies
        ):
            raise ValueError(
                "Unsupported circuit topology"
            )

        reference_points = validate_point_count(
            "reference_points",
            self.reference_points,
        )

        budgets = validate_frequency_budgets(
            tuple(self.frequency_budgets),
            reference_points,
        )

        minimum_hz = float(self.minimum_hz)
        maximum_hz = float(self.maximum_hz)

        if (
            not np.isfinite(minimum_hz)
            or not np.isfinite(maximum_hz)
            or minimum_hz <= 0.0
            or maximum_hz <= minimum_hz
        ):
            raise ValueError(
                "Invalid frequency interval"
            )

        impedance = float(
            self.reference_impedance_ohm
        )

        if (
            not np.isfinite(impedance)
            or impedance <= 0.0
        ):
            raise ValueError(
                "Invalid reference impedance"
            )

        offset = validate_integer_sequence(
            "diagnostic_seed_offset",
            (self.diagnostic_seed_offset,),
            minimum=1,
        )[0]

        effective_seeds = {
            seed + offset
            for seed in seeds
        }

        if effective_seeds.intersection(seeds):
            raise ValueError(
                "Diagnostic and nominal seed schedules overlap"
            )

        object.__setattr__(
            self,
            "seeds",
            tuple(sorted(seeds)),
        )

        object.__setattr__(
            self,
            "design_count_per_seed",
            design_count,
        )

        object.__setattr__(
            self,
            "topologies",
            topologies,
        )

        object.__setattr__(
            self,
            "frequency_budgets",
            budgets,
        )

        object.__setattr__(
            self,
            "reference_points",
            reference_points,
        )

        object.__setattr__(
            self,
            "minimum_hz",
            minimum_hz,
        )

        object.__setattr__(
            self,
            "maximum_hz",
            maximum_hz,
        )

        object.__setattr__(
            self,
            "reference_impedance_ohm",
            impedance,
        )

        object.__setattr__(
            self,
            "diagnostic_seed_offset",
            offset,
        )

    @property
    def design_count(self) -> int:
        return (
            len(self.seeds)
            * self.design_count_per_seed
        )

    @property
    def reference_response_count(self) -> int:
        return (
            self.design_count
            * len(self.topologies)
        )

    @property
    def comparison_count(self) -> int:
        return (
            self.reference_response_count
            * len(self.frequency_budgets)
        )

    def snapshot(self) -> dict:

        return {
            "experiment_id": "P02",
            "study": "frequency_convergence",
            "seeds": list(self.seeds),
            "effective_sampling_seeds": [
                seed + self.diagnostic_seed_offset
                for seed in self.seeds
            ],
            "diagnostic_seed_offset": (
                self.diagnostic_seed_offset
            ),
            "design_sampling_method": "sobol",
            "design_count_per_seed": (
                self.design_count_per_seed
            ),
            "design_count": self.design_count,
            "topologies": list(self.topologies),
            "frequency_budgets": list(
                self.frequency_budgets
            ),
            "reference_points": self.reference_points,
            "minimum_hz": self.minimum_hz,
            "maximum_hz": self.maximum_hz,
            "reference_impedance_ohm": (
                self.reference_impedance_ohm
            ),
            "reference_response_count": (
                self.reference_response_count
            ),
            "comparison_count": (
                self.comparison_count
            ),
            "frequency_spacing": "logarithmic",
            "interpolation_coordinate": (
                "log_frequency"
            ),
            "interpolation_method": "linear",
            "interpolation_representation": (
                "real_imag"
            ),
        }


def generate_frequency_designs(
    protocol: FrequencyConvergenceProtocol,
    specifications: list[ParameterSpec],
) -> dict:
    """Generate matched diagnostic RLC designs."""

    specifications = list(specifications)

    validate_parameter_specifications(
        specifications,
        dimensions=3,
    )

    names = tuple(
        specification.name
        for specification in specifications
    )

    if names != PARAMETER_NAMES:
        raise ValueError(
            "Expected RLC parameter order: "
            "resistance_ohm, inductance_h, capacitance_f"
        )

    records = []

    unit_blocks = []

    physical_blocks = []

    for seed in protocol.seeds:

        effective_seed = (
            seed
            + protocol.diagnostic_seed_offset
        )

        unit_samples = sample_unit_hypercube(
            sample_count=(
                protocol.design_count_per_seed
            ),
            dimensions=3,
            method="sobol",
            seed=effective_seed,
            scramble=True,
        )

        physical_samples = scale_samples(
            unit_samples,
            specifications,
        )

        if not np.all(
            np.isfinite(physical_samples)
        ):
            raise ValueError(
                "Nonfinite physical design values"
            )

        if np.any(physical_samples <= 0.0):
            raise ValueError(
                "RLC parameters must be positive"
            )

        unit_blocks.append(
            unit_samples
        )

        physical_blocks.append(
            physical_samples
        )

        for index, row in enumerate(
            physical_samples
        ):

            parameters = {
                name: float(value)
                for name, value
                in zip(names, row)
            }

            records.append(
                {
                    "design_id": (
                        f"seed{seed}_design{index:03d}"
                    ),
                    "seed": seed,
                    "effective_sampling_seed": (
                        effective_seed
                    ),
                    "design_index": index,
                    "parameters": parameters,
                }
            )

    unit_samples = np.concatenate(
        unit_blocks,
        axis=0,
    )

    physical_samples = np.concatenate(
        physical_blocks,
        axis=0,
    )

    if (
        physical_samples.shape
        != (protocol.design_count, 3)
    ):
        raise RuntimeError(
            "Unexpected diagnostic design shape"
        )

    if (
        np.unique(
            physical_samples,
            axis=0,
        ).shape[0]
        != protocol.design_count
    ):
        raise RuntimeError(
            "Duplicate diagnostic physical designs"
        )

    return {
        "design_count": protocol.design_count,
        "parameter_names": list(names),
        "records": records,
        "unit_samples": unit_samples,
        "physical_samples": physical_samples,
        "unit_samples_sha256": (
            sampling_fingerprint(unit_samples)
        ),
        "physical_samples_sha256": (
            sampling_fingerprint(physical_samples)
        ),
    }


def iter_frequency_convergence_results(
    protocol: FrequencyConvergenceProtocol,
    specifications: list[ParameterSpec],
) -> Iterator[dict]:
    """Execute convergence studies with matched physical designs."""

    designs = generate_frequency_designs(
        protocol,
        specifications,
    )

    repeated_designs = generate_frequency_designs(
        protocol,
        specifications,
    )

    for key in (
        "unit_samples",
        "physical_samples",
    ):
        if not np.array_equal(
            designs[key],
            repeated_designs[key],
        ):
            raise RuntimeError(
                "Diagnostic design reproducibility failed"
            )

    for design in designs["records"]:

        for topology in protocol.topologies:

            result = evaluate_frequency_convergence(
                parameters=design["parameters"],
                topology=topology,
                frequency_budgets=(
                    protocol.frequency_budgets
                ),
                reference_points=(
                    protocol.reference_points
                ),
                minimum_hz=protocol.minimum_hz,
                maximum_hz=protocol.maximum_hz,
                reference_impedance_ohm=(
                    protocol.reference_impedance_ohm
                ),
            )

            result["design_id"] = (
                design["design_id"]
            )

            result["seed"] = design["seed"]

            result["effective_sampling_seed"] = (
                design["effective_sampling_seed"]
            )

            result["physical_designs_sha256"] = (
                designs["physical_samples_sha256"]
            )

            result["design_reproducibility_passed"] = (
                True
            )

            for record in result["records"]:

                record["design_id"] = (
                    design["design_id"]
                )

                record["seed"] = design["seed"]

                record["effective_sampling_seed"] = (
                    design["effective_sampling_seed"]
                )

                record["parameters"] = dict(
                    design["parameters"]
                )

            yield result


def validate_frequency_study_records(
    protocol: FrequencyConvergenceProtocol,
    records: list[dict],
) -> dict:
    """Verify complete matched-design comparison coverage."""

    expected = {
        (
            seed,
            f"seed{seed}_design{index:03d}",
            topology,
            budget,
        )
        for seed in protocol.seeds
        for index in range(
            protocol.design_count_per_seed
        )
        for topology in protocol.topologies
        for budget in protocol.frequency_budgets
    }

    observed = {
        (
            record["seed"],
            record["design_id"],
            record["topology"],
            record["frequency_points"],
        )
        for record in records
    }

    if len(records) != protocol.comparison_count:
        raise ValueError(
            "Incorrect convergence comparison count"
        )

    if len(observed) != len(records):
        raise ValueError(
            "Duplicate convergence comparison records"
        )

    if observed != expected:
        raise ValueError(
            "Incomplete matched-design comparisons"
        )

    matched_parameters = {}

    for record in records:

        design_key = (
            record["seed"],
            record["design_id"],
        )

        parameters = tuple(
            record["parameters"][name]
            for name in PARAMETER_NAMES
        )

        if design_key in matched_parameters:
            if (
                matched_parameters[design_key]
                != parameters
            ):
                raise ValueError(
                    "Physical parameters differ "
                    "within a matched design"
                )
        else:
            matched_parameters[design_key] = (
                parameters
            )

        if (
            record["reference_frequency_points"]
            != protocol.reference_points
        ):
            raise ValueError(
                "Inconsistent reference frequency resolution"
            )

        if (
            record["effective_sampling_seed"]
            != record["seed"]
            + protocol.diagnostic_seed_offset
        ):
            raise ValueError(
                "Incorrect diagnostic sampling seed"
            )

        for name in (
            "maximum_absolute_error",
            "mean_absolute_error",
            "root_mean_squared_error",
            "relative_l2_error",
        ):

            value = record["metrics"][name]

            if (
                value is None
                or not np.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(
                    f"Invalid convergence metric: {name}"
                )

    return {
        "comparison_count": len(records),
        "expected_comparison_count": (
            protocol.comparison_count
        ),
        "unique_comparison_count": len(observed),
        "matched_design_count": len(
            matched_parameters
        ),
        "missing_comparison_count": 0,
        "duplicate_comparison_count": 0,
        "matched_designs": True,
        "passed": True,
    }


def create_pilot_frequency_protocol(
) -> FrequencyConvergenceProtocol:
    """Small convergence experiment for integration testing."""

    return FrequencyConvergenceProtocol(
        seeds=(42, 43),
        design_count_per_seed=2,
        frequency_budgets=(51, 101, 201),
        reference_points=801,
    )


def create_full_frequency_protocol(
) -> FrequencyConvergenceProtocol:
    """Complete P02 frequency convergence experiment."""

    return FrequencyConvergenceProtocol()
