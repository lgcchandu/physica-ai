"""Controlled physical parameter sensitivity experiment for P02."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from datasets.sampling import ParameterSpec

from evaluation.frequency_convergence import (
    validate_point_count,
)

from evaluation.parameter_sensitivity import (
    PARAMETER_NAMES,
    DEFAULT_STEP_SIZES,
    DEFAULT_REFERENCE_STEP,
    DEFAULT_FREQUENCY_POINTS,
    evaluate_parameter_sensitivity,
    validate_step_size,
    validate_step_sizes,
    validate_physical_parameters,
)

from experiments.frequency_convergence_study import (
    FrequencyConvergenceProtocol,
    create_pilot_frequency_protocol,
    create_full_frequency_protocol,
    generate_frequency_designs,
)


@dataclass(frozen=True)
class ParameterSensitivityProtocol:
    """Matched-design logarithmic sensitivity protocol."""

    design_protocol: FrequencyConvergenceProtocol = field(
        default_factory=FrequencyConvergenceProtocol
    )

    parameters: tuple[str, ...] = PARAMETER_NAMES

    step_sizes: tuple[float, ...] = (
        DEFAULT_STEP_SIZES
    )

    reference_step_size: float = (
        DEFAULT_REFERENCE_STEP
    )

    frequency_points: int = (
        DEFAULT_FREQUENCY_POINTS
    )

    def __post_init__(self) -> None:

        if not isinstance(
            self.design_protocol,
            FrequencyConvergenceProtocol,
        ):
            raise TypeError(
                "Expected FrequencyConvergenceProtocol"
            )

        parameters = tuple(self.parameters)

        if not parameters:
            raise ValueError(
                "Sensitivity parameters cannot be empty"
            )

        if len(set(parameters)) != len(parameters):
            raise ValueError(
                "Duplicate sensitivity parameters"
            )

        if any(
            name not in PARAMETER_NAMES
            for name in parameters
        ):
            raise ValueError(
                "Unsupported sensitivity parameter"
            )

        reference_step = validate_step_size(
            self.reference_step_size
        )

        steps = validate_step_sizes(
            tuple(self.step_sizes),
            reference_step,
        )

        frequency_points = validate_point_count(
            "frequency_points",
            self.frequency_points,
        )

        object.__setattr__(
            self,
            "parameters",
            parameters,
        )

        object.__setattr__(
            self,
            "step_sizes",
            steps,
        )

        object.__setattr__(
            self,
            "reference_step_size",
            reference_step,
        )

        object.__setattr__(
            self,
            "frequency_points",
            frequency_points,
        )

    @property
    def design_count(self) -> int:

        return self.design_protocol.design_count

    @property
    def sensitivity_case_count(self) -> int:

        return (
            self.design_count
            * len(self.design_protocol.topologies)
            * len(self.parameters)
        )

    @property
    def comparison_count(self) -> int:

        return (
            self.sensitivity_case_count
            * len(self.step_sizes)
        )

    @property
    def derivative_evaluation_count(self) -> int:

        return (
            self.sensitivity_case_count
            * (len(self.step_sizes) + 1)
        )

    @property
    def solver_response_count(self) -> int:

        return (
            self.derivative_evaluation_count * 2
        )

    @property
    def solver_frequency_evaluations(self) -> int:

        return (
            self.solver_response_count
            * self.frequency_points
        )

    def snapshot(self) -> dict:

        return {
            "experiment_id": "P02",
            "study": "parameter_sensitivity",
            "design_protocol": (
                self.design_protocol.snapshot()
            ),
            "parameters": list(self.parameters),
            "step_sizes": list(self.step_sizes),
            "reference_step_size": (
                self.reference_step_size
            ),
            "frequency_points": (
                self.frequency_points
            ),
            "design_count": self.design_count,
            "sensitivity_case_count": (
                self.sensitivity_case_count
            ),
            "comparison_count": (
                self.comparison_count
            ),
            "derivative_evaluation_count": (
                self.derivative_evaluation_count
            ),
            "solver_response_count": (
                self.solver_response_count
            ),
            "solver_frequency_evaluations": (
                self.solver_frequency_evaluations
            ),
            "derivative_method": (
                "central_log_parameter_difference"
            ),
            "reference_type": (
                "small_step_numerical_derivative"
            ),
            "matched_frequency_study_designs": True,
        }


def iter_parameter_sensitivity_results(
    protocol: ParameterSensitivityProtocol,
    specifications: list[ParameterSpec],
) -> Iterator[dict]:
    """Execute matched-design sensitivity comparisons."""

    design_protocol = protocol.design_protocol

    designs = generate_frequency_designs(
        design_protocol,
        specifications,
    )

    repeated_designs = generate_frequency_designs(
        design_protocol,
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
                "Sensitivity design reproducibility failed"
            )

    for design in designs["records"]:

        parameters = validate_physical_parameters(
            design["parameters"]
        )

        for topology in design_protocol.topologies:

            for parameter_name in protocol.parameters:

                result = evaluate_parameter_sensitivity(
                    parameters=parameters,
                    parameter_name=parameter_name,
                    topology=topology,
                    step_sizes=protocol.step_sizes,
                    reference_step_size=(
                        protocol.reference_step_size
                    ),
                    frequency_points=(
                        protocol.frequency_points
                    ),
                    minimum_hz=(
                        design_protocol.minimum_hz
                    ),
                    maximum_hz=(
                        design_protocol.maximum_hz
                    ),
                    reference_impedance_ohm=(
                        design_protocol
                        .reference_impedance_ohm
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

                result[
                    "design_reproducibility_passed"
                ] = True

                for record in result["records"]:

                    record["design_id"] = (
                        design["design_id"]
                    )

                    record["seed"] = design["seed"]

                    record[
                        "effective_sampling_seed"
                    ] = design[
                        "effective_sampling_seed"
                    ]

                    record["parameters"] = dict(
                        parameters
                    )

                yield result


def validate_sensitivity_study_records(
    protocol: ParameterSensitivityProtocol,
    records: list[dict],
) -> dict:
    """Validate complete matched sensitivity comparisons."""

    design_protocol = protocol.design_protocol

    expected = {
        (
            seed,
            f"seed{seed}_design{index:03d}",
            topology,
            parameter_name,
            step_size,
        )
        for seed in design_protocol.seeds
        for index in range(
            design_protocol.design_count_per_seed
        )
        for topology in design_protocol.topologies
        for parameter_name in protocol.parameters
        for step_size in protocol.step_sizes
    }

    observed = {
        (
            record["seed"],
            record["design_id"],
            record["topology"],
            record["parameter_name"],
            record["step_size"],
        )
        for record in records
    }

    if len(records) != protocol.comparison_count:
        raise ValueError(
            "Incorrect sensitivity comparison count"
        )

    if len(observed) != len(records):
        raise ValueError(
            "Duplicate sensitivity comparisons"
        )

    if observed != expected:
        raise ValueError(
            "Incomplete matched sensitivity experiment"
        )

    matched_parameters = {}

    undefined_relative_error_count = 0

    for record in records:

        design_key = (
            record["seed"],
            record["design_id"],
        )

        parameters = validate_physical_parameters(
            record["parameters"]
        )

        parameter_values = tuple(
            parameters[name]
            for name in PARAMETER_NAMES
        )

        if design_key in matched_parameters:

            if (
                matched_parameters[design_key]
                != parameter_values
            ):
                raise ValueError(
                    "Inconsistent matched physical designs"
                )

        else:
            matched_parameters[design_key] = (
                parameter_values
            )

        if (
            record["frequency_points"]
            != protocol.frequency_points
        ):
            raise ValueError(
                "Inconsistent sensitivity frequency grid"
            )

        if (
            record["reference_step_size"]
            != protocol.reference_step_size
        ):
            raise ValueError(
                "Inconsistent reference derivative step"
            )

        if (
            record["effective_sampling_seed"]
            != record["seed"]
            + design_protocol.diagnostic_seed_offset
        ):
            raise ValueError(
                "Incorrect diagnostic sampling seed"
            )

        metrics = record["metrics"]

        for name in (
            "maximum_absolute_sensitivity",
            "mean_absolute_sensitivity",
            "root_mean_squared_sensitivity",
            "derivative_maximum_absolute_error",
            "derivative_mean_absolute_error",
            "derivative_root_mean_squared_error",
            "reference_derivative_l2_norm",
        ):

            value = metrics[name]

            if (
                not np.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(
                    f"Invalid sensitivity metric: {name}"
                )

        relative_error = metrics[
            "derivative_relative_l2_error"
        ]

        reference_norm = metrics[
            "reference_derivative_l2_norm"
        ]

        if relative_error is None:

            if reference_norm != 0.0:
                raise ValueError(
                    "Unexpected undefined relative error"
                )

            undefined_relative_error_count += 1

        elif (
            reference_norm == 0.0
            or not np.isfinite(relative_error)
            or relative_error < 0.0
        ):
            raise ValueError(
                "Invalid derivative relative L2 error"
            )

        perturbations = record["perturbations"]

        target = record["parameter_name"]

        positive = validate_physical_parameters(
            perturbations["positive_parameters"]
        )

        negative = validate_physical_parameters(
            perturbations["negative_parameters"]
        )

        for name in PARAMETER_NAMES:

            if name == target:

                if not (
                    negative[name]
                    < parameters[name]
                    < positive[name]
                ):
                    raise ValueError(
                        "Invalid target parameter perturbation"
                    )

                expected_positive = (
                    parameters[name]
                    * np.exp(record["step_size"])
                )

                expected_negative = (
                    parameters[name]
                    * np.exp(-record["step_size"])
                )

                if not (
                    np.isclose(
                        positive[name],
                        expected_positive,
                        rtol=1e-12,
                        atol=0.0,
                    )
                    and np.isclose(
                        negative[name],
                        expected_negative,
                        rtol=1e-12,
                        atol=0.0,
                    )
                ):
                    raise ValueError(
                        "Incorrect logarithmic perturbation"
                    )

            elif (
                positive[name] != parameters[name]
                or negative[name] != parameters[name]
            ):
                raise ValueError(
                    "Nontarget parameter was modified"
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
        "undefined_relative_error_count": (
            undefined_relative_error_count
        ),
        "missing_comparison_count": 0,
        "duplicate_comparison_count": 0,
        "matched_designs": True,
        "single_parameter_perturbations": True,
        "passed": True,
    }


def create_pilot_sensitivity_protocol(
) -> ParameterSensitivityProtocol:
    """Small sensitivity experiment for integration testing."""

    return ParameterSensitivityProtocol(
        design_protocol=(
            create_pilot_frequency_protocol()
        ),
        parameters=PARAMETER_NAMES,
        step_sizes=DEFAULT_STEP_SIZES,
        reference_step_size=(
            DEFAULT_REFERENCE_STEP
        ),
        frequency_points=51,
    )


def create_full_sensitivity_protocol(
) -> ParameterSensitivityProtocol:
    """Complete P02 sensitivity experiment."""

    return ParameterSensitivityProtocol(
        design_protocol=(
            create_full_frequency_protocol()
        ),
        parameters=PARAMETER_NAMES,
        step_sizes=DEFAULT_STEP_SIZES,
        reference_step_size=(
            DEFAULT_REFERENCE_STEP
        ),
        frequency_points=(
            DEFAULT_FREQUENCY_POINTS
        ),
    )
