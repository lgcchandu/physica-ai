"""Complex RF physical parameter sensitivity metrics for PhysicaAI."""

from __future__ import annotations

import numpy as np

from evaluation.frequency_convergence import (
    create_frequency_grid,
    simulate_rf_response,
    validate_frequency_grid,
    validate_complex_response,
    complex_error_metrics,
    per_channel_error_metrics,
)


PARAMETER_NAMES = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)

DEFAULT_STEP_SIZES = (
    1e-2,
    1e-3,
    1e-4,
)

DEFAULT_REFERENCE_STEP = 1e-5

DEFAULT_FREQUENCY_POINTS = 201


def validate_physical_parameters(
    parameters: dict,
) -> dict:
    """Validate positive and finite RLC parameters."""

    if set(parameters) != set(PARAMETER_NAMES):
        raise ValueError(
            "Exactly three RLC parameters are required"
        )

    normalized = {}

    for name in PARAMETER_NAMES:

        value = parameters[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            )
        ):
            raise ValueError(
                f"Invalid physical parameter: {name}"
            )

        value = float(value)

        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"{name} must be finite and positive"
            )

        normalized[name] = value

    return normalized


def validate_step_size(
    step_size: float,
) -> float:
    """Validate a positive logarithmic perturbation step."""

    if (
        isinstance(step_size, (bool, np.bool_))
        or not isinstance(
            step_size,
            (int, float, np.integer, np.floating),
        )
    ):
        raise ValueError(
            "Step size must be a real number"
        )

    step_size = float(step_size)

    if (
        not np.isfinite(step_size)
        or step_size <= 0.0
        or step_size > 1.0
    ):
        raise ValueError(
            "Step size must be finite and in (0, 1]"
        )

    return step_size


def validate_step_sizes(
    step_sizes: tuple[float, ...],
    reference_step_size: float,
) -> tuple[float, ...]:
    """Validate candidate steps relative to the reference."""

    reference_step_size = validate_step_size(
        reference_step_size
    )

    steps = tuple(
        validate_step_size(step)
        for step in step_sizes
    )

    if not steps:
        raise ValueError(
            "Candidate step sizes cannot be empty"
        )

    if len(set(steps)) != len(steps):
        raise ValueError(
            "Duplicate candidate step sizes"
        )

    if any(
        step <= reference_step_size
        for step in steps
    ):
        raise ValueError(
            "Candidate steps must exceed "
            "the reference step size"
        )

    return tuple(
        sorted(steps, reverse=True)
    )


def create_parameter_perturbations(
    parameters: dict,
    parameter_name: str,
    step_size: float,
) -> dict:
    """Create matched positive and negative perturbations."""

    parameters = validate_physical_parameters(
        parameters
    )

    if parameter_name not in PARAMETER_NAMES:
        raise ValueError(
            f"Unsupported parameter: {parameter_name}"
        )

    step_size = validate_step_size(
        step_size
    )

    nominal = parameters[parameter_name]

    positive_value = float(
        nominal * np.exp(step_size)
    )

    negative_value = float(
        nominal * np.exp(-step_size)
    )

    if (
        not np.isfinite(positive_value)
        or not np.isfinite(negative_value)
        or negative_value <= 0.0
    ):
        raise ValueError(
            "Invalid perturbed parameter values"
        )

    if not (
        negative_value < nominal < positive_value
    ):
        raise ValueError(
            "Perturbation is below numerical resolution"
        )

    positive = dict(parameters)
    negative = dict(parameters)

    positive[parameter_name] = positive_value
    negative[parameter_name] = negative_value

    return {
        "parameter_name": parameter_name,
        "step_size": step_size,
        "nominal_value": nominal,
        "positive_value": positive_value,
        "negative_value": negative_value,
        "positive_parameters": positive,
        "negative_parameters": negative,
        "positive_fractional_change": float(
            positive_value / nominal - 1.0
        ),
        "negative_fractional_change": float(
            negative_value / nominal - 1.0
        ),
    }


def central_log_parameter_derivative(
    parameters: dict,
    parameter_name: str,
    topology: str,
    frequency_hz: np.ndarray,
    step_size: float,
    reference_impedance_ohm: float = 50.0,
) -> dict:
    """Approximate dS/d(log p) using central differences."""

    frequency_hz = validate_frequency_grid(
        frequency_hz
    )

    perturbations = create_parameter_perturbations(
        parameters=parameters,
        parameter_name=parameter_name,
        step_size=step_size,
    )

    positive_response = simulate_rf_response(
        parameters=perturbations[
            "positive_parameters"
        ],
        topology=topology,
        frequency_hz=frequency_hz,
        reference_impedance_ohm=(
            reference_impedance_ohm
        ),
    )

    negative_response = simulate_rf_response(
        parameters=perturbations[
            "negative_parameters"
        ],
        topology=topology,
        frequency_hz=frequency_hz,
        reference_impedance_ohm=(
            reference_impedance_ohm
        ),
    )

    derivative = (
        positive_response - negative_response
    ) / (
        2.0 * perturbations["step_size"]
    )

    derivative = validate_complex_response(
        derivative,
        frequency_hz.size,
    )

    return {
        "parameter_name": parameter_name,
        "topology": topology,
        "step_size": perturbations["step_size"],
        "derivative_method": (
            "central_log_parameter_difference"
        ),
        "perturbations": perturbations,
        "frequency_hz": frequency_hz,
        "positive_response": positive_response,
        "negative_response": negative_response,
        "derivative": derivative,
    }


def sensitivity_metrics(
    derivative: np.ndarray,
) -> dict:
    """Summarize complex logarithmic parameter sensitivity."""

    derivative = np.asarray(derivative)

    if (
        derivative.size == 0
        or not np.iscomplexobj(derivative)
    ):
        raise ValueError(
            "Nonempty complex derivative required"
        )

    derivative = np.asarray(
        derivative,
        dtype=np.complex128,
    )

    if not np.all(np.isfinite(derivative)):
        raise ValueError(
            "Nonfinite sensitivity values"
        )

    magnitude = np.abs(derivative)

    result = {
        "element_count": int(derivative.size),
        "maximum_absolute_sensitivity": float(
            np.max(magnitude)
        ),
        "mean_absolute_sensitivity": float(
            np.mean(magnitude)
        ),
        "root_mean_squared_sensitivity": float(
            np.sqrt(
                np.mean(magnitude ** 2)
            )
        ),
        "median_absolute_sensitivity": float(
            np.median(magnitude)
        ),
        "p95_absolute_sensitivity": float(
            np.percentile(magnitude, 95)
        ),
        "sensitivity_l2_norm": float(
            np.linalg.norm(
                derivative.ravel()
            )
        ),
    }

    if not all(
        np.isfinite(value)
        for value in result.values()
    ):
        raise ValueError(
            "Nonfinite sensitivity metrics"
        )

    return result


def channel_sensitivity_metrics(
    derivative: np.ndarray,
    frequency_hz: np.ndarray,
) -> dict:
    """Report sensitivity separately for each S-parameter."""

    frequency_hz = validate_frequency_grid(
        frequency_hz
    )

    derivative = validate_complex_response(
        derivative,
        frequency_hz.size,
    )

    channel_indices = {
        "S11": (0, 0),
        "S12": (0, 1),
        "S21": (1, 0),
        "S22": (1, 1),
    }

    records = {}

    for channel, (row, column) in (
        channel_indices.items()
    ):

        values = derivative[:, row, column]

        metrics = sensitivity_metrics(
            values
        )

        peak_index = int(
            np.argmax(np.abs(values))
        )

        metrics["peak_frequency_hz"] = float(
            frequency_hz[peak_index]
        )

        metrics["peak_frequency_index"] = (
            peak_index
        )

        records[channel] = metrics

    return records


def derivative_error_metrics(
    derivative: np.ndarray,
    reference_derivative: np.ndarray,
) -> dict:
    """Compare finite-difference derivative estimates."""

    errors = complex_error_metrics(
        derivative,
        reference_derivative,
    )

    return {
        "element_count": errors["element_count"],
        "derivative_maximum_absolute_error": (
            errors["maximum_absolute_error"]
        ),
        "derivative_mean_absolute_error": (
            errors["mean_absolute_error"]
        ),
        "derivative_root_mean_squared_error": (
            errors["root_mean_squared_error"]
        ),
        "derivative_relative_l2_error": (
            errors["relative_l2_error"]
        ),
        "reference_derivative_l2_norm": (
            errors["reference_l2_norm"]
        ),
        "derivative_error_l2_norm": (
            errors["error_l2_norm"]
        ),
    }


def evaluate_parameter_sensitivity(
    parameters: dict,
    parameter_name: str,
    topology: str,
    step_sizes: tuple[float, ...] = (
        DEFAULT_STEP_SIZES
    ),
    reference_step_size: float = (
        DEFAULT_REFERENCE_STEP
    ),
    frequency_points: int = (
        DEFAULT_FREQUENCY_POINTS
    ),
    minimum_hz: float = 1e6,
    maximum_hz: float = 1e9,
    reference_impedance_ohm: float = 50.0,
) -> dict:
    """Evaluate sensitivity and finite-difference convergence."""

    parameters = validate_physical_parameters(
        parameters
    )

    reference_step_size = validate_step_size(
        reference_step_size
    )

    steps = validate_step_sizes(
        step_sizes,
        reference_step_size,
    )

    frequency_hz = create_frequency_grid(
        minimum_hz,
        maximum_hz,
        frequency_points,
    )

    reference = central_log_parameter_derivative(
        parameters=parameters,
        parameter_name=parameter_name,
        topology=topology,
        frequency_hz=frequency_hz,
        step_size=reference_step_size,
        reference_impedance_ohm=(
            reference_impedance_ohm
        ),
    )

    reference_derivative = reference[
        "derivative"
    ]

    reference_metrics = sensitivity_metrics(
        reference_derivative
    )

    reference_channel_metrics = (
        channel_sensitivity_metrics(
            reference_derivative,
            frequency_hz,
        )
    )

    records = []
    candidate_artifacts = {}

    for step in steps:

        candidate = (
            central_log_parameter_derivative(
                parameters=parameters,
                parameter_name=parameter_name,
                topology=topology,
                frequency_hz=frequency_hz,
                step_size=step,
                reference_impedance_ohm=(
                    reference_impedance_ohm
                ),
            )
        )

        derivative = candidate["derivative"]

        metrics = sensitivity_metrics(
            derivative
        )

        metrics.update(
            derivative_error_metrics(
                derivative,
                reference_derivative,
            )
        )

        records.append(
            {
                "parameter_name": parameter_name,
                "topology": topology,
                "step_size": step,
                "reference_step_size": (
                    reference_step_size
                ),
                "frequency_points": int(
                    frequency_hz.size
                ),
                "derivative_method": (
                    "central_log_parameter_difference"
                ),
                "metrics": metrics,
                "channel_sensitivity": (
                    channel_sensitivity_metrics(
                        derivative,
                        frequency_hz,
                    )
                ),
                "channel_derivative_errors": (
                    per_channel_error_metrics(
                        derivative,
                        reference_derivative,
                    )
                ),
                "perturbations": (
                    candidate["perturbations"]
                ),
            }
        )

        candidate_artifacts[str(step)] = (
            candidate
        )

    return {
        "parameter_name": parameter_name,
        "topology": topology,
        "parameters": parameters,
        "frequency_points": int(
            frequency_hz.size
        ),
        "frequency_hz": frequency_hz,
        "reference_impedance_ohm": float(
            reference_impedance_ohm
        ),
        "step_sizes": list(steps),
        "reference_step_size": (
            reference_step_size
        ),
        "reference_type": (
            "small_step_numerical_derivative"
        ),
        "reference_metrics": reference_metrics,
        "reference_channel_metrics": (
            reference_channel_metrics
        ),
        "reference_artifacts": reference,
        "candidate_artifacts": (
            candidate_artifacts
        ),
        "comparison_count": len(records),
        "records": records,
    }
