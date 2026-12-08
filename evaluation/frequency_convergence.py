"""Complex RF frequency-grid convergence metrics for PhysicaAI P02."""

from __future__ import annotations

import numpy as np

from domains.rf.simulator import RFCircuitDomain


DEFAULT_FREQUENCY_BUDGETS = (
    51,
    101,
    201,
    401,
    801,
    1601,
    3201,
)

DEFAULT_REFERENCE_POINTS = 12801

SUPPORTED_TOPOLOGIES = (
    "lowpass",
    "highpass",
    "bandpass",
)


def validate_point_count(
    name: str,
    value: int,
) -> int:
    """Validate a frequency-grid point count."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 2
    ):
        raise ValueError(
            f"{name} must be an integer >= 2"
        )

    return int(value)


def validate_frequency_grid(
    frequency_hz: np.ndarray,
) -> np.ndarray:
    """Validate positive, strictly increasing frequencies."""

    array = np.asarray(frequency_hz)

    if array.dtype.kind not in "iuf":
        raise ValueError(
            "Frequencies must be real numeric values"
        )

    array = np.asarray(
        array,
        dtype=np.float64,
    )

    if array.ndim != 1 or array.size < 2:
        raise ValueError(
            "Frequency grid must contain at least two points"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Nonfinite frequencies detected"
        )

    if np.any(array <= 0.0):
        raise ValueError(
            "Frequencies must be positive"
        )

    if np.any(np.diff(array) <= 0.0):
        raise ValueError(
            "Frequencies must be strictly increasing"
        )

    return array


def create_frequency_grid(
    minimum_hz: float,
    maximum_hz: float,
    points: int,
) -> np.ndarray:
    """Construct a logarithmically spaced frequency grid."""

    points = validate_point_count(
        "points",
        points,
    )

    minimum_hz = float(minimum_hz)
    maximum_hz = float(maximum_hz)

    if not np.isfinite(minimum_hz):
        raise ValueError(
            "Minimum frequency must be finite"
        )

    if not np.isfinite(maximum_hz):
        raise ValueError(
            "Maximum frequency must be finite"
        )

    if minimum_hz <= 0.0:
        raise ValueError(
            "Minimum frequency must be positive"
        )

    if maximum_hz <= minimum_hz:
        raise ValueError(
            "Maximum frequency must exceed minimum frequency"
        )

    frequency_hz = np.geomspace(
        minimum_hz,
        maximum_hz,
        num=points,
        dtype=np.float64,
    )

    return validate_frequency_grid(
        frequency_hz
    )


def validate_complex_response(
    response: np.ndarray,
    frequency_count: int,
) -> np.ndarray:
    """Validate a complex two-port scattering response."""

    array = np.asarray(response)

    if not np.iscomplexobj(array):
        raise ValueError(
            "RF response must contain complex values"
        )

    array = np.asarray(
        array,
        dtype=np.complex128,
    )

    expected_shape = (
        frequency_count,
        2,
        2,
    )

    if array.shape != expected_shape:
        raise ValueError(
            f"Expected response shape {expected_shape}, "
            f"received {array.shape}"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Nonfinite complex response detected"
        )

    return array


def interpolate_complex_response(
    source_frequency_hz: np.ndarray,
    source_response: np.ndarray,
    target_frequency_hz: np.ndarray,
) -> np.ndarray:
    """Interpolate real and imaginary components in log frequency."""

    source_frequency_hz = validate_frequency_grid(
        source_frequency_hz
    )

    target_frequency_hz = validate_frequency_grid(
        target_frequency_hz
    )

    source_response = validate_complex_response(
        source_response,
        source_frequency_hz.size,
    )

    if (
        target_frequency_hz[0]
        < source_frequency_hz[0]
        or target_frequency_hz[-1]
        > source_frequency_hz[-1]
    ):
        raise ValueError(
            "Frequency extrapolation is not permitted"
        )

    source_log = np.log10(
        source_frequency_hz
    )

    target_log = np.log10(
        target_frequency_hz
    )

    reconstructed = np.empty(
        (
            target_frequency_hz.size,
            2,
            2,
        ),
        dtype=np.complex128,
    )

    for output_port in range(2):
        for input_port in range(2):

            channel = source_response[
                :,
                output_port,
                input_port,
            ]

            real_part = np.interp(
                target_log,
                source_log,
                channel.real,
            )

            imaginary_part = np.interp(
                target_log,
                source_log,
                channel.imag,
            )

            reconstructed[
                :,
                output_port,
                input_port,
            ] = (
                real_part
                + 1j * imaginary_part
            )

    return validate_complex_response(
        reconstructed,
        target_frequency_hz.size,
    )


def complex_error_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> dict:
    """Measure complex-valued reconstruction error."""

    prediction = np.asarray(prediction)
    reference = np.asarray(reference)

    if prediction.shape != reference.shape:
        raise ValueError(
            "Prediction and reference shapes differ"
        )

    if prediction.size == 0:
        raise ValueError(
            "Response arrays cannot be empty"
        )

    if (
        not np.iscomplexobj(prediction)
        or not np.iscomplexobj(reference)
    ):
        raise ValueError(
            "Complex-valued responses are required"
        )

    prediction = np.asarray(
        prediction,
        dtype=np.complex128,
    )

    reference = np.asarray(
        reference,
        dtype=np.complex128,
    )

    if (
        not np.all(np.isfinite(prediction))
        or not np.all(np.isfinite(reference))
    ):
        raise ValueError(
            "Nonfinite response values detected"
        )

    difference = prediction - reference

    absolute_error = np.abs(
        difference
    )

    reference_norm = float(
        np.linalg.norm(
            reference.ravel()
        )
    )

    error_norm = float(
        np.linalg.norm(
            difference.ravel()
        )
    )

    result = {
        "element_count": int(reference.size),
        "maximum_absolute_error": float(
            np.max(absolute_error)
        ),
        "mean_absolute_error": float(
            np.mean(absolute_error)
        ),
        "root_mean_squared_error": float(
            np.sqrt(
                np.mean(
                    absolute_error ** 2
                )
            )
        ),
        "relative_l2_error": (
            error_norm / reference_norm
            if reference_norm > 0.0
            else None
        ),
        "reference_l2_norm": reference_norm,
        "error_l2_norm": error_norm,
    }

    for value in result.values():
        if value is not None:
            if not np.isfinite(value):
                raise ValueError(
                    "Nonfinite reconstruction error metric"
                )

    return result


def per_channel_error_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> dict:
    """Report separate S11, S12, S21 and S22 errors."""

    reference = np.asarray(reference)

    if reference.ndim != 3:
        raise ValueError(
            "Expected three-dimensional RF response"
        )

    frequency_count = reference.shape[0]

    reference = validate_complex_response(
        reference,
        frequency_count,
    )

    prediction = validate_complex_response(
        prediction,
        frequency_count,
    )

    channel_indices = {
        "S11": (0, 0),
        "S12": (0, 1),
        "S21": (1, 0),
        "S22": (1, 1),
    }

    return {
        channel: complex_error_metrics(
            prediction[:, row, column],
            reference[:, row, column],
        )
        for channel, (row, column)
        in channel_indices.items()
    }


def simulate_rf_response(
    parameters: dict,
    topology: str,
    frequency_hz: np.ndarray,
    reference_impedance_ohm: float = 50.0,
) -> np.ndarray:
    """Evaluate the validated PhysicaAI RF circuit solver."""

    if topology not in SUPPORTED_TOPOLOGIES:
        raise ValueError(
            f"Unsupported RF topology: {topology}"
        )

    frequency_hz = validate_frequency_grid(
        frequency_hz
    )

    reference_impedance_ohm = float(
        reference_impedance_ohm
    )

    if (
        not np.isfinite(reference_impedance_ohm)
        or reference_impedance_ohm <= 0.0
    ):
        raise ValueError(
            "Reference impedance must be finite and positive"
        )

    domain = RFCircuitDomain(
        topology=topology,
        reference_impedance=reference_impedance_ohm,
    )

    result = domain.simulate(
        parameters,
        frequency_hz,
    )

    return validate_complex_response(
        result.response,
        frequency_hz.size,
    )


def validate_frequency_budgets(
    frequency_budgets: tuple[int, ...],
    reference_points: int,
) -> tuple[int, ...]:
    """Validate unique candidate grids below reference resolution."""

    reference_points = validate_point_count(
        "reference_points",
        reference_points,
    )

    budgets = tuple(
        validate_point_count(
            "frequency budget",
            budget,
        )
        for budget in frequency_budgets
    )

    if not budgets:
        raise ValueError(
            "Frequency budgets cannot be empty"
        )

    if len(set(budgets)) != len(budgets):
        raise ValueError(
            "Duplicate frequency budgets"
        )

    if any(
        budget >= reference_points
        for budget in budgets
    ):
        raise ValueError(
            "Candidate grids must be smaller "
            "than the reference grid"
        )

    return tuple(sorted(budgets))


def evaluate_frequency_convergence(
    parameters: dict,
    topology: str,
    frequency_budgets: tuple[int, ...] = (
        DEFAULT_FREQUENCY_BUDGETS
    ),
    reference_points: int = DEFAULT_REFERENCE_POINTS,
    minimum_hz: float = 1e6,
    maximum_hz: float = 1e9,
    reference_impedance_ohm: float = 50.0,
) -> dict:
    """Compare candidate frequency grids against a dense reference."""

    reference_points = validate_point_count(
        "reference_points",
        reference_points,
    )

    budgets = validate_frequency_budgets(
        frequency_budgets,
        reference_points,
    )

    reference_frequency_hz = create_frequency_grid(
        minimum_hz,
        maximum_hz,
        reference_points,
    )

    reference_response = simulate_rf_response(
        parameters=parameters,
        topology=topology,
        frequency_hz=reference_frequency_hz,
        reference_impedance_ohm=reference_impedance_ohm,
    )

    records = []

    candidate_artifacts = {}

    for budget in budgets:

        candidate_frequency_hz = create_frequency_grid(
            minimum_hz,
            maximum_hz,
            budget,
        )

        candidate_response = simulate_rf_response(
            parameters=parameters,
            topology=topology,
            frequency_hz=candidate_frequency_hz,
            reference_impedance_ohm=reference_impedance_ohm,
        )

        reconstructed_response = (
            interpolate_complex_response(
                source_frequency_hz=(
                    candidate_frequency_hz
                ),
                source_response=(
                    candidate_response
                ),
                target_frequency_hz=(
                    reference_frequency_hz
                ),
            )
        )

        metrics = complex_error_metrics(
            reconstructed_response,
            reference_response,
        )

        channel_metrics = per_channel_error_metrics(
            reconstructed_response,
            reference_response,
        )

        point_reduction_fraction = (
            1.0 - budget / reference_points
        )

        nested_grid_expected = (
            (reference_points - 1)
            % (budget - 1)
            == 0
        )

        records.append(
            {
                "topology": topology,
                "frequency_points": budget,
                "reference_frequency_points": (
                    reference_points
                ),
                "frequency_point_reduction_fraction": (
                    point_reduction_fraction
                ),
                "nested_grid_expected": (
                    nested_grid_expected
                ),
                "interpolation_coordinate": (
                    "log_frequency"
                ),
                "interpolation_method": "linear",
                "interpolation_representation": (
                    "real_imag"
                ),
                "metrics": metrics,
                "channel_metrics": channel_metrics,
            }
        )

        candidate_artifacts[str(budget)] = {
            "frequency_hz": (
                candidate_frequency_hz
            ),
            "response": candidate_response,
            "reconstructed_response": (
                reconstructed_response
            ),
        }

    return {
        "topology": topology,
        "parameters": {
            name: float(value)
            for name, value in parameters.items()
        },
        "reference_impedance_ohm": float(
            reference_impedance_ohm
        ),
        "frequency_minimum_hz": float(
            minimum_hz
        ),
        "frequency_maximum_hz": float(
            maximum_hz
        ),
        "frequency_spacing": "logarithmic",
        "frequency_budgets": list(budgets),
        "reference_frequency_points": (
            reference_points
        ),
        "comparison_count": len(records),
        "reference_type": (
            "dense_numerical_simulation"
        ),
        "records": records,
        "reference_frequency_hz": (
            reference_frequency_hz
        ),
        "reference_response": reference_response,
        "candidate_artifacts": candidate_artifacts,
    }
