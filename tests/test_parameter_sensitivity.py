"""Numerical tests for logarithmic RF parameter sensitivity."""

import numpy as np
import pytest

from evaluation.frequency_convergence import (
    create_frequency_grid,
)

from evaluation.parameter_sensitivity import (
    PARAMETER_NAMES,
    validate_physical_parameters,
    validate_step_size,
    validate_step_sizes,
    create_parameter_perturbations,
    central_log_parameter_derivative,
    sensitivity_metrics,
    channel_sensitivity_metrics,
    derivative_error_metrics,
    evaluate_parameter_sensitivity,
)


PARAMETERS = {
    "resistance_ohm": 50.0,
    "inductance_h": 250e-9,
    "capacitance_f": 250e-12,
}


def test_valid_physical_parameters():
    assert validate_physical_parameters(
        PARAMETERS
    ) == PARAMETERS


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, np.nan, np.inf, True, "50"],
)
def test_invalid_physical_parameters(value):
    parameters = dict(PARAMETERS)
    parameters["resistance_ohm"] = value

    with pytest.raises(ValueError):
        validate_physical_parameters(parameters)


def test_missing_parameter_rejected():
    parameters = dict(PARAMETERS)
    del parameters["inductance_h"]

    with pytest.raises(ValueError):
        validate_physical_parameters(parameters)


@pytest.mark.parametrize(
    "step",
    [0.0, -0.01, np.nan, np.inf, True, 2.0],
)
def test_invalid_step_size(step):
    with pytest.raises(ValueError):
        validate_step_size(step)


def test_step_sizes_are_sorted():
    assert validate_step_sizes(
        (1e-4, 1e-2, 1e-3),
        1e-5,
    ) == (1e-2, 1e-3, 1e-4)


@pytest.mark.parametrize(
    "steps",
    [
        (),
        (1e-2, 1e-2),
        (1e-5,),
        (1e-6,),
    ],
)
def test_invalid_candidate_steps(steps):
    with pytest.raises(ValueError):
        validate_step_sizes(steps, 1e-5)


@pytest.mark.parametrize("parameter", PARAMETER_NAMES)
def test_logarithmic_perturbations(parameter):
    step = 1e-2

    result = create_parameter_perturbations(
        PARAMETERS,
        parameter,
        step,
    )

    nominal = PARAMETERS[parameter]

    assert result["positive_value"] > nominal
    assert result["negative_value"] < nominal

    np.testing.assert_allclose(
        np.log(result["positive_value"] / nominal),
        step,
        atol=1e-14,
    )

    np.testing.assert_allclose(
        np.log(result["negative_value"] / nominal),
        -step,
        atol=1e-14,
    )


@pytest.mark.parametrize("parameter", PARAMETER_NAMES)
def test_nontarget_parameters_unchanged(parameter):
    result = create_parameter_perturbations(
        PARAMETERS,
        parameter,
        1e-3,
    )

    for name in PARAMETER_NAMES:
        if name != parameter:
            assert (
                result["positive_parameters"][name]
                == PARAMETERS[name]
            )

            assert (
                result["negative_parameters"][name]
                == PARAMETERS[name]
            )


def test_perturbation_does_not_mutate_input():
    original = dict(PARAMETERS)

    create_parameter_perturbations(
        original,
        "resistance_ohm",
        1e-2,
    )

    assert original == PARAMETERS


def test_known_sensitivity_magnitude():
    derivative = np.full(
        (10, 2, 2),
        3.0 + 4.0j,
        dtype=np.complex128,
    )

    metrics = sensitivity_metrics(derivative)

    assert metrics["maximum_absolute_sensitivity"] == 5.0
    assert metrics["mean_absolute_sensitivity"] == 5.0
    assert metrics["root_mean_squared_sensitivity"] == 5.0


def test_zero_sensitivity():
    derivative = np.zeros(
        (10, 2, 2),
        dtype=np.complex128,
    )

    metrics = sensitivity_metrics(derivative)

    assert metrics["maximum_absolute_sensitivity"] == 0.0
    assert metrics["sensitivity_l2_norm"] == 0.0


def test_peak_sensitivity_frequency():
    frequency = create_frequency_grid(1e6, 1e9, 51)

    derivative = np.zeros(
        (51, 2, 2),
        dtype=np.complex128,
    )

    derivative[20, 1, 0] = 5.0j

    metrics = channel_sensitivity_metrics(
        derivative,
        frequency,
    )

    assert metrics["S21"]["peak_frequency_index"] == 20
    assert (
        metrics["S21"]["peak_frequency_hz"]
        == frequency[20]
    )


def test_identical_derivative_error():
    derivative = np.ones(
        (10, 2, 2),
        dtype=np.complex128,
    )

    metrics = derivative_error_metrics(
        derivative,
        derivative,
    )

    assert metrics["derivative_relative_l2_error"] == 0.0


def test_zero_reference_derivative():
    derivative = np.zeros(
        (10, 2, 2),
        dtype=np.complex128,
    )

    metrics = derivative_error_metrics(
        derivative,
        derivative,
    )

    assert metrics["derivative_relative_l2_error"] is None


@pytest.mark.parametrize(
    "topology",
    ["lowpass", "highpass", "bandpass"],
)
@pytest.mark.parametrize("parameter", PARAMETER_NAMES)
def test_finite_difference_shape(topology, parameter):
    frequency = create_frequency_grid(1e6, 1e9, 51)

    result = central_log_parameter_derivative(
        parameters=PARAMETERS,
        parameter_name=parameter,
        topology=topology,
        frequency_hz=frequency,
        step_size=1e-3,
    )

    derivative = result["derivative"]

    assert derivative.shape == (51, 2, 2)
    assert derivative.dtype == np.complex128
    assert np.all(np.isfinite(derivative))


def test_analytical_log_derivative(monkeypatch):
    """Compare against a known synthetic analytical derivative."""

    def analytical_solver(
        parameters,
        topology,
        frequency_hz,
        reference_impedance_ohm=50.0,
    ):
        resistance = parameters["resistance_ohm"]

        value = (
            np.log(resistance)
            + 2j * np.log(resistance)
        )

        return np.full(
            (len(frequency_hz), 2, 2),
            value,
            dtype=np.complex128,
        )

    monkeypatch.setattr(
        "evaluation.parameter_sensitivity.simulate_rf_response",
        analytical_solver,
    )

    result = central_log_parameter_derivative(
        parameters=PARAMETERS,
        parameter_name="resistance_ohm",
        topology="lowpass",
        frequency_hz=create_frequency_grid(
            1e6, 1e9, 51
        ),
        step_size=1e-3,
    )

    np.testing.assert_allclose(
        result["derivative"],
        1.0 + 2.0j,
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize("parameter", PARAMETER_NAMES)
def test_sensitivity_experiment(parameter):
    result = evaluate_parameter_sensitivity(
        parameters=PARAMETERS,
        parameter_name=parameter,
        topology="lowpass",
        frequency_points=51,
    )

    assert result["comparison_count"] == 3

    for record in result["records"]:
        assert record["frequency_points"] == 51

        metrics = record["metrics"]

        assert (
            metrics["maximum_absolute_sensitivity"]
            >= 0.0
        )

        assert np.isfinite(
            metrics["derivative_maximum_absolute_error"]
        )
