"""Numerical validation tests for RF frequency convergence."""

import numpy as np
import pytest

from evaluation.frequency_convergence import (
    create_frequency_grid,
    validate_frequency_grid,
    validate_frequency_budgets,
    validate_complex_response,
    interpolate_complex_response,
    complex_error_metrics,
    per_channel_error_metrics,
    simulate_rf_response,
    evaluate_frequency_convergence,
)


PARAMETERS = {
    "resistance_ohm": 50.0,
    "inductance_h": 250e-9,
    "capacitance_f": 250e-12,
}


def test_frequency_grid_shape():
    grid = create_frequency_grid(1e6, 1e9, 201)
    assert grid.shape == (201,)
    assert grid.dtype == np.float64


def test_frequency_grid_endpoints():
    grid = create_frequency_grid(1e6, 1e9, 201)
    assert grid[0] == 1e6
    assert grid[-1] == 1e9


def test_logarithmic_spacing():
    grid = create_frequency_grid(1e6, 1e9, 201)
    differences = np.diff(np.log10(grid))

    np.testing.assert_allclose(
        differences,
        differences[0],
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "grid",
    [
        [],
        [1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, np.nan],
        [1.0, np.inf],
        [1.0 + 1j, 2.0 + 1j],
    ],
)
def test_invalid_frequency_grid(grid):
    with pytest.raises(ValueError):
        validate_frequency_grid(grid)


@pytest.mark.parametrize(
    "points",
    [0, 1, -1, 2.5, True],
)
def test_invalid_point_count(points):
    with pytest.raises(ValueError):
        create_frequency_grid(1e6, 1e9, points)


@pytest.mark.parametrize(
    "minimum,maximum",
    [
        (0.0, 1e9),
        (-1.0, 1e9),
        (1e9, 1e6),
        (1e6, 1e6),
        (np.nan, 1e9),
        (1e6, np.inf),
    ],
)
def test_invalid_frequency_interval(minimum, maximum):
    with pytest.raises(ValueError):
        create_frequency_grid(minimum, maximum, 51)


def test_frequency_budgets_are_sorted():
    assert validate_frequency_budgets(
        (201, 51, 101), 801
    ) == (51, 101, 201)


@pytest.mark.parametrize(
    "budgets",
    [
        (),
        (51, 51),
        (51, 801),
        (51, 1601),
        (1, 51),
    ],
)
def test_invalid_frequency_budgets(budgets):
    with pytest.raises(ValueError):
        validate_frequency_budgets(budgets, 801)


def test_complex_response_validation():
    response = np.ones((51, 2, 2), dtype=np.complex128)

    validated = validate_complex_response(response, 51)

    assert validated.shape == (51, 2, 2)
    assert validated.dtype == np.complex128


def test_real_response_rejected():
    with pytest.raises(ValueError):
        validate_complex_response(
            np.ones((51, 2, 2)), 51
        )


def test_wrong_response_shape_rejected():
    with pytest.raises(ValueError):
        validate_complex_response(
            np.ones((51, 4), dtype=np.complex128),
            51,
        )


def test_nonfinite_response_rejected():
    response = np.ones((51, 2, 2), dtype=np.complex128)
    response[0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_complex_response(response, 51)


def test_constant_complex_interpolation():
    source = create_frequency_grid(1e6, 1e9, 11)
    target = create_frequency_grid(1e6, 1e9, 101)

    response = np.full(
        (11, 2, 2),
        0.3 + 0.4j,
        dtype=np.complex128,
    )

    reconstructed = interpolate_complex_response(
        source, response, target
    )

    np.testing.assert_allclose(
        reconstructed,
        0.3 + 0.4j,
        atol=1e-14,
    )


def test_log_linear_complex_interpolation():
    source = create_frequency_grid(1e6, 1e9, 11)
    target = create_frequency_grid(1e6, 1e9, 101)

    def analytical_response(grid):
        values = (
            0.1 * np.log10(grid)
            + 1j * 0.2 * np.log10(grid)
        )

        return np.broadcast_to(
            values[:, None, None],
            (grid.size, 2, 2),
        ).copy()

    reconstructed = interpolate_complex_response(
        source,
        analytical_response(source),
        target,
    )

    np.testing.assert_allclose(
        reconstructed,
        analytical_response(target),
        atol=1e-13,
        rtol=1e-13,
    )


def test_frequency_extrapolation_rejected():
    source = create_frequency_grid(1e6, 1e9, 11)
    target = create_frequency_grid(1e5, 1e9, 101)

    response = np.ones(
        (11, 2, 2),
        dtype=np.complex128,
    )

    with pytest.raises(ValueError):
        interpolate_complex_response(
            source, response, target
        )


def test_identical_response_error():
    response = np.ones(
        (10, 2, 2),
        dtype=np.complex128,
    )

    metrics = complex_error_metrics(
        response, response
    )

    assert metrics["maximum_absolute_error"] == 0.0
    assert metrics["mean_absolute_error"] == 0.0
    assert metrics["root_mean_squared_error"] == 0.0
    assert metrics["relative_l2_error"] == 0.0


def test_known_complex_error():
    reference = np.array([1.0 + 0j])
    prediction = np.array([1.0 + 2j])

    metrics = complex_error_metrics(
        prediction, reference
    )

    assert metrics["maximum_absolute_error"] == 2.0
    assert metrics["relative_l2_error"] == 2.0


def test_zero_reference_norm():
    reference = np.zeros(4, dtype=np.complex128)
    prediction = np.ones(4, dtype=np.complex128)

    metrics = complex_error_metrics(
        prediction, reference
    )

    assert metrics["relative_l2_error"] is None


def test_channel_error_mapping():
    reference = np.zeros(
        (10, 2, 2),
        dtype=np.complex128,
    )

    prediction = reference.copy()
    prediction[:, 0, 1] = 2.0j

    metrics = per_channel_error_metrics(
        prediction, reference
    )

    assert metrics["S12"]["maximum_absolute_error"] == 2.0
    assert metrics["S21"]["maximum_absolute_error"] == 0.0


@pytest.mark.parametrize(
    "topology",
    ["lowpass", "highpass", "bandpass"],
)
def test_solver_response_shape(topology):
    grid = create_frequency_grid(1e6, 1e9, 51)

    response = simulate_rf_response(
        PARAMETERS,
        topology,
        grid,
    )

    assert response.shape == (51, 2, 2)
    assert np.all(np.isfinite(response))


@pytest.mark.parametrize(
    "topology",
    ["lowpass", "highpass", "bandpass"],
)
def test_frequency_convergence_experiment(topology):
    result = evaluate_frequency_convergence(
        parameters=PARAMETERS,
        topology=topology,
        frequency_budgets=(51, 101, 201),
        reference_points=801,
    )

    assert result["comparison_count"] == 3
    assert result["reference_response"].shape == (
        801, 2, 2
    )

    for record in result["records"]:
        assert record["nested_grid_expected"]

        metrics = record["metrics"]

        assert metrics["element_count"] == 801 * 4
        assert metrics["maximum_absolute_error"] >= 0.0
        assert np.isfinite(metrics["relative_l2_error"])


def test_nested_frequency_reconstruction():
    result = evaluate_frequency_convergence(
        parameters=PARAMETERS,
        topology="lowpass",
        frequency_budgets=(51,),
        reference_points=801,
    )

    reference = result["reference_response"]

    candidate = result["candidate_artifacts"]["51"]

    np.testing.assert_allclose(
        candidate["response"],
        reference[::16],
        atol=1e-12,
        rtol=1e-12,
    )
