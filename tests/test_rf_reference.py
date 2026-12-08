"""Cross-validation against scikit-rf circuit networks."""

import numpy as np
import pytest

from domains.rf.reference import (
    simulate_skrf_reference,
    compare_reference,
)

from domains.rf.simulator import (
    RFCircuitDomain,
    logarithmic_frequency_grid,
)

from domains.rf.topologies import (
    SUPPORTED_TOPOLOGIES,
)


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
@pytest.mark.parametrize(
    "reference_impedance",
    [25.0, 50.0, 75.0],
)
def test_reference_solver_agreement(
    topology,
    reference_impedance,
):

    parameters = {
        "resistance_ohm": 10.0,
        "inductance_h": 100e-9,
        "capacitance_f": 100e-12,
    }

    frequency = logarithmic_frequency_grid(
        points=201
    )

    candidate = RFCircuitDomain(
        topology,
        reference_impedance,
    ).simulate(
        parameters,
        frequency,
    ).response

    reference = simulate_skrf_reference(
        topology,
        parameters,
        frequency,
        reference_impedance,
    )

    np.testing.assert_allclose(
        candidate,
        reference,
        atol=1e-9,
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
def test_random_reference_agreement(topology):

    rng = np.random.default_rng(42)

    frequency = logarithmic_frequency_grid(
        points=101
    )

    domain = RFCircuitDomain(topology)

    for _ in range(10):

        parameters = {
            "resistance_ohm": float(
                rng.uniform(1, 100)
            ),
            "inductance_h": float(
                rng.uniform(10e-9, 500e-9)
            ),
            "capacitance_f": float(
                rng.uniform(10e-12, 500e-12)
            ),
        }

        candidate = domain.simulate(
            parameters,
            frequency,
        ).response

        reference = simulate_skrf_reference(
            topology,
            parameters,
            frequency,
        )

        np.testing.assert_allclose(
            candidate,
            reference,
            atol=1e-9,
            rtol=1e-8,
        )


def test_exact_reference_agreement():

    response = np.array(
        [1 + 1j, 0.5 + 0j]
    )

    metrics = compare_reference(
        response,
        response,
    )

    assert metrics[
        "maximum_absolute_error"
    ] == 0.0

    assert metrics["rmse"] == 0.0

    assert metrics[
        "relative_l2_error"
    ] == 0.0


def test_known_reference_error():

    candidate = np.array(
        [1.0, 2.0]
    )

    reference = np.array(
        [1.0, 1.0]
    )

    metrics = compare_reference(
        candidate,
        reference,
    )

    assert metrics[
        "maximum_absolute_error"
    ] == 1.0

    assert metrics[
        "mean_absolute_error"
    ] == 0.5

    assert np.isclose(
        metrics["rmse"],
        np.sqrt(0.5),
    )


def test_reference_shape_mismatch():

    with pytest.raises(ValueError):
        compare_reference(
            [1, 2],
            [1],
        )


def test_zero_reference_norm():

    metrics = compare_reference(
        [1.0],
        [0.0],
    )

    assert metrics[
        "relative_l2_error"
    ] is None


def test_invalid_reference_values():

    with pytest.raises(ValueError):
        compare_reference(
            [np.nan],
            [1.0],
        )
