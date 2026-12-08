"""Numerical and physical validation of RF circuit simulation."""

import numpy as np
import pytest

from domains.rf.components import CircuitComponent

from domains.rf.fundamentals import (
    lc_resonant_frequency,
)

from domains.rf.simulator import (
    RFCircuitDomain,
    logarithmic_frequency_grid,
    simulate_components,
)

from domains.rf.topologies import (
    SUPPORTED_TOPOLOGIES,
    build_circuit,
)

from domains.rf.validation import (
    passivity_metrics,
    reciprocity_metrics,
    port_power_metrics,
    validate_physical_response,
)


PARAMETERS = {
    "resistance_ohm": 10.0,
    "inductance_h": 100e-9,
    "capacitance_f": 100e-12,
}


def test_frequency_grid():

    frequency = logarithmic_frequency_grid()

    assert frequency.shape == (201,)

    assert np.isclose(
        frequency[0],
        1e6,
    )

    assert np.isclose(
        frequency[-1],
        1e9,
    )

    assert np.all(
        np.diff(frequency) > 0
    )


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
def test_simulator_output(topology):

    domain = RFCircuitDomain(topology)

    frequency = logarithmic_frequency_grid()

    result = domain.simulate(
        PARAMETERS,
        frequency,
    )

    assert result.domain == "rf"

    assert result.response.shape == (
        201, 2, 2
    )

    assert result.response.dtype == (
        np.complex128
    )

    assert np.all(
        np.isfinite(result.response)
    )

    assert result.coordinate_unit == "Hz"

    assert result.response_unit == (
        "dimensionless"
    )


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
def test_physical_consistency(topology):

    result = RFCircuitDomain(
        topology
    ).simulate(
        PARAMETERS,
        logarithmic_frequency_grid(),
    )

    metrics = validate_physical_response(
        result.response
    )

    assert metrics[
        "is_physically_consistent"
    ]

    assert metrics["passivity"][
        "violation_count"
    ] == 0

    assert metrics["reciprocity"][
        "violation_count"
    ] == 0


def test_lowpass_frequency_behavior():

    result = RFCircuitDomain(
        "lowpass"
    ).simulate(
        PARAMETERS,
        np.array([1e6, 1e9]),
    )

    transmission = np.abs(
        result.response[:, 1, 0]
    )

    assert transmission[0] > 0.8

    assert transmission[-1] < 0.1


def test_highpass_frequency_behavior():

    result = RFCircuitDomain(
        "highpass"
    ).simulate(
        PARAMETERS,
        np.array([1e6, 1e9]),
    )

    transmission = np.abs(
        result.response[:, 1, 0]
    )

    assert transmission[0] < 0.1

    assert transmission[-1] > 0.8


def test_bandpass_resonance():

    resonance = lc_resonant_frequency(
        PARAMETERS["inductance_h"],
        PARAMETERS["capacitance_f"],
    )

    frequency = np.array(
        [
            resonance / 10,
            resonance,
            resonance * 10,
        ]
    )

    result = RFCircuitDomain(
        "bandpass"
    ).simulate(
        PARAMETERS,
        frequency,
    )

    transmission = np.abs(
        result.response[:, 1, 0]
    )

    assert transmission[1] > transmission[0]
    assert transmission[1] > transmission[2]

    expected = 100 / 110

    assert np.isclose(
        transmission[1],
        expected,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
def test_deterministic_simulation(topology):

    domain = RFCircuitDomain(topology)

    frequency = logarithmic_frequency_grid()

    first = domain.simulate(
        PARAMETERS,
        frequency,
    )

    second = domain.simulate(
        PARAMETERS,
        frequency,
    )

    np.testing.assert_array_equal(
        first.response,
        second.response,
    )


@pytest.mark.parametrize(
    "topology",
    SUPPORTED_TOPOLOGIES,
)
def test_random_passive_circuits(topology):

    rng = np.random.default_rng(42)

    frequency = logarithmic_frequency_grid(
        points=101
    )

    domain = RFCircuitDomain(topology)

    for _ in range(25):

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

        result = domain.simulate(
            parameters,
            frequency,
        )

        metrics = validate_physical_response(
            result.response
        )

        assert metrics[
            "is_physically_consistent"
        ]


def test_detect_active_network():

    scattering = np.array(
        [
            [
                [0, 1.2],
                [1.2, 0],
            ]
        ]
    )

    metrics = passivity_metrics(
        scattering
    )

    assert not metrics["is_passive"]

    assert metrics["violation_count"] == 1


def test_detect_nonreciprocal_network():

    scattering = np.array(
        [
            [
                [0, 0.1],
                [0.8, 0],
            ]
        ]
    )

    metrics = reciprocity_metrics(
        scattering
    )

    assert not metrics["is_reciprocal"]


def test_detect_power_violation():

    scattering = np.ones(
        (1, 2, 2)
    )

    metrics = port_power_metrics(
        scattering
    )

    assert not metrics[
        "is_power_consistent"
    ]


def test_singular_value_check_is_stronger():

    scattering = np.full(
        (1, 2, 2),
        0.7,
    )

    assert port_power_metrics(
        scattering
    )["is_power_consistent"]

    assert not passivity_metrics(
        scattering
    )["is_passive"]


def test_invalid_topology():

    with pytest.raises(ValueError):
        RFCircuitDomain("unsupported")


def test_missing_parameters():

    with pytest.raises(ValueError):
        build_circuit(
            "lowpass",
            {"resistance_ohm": 10},
        )


def test_unexpected_parameters():

    parameters = dict(PARAMETERS)

    parameters["unknown"] = 1

    with pytest.raises(ValueError):
        build_circuit(
            "lowpass",
            parameters,
        )


@pytest.mark.parametrize(
    "name",
    PARAMETERS.keys(),
)
def test_negative_parameters(name):

    parameters = dict(PARAMETERS)

    parameters[name] = -1

    with pytest.raises(ValueError):
        build_circuit(
            "lowpass",
            parameters,
        )


@pytest.mark.parametrize(
    "frequency",
    [
        [],
        [0, 1e6],
        [1e6, 1e6],
        [2e6, 1e6],
        [1e6, np.nan],
        [[1e6, 2e6]],
    ],
)
def test_invalid_frequency_grid(frequency):

    with pytest.raises(ValueError):
        RFCircuitDomain().simulate(
            PARAMETERS,
            frequency,
        )


def test_invalid_component():

    with pytest.raises(ValueError):
        CircuitComponent(
            "unknown",
            1.0,
        )


def test_invalid_connection():

    with pytest.raises(ValueError):
        CircuitComponent(
            "resistor",
            10.0,
            "unknown",
        )


def test_empty_circuit():

    with pytest.raises(ValueError):
        simulate_components(
            [],
            [1e6],
        )


def test_invalid_component_type():

    with pytest.raises(TypeError):
        simulate_components(
            [10],
            [1e6],
        )


def test_invalid_frequency_grid_bounds():

    with pytest.raises(ValueError):
        logarithmic_frequency_grid(
            minimum_hz=1e9,
            maximum_hz=1e6,
        )


def test_invalid_frequency_grid_count():

    with pytest.raises(ValueError):
        logarithmic_frequency_grid(
            points=1,
        )


def test_simulator_metadata():

    metadata = RFCircuitDomain(
        "highpass"
    ).snapshot()

    assert metadata["topology"] == (
        "highpass"
    )

    assert metadata["measurement_type"] == (
        "numerical_simulation"
    )

    assert metadata[
        "reference_impedance_ohm"
    ] == 50.0
