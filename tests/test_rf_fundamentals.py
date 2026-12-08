"""Regression tests for fundamental RF calculations."""

import numpy as np
import pytest

from domains.rf.fundamentals import (
    REFERENCE_IMPEDANCE_OHM,
    angular_frequency,
    resistor_impedance,
    inductor_impedance,
    capacitor_impedance,
    lc_resonant_frequency,
    magnitude_to_db,
)


def test_reference_impedance():
    assert REFERENCE_IMPEDANCE_OHM == 50.0


def test_angular_frequency():
    assert np.isclose(
        angular_frequency(1e6),
        2 * np.pi * 1e6,
    )


def test_resistor_impedance():
    frequencies = np.array([1e6, 2e6, 3e6])

    impedance = resistor_impedance(
        50.0,
        frequencies,
    )

    np.testing.assert_allclose(
        impedance,
        [50 + 0j, 50 + 0j, 50 + 0j],
    )


def test_inductor_impedance():
    impedance = inductor_impedance(
        1e-6,
        1e6,
    )

    assert np.isclose(
        impedance,
        1j * 2 * np.pi,
    )


def test_capacitor_impedance():
    impedance = capacitor_impedance(
        1e-9,
        1e6,
    )

    expected = -1j / (
        2 * np.pi * 1e6 * 1e-9
    )

    assert np.isclose(
        impedance,
        expected,
    )


def test_inductor_frequency_scaling():
    impedance = inductor_impedance(
        1e-6,
        [1e6, 2e6],
    )

    assert np.isclose(
        impedance[1],
        2 * impedance[0],
    )


def test_capacitor_frequency_scaling():
    impedance = capacitor_impedance(
        1e-9,
        [1e6, 2e6],
    )

    assert np.isclose(
        impedance[1],
        impedance[0] / 2,
    )


def test_lc_resonant_frequency():
    frequency = lc_resonant_frequency(
        100e-9,
        100e-12,
    )

    assert np.isclose(
        frequency,
        50_329_212.10448703,
    )


def test_lc_reactance_cancellation():
    inductance = 100e-9
    capacitance = 100e-12

    frequency = lc_resonant_frequency(
        inductance,
        capacitance,
    )

    total = (
        inductor_impedance(inductance, frequency)
        + capacitor_impedance(capacitance, frequency)
    )

    assert np.isclose(total, 0.0, atol=1e-10)


def test_decibel_conversion():
    np.testing.assert_allclose(
        magnitude_to_db([1.0, 0.1, 0.01]),
        [0.0, -20.0, -40.0],
    )


def test_complex_decibel_conversion():
    assert np.isclose(
        magnitude_to_db(1j),
        0.0,
    )


def test_zero_magnitude_floor():
    assert magnitude_to_db(0.0) == -300.0


@pytest.mark.parametrize(
    "frequency",
    [0, -1, np.nan, np.inf, []],
)
def test_invalid_frequency(frequency):
    with pytest.raises(ValueError):
        angular_frequency(frequency)


@pytest.mark.parametrize(
    "frequency",
    [True, "1000", 1 + 2j],
)
def test_invalid_frequency_type(frequency):
    with pytest.raises(TypeError):
        angular_frequency(frequency)


@pytest.mark.parametrize(
    "value",
    [0, -1, np.nan, np.inf],
)
def test_invalid_physical_parameters(value):
    with pytest.raises(ValueError):
        resistor_impedance(value, 1e6)

    with pytest.raises(ValueError):
        inductor_impedance(value, 1e6)

    with pytest.raises(ValueError):
        capacitor_impedance(value, 1e6)


def test_invalid_boolean_parameter():
    with pytest.raises(TypeError):
        resistor_impedance(True, 1e6)


def test_invalid_response():
    with pytest.raises(ValueError):
        magnitude_to_db(np.nan)


def test_invalid_decibel_floor():
    with pytest.raises(ValueError):
        magnitude_to_db(1.0, floor_db=0)
