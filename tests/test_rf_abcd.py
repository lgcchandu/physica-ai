"""Analytical regression tests for RF transmission matrices."""

import numpy as np
import pytest

from domains.rf.abcd import (
    series_matrix,
    shunt_matrix,
    identity_matrix,
    cascade_matrices,
    abcd_to_s,
)


def test_series_matrix():

    matrix = series_matrix(
        [10 + 5j]
    )

    np.testing.assert_allclose(
        matrix[0],
        [
            [1, 10 + 5j],
            [0, 1],
        ],
    )


def test_shunt_matrix():

    matrix = shunt_matrix(
        [0.02 + 0.01j]
    )

    np.testing.assert_allclose(
        matrix[0],
        [
            [1, 0],
            [0.02 + 0.01j, 1],
        ],
    )


def test_identity_network():

    scattering = abcd_to_s(
        identity_matrix(3)
    )

    expected = np.repeat(
        np.array(
            [[0, 1], [1, 0]],
            dtype=np.complex128,
        )[None, :, :],
        3,
        axis=0,
    )

    np.testing.assert_allclose(
        scattering,
        expected,
    )


def test_series_resistor_analytical():

    resistance = 50.0
    z0 = 50.0

    scattering = abcd_to_s(
        series_matrix(resistance),
        z0,
    )[0]

    reflection = resistance / (
        2 * z0 + resistance
    )

    transmission = 2 * z0 / (
        2 * z0 + resistance
    )

    np.testing.assert_allclose(
        scattering,
        [
            [reflection, transmission],
            [transmission, reflection],
        ],
    )


def test_shunt_resistor_analytical():

    resistance = 50.0
    z0 = 50.0

    scattering = abcd_to_s(
        shunt_matrix(1 / resistance),
        z0,
    )[0]

    reflection = -z0 / (
        2 * resistance + z0
    )

    transmission = 2 * resistance / (
        2 * resistance + z0
    )

    np.testing.assert_allclose(
        scattering,
        [
            [reflection, transmission],
            [transmission, reflection],
        ],
    )


def test_cascade_series_impedances():

    combined = cascade_matrices(
        series_matrix([10, 20]),
        series_matrix([30, 40]),
    )

    expected = series_matrix(
        [40, 60]
    )

    np.testing.assert_allclose(
        combined,
        expected,
    )


def test_cascade_shunt_admittances():

    combined = cascade_matrices(
        shunt_matrix([0.01, 0.02]),
        shunt_matrix([0.03, 0.04]),
    )

    expected = shunt_matrix(
        [0.04, 0.06]
    )

    np.testing.assert_allclose(
        combined,
        expected,
    )


def test_cascade_order():

    series = series_matrix(50)
    shunt = shunt_matrix(0.02)

    first = cascade_matrices(
        series,
        shunt,
    )

    second = cascade_matrices(
        shunt,
        series,
    )

    assert not np.allclose(
        first,
        second,
    )


def test_reciprocal_matrix_determinant():

    matrix = cascade_matrices(
        series_matrix([10 + 2j]),
        shunt_matrix([0.01j]),
    )

    np.testing.assert_allclose(
        np.linalg.det(matrix),
        1.0,
        atol=1e-12,
    )


def test_lossless_series_reactance():

    scattering = abcd_to_s(
        series_matrix([10j, 50j, 100j])
    )

    power = np.sum(
        np.abs(scattering) ** 2,
        axis=1,
    )

    np.testing.assert_allclose(
        power,
        1.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "value",
    [[], [np.nan], [np.inf], [[1, 2]]],
)
def test_invalid_series_impedance(value):

    with pytest.raises(ValueError):
        series_matrix(value)


def test_invalid_matrix_shape():

    with pytest.raises(ValueError):
        abcd_to_s(np.eye(2))


def test_empty_cascade():

    with pytest.raises(ValueError):
        cascade_matrices()


def test_incompatible_matrix_shapes():

    with pytest.raises(ValueError):
        cascade_matrices(
            identity_matrix(2),
            identity_matrix(3),
        )


def test_invalid_reference_impedance():

    with pytest.raises(ValueError):
        abcd_to_s(
            identity_matrix(2),
            reference_impedance=0,
        )


def test_singular_conversion():

    with pytest.raises(ValueError):
        abcd_to_s(
            np.zeros((1, 2, 2))
        )
