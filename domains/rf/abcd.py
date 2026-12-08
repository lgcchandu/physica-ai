"""ABCD transmission matrix operations for RF networks."""

import numpy as np

from .fundamentals import (
    REFERENCE_IMPEDANCE_OHM,
    _positive_scalar,
)


def _complex_vector(name, values):
    """Validate a scalar or one-dimensional complex vector."""

    values = np.asarray(values)

    if not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"{name} must be numerical.")

    values = np.atleast_1d(
        values.astype(np.complex128)
    )

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            f"{name} must be a nonempty vector."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{name} must contain finite values."
        )

    return values


def validate_abcd(matrix):
    """Validate frequency-indexed ABCD matrices."""

    matrix = np.asarray(
        matrix,
        dtype=np.complex128,
    )

    if (
        matrix.ndim != 3
        or matrix.shape[1:] != (2, 2)
        or matrix.shape[0] == 0
    ):
        raise ValueError(
            "ABCD matrix shape must be (N, 2, 2)."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "ABCD matrices must contain finite values."
        )

    return matrix


def series_matrix(impedance):
    """Create ABCD matrices for a series impedance."""

    impedance = _complex_vector(
        "Impedance",
        impedance,
    )

    matrix = np.zeros(
        (impedance.size, 2, 2),
        dtype=np.complex128,
    )

    matrix[:, 0, 0] = 1.0
    matrix[:, 0, 1] = impedance
    matrix[:, 1, 1] = 1.0

    return matrix


def shunt_matrix(admittance):
    """Create ABCD matrices for a shunt admittance."""

    admittance = _complex_vector(
        "Admittance",
        admittance,
    )

    matrix = np.zeros(
        (admittance.size, 2, 2),
        dtype=np.complex128,
    )

    matrix[:, 0, 0] = 1.0
    matrix[:, 1, 0] = admittance
    matrix[:, 1, 1] = 1.0

    return matrix


def identity_matrix(frequency_count):
    """Create an ideal through-network matrix."""

    if (
        isinstance(frequency_count, (bool, np.bool_))
        or not isinstance(
            frequency_count,
            (int, np.integer),
        )
        or frequency_count <= 0
    ):
        raise ValueError(
            "Frequency count must be a positive integer."
        )

    return np.repeat(
        np.eye(
            2,
            dtype=np.complex128,
        )[None, :, :],
        frequency_count,
        axis=0,
    )


def cascade_matrices(*matrices):
    """Cascade networks in input-to-output order."""

    if not matrices:
        raise ValueError(
            "At least one matrix is required."
        )

    result = validate_abcd(
        matrices[0]
    ).copy()

    for matrix in matrices[1:]:
        matrix = validate_abcd(matrix)

        if matrix.shape != result.shape:
            raise ValueError(
                "All matrices must share the same shape."
            )

        result = np.matmul(
            result,
            matrix,
        )

    return validate_abcd(result)


def abcd_to_s(
    matrix,
    reference_impedance=REFERENCE_IMPEDANCE_OHM,
):
    """Convert ABCD matrices to complex S-parameters.

    Assumes equal, real, positive port impedances.
    Output ordering is [[S11, S12], [S21, S22]].
    """

    matrix = validate_abcd(matrix)

    z0 = _positive_scalar(
        "Reference impedance",
        reference_impedance,
    )

    a = matrix[:, 0, 0]
    b = matrix[:, 0, 1]
    c = matrix[:, 1, 0]
    d = matrix[:, 1, 1]

    denominator = (
        a + b / z0 + c * z0 + d
    )

    if np.any(
        np.abs(denominator)
        <= np.finfo(np.float64).tiny
    ):
        raise ValueError(
            "Singular ABCD-to-S conversion."
        )

    determinant = a * d - b * c

    scattering = np.empty_like(matrix)

    scattering[:, 0, 0] = (
        a + b / z0 - c * z0 - d
    ) / denominator

    scattering[:, 1, 0] = (
        2.0 / denominator
    )

    scattering[:, 0, 1] = (
        2.0 * determinant / denominator
    )

    scattering[:, 1, 1] = (
        -a + b / z0 - c * z0 + d
    ) / denominator

    if not np.all(np.isfinite(scattering)):
        raise ValueError(
            "S-parameter conversion produced invalid values."
        )

    return scattering
