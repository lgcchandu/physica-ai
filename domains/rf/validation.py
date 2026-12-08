"""Physical consistency validation for RF responses."""

import numpy as np


def validate_scattering(scattering):

    scattering = np.asarray(
        scattering,
        dtype=np.complex128,
    )

    if (
        scattering.ndim != 3
        or scattering.shape[1:] != (2, 2)
        or scattering.shape[0] == 0
    ):
        raise ValueError(
            "Scattering shape must be (N, 2, 2)."
        )

    if not np.all(np.isfinite(scattering)):
        raise ValueError(
            "Scattering parameters must be finite."
        )

    return scattering


def validate_tolerance(tolerance):

    if isinstance(tolerance, (bool, np.bool_)):
        raise TypeError(
            "Tolerance cannot be Boolean."
        )

    if not isinstance(
        tolerance,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(
            "Tolerance must be a real number."
        )

    tolerance = float(tolerance)

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "Tolerance must be finite and nonnegative."
        )

    return tolerance


def passivity_metrics(
    scattering,
    tolerance=1e-9,
):
    """Evaluate passivity using singular values."""

    scattering = validate_scattering(
        scattering
    )

    tolerance = validate_tolerance(
        tolerance
    )

    singular_values = np.linalg.svd(
        scattering,
        compute_uv=False,
    )

    maximum = singular_values[:, 0]

    violations = maximum > (
        1.0 + tolerance
    )

    excess = np.maximum(
        maximum - 1.0,
        0.0,
    )

    return {
        "frequency_count": int(maximum.size),
        "maximum_singular_value": float(
            np.max(maximum)
        ),
        "maximum_passivity_excess": float(
            np.max(excess)
        ),
        "violation_count": int(
            np.count_nonzero(violations)
        ),
        "violation_fraction": float(
            np.mean(violations)
        ),
        "is_passive": bool(
            not np.any(violations)
        ),
        "tolerance": tolerance,
    }


def reciprocity_metrics(
    scattering,
    tolerance=1e-9,
):
    """Evaluate S12 and S21 agreement."""

    scattering = validate_scattering(
        scattering
    )

    tolerance = validate_tolerance(
        tolerance
    )

    error = np.abs(
        scattering[:, 0, 1]
        - scattering[:, 1, 0]
    )

    violations = error > tolerance

    return {
        "maximum_reciprocity_error": float(
            np.max(error)
        ),
        "mean_reciprocity_error": float(
            np.mean(error)
        ),
        "violation_count": int(
            np.count_nonzero(violations)
        ),
        "violation_fraction": float(
            np.mean(violations)
        ),
        "is_reciprocal": bool(
            not np.any(violations)
        ),
        "tolerance": tolerance,
    }


def port_power_metrics(
    scattering,
    tolerance=1e-9,
):
    """Evaluate outgoing power for individual port excitation."""

    scattering = validate_scattering(
        scattering
    )

    tolerance = validate_tolerance(
        tolerance
    )

    outgoing_power = np.sum(
        np.abs(scattering) ** 2,
        axis=1,
    )

    violations = outgoing_power > (
        1.0 + tolerance
    )

    return {
        "maximum_outgoing_power": float(
            np.max(outgoing_power)
        ),
        "minimum_absorbed_power": float(
            np.min(1.0 - outgoing_power)
        ),
        "violation_count": int(
            np.count_nonzero(violations)
        ),
        "is_power_consistent": bool(
            not np.any(violations)
        ),
        "tolerance": tolerance,
    }


def validate_physical_response(
    scattering,
    tolerance=1e-9,
):
    """Return combined physical consistency metrics."""

    passivity = passivity_metrics(
        scattering,
        tolerance,
    )

    reciprocity = reciprocity_metrics(
        scattering,
        tolerance,
    )

    power = port_power_metrics(
        scattering,
        tolerance,
    )

    return {
        "passivity": passivity,
        "reciprocity": reciprocity,
        "port_power": power,
        "is_physically_consistent": bool(
            passivity["is_passive"]
            and reciprocity["is_reciprocal"]
            and power["is_power_consistent"]
        ),
    }
