"""Fundamental RF calculations using SI units."""

import numpy as np


REFERENCE_IMPEDANCE_OHM = 50.0


def _positive_scalar(name, value):
    """Validate a finite, strictly positive real scalar."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} cannot be Boolean.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a real number.")

    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )

    return value


def angular_frequency(frequency_hz):
    """Convert frequency in Hz to angular frequency."""

    frequency = np.asarray(frequency_hz)

    if frequency.dtype.kind not in "iuf":
        raise TypeError(
            "Frequency must contain real numerical values."
        )

    frequency = frequency.astype(np.float64)

    if frequency.size == 0:
        raise ValueError(
            "Frequency cannot be empty."
        )

    if not np.all(np.isfinite(frequency)):
        raise ValueError(
            "Frequency must contain finite values."
        )

    if np.any(frequency <= 0):
        raise ValueError(
            "Frequency must be strictly positive."
        )

    omega = 2.0 * np.pi * frequency

    if not np.all(np.isfinite(omega)):
        raise ValueError(
            "Angular frequency exceeds numerical range."
        )

    return omega


def resistor_impedance(resistance_ohm, frequency_hz):
    """Calculate frequency-independent resistor impedance."""

    resistance = _positive_scalar(
        "Resistance",
        resistance_ohm,
    )

    omega = angular_frequency(frequency_hz)

    return np.full(
        omega.shape,
        resistance,
        dtype=np.complex128,
    )


def inductor_impedance(inductance_h, frequency_hz):
    """Calculate ideal inductor impedance in ohms."""

    inductance = _positive_scalar(
        "Inductance",
        inductance_h,
    )

    omega = angular_frequency(frequency_hz)

    return 1j * omega * inductance


def capacitor_impedance(capacitance_f, frequency_hz):
    """Calculate ideal capacitor impedance in ohms."""

    capacitance = _positive_scalar(
        "Capacitance",
        capacitance_f,
    )

    omega = angular_frequency(frequency_hz)

    return 1.0 / (1j * omega * capacitance)


def lc_resonant_frequency(inductance_h, capacitance_f):
    """Calculate ideal LC natural frequency in Hz."""

    inductance = _positive_scalar(
        "Inductance",
        inductance_h,
    )

    capacitance = _positive_scalar(
        "Capacitance",
        capacitance_f,
    )

    return 1.0 / (
        2.0 * np.pi
        * np.sqrt(inductance * capacitance)
    )


def magnitude_to_db(response, floor_db=-300.0):
    """Convert an amplitude response to decibels."""

    response = np.asarray(response)

    if not np.issubdtype(response.dtype, np.number):
        raise TypeError(
            "Response must contain numerical values."
        )

    if not np.all(np.isfinite(response)):
        raise ValueError(
            "Response must contain finite values."
        )

    if isinstance(floor_db, (bool, np.bool_)):
        raise TypeError("Decibel floor cannot be Boolean.")

    if not isinstance(
        floor_db,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("Decibel floor must be real.")

    if not np.isfinite(floor_db) or floor_db >= 0:
        raise ValueError(
            "Decibel floor must be finite and negative."
        )

    magnitude = np.abs(response)

    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(magnitude)

    return np.maximum(db, floor_db)
