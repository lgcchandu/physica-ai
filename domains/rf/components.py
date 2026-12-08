"""Reusable passive RF circuit components."""

from dataclasses import dataclass

import numpy as np

from .abcd import (
    series_matrix,
    shunt_matrix,
)

from .fundamentals import (
    _positive_scalar,
    resistor_impedance,
    inductor_impedance,
    capacitor_impedance,
)


SUPPORTED_COMPONENTS = (
    "resistor",
    "inductor",
    "capacitor",
)

SUPPORTED_CONNECTIONS = (
    "series",
    "shunt",
)


@dataclass(frozen=True)
class CircuitComponent:
    """An ideal passive component using SI units."""

    kind: str
    value: float
    connection: str = "series"

    def __post_init__(self):

        if self.kind not in SUPPORTED_COMPONENTS:
            raise ValueError(
                f"Unsupported component: {self.kind}"
            )

        if self.connection not in SUPPORTED_CONNECTIONS:
            raise ValueError(
                f"Unsupported connection: {self.connection}"
            )

        value = _positive_scalar(
            self.kind,
            self.value,
        )

        object.__setattr__(
            self,
            "value",
            value,
        )

    @property
    def unit(self):

        units = {
            "resistor": "ohm",
            "inductor": "H",
            "capacitor": "F",
        }

        return units[self.kind]

    def impedance(self, frequency_hz):
        """Calculate component impedance."""

        functions = {
            "resistor": resistor_impedance,
            "inductor": inductor_impedance,
            "capacitor": capacitor_impedance,
        }

        impedance = functions[self.kind](
            self.value,
            frequency_hz,
        )

        if not np.all(np.isfinite(impedance)):
            raise ValueError(
                "Component impedance is not finite."
            )

        return impedance

    def abcd(self, frequency_hz):
        """Generate component transmission matrices."""

        impedance = self.impedance(
            frequency_hz
        )

        if self.connection == "series":
            return series_matrix(impedance)

        if np.any(impedance == 0):
            raise ValueError(
                "Cannot invert zero shunt impedance."
            )

        admittance = 1.0 / impedance

        return shunt_matrix(admittance)

    def snapshot(self):
        """Return serializable component metadata."""

        return {
            "kind": self.kind,
            "value": self.value,
            "connection": self.connection,
            "unit": self.unit,
        }
