"""Physics-based passive RF circuit simulator."""

from typing import Mapping

import numpy as np

from domains.base import (
    PhysicalDomain,
    SimulationResult,
)

from .abcd import (
    abcd_to_s,
    cascade_matrices,
)

from .components import CircuitComponent

from .fundamentals import (
    REFERENCE_IMPEDANCE_OHM,
    _positive_scalar,
    angular_frequency,
)

from .topologies import (
    build_circuit,
    validate_topology,
    validate_circuit_parameters,
)


def validate_frequency_grid(frequency_hz):
    """Validate a strictly increasing frequency grid."""

    frequency = np.asarray(frequency_hz)

    if frequency.ndim != 1:
        raise ValueError(
            "Frequency grid must be one-dimensional."
        )

    angular_frequency(frequency)

    frequency = frequency.astype(
        np.float64,
        copy=True,
    )

    if np.any(np.diff(frequency) <= 0):
        raise ValueError(
            "Frequencies must be strictly increasing."
        )

    return frequency


def logarithmic_frequency_grid(
    minimum_hz=1e6,
    maximum_hz=1e9,
    points=201,
):
    """Generate a logarithmically spaced frequency grid."""

    minimum_hz = _positive_scalar(
        "Minimum frequency",
        minimum_hz,
    )

    maximum_hz = _positive_scalar(
        "Maximum frequency",
        maximum_hz,
    )

    if maximum_hz <= minimum_hz:
        raise ValueError(
            "Maximum frequency must exceed minimum."
        )

    if (
        isinstance(points, (bool, np.bool_))
        or not isinstance(
            points,
            (int, np.integer),
        )
        or points < 2
    ):
        raise ValueError(
            "At least two frequency points are required."
        )

    return validate_frequency_grid(
        np.geomspace(
            minimum_hz,
            maximum_hz,
            points,
        )
    )


def simulate_components(
    components,
    frequency_hz,
    reference_impedance=REFERENCE_IMPEDANCE_OHM,
):
    """Simulate an arbitrary cascade of passive components."""

    frequency = validate_frequency_grid(
        frequency_hz
    )

    components = tuple(components)

    if not components:
        raise ValueError(
            "Circuit cannot be empty."
        )

    if not all(
        isinstance(component, CircuitComponent)
        for component in components
    ):
        raise TypeError(
            "All elements must be CircuitComponent objects."
        )

    matrices = [
        component.abcd(frequency)
        for component in components
    ]

    network = cascade_matrices(*matrices)

    return abcd_to_s(
        network,
        reference_impedance,
    )


class RFCircuitDomain(PhysicalDomain):
    """Parameterized RF circuit simulation domain."""

    def __init__(
        self,
        topology="lowpass",
        reference_impedance=REFERENCE_IMPEDANCE_OHM,
    ):

        validate_topology(topology)

        self.topology = topology

        self.reference_impedance = _positive_scalar(
            "Reference impedance",
            reference_impedance,
        )

    @property
    def name(self):
        return "rf"

    def validate_parameters(
        self,
        parameters: Mapping[str, float],
    ) -> None:

        validate_circuit_parameters(parameters)

    def simulate(
        self,
        parameters: Mapping[str, float],
        coordinates: np.ndarray,
    ) -> SimulationResult:

        parameters = validate_circuit_parameters(
            parameters
        )

        frequency = validate_frequency_grid(
            coordinates
        )

        components = build_circuit(
            self.topology,
            parameters,
        )

        scattering = simulate_components(
            components,
            frequency,
            self.reference_impedance,
        )

        return SimulationResult(
            domain=self.name,
            coordinates=frequency,
            response=scattering,
            parameters=parameters,
            coordinate_unit="Hz",
            response_unit="dimensionless",
        )

    def snapshot(self):

        return {
            "domain": self.name,
            "topology": self.topology,
            "reference_impedance_ohm": (
                self.reference_impedance
            ),
            "solver": "vectorized_abcd",
            "precision": "complex128",
            "measurement_type": "numerical_simulation",
            "component_model": "ideal_lumped_passive",
            "s_parameter_order": [
                ["S11", "S12"],
                ["S21", "S22"],
            ],
        }
