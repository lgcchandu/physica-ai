"""Radio-frequency circuit simulation domain."""

from .fundamentals import (
    REFERENCE_IMPEDANCE_OHM,
    angular_frequency,
    resistor_impedance,
    inductor_impedance,
    capacitor_impedance,
    lc_resonant_frequency,
    magnitude_to_db,
)

from .abcd import (
    series_matrix,
    shunt_matrix,
    identity_matrix,
    cascade_matrices,
    abcd_to_s,
)

from .components import CircuitComponent

from .topologies import (
    SUPPORTED_TOPOLOGIES,
    build_circuit,
)

from .simulator import (
    RFCircuitDomain,
    logarithmic_frequency_grid,
    simulate_components,
)

from .validation import (
    passivity_metrics,
    reciprocity_metrics,
    port_power_metrics,
    validate_physical_response,
)

__all__ = [
    "REFERENCE_IMPEDANCE_OHM",
    "angular_frequency",
    "resistor_impedance",
    "inductor_impedance",
    "capacitor_impedance",
    "lc_resonant_frequency",
    "magnitude_to_db",
    "series_matrix",
    "shunt_matrix",
    "identity_matrix",
    "cascade_matrices",
    "abcd_to_s",
    "CircuitComponent",
    "SUPPORTED_TOPOLOGIES",
    "build_circuit",
    "RFCircuitDomain",
    "logarithmic_frequency_grid",
    "simulate_components",
    "passivity_metrics",
    "reciprocity_metrics",
    "port_power_metrics",
    "validate_physical_response",
]
