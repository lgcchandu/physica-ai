"""Parameterized passive RF circuit topologies."""

from .components import CircuitComponent
from .fundamentals import _positive_scalar


SUPPORTED_TOPOLOGIES = (
    "lowpass",
    "highpass",
    "bandpass",
)

REQUIRED_PARAMETERS = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)


def validate_topology(topology):

    if topology not in SUPPORTED_TOPOLOGIES:
        raise ValueError(
            f"Unsupported topology: {topology}"
        )


def validate_circuit_parameters(parameters):

    expected = set(REQUIRED_PARAMETERS)
    received = set(parameters)

    missing = expected - received
    unexpected = received - expected

    if missing:
        raise ValueError(
            f"Missing parameters: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected parameters: {sorted(unexpected)}"
        )

    return {
        name: _positive_scalar(
            name,
            parameters[name],
        )
        for name in REQUIRED_PARAMETERS
    }


def build_circuit(topology, parameters):
    """Build an ordered tuple of circuit components."""

    validate_topology(topology)

    parameters = validate_circuit_parameters(
        parameters
    )

    r = parameters["resistance_ohm"]
    l = parameters["inductance_h"]
    c = parameters["capacitance_f"]

    resistor = CircuitComponent(
        "resistor",
        r,
        "series",
    )

    if topology == "lowpass":

        return (
            resistor,
            CircuitComponent(
                "inductor",
                l,
                "series",
            ),
            CircuitComponent(
                "capacitor",
                c,
                "shunt",
            ),
        )

    if topology == "highpass":

        return (
            resistor,
            CircuitComponent(
                "capacitor",
                c,
                "series",
            ),
            CircuitComponent(
                "inductor",
                l,
                "shunt",
            ),
        )

    return (
        resistor,
        CircuitComponent(
            "inductor",
            l,
            "series",
        ),
        CircuitComponent(
            "capacitor",
            c,
            "series",
        ),
    )
