"""Independent circuit-network reference using scikit-rf."""

import numpy as np
import skrf as rf

from skrf.circuit import Circuit

from .fundamentals import (
    REFERENCE_IMPEDANCE_OHM,
    _positive_scalar,
)

from .simulator import validate_frequency_grid
from .topologies import build_circuit


def simulate_skrf_reference(
    topology,
    parameters,
    frequency_hz,
    reference_impedance=REFERENCE_IMPEDANCE_OHM,
):
    """Assemble a passive network using scikit-rf Circuit."""

    frequencies = validate_frequency_grid(
        frequency_hz
    )

    z0 = _positive_scalar(
        "Reference impedance",
        reference_impedance,
    )

    frequency = rf.Frequency.from_f(
        frequencies,
        unit="hz",
    )

    medium = rf.media.DefinedGammaZ0(
        frequency=frequency,
        z0=z0,
        z0_port=z0,
    )

    input_port = Circuit.Port(
        frequency,
        name="input_port",
        z0=z0,
    )

    output_port = Circuit.Port(
        frequency,
        name="output_port",
        z0=z0,
    )

    components = build_circuit(
        topology,
        parameters,
    )

    connections = []
    current_node = [(input_port, 0)]

    for index, component in enumerate(components):

        name = f"component_{index}"

        if component.kind == "resistor":

            network = medium.resistor(
                component.value,
                name=name,
            )

        elif component.kind == "inductor":

            network = medium.inductor(
                component.value,
                name=name,
            )

        else:

            network = medium.capacitor(
                component.value,
                name=name,
            )

        if component.connection == "series":

            current_node.append(
                (network, 0)
            )

            connections.append(
                current_node
            )

            current_node = [
                (network, 1)
            ]

        else:

            ground = Circuit.Ground(
                frequency,
                name=f"ground_{index}",
                z0=z0,
            )

            current_node.append(
                (network, 0)
            )

            connections.append(
                [
                    (network, 1),
                    (ground, 0),
                ]
            )

    current_node.append(
        (output_port, 0)
    )

    connections.append(
        current_node
    )

    circuit = Circuit(connections)

    scattering = np.asarray(
        circuit.network.s,
        dtype=np.complex128,
    )

    if scattering.shape != (
        frequencies.size,
        2,
        2,
    ):
        raise ValueError(
            "Unexpected reference response shape."
        )

    if not np.all(np.isfinite(scattering)):
        raise ValueError(
            "Reference solver produced invalid values."
        )

    return scattering


def compare_reference(
    candidate,
    reference,
):
    """Calculate numerical agreement between solvers."""

    candidate = np.asarray(
        candidate,
        dtype=np.complex128,
    )

    reference = np.asarray(
        reference,
        dtype=np.complex128,
    )

    if candidate.shape != reference.shape:
        raise ValueError(
            "Candidate and reference shapes differ."
        )

    if candidate.size == 0:
        raise ValueError(
            "Responses cannot be empty."
        )

    if (
        not np.all(np.isfinite(candidate))
        or not np.all(np.isfinite(reference))
    ):
        raise ValueError(
            "Responses must contain finite values."
        )

    difference = candidate - reference

    absolute_error = np.abs(difference)

    reference_norm = np.linalg.norm(
        reference.ravel()
    )

    relative_l2 = (
        np.linalg.norm(difference.ravel())
        / reference_norm
        if reference_norm > 0
        else None
    )

    return {
        "element_count": int(candidate.size),
        "maximum_absolute_error": float(
            np.max(absolute_error)
        ),
        "mean_absolute_error": float(
            np.mean(absolute_error)
        ),
        "rmse": float(
            np.sqrt(
                np.mean(absolute_error ** 2)
            )
        ),
        "relative_l2_error": (
            float(relative_l2)
            if relative_l2 is not None
            else None
        ),
    }
