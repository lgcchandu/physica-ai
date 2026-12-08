"""Deterministic categorical RF topology encoding."""

import numpy as np


TOPOLOGY_VOCABULARY = (
    "lowpass",
    "highpass",
    "bandpass",
)


def validate_vocabulary(vocabulary):

    vocabulary = tuple(vocabulary)

    if not vocabulary:
        raise ValueError(
            "Topology vocabulary cannot be empty."
        )

    if len(set(vocabulary)) != len(vocabulary):
        raise ValueError(
            "Duplicate topology names."
        )

    for name in vocabulary:

        if name not in TOPOLOGY_VOCABULARY:
            raise ValueError(
                f"Unsupported topology: {name}"
            )

    return vocabulary


def encode_topology(
    topology,
    vocabulary=TOPOLOGY_VOCABULARY,
):

    vocabulary = validate_vocabulary(
        vocabulary
    )

    if topology not in vocabulary:
        raise ValueError(
            f"Unknown topology: {topology}"
        )

    encoded = np.zeros(
        len(vocabulary),
        dtype=np.float32,
    )

    encoded[
        vocabulary.index(topology)
    ] = 1.0

    return encoded


def encode_topologies(
    topologies,
    vocabulary=TOPOLOGY_VOCABULARY,
):

    topologies = tuple(topologies)

    if not topologies:
        raise ValueError(
            "Expected at least one topology."
        )

    return np.stack(
        [
            encode_topology(
                topology,
                vocabulary,
            )
            for topology in topologies
        ],
        axis=0,
    )


def topology_feature_names(
    vocabulary=TOPOLOGY_VOCABULARY,
):

    vocabulary = validate_vocabulary(
        vocabulary
    )

    return tuple(
        f"topology_{name}"
        for name in vocabulary
    )


def decode_topology(
    encoded,
    vocabulary=TOPOLOGY_VOCABULARY,
):

    vocabulary = validate_vocabulary(
        vocabulary
    )

    encoded = np.asarray(encoded)

    if encoded.shape != (len(vocabulary),):
        raise ValueError(
            "Invalid topology encoding shape."
        )

    if not np.all(
        (encoded == 0) | (encoded == 1)
    ):
        raise ValueError(
            "Expected binary topology encoding."
        )

    if encoded.sum() != 1:
        raise ValueError(
            "Expected exactly one active topology."
        )

    return vocabulary[
        int(np.argmax(encoded))
    ]
