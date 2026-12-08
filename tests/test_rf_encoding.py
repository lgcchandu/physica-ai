"""Regression tests for RF categorical and target encoding."""

import numpy as np
import pytest

from datasets.encoding import (
    TOPOLOGY_VOCABULARY,
    encode_topology,
    encode_topologies,
    decode_topology,
    validate_vocabulary,
    topology_feature_names,
)

from datasets.targets import (
    TARGET_CHANNEL_NAMES,
    encode_complex_response,
    decode_complex_response,
    target_metadata,
)


@pytest.mark.parametrize(
    "topology,expected",
    [
        ("lowpass", [1, 0, 0]),
        ("highpass", [0, 1, 0]),
        ("bandpass", [0, 0, 1]),
    ],
)
def test_topology_encoding(
    topology,
    expected,
):

    encoded = encode_topology(
        topology
    )

    assert encoded.dtype == np.float32

    np.testing.assert_array_equal(
        encoded,
        expected,
    )


@pytest.mark.parametrize(
    "topology",
    TOPOLOGY_VOCABULARY,
)
def test_topology_roundtrip(topology):

    assert decode_topology(
        encode_topology(topology)
    ) == topology


def test_topology_batch():

    encoded = encode_topologies(
        TOPOLOGY_VOCABULARY
    )

    np.testing.assert_array_equal(
        encoded,
        np.eye(3),
    )


def test_topology_feature_names():

    assert topology_feature_names() == (
        "topology_lowpass",
        "topology_highpass",
        "topology_bandpass",
    )


@pytest.mark.parametrize(
    "invalid",
    [
        (),
        ("lowpass", "lowpass"),
        ("unknown",),
    ],
)
def test_invalid_vocabulary(invalid):

    with pytest.raises(ValueError):

        validate_vocabulary(invalid)


@pytest.mark.parametrize(
    "invalid",
    [
        [0, 0, 0],
        [1, 1, 0],
        [0.5, 0.5, 0],
        [1, 0],
        [np.nan, 0, 1],
    ],
)
def test_invalid_topology_decoding(invalid):

    with pytest.raises(ValueError):

        decode_topology(invalid)


def test_unknown_topology():

    with pytest.raises(ValueError):

        encode_topology("unknown")


@pytest.fixture
def complex_response():

    rng = np.random.default_rng(42)

    real = rng.uniform(
        -0.5,
        0.5,
        size=(7, 51, 2, 2),
    )

    imaginary = rng.uniform(
        -0.5,
        0.5,
        size=(7, 51, 2, 2),
    )

    return real + 1j * imaginary


def test_explicit_channel_order():

    response = np.array(
        [
            [
                [1 + 2j, 3 + 4j],
                [5 + 6j, 7 + 8j],
            ]
        ]
    )

    encoded = encode_complex_response(
        response
    )

    np.testing.assert_array_equal(
        encoded,
        [[1, 2, 3, 4, 5, 6, 7, 8]],
    )


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64],
)
def test_target_shape_and_precision(
    complex_response,
    dtype,
):

    encoded = encode_complex_response(
        complex_response,
        dtype=dtype,
    )

    assert encoded.shape == (7, 51, 8)
    assert encoded.dtype == dtype


def test_float64_exact_reconstruction(
    complex_response,
):

    encoded = encode_complex_response(
        complex_response,
        dtype=np.float64,
    )

    restored = decode_complex_response(
        encoded
    )

    assert restored.dtype == np.complex128

    np.testing.assert_array_equal(
        restored,
        complex_response,
    )


def test_float32_reconstruction(
    complex_response,
):

    encoded = encode_complex_response(
        complex_response,
        dtype=np.float32,
    )

    restored = decode_complex_response(
        encoded
    )

    maximum_error = np.max(
        np.abs(
            restored - complex_response
        )
    )

    assert maximum_error <= 1e-7


def test_single_response_shape(
    complex_response,
):

    encoded = encode_complex_response(
        complex_response[0]
    )

    assert encoded.shape == (51, 8)

    assert decode_complex_response(
        encoded
    ).shape == (51, 2, 2)


def test_target_metadata():

    metadata = target_metadata()

    assert metadata["channel_count"] == 8

    assert metadata["channel_names"] == list(
        TARGET_CHANNEL_NAMES
    )

    assert metadata["normalized"] is False


@pytest.mark.parametrize(
    "invalid",
    [
        np.ones((2, 2), dtype=np.complex128),
        np.ones((5, 3, 3), dtype=np.complex128),
        np.ones((5, 2, 2)),
        np.empty((0, 2, 2), dtype=np.complex128),
        np.full((5, 2, 2), np.nan + 1j),
    ],
)
def test_invalid_complex_targets(invalid):

    with pytest.raises(
        (TypeError, ValueError)
    ):

        encode_complex_response(invalid)


@pytest.mark.parametrize(
    "invalid",
    [
        np.ones(8),
        np.ones((5, 7)),
        np.ones((5, 8), dtype=np.complex128),
        np.full((5, 8), np.nan),
        np.empty((0, 8)),
    ],
)
def test_invalid_encoded_targets(invalid):

    with pytest.raises(
        (TypeError, ValueError)
    ):

        decode_complex_response(invalid)


def test_unsupported_target_precision(
    complex_response,
):

    with pytest.raises(ValueError):

        encode_complex_response(
            complex_response,
            dtype=np.float16,
        )
