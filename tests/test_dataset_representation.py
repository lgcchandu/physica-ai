"""Regression tests for complex RF response encoding."""

import numpy as np
import pytest

from datasets.representation import (
    encode_response,
    decode_response,
    representation_error,
)


@pytest.fixture
def response():

    rng = np.random.default_rng(42)

    real = rng.uniform(
        -0.5,
        0.5,
        size=(4, 3, 21, 2, 2),
    )

    imaginary = rng.uniform(
        -0.5,
        0.5,
        size=real.shape,
    )

    return real + 1j * imaginary


@pytest.mark.parametrize(
    "representation,channels",
    [
        ("real_imag", 8),
        ("magnitude_phase", 8),
        ("magnitude", 4),
    ],
)
def test_encoding_shape(
    response,
    representation,
    channels,
):

    encoded = encode_response(
        response,
        representation,
    )

    assert encoded.shape == (
        4, 3, 21, channels
    )


@pytest.mark.parametrize(
    "representation",
    ["real_imag", "magnitude_phase"],
)
@pytest.mark.parametrize(
    "dtype,tolerance",
    [
        (np.float32, 5e-7),
        (np.float64, 1e-14),
    ],
)
def test_roundtrip(
    response,
    representation,
    dtype,
    tolerance,
):

    encoded = encode_response(
        response,
        representation,
        dtype,
    )

    reconstructed = decode_response(
        encoded,
        representation,
    )

    assert encoded.dtype == dtype

    assert reconstructed.shape == response.shape

    assert reconstructed.dtype == np.complex128

    np.testing.assert_allclose(
        reconstructed,
        response,
        atol=tolerance,
        rtol=0,
    )


def test_channel_order():

    response = np.array(
        [
            [
                [1 + 5j, 2 + 6j],
                [3 + 7j, 4 + 8j],
            ]
        ]
    )

    encoded = encode_response(
        response,
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        encoded[0],
        [1, 2, 3, 4, 5, 6, 7, 8],
    )


def test_magnitude_only(response):

    encoded = encode_response(
        response,
        representation="magnitude",
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        encoded,
        np.abs(response).reshape(
            4, 3, 21, 4
        ),
    )


def test_magnitude_only_not_reversible(response):

    encoded = encode_response(
        response,
        representation="magnitude",
    )

    with pytest.raises(ValueError):

        decode_response(
            encoded,
            representation="magnitude",
        )


def test_exact_float64_real_imag(response):

    encoded = encode_response(
        response,
        dtype=np.float64,
    )

    reconstructed = decode_response(encoded)

    np.testing.assert_array_equal(
        reconstructed,
        response,
    )


def test_zero_response_roundtrip():

    response = np.zeros(
        (3, 2, 2),
        dtype=np.complex128,
    )

    encoded = encode_response(
        response,
        representation="magnitude_phase",
    )

    reconstructed = decode_response(
        encoded,
        representation="magnitude_phase",
    )

    np.testing.assert_array_equal(
        reconstructed,
        response,
    )


def test_exact_representation_error(response):

    metrics = representation_error(
        response,
        response,
    )

    assert metrics["maximum_absolute_error"] == 0
    assert metrics["mean_absolute_error"] == 0
    assert metrics["rmse"] == 0
    assert metrics["relative_l2_error"] == 0


def test_zero_reference_norm():

    response = np.zeros(
        (2, 2),
        dtype=np.complex128,
    )

    metrics = representation_error(
        response,
        response,
    )

    assert metrics["relative_l2_error"] is None


def test_invalid_response_shape():

    with pytest.raises(ValueError):
        encode_response(
            np.ones((3, 4))
        )


def test_invalid_response_values():

    response = np.full(
        (2, 2),
        np.nan,
    )

    with pytest.raises(ValueError):
        encode_response(response)


def test_invalid_encoding_dtype(response):

    with pytest.raises(TypeError):
        encode_response(
            response,
            dtype=np.int64,
        )


def test_invalid_encoded_channels():

    with pytest.raises(ValueError):
        decode_response(
            np.ones((3, 7))
        )


def test_negative_magnitude():

    encoded = np.ones((1, 8))

    encoded[0, 0] = -1

    with pytest.raises(ValueError):
        decode_response(
            encoded,
            representation="magnitude_phase",
        )


def test_invalid_representation(response):

    with pytest.raises(ValueError):
        encode_response(
            response,
            representation="unsupported",
        )
