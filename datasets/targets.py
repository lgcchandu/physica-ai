"""Complex RF response target encoding."""

import numpy as np


TARGET_CHANNEL_NAMES = (
    "S11_real",
    "S11_imag",
    "S12_real",
    "S12_imag",
    "S21_real",
    "S21_imag",
    "S22_real",
    "S22_imag",
)


def encode_complex_response(
    response,
    dtype=np.float32,
):

    response = np.asarray(response)

    if (
        response.ndim < 3
        or response.shape[-2:] != (2, 2)
        or response.shape[-3] == 0
        or response.size == 0
    ):
        raise ValueError(
            "Expected complex response shape (..., F, 2, 2)."
        )

    if response.dtype.kind != "c":
        raise TypeError(
            "Expected complex-valued RF responses."
        )

    if not np.all(np.isfinite(response)):
        raise ValueError(
            "Responses must be finite."
        )

    dtype = np.dtype(dtype)

    if dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise ValueError(
            "Unsupported target precision."
        )

    flattened = response.reshape(
        *response.shape[:-2],
        4,
    )

    encoded = np.stack(
        (
            flattened.real,
            flattened.imag,
        ),
        axis=-1,
    )

    encoded = encoded.reshape(
        *response.shape[:-2],
        8,
    )

    encoded = encoded.astype(
        dtype,
        copy=False,
    )

    if not np.all(np.isfinite(encoded)):
        raise ValueError(
            "Target encoding produced nonfinite values."
        )

    return encoded


def decode_complex_response(encoded):

    encoded = np.asarray(encoded)

    if (
        encoded.ndim < 2
        or encoded.shape[-1] != 8
        or encoded.shape[-2] == 0
        or encoded.size == 0
    ):
        raise ValueError(
            "Expected target shape (..., F, 8)."
        )

    if encoded.dtype.kind not in "iuf":
        raise TypeError(
            "Encoded targets must be real-valued."
        )

    if not np.all(np.isfinite(encoded)):
        raise ValueError(
            "Encoded targets must be finite."
        )

    encoded = encoded.astype(
        np.float64,
        copy=False,
    )

    paired = encoded.reshape(
        *encoded.shape[:-1],
        4,
        2,
    )

    complex_values = (
        paired[..., 0]
        + 1j * paired[..., 1]
    )

    return complex_values.reshape(
        *encoded.shape[:-1],
        2,
        2,
    ).astype(
        np.complex128,
        copy=False,
    )


def target_metadata():

    return {
        "representation": "real_imaginary",
        "training_dtype": "float32",
        "reference_dtype": "complex128",
        "channel_count": 8,
        "channel_names": list(
            TARGET_CHANNEL_NAMES
        ),
        "normalized": False,
    }
