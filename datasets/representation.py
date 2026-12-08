"""Complex RF response representations for machine learning."""

import numpy as np


SUPPORTED_REPRESENTATIONS = (
    "real_imag",
    "magnitude_phase",
    "magnitude",
)


def validate_complex_response(response):

    response = np.asarray(response)

    if response.ndim < 2:
        raise ValueError(
            "Response requires two port axes."
        )

    if response.shape[-2:] != (2, 2):
        raise ValueError(
            "Final response dimensions must be (2, 2)."
        )

    if response.size == 0:
        raise ValueError(
            "Response cannot be empty."
        )

    if not np.issubdtype(
        response.dtype,
        np.number,
    ):
        raise TypeError(
            "Response must be numerical."
        )

    if not np.all(np.isfinite(response)):
        raise ValueError(
            "Response must contain finite values."
        )

    return response.astype(
        np.complex128,
        copy=False,
    )


def encode_response(
    response,
    representation="real_imag",
    dtype=np.float32,
):
    """Convert complex S-parameters into real channels.

    Matrix order:
        S11, S12, S21, S22

    Real/imaginary channel order:
        Re(S11), Re(S12), Re(S21), Re(S22),
        Im(S11), Im(S12), Im(S21), Im(S22)

    Magnitude/phase channel order:
        Four magnitudes followed by four phases in radians.
    """

    response = validate_complex_response(
        response
    )

    if representation not in SUPPORTED_REPRESENTATIONS:
        raise ValueError(
            "Unsupported response representation."
        )

    dtype = np.dtype(dtype)

    if dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise TypeError(
            "Encoding dtype must be float32 or float64."
        )

    flattened = response.reshape(
        *response.shape[:-2],
        4,
    )

    if representation == "real_imag":

        encoded = np.concatenate(
            (
                flattened.real,
                flattened.imag,
            ),
            axis=-1,
        )

    elif representation == "magnitude_phase":

        encoded = np.concatenate(
            (
                np.abs(flattened),
                np.angle(flattened),
            ),
            axis=-1,
        )

    else:

        encoded = np.abs(flattened)

    encoded = encoded.astype(dtype)

    if not np.all(np.isfinite(encoded)):
        raise ValueError(
            "Encoding produced invalid values."
        )

    return encoded


def decode_response(
    encoded,
    representation="real_imag",
):
    """Reconstruct complex S-parameters."""

    encoded = np.asarray(encoded)

    if encoded.dtype.kind != "f":
        raise TypeError(
            "Encoded response must be real floating point."
        )

    if encoded.ndim == 0 or encoded.size == 0:
        raise ValueError(
            "Encoded response cannot be empty."
        )

    if not np.all(np.isfinite(encoded)):
        raise ValueError(
            "Encoded response must contain finite values."
        )

    if representation == "magnitude":
        raise ValueError(
            "Magnitude-only data cannot recover phase."
        )

    if representation not in (
        "real_imag",
        "magnitude_phase",
    ):
        raise ValueError(
            "Unsupported response representation."
        )

    if encoded.shape[-1] != 8:
        raise ValueError(
            "Expected eight encoded response channels."
        )

    encoded = encoded.astype(
        np.float64,
        copy=False,
    )

    first = encoded[..., :4]
    second = encoded[..., 4:]

    if representation == "real_imag":

        response = first + 1j * second

    else:

        if np.any(first < 0):
            raise ValueError(
                "Magnitude cannot be negative."
            )

        response = first * np.exp(
            1j * second
        )

    return response.reshape(
        *encoded.shape[:-1],
        2,
        2,
    )


def representation_error(
    original,
    reconstructed,
):
    """Measure numerical representation round-trip error."""

    original = validate_complex_response(
        original
    )

    reconstructed = validate_complex_response(
        reconstructed
    )

    if original.shape != reconstructed.shape:
        raise ValueError(
            "Response shapes do not match."
        )

    error = np.abs(
        original - reconstructed
    )

    norm = np.linalg.norm(
        original.ravel()
    )

    return {
        "maximum_absolute_error": float(
            error.max()
        ),
        "mean_absolute_error": float(
            error.mean()
        ),
        "rmse": float(
            np.sqrt(
                np.mean(error ** 2)
            )
        ),
        "relative_l2_error": (
            float(
                np.linalg.norm(error.ravel())
                / norm
            )
            if norm > 0
            else None
        ),
    }
