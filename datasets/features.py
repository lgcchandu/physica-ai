"""Physics-derived RF machine learning input features."""

import numpy as np


SUPPORTED_FEATURE_SETS = (
    "raw",
    "log",
    "physics",
)

RAW_FEATURE_NAMES = (
    "resistance_ohm",
    "inductance_h",
    "capacitance_f",
)

LOG_FEATURE_NAMES = (
    "log10_resistance_ohm",
    "log10_inductance_h",
    "log10_capacitance_f",
)

PHYSICS_FEATURE_NAMES = (
    *LOG_FEATURE_NAMES,
    "log10_lc_frequency_hz",
    "log10_lc_impedance_ohm",
    "log10_series_quality_factor",
)


def validate_parameters(parameters):

    parameters = np.asarray(
        parameters
    )

    if parameters.dtype.kind not in "iuf":
        raise TypeError(
            "Physical parameters must be real numbers."
        )

    parameters = parameters.astype(
        np.float64,
        copy=False,
    )

    if (
        parameters.ndim != 2
        or parameters.shape[1] != 3
        or parameters.shape[0] == 0
    ):
        raise ValueError(
            "Expected parameter matrix with shape (N, 3)."
        )

    if not np.all(
        np.isfinite(parameters)
    ):
        raise ValueError(
            "Parameters must be finite."
        )

    if np.any(parameters <= 0):
        raise ValueError(
            "RF parameters must be positive."
        )

    return parameters


def derive_physical_features(parameters):
    """Calculate ideal RLC physical descriptors."""

    parameters = validate_parameters(
        parameters
    )

    resistance = parameters[:, 0]
    inductance = parameters[:, 1]
    capacitance = parameters[:, 2]

    characteristic_frequency = (
        1.0
        / (
            2.0
            * np.pi
            * np.sqrt(
                inductance * capacitance
            )
        )
    )

    characteristic_impedance = np.sqrt(
        inductance / capacitance
    )

    series_quality_factor = (
        characteristic_impedance
        / resistance
    )

    derived = np.column_stack(
        (
            characteristic_frequency,
            characteristic_impedance,
            series_quality_factor,
        )
    )

    if not np.all(
        np.isfinite(derived)
    ):
        raise ValueError(
            "Derived physical features are nonfinite."
        )

    if np.any(derived <= 0):
        raise ValueError(
            "Derived physical features must be positive."
        )

    return derived


def feature_names(feature_set):

    if feature_set == "raw":
        return RAW_FEATURE_NAMES

    if feature_set == "log":
        return LOG_FEATURE_NAMES

    if feature_set == "physics":
        return PHYSICS_FEATURE_NAMES

    raise ValueError(
        f"Unsupported feature set: {feature_set}"
    )


def build_features(
    parameters,
    feature_set="physics",
):
    """Construct deterministic RF model input features."""

    parameters = validate_parameters(
        parameters
    )

    if feature_set == "raw":

        features = parameters.copy()

    elif feature_set == "log":

        features = np.log10(
            parameters
        )

    elif feature_set == "physics":

        derived = derive_physical_features(
            parameters
        )

        features = np.log10(
            np.column_stack(
                (
                    parameters,
                    derived,
                )
            )
        )

    else:

        raise ValueError(
            f"Unsupported feature set: {feature_set}"
        )

    if not np.all(
        np.isfinite(features)
    ):
        raise ValueError(
            "Feature construction produced nonfinite values."
        )

    return features


def feature_metadata(feature_set):

    names = feature_names(
        feature_set
    )

    return {
        "feature_set": feature_set,
        "feature_names": list(names),
        "feature_count": len(names),
        "parameter_order": list(
            RAW_FEATURE_NAMES
        ),
        "uses_response_targets": False,
        "requires_fitting": False,
        "physical_assumptions": (
            "ideal lumped RLC descriptors"
        ),
    }
