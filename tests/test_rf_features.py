"""Regression tests for RF physical feature engineering."""

import numpy as np
import pytest

from datasets.features import (
    build_features,
    derive_physical_features,
    feature_names,
    feature_metadata,
    validate_parameters,
)


@pytest.fixture
def parameters():

    return np.array(
        [
            [10.0, 100e-9, 100e-12],
            [25.0, 200e-9, 50e-12],
            [50.0, 300e-9, 200e-12],
        ],
        dtype=np.float64,
    )


def test_raw_features(parameters):

    actual = build_features(
        parameters,
        "raw",
    )

    np.testing.assert_array_equal(
        actual,
        parameters,
    )

    assert not np.shares_memory(
        actual,
        parameters,
    )


def test_log_features(parameters):

    np.testing.assert_allclose(
        build_features(parameters, "log"),
        np.log10(parameters),
    )


def test_characteristic_frequency():

    parameters = np.array(
        [[10.0, 100e-9, 100e-12]]
    )

    derived = derive_physical_features(
        parameters
    )

    assert derived[0, 0] == pytest.approx(
        50.329212104e6,
        rel=1e-9,
    )


def test_characteristic_impedance():

    parameters = np.array(
        [[10.0, 100e-9, 100e-12]]
    )

    derived = derive_physical_features(
        parameters
    )

    assert derived[0, 1] == pytest.approx(
        np.sqrt(1000.0)
    )


def test_series_quality_factor():

    parameters = np.array(
        [[10.0, 100e-9, 100e-12]]
    )

    derived = derive_physical_features(
        parameters
    )

    assert derived[0, 2] == pytest.approx(
        np.sqrt(1000.0) / 10.0
    )


def test_physics_feature_values(parameters):

    features = build_features(
        parameters,
        "physics",
    )

    expected = np.log10(
        np.column_stack(
            (
                parameters,
                derive_physical_features(
                    parameters
                ),
            )
        )
    )

    np.testing.assert_allclose(
        features,
        expected,
    )


@pytest.mark.parametrize(
    "feature_set,dimension",
    [
        ("raw", 3),
        ("log", 3),
        ("physics", 6),
    ],
)
def test_feature_dimensions(
    parameters,
    feature_set,
    dimension,
):

    features = build_features(
        parameters,
        feature_set,
    )

    assert features.shape == (
        3,
        dimension,
    )

    assert len(
        feature_names(feature_set)
    ) == dimension


@pytest.mark.parametrize(
    "feature_set",
    ["raw", "log", "physics"],
)
def test_feature_metadata(feature_set):

    metadata = feature_metadata(
        feature_set
    )

    assert metadata["feature_set"] == feature_set
    assert metadata["uses_response_targets"] is False
    assert metadata["requires_fitting"] is False


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [10.0, 100e-9, 100e-12],
        [[10.0, 100e-9]],
        [[0.0, 100e-9, 100e-12]],
        [[-10.0, 100e-9, 100e-12]],
        [[10.0, 0.0, 100e-12]],
        [[10.0, 100e-9, -100e-12]],
        [[np.nan, 100e-9, 100e-12]],
        [[np.inf, 100e-9, 100e-12]],
        [["10", "20", "30"]],
        [[1 + 2j, 2, 3]],
        [[True, False, True]],
    ],
)
def test_invalid_parameters(invalid):

    with pytest.raises(
        (TypeError, ValueError)
    ):

        validate_parameters(invalid)


def test_unknown_feature_set(parameters):

    with pytest.raises(ValueError):

        build_features(
            parameters,
            "unknown",
        )


def test_logarithmic_physical_relationships(
    parameters,
):

    features = build_features(
        parameters,
        "physics",
    )

    log_r = features[:, 0]
    log_l = features[:, 1]
    log_c = features[:, 2]

    np.testing.assert_allclose(
        features[:, 3],
        -np.log10(2 * np.pi)
        - 0.5 * (log_l + log_c),
    )

    np.testing.assert_allclose(
        features[:, 4],
        0.5 * (log_l - log_c),
    )

    np.testing.assert_allclose(
        features[:, 5],
        0.5 * (log_l - log_c) - log_r,
    )
