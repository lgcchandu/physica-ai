"""Regression tests for frozen feature normalization."""

import numpy as np
import pytest

from datasets.normalization import (
    StandardNormalizer,
)


@pytest.fixture
def training_features():

    return np.array(
        [
            [1.0, 10.0, 100.0],
            [2.0, 20.0, 200.0],
            [3.0, 30.0, 300.0],
            [4.0, 40.0, 400.0],
        ],
        dtype=np.float64,
    )


def test_training_mean(training_features):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    np.testing.assert_allclose(
        normalizer.mean,
        training_features.mean(axis=0),
    )


def test_training_scale(training_features):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    np.testing.assert_allclose(
        normalizer.scale,
        training_features.std(axis=0),
    )


def test_standardized_mean(training_features):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    transformed = normalizer.transform(
        training_features
    )

    np.testing.assert_allclose(
        transformed.mean(axis=0),
        0.0,
        atol=1e-12,
    )


def test_standardized_variance(
    training_features,
):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    transformed = normalizer.transform(
        training_features
    )

    np.testing.assert_allclose(
        transformed.std(axis=0),
        1.0,
        atol=1e-12,
    )


def test_inverse_transformation(
    training_features,
):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    restored = normalizer.inverse_transform(
        normalizer.transform(
            training_features
        )
    )

    np.testing.assert_allclose(
        restored,
        training_features,
        rtol=1e-12,
        atol=1e-12,
    )


def test_constant_feature():

    values = np.array(
        [
            [1.0, 7.0],
            [2.0, 7.0],
            [3.0, 7.0],
        ]
    )

    normalizer = StandardNormalizer.fit(
        values
    )

    assert normalizer.constant_mask[1]
    assert normalizer.scale[1] == 1.0

    transformed = normalizer.transform(
        values
    )

    np.testing.assert_array_equal(
        transformed[:, 1],
        np.zeros(3),
    )


def test_ood_transformation_not_clipped():

    normalizer = StandardNormalizer.fit(
        [[1.0], [2.0], [3.0]]
    )

    transformed = normalizer.transform(
        [[100.0]]
    )

    assert transformed[0, 0] > 10.0


def test_transform_does_not_refit(
    training_features,
):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    before = normalizer.snapshot()

    normalizer.transform(
        [[1000.0, 2000.0, 3000.0]]
    )

    assert normalizer.snapshot() == before


def test_statistics_read_only(
    training_features,
):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    assert not normalizer.mean.flags.writeable
    assert not normalizer.scale.flags.writeable
    assert not normalizer.constant_mask.flags.writeable

    with pytest.raises(ValueError):

        normalizer.mean[0] = 100.0


def test_snapshot_roundtrip(
    training_features,
):

    original = StandardNormalizer.fit(
        training_features
    )

    restored = StandardNormalizer.from_snapshot(
        original.snapshot()
    )

    assert restored.snapshot() == original.snapshot()

    np.testing.assert_array_equal(
        restored.transform(training_features),
        original.transform(training_features),
    )


def test_training_count(training_features):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    assert normalizer.training_count == 4
    assert normalizer.feature_count == 3


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [1.0, 2.0],
        np.empty((0, 3)),
        np.empty((3, 0)),
        [[np.nan]],
        [[np.inf]],
        [[1 + 2j]],
        [["1"]],
        [[True]],
    ],
)
def test_invalid_training_features(invalid):

    with pytest.raises(
        (TypeError, ValueError)
    ):

        StandardNormalizer.fit(invalid)


def test_transform_dimension_mismatch(
    training_features,
):

    normalizer = StandardNormalizer.fit(
        training_features
    )

    with pytest.raises(ValueError):

        normalizer.transform(
            [[1.0, 2.0]]
        )


def test_invalid_serialized_scale(
    training_features,
):

    snapshot = StandardNormalizer.fit(
        training_features
    ).snapshot()

    snapshot["scale"][0] = 0.0

    with pytest.raises(ValueError):

        StandardNormalizer.from_snapshot(
            snapshot
        )


def test_invalid_serialized_method(
    training_features,
):

    snapshot = StandardNormalizer.fit(
        training_features
    ).snapshot()

    snapshot["method"] = "unknown"

    with pytest.raises(ValueError):

        StandardNormalizer.from_snapshot(
            snapshot
        )
