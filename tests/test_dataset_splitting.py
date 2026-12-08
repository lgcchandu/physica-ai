"""Regression tests for leakage-resistant dataset splitting."""

import numpy as np
import pytest

from datasets.splitting import (
    DatasetSplit,
    create_dataset_split,
    validate_split,
    expand_group_indices,
)


def test_full_dataset_split_counts():

    split = create_dataset_split(4096)

    assert split.train.size == 2868
    assert split.validation.size == 614
    assert split.test.size == 614
    assert split.total_count == 4096


def test_split_reproducibility():

    first = create_dataset_split(
        128,
        seed=43,
    )

    second = create_dataset_split(
        128,
        seed=43,
    )

    for name in ("train", "validation", "test"):

        np.testing.assert_array_equal(
            getattr(first, name),
            getattr(second, name),
        )


def test_split_seed_changes_assignment():

    first = create_dataset_split(
        128,
        seed=43,
    )

    second = create_dataset_split(
        128,
        seed=44,
    )

    assert not np.array_equal(
        first.train,
        second.train,
    )


def test_complete_split_coverage():

    split = create_dataset_split(128)

    assert validate_split(split, 128)


def test_no_group_overlap():

    split = create_dataset_split(128)

    assert np.intersect1d(
        split.train,
        split.validation,
    ).size == 0

    assert np.intersect1d(
        split.train,
        split.test,
    ).size == 0

    assert np.intersect1d(
        split.validation,
        split.test,
    ).size == 0


def test_expand_group_indices():

    expanded = expand_group_indices(
        np.array([0, 2, 4]),
        responses_per_group=3,
    )

    np.testing.assert_array_equal(
        expanded,
        [0, 1, 2, 6, 7, 8, 12, 13, 14],
    )


def test_cross_topology_split_isolation():

    split = create_dataset_split(128)

    train = expand_group_indices(
        split.train,
        3,
    )

    validation = expand_group_indices(
        split.validation,
        3,
    )

    test = expand_group_indices(
        split.test,
        3,
    )

    assert np.intersect1d(
        train,
        validation,
    ).size == 0

    assert np.intersect1d(
        train,
        test,
    ).size == 0

    assert np.intersect1d(
        validation,
        test,
    ).size == 0

    combined = np.concatenate(
        [train, validation, test]
    )

    np.testing.assert_array_equal(
        np.sort(combined),
        np.arange(384),
    )


def test_detect_overlapping_splits():

    with pytest.raises(ValueError):

        DatasetSplit(
            train=np.array([0, 1]),
            validation=np.array([1, 2]),
            test=np.array([3]),
            seed=43,
        )


def test_detect_duplicate_indices():

    with pytest.raises(ValueError):

        DatasetSplit(
            train=np.array([0, 0]),
            validation=np.array([1]),
            test=np.array([2]),
            seed=43,
        )


def test_detect_negative_indices():

    with pytest.raises(ValueError):

        DatasetSplit(
            train=np.array([-1, 0]),
            validation=np.array([1]),
            test=np.array([2]),
            seed=43,
        )


def test_detect_missing_indices():

    split = DatasetSplit(
        train=np.array([0]),
        validation=np.array([2]),
        test=np.array([3]),
        seed=43,
    )

    with pytest.raises(ValueError):
        validate_split(split, 4)


def test_detect_out_of_range_indices():

    split = DatasetSplit(
        train=np.array([0]),
        validation=np.array([1]),
        test=np.array([5]),
        seed=43,
    )

    with pytest.raises(ValueError):
        validate_split(split, 3)


def test_invalid_split_fractions():

    with pytest.raises(ValueError):

        create_dataset_split(
            128,
            train_fraction=0.8,
            validation_fraction=0.2,
            test_fraction=0.2,
        )


def test_insufficient_samples():

    with pytest.raises(ValueError):
        create_dataset_split(3)


def test_split_indices_read_only():

    split = create_dataset_split(32)

    assert not split.train.flags.writeable
    assert not split.validation.flags.writeable
    assert not split.test.flags.writeable


def test_invalid_group_index_type():

    with pytest.raises(TypeError):

        expand_group_indices(
            np.array([0.5, 1.5]),
            3,
        )


def test_invalid_responses_per_group():

    with pytest.raises(ValueError):

        expand_group_indices(
            np.array([0, 1]),
            0,
        )


def test_split_snapshot():

    split = create_dataset_split(128)

    snapshot = split.snapshot()

    assert snapshot["total_count"] == 128
    assert snapshot["seed"] == 43

    assert (
        snapshot["train_count"]
        + snapshot["validation_count"]
        + snapshot["test_count"]
        == 128
    )
