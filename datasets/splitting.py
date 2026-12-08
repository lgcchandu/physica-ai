"""Deterministic parameter-set-level dataset splitting."""

from dataclasses import dataclass

import numpy as np

from .sampling import validate_integer


@dataclass(frozen=True)
class DatasetSplit:

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    seed: int

    def __post_init__(self):

        seed = validate_integer("Seed", self.seed)

        object.__setattr__(
            self,
            "seed",
            seed,
        )

        for name in ("train", "validation", "test"):

            values = np.asarray(
                getattr(self, name)
            )

            if values.ndim != 1:
                raise ValueError(
                    "Split indices must be one-dimensional."
                )

            if values.dtype.kind not in "iu":
                raise TypeError(
                    "Split indices must be integers."
                )

            if np.any(values < 0):
                raise ValueError(
                    "Split indices cannot be negative."
                )

            values = values.astype(
                np.int64,
                copy=True,
            )

            if np.unique(values).size != values.size:
                raise ValueError(
                    "Duplicate indices within split."
                )

            values.setflags(write=False)

            object.__setattr__(
                self,
                name,
                values,
            )

        combined = np.concatenate(
            (
                self.train,
                self.validation,
                self.test,
            )
        )

        if np.unique(combined).size != combined.size:
            raise ValueError(
                "Data leakage: overlapping splits."
            )

    @property
    def total_count(self):

        return int(
            self.train.size
            + self.validation.size
            + self.test.size
        )

    def snapshot(self):

        return {
            "seed": self.seed,
            "total_count": self.total_count,
            "train_count": int(self.train.size),
            "validation_count": int(self.validation.size),
            "test_count": int(self.test.size),
            "train": self.train.tolist(),
            "validation": self.validation.tolist(),
            "test": self.test.tolist(),
        }


def create_dataset_split(
    sample_count,
    train_fraction=0.70,
    validation_fraction=0.15,
    test_fraction=0.15,
    seed=43,
):
    """Split independent parameter sets deterministically."""

    sample_count = validate_integer(
        "Sample count",
        sample_count,
        minimum=3,
    )

    seed = validate_integer("Seed", seed)

    fractions = (
        train_fraction,
        validation_fraction,
        test_fraction,
    )

    for value in fractions:

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                "Split fractions cannot be Boolean."
            )

        if not isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError(
                "Split fractions must be numerical."
            )

        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(
                "Split fractions must lie between zero and one."
            )

    if not np.isclose(
        sum(fractions),
        1.0,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "Split fractions must sum to one."
        )

    validation_count = int(
        np.floor(
            sample_count * validation_fraction
        )
    )

    test_count = int(
        np.floor(
            sample_count * test_fraction
        )
    )

    train_count = (
        sample_count
        - validation_count
        - test_count
    )

    if min(
        train_count,
        validation_count,
        test_count,
    ) < 1:
        raise ValueError(
            "Each split must contain at least one sample."
        )

    rng = np.random.default_rng(seed)

    indices = rng.permutation(
        sample_count
    )

    split = DatasetSplit(
        train=np.sort(
            indices[:train_count]
        ),
        validation=np.sort(
            indices[
                train_count:
                train_count + validation_count
            ]
        ),
        test=np.sort(
            indices[
                train_count + validation_count:
            ]
        ),
        seed=seed,
    )

    validate_split(
        split,
        sample_count,
    )

    return split


def validate_split(split, sample_count):
    """Verify complete, disjoint parameter-set coverage."""

    sample_count = validate_integer(
        "Sample count",
        sample_count,
        minimum=1,
    )

    combined = np.concatenate(
        (
            split.train,
            split.validation,
            split.test,
        )
    )

    if combined.size != sample_count:
        raise ValueError(
            "Split does not cover all parameter sets."
        )

    if not np.array_equal(
        np.sort(combined),
        np.arange(sample_count),
    ):
        raise ValueError(
            "Split indices are missing or duplicated."
        )

    return True


def expand_group_indices(
    group_indices,
    responses_per_group,
):
    """Map parameter-set indices to flattened response indices."""

    responses_per_group = validate_integer(
        "Responses per group",
        responses_per_group,
        minimum=1,
    )

    groups = np.asarray(group_indices)

    if groups.ndim != 1:
        raise ValueError(
            "Group indices must be one-dimensional."
        )

    if groups.dtype.kind not in "iu":
        raise TypeError(
            "Group indices must be integers."
        )

    if np.any(groups < 0):
        raise ValueError(
            "Group indices cannot be negative."
        )

    offsets = np.arange(
        responses_per_group,
        dtype=np.int64,
    )

    expanded = (
        groups.astype(np.int64)[:, None]
        * responses_per_group
        + offsets[None, :]
    )

    return expanded.reshape(-1)
