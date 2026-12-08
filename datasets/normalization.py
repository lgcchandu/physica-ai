"""Training-only feature normalization."""

from dataclasses import dataclass

import numpy as np


def validate_matrix(values):

    values = np.asarray(values)

    if values.dtype.kind not in "iuf":
        raise TypeError(
            "Expected real numerical values."
        )

    values = values.astype(
        np.float64,
        copy=False,
    )

    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] == 0
    ):
        raise ValueError(
            "Expected a nonempty feature matrix."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Features must be finite."
        )

    return values


@dataclass(frozen=True)
class StandardNormalizer:
    """Frozen training feature statistics."""

    mean: np.ndarray
    scale: np.ndarray
    constant_mask: np.ndarray
    training_count: int

    def __post_init__(self):

        mean = np.array(
            self.mean,
            dtype=np.float64,
            copy=True,
        )

        scale = np.array(
            self.scale,
            dtype=np.float64,
            copy=True,
        )

        mask = np.array(
            self.constant_mask,
            dtype=bool,
            copy=True,
        )

        if (
            mean.ndim != 1
            or mean.size == 0
            or scale.shape != mean.shape
            or mask.shape != mean.shape
        ):
            raise ValueError(
                "Invalid normalization statistics."
            )

        if not np.all(np.isfinite(mean)):
            raise ValueError("Nonfinite mean.")

        if not np.all(np.isfinite(scale)):
            raise ValueError("Nonfinite scale.")

        if np.any(scale <= 0):
            raise ValueError(
                "Normalization scales must be positive."
            )

        if (
            isinstance(self.training_count, bool)
            or not isinstance(
                self.training_count,
                (int, np.integer),
            )
            or self.training_count < 1
        ):
            raise ValueError(
                "Invalid training count."
            )

        mean.setflags(write=False)
        scale.setflags(write=False)
        mask.setflags(write=False)

        object.__setattr__(
            self, "mean", mean
        )

        object.__setattr__(
            self, "scale", scale
        )

        object.__setattr__(
            self, "constant_mask", mask
        )

    @classmethod
    def fit(cls, training_features):

        values = validate_matrix(
            training_features
        )

        mean = values.mean(axis=0)
        standard_deviation = values.std(axis=0)

        constant_mask = (
            standard_deviation == 0.0
        )

        scale = np.where(
            constant_mask,
            1.0,
            standard_deviation,
        )

        return cls(
            mean=mean,
            scale=scale,
            constant_mask=constant_mask,
            training_count=values.shape[0],
        )

    @property
    def feature_count(self):

        return self.mean.size

    def transform(self, features):

        values = validate_matrix(features)

        if values.shape[1] != self.feature_count:
            raise ValueError(
                "Feature dimension mismatch."
            )

        normalized = (
            values - self.mean
        ) / self.scale

        if not np.all(
            np.isfinite(normalized)
        ):
            raise ValueError(
                "Normalization produced nonfinite values."
            )

        return normalized

    def inverse_transform(self, features):

        values = validate_matrix(features)

        if values.shape[1] != self.feature_count:
            raise ValueError(
                "Feature dimension mismatch."
            )

        restored = (
            values * self.scale
        ) + self.mean

        if not np.all(np.isfinite(restored)):
            raise ValueError(
                "Inverse transformation failed."
            )

        return restored

    def snapshot(self):

        return {
            "method": "standardization",
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "constant_mask": (
                self.constant_mask.tolist()
            ),
            "training_count": int(
                self.training_count
            ),
            "feature_count": int(
                self.feature_count
            ),
            "variance_ddof": 0,
        }

    @classmethod
    def from_snapshot(cls, snapshot):

        if snapshot["method"] != "standardization":
            raise ValueError(
                "Unsupported normalization method."
            )

        if snapshot["variance_ddof"] != 0:
            raise ValueError(
                "Unsupported variance convention."
            )

        normalizer = cls(
            mean=snapshot["mean"],
            scale=snapshot["scale"],
            constant_mask=snapshot["constant_mask"],
            training_count=snapshot["training_count"],
        )

        if (
            normalizer.feature_count
            != snapshot["feature_count"]
        ):
            raise ValueError(
                "Invalid serialized feature count."
            )

        return normalizer
