"""Reproducible training-only RF preprocessing."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis import training_design_indices

from .features import (
    RAW_FEATURE_NAMES,
    build_features,
    feature_names,
)

from .normalization import (
    StandardNormalizer,
)

from .encoding import (
    TOPOLOGY_VOCABULARY,
    validate_vocabulary,
    encode_topology,
    topology_feature_names,
)

from .serialization import dataset_fingerprint
from .targets import target_metadata


SCHEMA_VERSION = "1.0"


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint_json(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def validate_parameter_order(dataset):

    if (
        tuple(dataset.parameter_names)
        != RAW_FEATURE_NAMES
    ):
        raise ValueError(
            "Unexpected physical parameter order."
        )


def training_indices_fingerprint(indices):

    indices = np.asarray(
        indices,
        dtype=np.int64,
    )

    return fingerprint_json(
        indices.tolist()
    )


@dataclass(frozen=True)
class RFPreprocessor:

    feature_set: str
    normalizer: StandardNormalizer
    topology_vocabulary: tuple
    source_dataset_sha256: str
    training_indices_sha256: str

    def __post_init__(self):

        names = feature_names(
            self.feature_set
        )

        vocabulary = validate_vocabulary(
            self.topology_vocabulary
        )

        if (
            len(names)
            != self.normalizer.feature_count
        ):
            raise ValueError(
                "Normalizer feature dimension mismatch."
            )

        for fingerprint in (
            self.source_dataset_sha256,
            self.training_indices_sha256,
        ):

            if (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(
                    char not in "0123456789abcdef"
                    for char in fingerprint
                )
            ):
                raise ValueError(
                    "Invalid SHA-256 fingerprint."
                )

        object.__setattr__(
            self,
            "topology_vocabulary",
            vocabulary,
        )

    @classmethod
    def fit(
        cls,
        dataset,
        feature_set="physics",
    ):

        validate_parameter_order(
            dataset
        )

        indices = training_design_indices(
            dataset
        )

        parameters = dataset.parameters[
            indices
        ]

        features = build_features(
            parameters,
            feature_set,
        )

        normalizer = StandardNormalizer.fit(
            features
        )

        vocabulary = tuple(
            TOPOLOGY_VOCABULARY
        )

        if not set(
            dataset.topologies
        ).issubset(vocabulary):
            raise ValueError(
                "Unsupported dataset topology."
            )

        return cls(
            feature_set=feature_set,
            normalizer=normalizer,
            topology_vocabulary=vocabulary,
            source_dataset_sha256=(
                dataset_fingerprint(dataset)
            ),
            training_indices_sha256=(
                training_indices_fingerprint(
                    indices
                )
            ),
        )

    @property
    def input_feature_names(self):

        return (
            *feature_names(
                self.feature_set
            ),
            *topology_feature_names(
                self.topology_vocabulary
            ),
        )

    @property
    def input_dimension(self):

        return len(
            self.input_feature_names
        )

    def verify_training_source(
        self,
        dataset,
    ):

        validate_parameter_order(dataset)

        indices = training_design_indices(
            dataset
        )

        if (
            dataset_fingerprint(dataset)
            != self.source_dataset_sha256
        ):
            raise ValueError(
                "Training source fingerprint mismatch."
            )

        if (
            training_indices_fingerprint(indices)
            != self.training_indices_sha256
        ):
            raise ValueError(
                "Training split fingerprint mismatch."
            )

        if (
            indices.size
            != self.normalizer.training_count
        ):
            raise ValueError(
                "Training count mismatch."
            )

        return True

    def transform(
        self,
        parameters,
        topology,
    ):

        physical_features = build_features(
            parameters,
            self.feature_set,
        )

        normalized = (
            self.normalizer.transform(
                physical_features
            )
        )

        encoded = encode_topology(
            topology,
            self.topology_vocabulary,
        )

        categorical = np.broadcast_to(
            encoded,
            (
                normalized.shape[0],
                encoded.size,
            ),
        )

        features = np.concatenate(
            (
                normalized,
                categorical,
            ),
            axis=1,
        ).astype(np.float32)

        if not np.all(
            np.isfinite(features)
        ):
            raise ValueError(
                "Preprocessing produced nonfinite inputs."
            )

        return features

    def snapshot(self):

        return {
            "schema_version": SCHEMA_VERSION,
            "feature_set": self.feature_set,
            "fit_scope": "training_only",
            "input_dimension": (
                self.input_dimension
            ),
            "input_feature_names": list(
                self.input_feature_names
            ),
            "input_dtype": "float32",
            "topology_vocabulary": list(
                self.topology_vocabulary
            ),
            "normalizer": (
                self.normalizer.snapshot()
            ),
            "source_dataset_sha256": (
                self.source_dataset_sha256
            ),
            "training_indices_sha256": (
                self.training_indices_sha256
            ),
            "target": target_metadata(),
        }

    @property
    def fingerprint(self):

        return fingerprint_json(
            self.snapshot()
        )

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "preprocessor": self.snapshot(),
            "sha256": self.fingerprint,
        }

        temporary = path.with_name(
            path.name + ".tmp"
        )

        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(path)

        return path

    @classmethod
    def load(cls, path):

        payload = json.loads(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

        snapshot = payload["preprocessor"]

        if (
            fingerprint_json(snapshot)
            != payload["sha256"]
        ):
            raise ValueError(
                "Preprocessor fingerprint mismatch."
            )

        if (
            snapshot["schema_version"]
            != SCHEMA_VERSION
        ):
            raise ValueError(
                "Unsupported preprocessing schema."
            )

        if (
            snapshot["fit_scope"]
            != "training_only"
        ):
            raise ValueError(
                "Invalid preprocessing fit scope."
            )

        preprocessor = cls(
            feature_set=snapshot["feature_set"],
            normalizer=(
                StandardNormalizer.from_snapshot(
                    snapshot["normalizer"]
                )
            ),
            topology_vocabulary=tuple(
                snapshot["topology_vocabulary"]
            ),
            source_dataset_sha256=(
                snapshot["source_dataset_sha256"]
            ),
            training_indices_sha256=(
                snapshot["training_indices_sha256"]
            ),
        )

        if preprocessor.snapshot() != snapshot:
            raise ValueError(
                "Inconsistent preprocessing metadata."
            )

        return preprocessor
