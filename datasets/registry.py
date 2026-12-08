"""Verified scientific dataset registry and loading."""

import json
from pathlib import Path

from .serialization import (
    load_dataset,
    dataset_fingerprint,
)

from .validation import (
    validate_dataset_structure,
    validate_dataset_splits,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REGISTRY = (
    ROOT / "configs/rf_dataset_registry.json"
)


def load_registry(path=DEFAULT_REGISTRY):
    """Load the registered full dataset identities."""

    registry = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    if registry["schema_version"] != "1.0":
        raise ValueError(
            "Unsupported dataset registry schema."
        )

    if registry["experiment_id"] != "RF-DATASET-V1":
        raise ValueError(
            "Unexpected dataset experiment."
        )

    return registry


def load_registered_dataset(
    root,
    name="in_distribution",
    registry_path=DEFAULT_REGISTRY,
    purpose="evaluation",
):
    """Load a dataset and enforce its registered identity."""

    if purpose not in (
        "training",
        "evaluation",
    ):
        raise ValueError(
            "Unsupported dataset loading purpose."
        )

    registry = load_registry(
        registry_path
    )

    if name not in registry["datasets"]:
        raise ValueError(
            f"Unregistered dataset: {name}"
        )

    expected = registry["datasets"][name]

    if (
        purpose == "training"
        and expected["evaluation_only"]
    ):
        raise ValueError(
            "Evaluation-only datasets cannot be "
            "loaded for training."
        )

    dataset = load_dataset(
        Path(root) / name,
        verify=True,
    )

    validate_dataset_structure(dataset)
    validate_dataset_splits(dataset)

    fingerprint = dataset_fingerprint(
        dataset
    )

    if fingerprint != expected["sha256"]:
        raise ValueError(
            f"Registered fingerprint mismatch: {name}"
        )

    if dataset.design_count != expected["design_count"]:
        raise ValueError(
            "Registered design count mismatch."
        )

    if dataset.response_count != expected["response_count"]:
        raise ValueError(
            "Registered response count mismatch."
        )

    evaluation_only = dataset.metadata.get(
        "evaluation_only",
        False,
    )

    if evaluation_only != expected["evaluation_only"]:
        raise ValueError(
            "Dataset evaluation policy mismatch."
        )

    if purpose == "training" and dataset.split is None:
        raise ValueError(
            "Training dataset requires split assignments."
        )

    return dataset
