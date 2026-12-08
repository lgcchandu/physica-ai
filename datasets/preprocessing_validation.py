"""Numerical and partition audits for RF preprocessing."""

import hashlib
import math

import numpy as np
import torch

from .analysis import training_design_indices
from .features import build_features
from .preprocessing import RFPreprocessor
from .torch_dataset import RFTorchDataset
from .dataloader import create_dataloader
from .targets import decode_complex_response


def require(condition, message):

    if not condition:
        raise ValueError(message)


def validate_normalization(
    dataset,
    processor,
    mean_tolerance=1e-10,
    std_tolerance=1e-10,
):

    processor.verify_training_source(dataset)

    indices = training_design_indices(dataset)

    features = build_features(
        dataset.parameters[indices],
        processor.feature_set,
    )

    normalizer = processor.normalizer

    normalized = normalizer.transform(features)

    means = normalized.mean(axis=0)
    deviations = normalized.std(axis=0)

    expected_deviations = np.where(
        normalizer.constant_mask,
        0.0,
        1.0,
    )

    maximum_mean_error = float(
        np.max(np.abs(means))
    )

    maximum_std_error = float(
        np.max(
            np.abs(
                deviations - expected_deviations
            )
        )
    )

    restored = normalizer.inverse_transform(
        normalized
    )

    inverse_error = float(
        np.max(np.abs(restored - features))
    )

    require(
        maximum_mean_error <= mean_tolerance,
        "Training mean tolerance exceeded.",
    )

    require(
        maximum_std_error <= std_tolerance,
        "Training standard deviation tolerance exceeded.",
    )

    require(
        np.allclose(
            restored,
            features,
            atol=1e-12,
            rtol=1e-12,
        ),
        "Normalization inverse transformation failed.",
    )

    require(
        np.array_equal(
            normalizer.mean,
            features.mean(axis=0),
        ),
        "Normalizer mean does not match training data.",
    )

    expected_scale = np.where(
        features.std(axis=0) == 0,
        1.0,
        features.std(axis=0),
    )

    require(
        np.array_equal(
            normalizer.scale,
            expected_scale,
        ),
        "Normalizer scale does not match training data.",
    )

    return {
        "passed": True,
        "feature_set": processor.feature_set,
        "training_design_count": int(indices.size),
        "physical_feature_count": features.shape[1],
        "input_dimension": processor.input_dimension,
        "normalized_mean": means.tolist(),
        "normalized_std": deviations.tolist(),
        "maximum_mean_error": maximum_mean_error,
        "maximum_std_error": maximum_std_error,
        "maximum_inverse_error": inverse_error,
        "constant_feature_count": int(
            normalizer.constant_mask.sum()
        ),
    }


def validate_partition_isolation(dataset):

    require(
        dataset.split is not None,
        "ID dataset requires split assignments.",
    )

    partitions = {
        name: set(
            getattr(dataset.split, name).tolist()
        )
        for name in (
            "train",
            "validation",
            "test",
        )
    }

    overlap = (
        len(
            partitions["train"]
            & partitions["validation"]
        )
        + len(
            partitions["train"]
            & partitions["test"]
        )
        + len(
            partitions["validation"]
            & partitions["test"]
        )
    )

    covered = set.union(
        *partitions.values()
    )

    require(
        overlap == 0,
        "Physical design partition overlap detected.",
    )

    require(
        covered == set(
            range(dataset.design_count)
        ),
        "Incomplete design partition coverage.",
    )

    return {
        "passed": True,
        "overlap_count": overlap,
        "covered_design_count": len(covered),
        "partition_design_counts": {
            name: len(indices)
            for name, indices in partitions.items()
        },
    }


def order_fingerprint(order):

    array = np.asarray(
        order,
        dtype="<i8",
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def collect_order(loader):

    order = []

    for batch in loader:

        order.extend(
            zip(
                batch["design_index"].tolist(),
                batch["topology_index"].tolist(),
            )
        )

    return order


def validate_dataloader(
    dataset,
    processor,
    partition,
    batch_size=64,
    seed=42,
    num_workers=0,
    reconstruction_tolerance=1e-7,
):

    samples = RFTorchDataset(
        dataset,
        processor,
        partition=partition,
    )

    loader = create_dataloader(
        samples,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
    )

    expected_order = [
        (int(design), topology)
        for design in samples.design_indices
        for topology in range(
            samples.topology_count
        )
    ]

    expected_identities = set(
        expected_order
    )

    order = []
    batch_sizes = []

    maximum_error = 0.0
    squared_error = 0.0
    absolute_error = 0.0
    complex_elements = 0

    for batch in loader:

        inputs = batch["inputs"]
        targets = batch["targets"]

        require(
            inputs.dtype == torch.float32,
            "Unexpected input dtype.",
        )

        require(
            targets.dtype == torch.float32,
            "Unexpected target dtype.",
        )

        require(
            inputs.ndim == 2
            and inputs.shape[1]
            == processor.input_dimension,
            "Unexpected input dimensions.",
        )

        require(
            tuple(targets.shape[1:])
            == samples.target_shape,
            "Unexpected target dimensions.",
        )

        require(
            bool(torch.isfinite(inputs).all()),
            "Nonfinite model inputs.",
        )

        require(
            bool(torch.isfinite(targets).all()),
            "Nonfinite model targets.",
        )

        designs = batch[
            "design_index"
        ].numpy()

        topologies = batch[
            "topology_index"
        ].numpy()

        identities = list(
            zip(
                designs.tolist(),
                topologies.tolist(),
            )
        )

        order.extend(identities)

        batch_sizes.append(
            int(inputs.shape[0])
        )

        for row, (design, topology) in enumerate(
            identities
        ):

            expected_input = processor.transform(
                dataset.parameters[
                    design:design + 1
                ],
                dataset.topologies[topology],
            )[0]

            require(
                np.array_equal(
                    inputs[row].numpy(),
                    expected_input,
                ),
                "Input and design identity mismatch.",
            )

        restored = decode_complex_response(
            targets.numpy()
        )

        reference = dataset.responses[
            designs,
            topologies,
        ]

        errors = np.abs(
            restored - reference
        )

        maximum_error = max(
            maximum_error,
            float(errors.max()),
        )

        squared_error += float(
            np.sum(errors ** 2)
        )

        absolute_error += float(
            errors.sum()
        )

        complex_elements += errors.size

    require(
        len(order) == len(samples),
        "Incorrect DataLoader sample count.",
    )

    require(
        len(set(order)) == len(order),
        "Duplicate DataLoader samples.",
    )

    require(
        set(order) == expected_identities,
        "Incorrect DataLoader sample coverage.",
    )

    require(
        maximum_error <= reconstruction_tolerance,
        "Target reconstruction tolerance exceeded.",
    )

    require(
        len(batch_sizes)
        == math.ceil(len(samples) / batch_size),
        "Incorrect batch count.",
    )

    if partition != "train":

        require(
            order == expected_order,
            "Evaluation sample order changed.",
        )

    second_loader = create_dataloader(
        samples,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
    )

    second_order = collect_order(
        second_loader
    )

    require(
        order == second_order,
        "DataLoader reproducibility failed.",
    )

    return {
        "passed": True,
        "partition": partition,
        "sample_count": len(samples),
        "design_count": int(
            samples.design_indices.size
        ),
        "batch_count": len(batch_sizes),
        "batch_size": batch_size,
        "last_batch_size": batch_sizes[-1],
        "input_dimension": (
            processor.input_dimension
        ),
        "target_shape": list(
            samples.target_shape
        ),
        "duplicate_sample_count": 0,
        "complete_sample_coverage": True,
        "deterministic_order": True,
        "order_sha256": order_fingerprint(
            order
        ),
        "complex_element_count": int(
            complex_elements
        ),
        "maximum_reconstruction_error": (
            maximum_error
        ),
        "mean_reconstruction_error": (
            absolute_error / complex_elements
        ),
        "reconstruction_rmse": float(
            np.sqrt(
                squared_error / complex_elements
            )
        ),
    }


def validate_serialization(
    dataset,
    processor,
    output_path,
):

    path = processor.save(
        output_path
    )

    restored = RFPreprocessor.load(path)

    require(
        restored.fingerprint
        == processor.fingerprint,
        "Preprocessor fingerprint mismatch.",
    )

    require(
        restored.snapshot()
        == processor.snapshot(),
        "Preprocessor metadata mismatch.",
    )

    indices = training_design_indices(
        dataset
    )

    parameters = dataset.parameters[
        indices
    ]

    for topology in dataset.topologies:

        original = processor.transform(
            parameters,
            topology,
        )

        reloaded = restored.transform(
            parameters,
            topology,
        )

        require(
            np.array_equal(
                original,
                reloaded,
            ),
            "Serialized transformation mismatch.",
        )

    return {
        "passed": True,
        "fingerprint": processor.fingerprint,
        "snapshot_equal": True,
        "transformation_equal": True,
        "verified_training_design_count": int(
            indices.size
        ),
    }
