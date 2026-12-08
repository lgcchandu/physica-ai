"""Regression tests for RF PyTorch data infrastructure."""

import numpy as np
import pytest
import torch

from datasets.preprocessing import RFPreprocessor

from datasets.torch_dataset import (
    RFTorchDataset,
)

from datasets.dataloader import (
    create_dataloader,
    create_id_dataloaders,
    create_ood_dataloader,
)

from datasets.targets import (
    decode_complex_response,
)

from test_rf_preprocessing import dataset


@pytest.fixture
def processor(dataset):

    return RFPreprocessor.fit(dataset)


@pytest.mark.parametrize(
    "partition,count",
    [
        ("train", 42),
        ("validation", 9),
        ("test", 9),
    ],
)
def test_partition_sample_counts(
    dataset,
    processor,
    partition,
    count,
):

    samples = RFTorchDataset(
        dataset,
        processor,
        partition=partition,
    )

    assert len(samples) == count


def test_sample_shapes(dataset, processor):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    sample = samples[0]

    assert sample["inputs"].shape == (9,)
    assert sample["targets"].shape == (11, 8)

    assert sample["inputs"].dtype == torch.float32
    assert sample["targets"].dtype == torch.float32


def test_sample_topology_order(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    for index in range(3):

        sample = samples[index]

        assert sample["topology_index"] == index

        expected = np.eye(
            3,
            dtype=np.float32,
        )[index]

        np.testing.assert_array_equal(
            sample["inputs"][-3:].numpy(),
            expected,
        )


def test_reference_reconstruction(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    for index in range(len(samples)):

        restored = decode_complex_response(
            samples[index]["targets"].numpy()
        )

        reference = samples.reference_response(
            index
        )

        assert np.max(
            np.abs(restored - reference)
        ) <= 1e-7


def test_design_partition_isolation(
    dataset,
    processor,
):

    partitions = {}

    for partition in (
        "train",
        "validation",
        "test",
    ):

        samples = RFTorchDataset(
            dataset,
            processor,
            partition=partition,
        )

        partitions[partition] = {
            samples[index]["design_index"]
            for index in range(len(samples))
        }

    assert not (
        partitions["train"]
        & partitions["validation"]
    )

    assert not (
        partitions["train"]
        & partitions["test"]
    )

    assert not (
        partitions["validation"]
        & partitions["test"]
    )

    assert len(
        set.union(*partitions.values())
    ) == dataset.design_count


def test_sample_mutation_isolated(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    original = samples[0]["inputs"].clone()

    changed = samples[0]["inputs"]

    changed[:] = 999.0

    assert torch.equal(
        samples[0]["inputs"],
        original,
    )


def test_invalid_partition(
    dataset,
    processor,
):

    with pytest.raises(ValueError):

        RFTorchDataset(
            dataset,
            processor,
            partition="unknown",
        )


def test_id_ood_partition_rejected(
    dataset,
    processor,
):

    with pytest.raises(ValueError):

        RFTorchDataset(
            dataset,
            processor,
            partition="ood",
        )


def test_ood_training_rejected(
    dataset,
    processor,
):

    dataset.metadata[
        "evaluation_only"
    ] = True

    dataset.split = None

    with pytest.raises(ValueError):

        RFTorchDataset(
            dataset,
            processor,
            partition="train",
        )


def test_ood_evaluation_allowed(
    dataset,
    processor,
):

    dataset.metadata[
        "evaluation_only"
    ] = True

    dataset.split = None

    loader = create_ood_dataloader(
        dataset,
        processor,
        batch_size=8,
    )

    assert len(loader.dataset) == 60


def test_out_of_range_sample(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    with pytest.raises(IndexError):

        samples[len(samples)]


def test_negative_index(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    assert torch.equal(
        samples[-1]["inputs"],
        samples[len(samples) - 1]["inputs"],
    )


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


def test_deterministic_batch_order(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    first = create_dataloader(
        samples,
        batch_size=8,
        seed=42,
    )

    second = create_dataloader(
        samples,
        batch_size=8,
        seed=42,
    )

    assert collect_order(first) == collect_order(second)


def test_different_training_seeds(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    first = create_dataloader(
        samples,
        seed=42,
    )

    second = create_dataloader(
        samples,
        seed=43,
    )

    assert collect_order(first) != collect_order(second)


def test_complete_epoch_coverage(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    loader = create_dataloader(
        samples,
        batch_size=8,
    )

    order = collect_order(loader)

    assert len(order) == len(samples)
    assert len(set(order)) == len(samples)


def test_incomplete_batch_preserved(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    loader = create_dataloader(
        samples,
        batch_size=8,
    )

    sizes = [
        batch["inputs"].shape[0]
        for batch in loader
    ]

    assert sizes == [8, 8, 8, 8, 8, 2]


def test_evaluation_order(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
        partition="validation",
    )

    loader = create_dataloader(
        samples,
        batch_size=4,
    )

    expected = [
        (design, topology)
        for design in dataset.split.validation
        for topology in range(3)
    ]

    assert collect_order(loader) == expected


def test_evaluation_shuffle_rejected(
    dataset,
    processor,
):

    samples = RFTorchDataset(
        dataset,
        processor,
        partition="test",
    )

    with pytest.raises(ValueError):

        create_dataloader(
            samples,
            shuffle=True,
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 1.5, True],
)
def test_invalid_batch_size(
    dataset,
    processor,
    batch_size,
):

    samples = RFTorchDataset(
        dataset,
        processor,
    )

    with pytest.raises(ValueError):

        create_dataloader(
            samples,
            batch_size=batch_size,
        )


def test_all_id_loaders(
    dataset,
    processor,
):

    loaders = create_id_dataloaders(
        dataset,
        processor,
        batch_size=8,
    )

    assert set(loaders) == {
        "train",
        "validation",
        "test",
    }

    assert len(loaders["train"].dataset) == 42
    assert len(loaders["validation"].dataset) == 9
    assert len(loaders["test"].dataset) == 9
