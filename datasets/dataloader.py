"""Reproducible RF PyTorch DataLoader construction."""

import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from .torch_dataset import RFTorchDataset


def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed() % (2 ** 32)
    )

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def validate_integer(
    name,
    value,
    minimum,
):

    if (
        isinstance(value, bool)
        or not isinstance(
            value,
            (int, np.integer),
        )
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer >= {minimum}."
        )

    return int(value)


def create_dataloader(
    dataset,
    batch_size=64,
    seed=42,
    num_workers=0,
    pin_memory=False,
    shuffle=None,
):

    if not isinstance(
        dataset,
        RFTorchDataset,
    ):
        raise TypeError(
            "Expected an RFTorchDataset."
        )

    batch_size = validate_integer(
        "batch_size",
        batch_size,
        1,
    )

    seed = validate_integer(
        "seed",
        seed,
        0,
    )

    if seed >= 2 ** 63:
        raise ValueError(
            "Seed exceeds supported range."
        )

    num_workers = validate_integer(
        "num_workers",
        num_workers,
        0,
    )

    if shuffle is None:

        shuffle = (
            dataset.partition == "train"
        )

    if not isinstance(shuffle, bool):
        raise TypeError(
            "shuffle must be a boolean."
        )

    if (
        shuffle
        and dataset.partition != "train"
    ):
        raise ValueError(
            "Evaluation partitions must not be shuffled."
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=False,
    )


def create_id_dataloaders(
    dataset,
    preprocessor,
    batch_size=64,
    seed=42,
    num_workers=0,
):

    loaders = {}

    for partition in (
        "train",
        "validation",
        "test",
    ):

        torch_dataset = RFTorchDataset(
            dataset,
            preprocessor,
            partition=partition,
        )

        loaders[partition] = (
            create_dataloader(
                torch_dataset,
                batch_size=batch_size,
                seed=seed,
                num_workers=num_workers,
            )
        )

    return loaders


def create_ood_dataloader(
    dataset,
    preprocessor,
    batch_size=64,
    seed=42,
    num_workers=0,
):

    torch_dataset = RFTorchDataset(
        dataset,
        preprocessor,
        partition="ood",
    )

    return create_dataloader(
        torch_dataset,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        shuffle=False,
    )
