"""Partition-aware PyTorch datasets for RF surrogates."""

import numpy as np
import torch

from torch.utils.data import Dataset

from .preprocessing import (
    RFPreprocessor,
    validate_parameter_order,
)

from .targets import (
    encode_complex_response,
)


SUPPORTED_PARTITIONS = (
    "train",
    "validation",
    "test",
    "ood",
)


class RFTorchDataset(Dataset):
    """Expose one RF circuit response per sample."""

    def __init__(
        self,
        dataset,
        preprocessor,
        partition="train",
    ):

        if not isinstance(
            preprocessor,
            RFPreprocessor,
        ):
            raise TypeError(
                "Expected an RFPreprocessor."
            )

        if partition not in SUPPORTED_PARTITIONS:
            raise ValueError(
                f"Unsupported partition: {partition}"
            )

        validate_parameter_order(
            dataset
        )

        evaluation_only = dataset.metadata.get(
            "evaluation_only",
            False,
        )

        if evaluation_only:

            if partition != "ood":
                raise ValueError(
                    "OOD datasets are evaluation-only."
                )

            if dataset.split is not None:
                raise ValueError(
                    "Unexpected OOD split assignments."
                )

            indices = np.arange(
                dataset.design_count,
                dtype=np.int64,
            )

        else:

            if partition == "ood":
                raise ValueError(
                    "ID dataset cannot use OOD partition."
                )

            if dataset.split is None:
                raise ValueError(
                    "Missing ID split assignments."
                )

            preprocessor.verify_training_source(
                dataset
            )

            indices = getattr(
                dataset.split,
                partition,
            )

        indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        if indices.size == 0:
            raise ValueError(
                "Selected partition is empty."
            )

        if (
            indices.ndim != 1
            or np.any(indices < 0)
            or np.any(
                indices >= dataset.design_count
            )
            or np.unique(indices).size
            != indices.size
        ):
            raise ValueError(
                "Invalid partition indices."
            )

        self.dataset = dataset
        self.preprocessor = preprocessor
        self.partition = partition

        self.design_indices = indices.copy()

        self.design_indices.setflags(
            write=False
        )

        self.topologies = tuple(
            dataset.topologies
        )

        if not self.topologies:
            raise ValueError(
                "Dataset has no topologies."
            )

        self.topology_count = len(
            self.topologies
        )

        parameters = dataset.parameters[
            self.design_indices
        ]

        self.features = np.stack(
            [
                preprocessor.transform(
                    parameters,
                    topology,
                )
                for topology in self.topologies
            ],
            axis=1,
        )

        self.features.setflags(
            write=False
        )

    def __len__(self):

        return (
            self.design_indices.size
            * self.topology_count
        )

    def __getitem__(self, index):

        if (
            isinstance(index, bool)
            or not isinstance(
                index,
                (int, np.integer),
            )
        ):
            raise TypeError(
                "Sample index must be an integer."
            )

        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(
                "RF sample index out of range."
            )

        local_design, topology_index = divmod(
            int(index),
            self.topology_count,
        )

        design_index = int(
            self.design_indices[
                local_design
            ]
        )

        inputs = self.features[
            local_design,
            topology_index,
        ].copy()

        reference = self.dataset.responses[
            design_index,
            topology_index,
        ]

        targets = encode_complex_response(
            reference,
            dtype=np.float32,
        )

        return {
            "inputs": torch.from_numpy(
                inputs
            ),
            "targets": torch.from_numpy(
                targets
            ),
            "design_index": design_index,
            "topology_index": topology_index,
        }

    @property
    def input_dimension(self):

        return (
            self.preprocessor.input_dimension
        )

    @property
    def target_shape(self):

        return (
            self.dataset.frequency_count,
            8,
        )

    def reference_response(self, index):

        if index < 0 or index >= len(self):
            raise IndexError(
                "RF sample index out of range."
            )

        local_design, topology_index = divmod(
            int(index),
            self.topology_count,
        )

        design_index = int(
            self.design_indices[
                local_design
            ]
        )

        return self.dataset.responses[
            design_index,
            topology_index,
        ].copy()

    def snapshot(self):

        return {
            "partition": self.partition,
            "design_count": int(
                self.design_indices.size
            ),
            "sample_count": len(self),
            "topologies": list(
                self.topologies
            ),
            "input_dimension": (
                self.input_dimension
            ),
            "target_shape": list(
                self.target_shape
            ),
            "input_dtype": "float32",
            "target_dtype": "float32",
            "preprocessor_sha256": (
                self.preprocessor.fingerprint
            ),
        }
