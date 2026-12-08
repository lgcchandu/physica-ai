"""RF dataset serialization and reproducibility fingerprints."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .rf_dataset import RFDataset
from .splitting import DatasetSplit


def canonical_json(data):

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def write_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def update_array_hash(digest, name, array):
    """Hash array identity, shape, dtype and content."""

    array = np.asarray(array)

    if array.dtype.kind not in "iufc":
        raise TypeError(
            "Unsupported fingerprint array dtype."
        )

    canonical_dtype = array.dtype.newbyteorder("<")

    array = np.ascontiguousarray(
        array.astype(
            canonical_dtype,
            copy=False,
        )
    )

    descriptor = canonical_json(
        {
            "name": name,
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "byte_count": int(array.nbytes),
        }
    )

    digest.update(
        len(descriptor).to_bytes(
            8,
            byteorder="little",
        )
    )

    digest.update(descriptor)

    digest.update(
        memoryview(array).cast("B")
    )


def dataset_metadata(dataset):

    return {
        "metadata": dataset.metadata,
        "parameter_names": list(
            dataset.parameter_names
        ),
        "topologies": list(
            dataset.topologies
        ),
        "reference_impedance_ohm": (
            dataset.reference_impedance_ohm
        ),
        "has_split": dataset.split is not None,
        "split_seed": (
            dataset.split.seed
            if dataset.split is not None
            else None
        ),
    }


def dataset_arrays(dataset):

    arrays = {
        "parameters": dataset.parameters,
        "frequency_hz": dataset.frequency_hz,
        "responses": dataset.responses,
    }

    if dataset.split is not None:

        arrays.update(
            {
                "train_indices": dataset.split.train,
                "validation_indices": (
                    dataset.split.validation
                ),
                "test_indices": dataset.split.test,
            }
        )

    return arrays


def dataset_fingerprint(dataset):
    """Generate a deterministic content fingerprint."""

    digest = hashlib.sha256()

    metadata = canonical_json(
        dataset_metadata(dataset)
    )

    digest.update(
        len(metadata).to_bytes(
            8,
            byteorder="little",
        )
    )

    digest.update(metadata)

    arrays = dataset_arrays(dataset)

    for name in sorted(arrays):

        update_array_hash(
            digest,
            name,
            arrays[name],
        )

    return digest.hexdigest()


def save_dataset(
    dataset,
    output_dir,
    compressed=True,
):
    """Save dataset arrays, metadata and manifest."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    arrays_path = output_dir / "arrays.npz"
    metadata_path = output_dir / "metadata.json"

    arrays = dataset_arrays(dataset)

    if compressed:

        np.savez_compressed(
            arrays_path,
            **arrays,
        )

    else:

        np.savez(
            arrays_path,
            **arrays,
        )

    write_json(
        metadata_path,
        dataset_metadata(dataset),
    )

    manifest = {
        "manifest_version": "1.0",
        "dataset_id": dataset.metadata["dataset_id"],
        "dataset_sha256": dataset_fingerprint(
            dataset
        ),
        "hash_algorithm": "sha256",
        "files": {
            "arrays.npz": {
                "sha256": file_sha256(
                    arrays_path
                ),
                "bytes": arrays_path.stat().st_size,
            },
            "metadata.json": {
                "sha256": file_sha256(
                    metadata_path
                ),
                "bytes": metadata_path.stat().st_size,
            },
        },
    }

    write_json(
        output_dir / "manifest.json",
        manifest,
    )

    return manifest


def load_dataset(
    input_dir,
    verify=True,
):
    """Load dataset without pickle and verify integrity."""

    input_dir = Path(input_dir)

    manifest = json.loads(
        (
            input_dir / "manifest.json"
        ).read_text(encoding="utf-8")
    )

    if manifest["manifest_version"] != "1.0":
        raise ValueError(
            "Unsupported manifest version."
        )

    if verify:

        expected_files = {
            "arrays.npz",
            "metadata.json",
        }

        if set(manifest["files"]) != expected_files:
            raise ValueError(
                "Unexpected manifest file entries."
            )

        for name in expected_files:

            information = manifest["files"][name]

            path = input_dir / name

            if not path.is_file():
                raise FileNotFoundError(path)

            if path.stat().st_size != information["bytes"]:
                raise ValueError(
                    f"File size mismatch: {name}"
                )

            if file_sha256(path) != information["sha256"]:
                raise ValueError(
                    f"File hash mismatch: {name}"
                )

    metadata = json.loads(
        (
            input_dir / "metadata.json"
        ).read_text(encoding="utf-8")
    )

    with np.load(
        input_dir / "arrays.npz",
        allow_pickle=False,
    ) as arrays:

        split = None

        if metadata["has_split"]:

            split = DatasetSplit(
                train=arrays["train_indices"],
                validation=arrays["validation_indices"],
                test=arrays["test_indices"],
                seed=metadata["split_seed"],
            )

        dataset = RFDataset(
            parameters=arrays["parameters"],
            frequency_hz=arrays["frequency_hz"],
            responses=arrays["responses"],
            parameter_names=tuple(
                metadata["parameter_names"]
            ),
            topologies=tuple(
                metadata["topologies"]
            ),
            reference_impedance_ohm=metadata[
                "reference_impedance_ohm"
            ],
            split=split,
            metadata=metadata["metadata"],
        )

    if verify:

        actual_fingerprint = dataset_fingerprint(
            dataset
        )

        if actual_fingerprint != manifest["dataset_sha256"]:
            raise ValueError(
                "Dataset content fingerprint mismatch."
            )

    return dataset
