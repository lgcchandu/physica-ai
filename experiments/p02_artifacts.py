"""Lossless numerical artifact storage for PhysicaAI P02."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np


ARTIFACT_SCHEMA_VERSION = "1.0"

SUPPORTED_STUDIES = (
    "sampling",
    "frequency_convergence",
    "parameter_sensitivity",
)


def file_sha256(path):
    """Calculate a streaming SHA-256 file fingerprint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def canonical_json(value):
    """Produce deterministic UTF-8 JSON bytes."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def write_json(path, value):
    """Write strict JSON using an atomic replacement."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            value,
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")

    temporary.replace(path)


def canonical_array(array):
    """Normalize numerical arrays for deterministic hashing."""

    array = np.asarray(array)

    if array.dtype.kind not in "biufc":
        raise ValueError(
            f"Unsupported array dtype: {array.dtype}"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Artifact array contains nonfinite values"
        )

    dtype = array.dtype.newbyteorder("<")

    return np.array(
        array,
        dtype=dtype,
        order="C",
        copy=True,
    )


def array_sha256(array):
    """Hash numerical content, shape and dtype."""

    array = canonical_array(array)

    descriptor = {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "byte_count": int(array.nbytes),
    }

    descriptor_bytes = canonical_json(
        descriptor
    )

    digest = hashlib.sha256()

    digest.update(
        len(descriptor_bytes).to_bytes(
            8,
            byteorder="little",
        )
    )

    digest.update(descriptor_bytes)

    digest.update(
        array.tobytes(order="C")
    )

    return digest.hexdigest()


def extract_arrays(value):
    """Separate nested metadata from numerical arrays.

    Array references are represented using reserved
    metadata keys. Complex scalar values are preserved
    as zero-dimensional numerical arrays.
    """

    arrays = {}

    def visit(item):

        if isinstance(item, np.ndarray):
            name = f"array_{len(arrays):06d}"

            arrays[name] = canonical_array(
                item
            )

            return {
                "__array_reference__": name,
            }

        if isinstance(
            item,
            (complex, np.complexfloating),
        ):
            return visit(
                np.asarray(item)
            )

        if isinstance(item, np.generic):
            return visit(item.item())

        if isinstance(item, Mapping):
            result = {}

            for key, child in item.items():

                if not isinstance(key, str):
                    raise TypeError(
                        "Metadata keys must be strings"
                    )

                if key == "__array_reference__":
                    raise ValueError(
                        "Reserved metadata key encountered"
                    )

                result[key] = visit(child)

            return result

        if isinstance(item, (list, tuple)):
            return [
                visit(child)
                for child in item
            ]

        if isinstance(item, Path):
            return str(item)

        if item is None or isinstance(
            item,
            (str, bool, int, float),
        ):
            return item

        raise TypeError(
            f"Unsupported artifact value: {type(item)}"
        )

    metadata = visit(value)

    # Reject invalid JSON before writing any artifacts.
    canonical_json(metadata)

    return metadata, arrays


def restore_arrays(metadata, arrays):
    """Reconstruct nested numerical artifact content."""

    if isinstance(metadata, dict):

        if "__array_reference__" in metadata:

            if set(metadata) != {
                "__array_reference__"
            }:
                raise ValueError(
                    "Invalid array reference"
                )

            name = metadata[
                "__array_reference__"
            ]

            if name not in arrays:
                raise ValueError(
                    f"Missing numerical array: {name}"
                )

            return arrays[name]

        return {
            key: restore_arrays(value, arrays)
            for key, value in metadata.items()
        }

    if isinstance(metadata, list):
        return [
            restore_arrays(value, arrays)
            for value in metadata
        ]

    return metadata


def save_record(directory, result):
    """Save one complete numerical experiment record."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    metadata, arrays = extract_arrays(
        result
    )

    descriptors = {}

    for name, array in arrays.items():

        descriptors[name] = {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "byte_count": int(array.nbytes),
            "sha256": array_sha256(array),
        }

    arrays_path = directory / "arrays.npz"

    np.savez_compressed(
        arrays_path,
        **arrays,
    )

    document = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "metadata": metadata,
        "arrays": descriptors,
        "array_count": len(arrays),
        "raw_array_bytes": sum(
            descriptor["byte_count"]
            for descriptor in descriptors.values()
        ),
        "arrays_file_sha256": file_sha256(
            arrays_path
        ),
        "arrays_file_bytes": (
            arrays_path.stat().st_size
        ),
    }

    write_json(
        directory / "metadata.json",
        document,
    )

    return {
        "array_count": len(arrays),
        "raw_array_bytes": document[
            "raw_array_bytes"
        ],
        "serialized_array_bytes": document[
            "arrays_file_bytes"
        ],
    }


def load_record(directory):
    """Load and verify one serialized experiment record."""

    directory = Path(directory)

    metadata_path = directory / "metadata.json"

    arrays_path = directory / "arrays.npz"

    document = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if document["schema_version"] != (
        ARTIFACT_SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported artifact schema"
        )

    if arrays_path.stat().st_size != (
        document["arrays_file_bytes"]
    ):
        raise ValueError(
            "Array archive size mismatch"
        )

    if file_sha256(arrays_path) != (
        document["arrays_file_sha256"]
    ):
        raise ValueError(
            "Array archive fingerprint mismatch"
        )

    descriptors = document["arrays"]

    if len(descriptors) != document["array_count"]:
        raise ValueError(
            "Array descriptor count mismatch"
        )

    arrays = {}

    with np.load(
        arrays_path,
        allow_pickle=False,
    ) as archive:

        if set(archive.files) != set(descriptors):
            raise ValueError(
                "Array archive contents do not match metadata"
            )

        for name in archive.files:

            array = archive[name]

            descriptor = descriptors[name]

            if list(array.shape) != descriptor["shape"]:
                raise ValueError(
                    f"Array shape mismatch: {name}"
                )

            if array.dtype.str != descriptor["dtype"]:
                raise ValueError(
                    f"Array dtype mismatch: {name}"
                )

            if array.nbytes != descriptor["byte_count"]:
                raise ValueError(
                    f"Array byte count mismatch: {name}"
                )

            if array_sha256(array) != descriptor["sha256"]:
                raise ValueError(
                    f"Array fingerprint mismatch: {name}"
                )

            arrays[name] = array

    if sum(
        array.nbytes
        for array in arrays.values()
    ) != document["raw_array_bytes"]:
        raise ValueError(
            "Total raw array byte count mismatch"
        )

    return restore_arrays(
        document["metadata"],
        arrays,
    )


class P02ArtifactStore:
    """Persistent storage callback for the P02 execution layer."""

    def __init__(self, root):

        self.root = Path(root)

        if self.root.exists() and any(
            self.root.iterdir()
        ):
            raise ValueError(
                "Output directory must be empty"
            )

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.records = []

        self.identities = set()

    def __call__(self, study, index, result):

        if study not in SUPPORTED_STUDIES:
            raise ValueError(
                f"Unsupported study: {study}"
            )

        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
        ):
            raise ValueError(
                "Record index must be a nonnegative integer"
            )

        identity = (study, index)

        if identity in self.identities:
            raise ValueError(
                f"Duplicate artifact record: {identity}"
            )

        directory = (
            self.root
            / study
            / f"{index:06d}"
        )

        information = save_record(
            directory,
            result,
        )

        self.records.append(
            {
                "study": study,
                "index": index,
                "directory": directory.relative_to(
                    self.root
                ).as_posix(),
                **information,
            }
        )

        self.identities.add(identity)

    def summary(self):
        """Summarize stored numerical artifacts."""

        return {
            "record_count": len(self.records),
            "records_by_study": {
                study: sum(
                    record["study"] == study
                    for record in self.records
                )
                for study in SUPPORTED_STUDIES
            },
            "array_count": sum(
                record["array_count"]
                for record in self.records
            ),
            "raw_array_bytes": sum(
                record["raw_array_bytes"]
                for record in self.records
            ),
            "serialized_array_bytes": sum(
                record["serialized_array_bytes"]
                for record in self.records
            ),
            "records": self.records,
        }


def create_artifact_manifest(root):
    """Fingerprint all completed experimental files."""

    root = Path(root)

    manifest_path = (
        root / "artifact_manifest.json"
    )

    files = {}

    for path in sorted(root.rglob("*")):

        if path.is_symlink():
            raise ValueError(
                "Symbolic links are not permitted in artifacts"
            )

        if not path.is_file():
            continue

        if path == manifest_path:
            continue

        relative = path.relative_to(
            root
        ).as_posix()

        files[relative] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }

    if not files:
        raise ValueError(
            "Cannot create an empty artifact manifest"
        )

    manifest = {
        "experiment_id": "P02",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "hash_algorithm": "sha256",
        "file_count": len(files),
        "total_file_bytes": sum(
            information["bytes"]
            for information in files.values()
        ),
        "files": files,
    }

    manifest["manifest_content_sha256"] = (
        hashlib.sha256(
            canonical_json(manifest)
        ).hexdigest()
    )

    write_json(
        manifest_path,
        manifest,
    )

    return manifest


def verify_artifact_manifest(root):
    """Verify artifact inventory, sizes and SHA-256 hashes."""

    root = Path(root)

    manifest = json.loads(
        (root / "artifact_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    expected_fingerprint = manifest[
        "manifest_content_sha256"
    ]

    payload = dict(manifest)

    del payload["manifest_content_sha256"]

    observed_fingerprint = hashlib.sha256(
        canonical_json(payload)
    ).hexdigest()

    if observed_fingerprint != expected_fingerprint:
        raise ValueError(
            "Manifest content fingerprint mismatch"
        )

    expected_files = manifest["files"]

    observed_files = set()

    for path in root.rglob("*"):

        if path.is_symlink():
            raise ValueError(
                "Unexpected symbolic link"
            )

        if path.is_file():

            relative = path.relative_to(
                root
            ).as_posix()

            if relative != "artifact_manifest.json":
                observed_files.add(relative)

    if observed_files != set(expected_files):
        raise ValueError(
            "Artifact inventory mismatch"
        )

    if len(expected_files) != manifest["file_count"]:
        raise ValueError(
            "Manifest file count mismatch"
        )

    total_bytes = 0

    for relative, information in expected_files.items():

        path = root / relative

        size = path.stat().st_size

        if size != information["bytes"]:
            raise ValueError(
                f"Artifact size mismatch: {relative}"
            )

        if file_sha256(path) != information["sha256"]:
            raise ValueError(
                f"Artifact fingerprint mismatch: {relative}"
            )

        total_bytes += size

    if total_bytes != manifest["total_file_bytes"]:
        raise ValueError(
            "Manifest total byte count mismatch"
        )

    return {
        "passed": True,
        "verified_file_count": len(expected_files),
        "verified_file_bytes": total_bytes,
        "manifest_content_sha256": (
            expected_fingerprint
        ),
    }
