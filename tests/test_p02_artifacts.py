"""Artifact serialization and integrity tests for P02."""

import json

import numpy as np
import pytest

from experiments.p02_artifacts import (
    array_sha256,
    canonical_array,
    extract_arrays,
    restore_arrays,
    save_record,
    load_record,
    file_sha256,
    write_json,
    P02ArtifactStore,
    create_artifact_manifest,
    verify_artifact_manifest,
)


@pytest.fixture
def numerical_result():

    return {
        "configuration": {
            "seed": 42,
            "topology": "lowpass",
        },
        "frequency_hz": np.geomspace(
            1e6,
            1e9,
            51,
        ),
        "response": np.array(
            [
                [0.2 + 0.3j, 0.5 - 0.1j],
                [0.5 - 0.1j, 0.1 + 0.4j],
            ],
            dtype=np.complex128,
        ),
        "metrics": {
            "error": np.float64(0.001),
            "passed": np.bool_(True),
            "count": np.int64(51),
        },
        "nested": [
            np.arange(
                10,
                dtype=np.int64,
            ),
            {
                "values": np.array(
                    [0.1, 0.2, 0.3],
                    dtype=np.float32,
                ),
            },
        ],
    }


def test_complex128_roundtrip(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    restored = load_record(directory)

    np.testing.assert_array_equal(
        restored["response"],
        numerical_result["response"],
    )

    assert (
        restored["response"].dtype
        == np.complex128
    )


def test_frequency_roundtrip(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    restored = load_record(directory)

    np.testing.assert_array_equal(
        restored["frequency_hz"],
        numerical_result["frequency_hz"],
    )


def test_nested_array_roundtrip(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    restored = load_record(directory)

    np.testing.assert_array_equal(
        restored["nested"][0],
        numerical_result["nested"][0],
    )

    np.testing.assert_array_equal(
        restored["nested"][1]["values"],
        numerical_result["nested"][1]["values"],
    )

    assert (
        restored["nested"][1]["values"].dtype
        == np.float32
    )


def test_numpy_scalar_serialization(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    restored = load_record(directory)

    assert restored["metrics"] == {
        "error": 0.001,
        "passed": True,
        "count": 51,
    }


def test_complex_scalar_serialization():

    metadata, arrays = extract_arrays(
        {"value": 0.5 + 0.2j}
    )

    restored = restore_arrays(
        metadata,
        arrays,
    )

    assert (
        restored["value"].item()
        == 0.5 + 0.2j
    )


def test_empty_array_roundtrip(tmp_path):

    directory = tmp_path / "record"

    original = np.empty(
        (0, 3),
        dtype=np.float64,
    )

    save_record(
        directory,
        {"values": original},
    )

    restored = load_record(directory)

    assert restored["values"].shape == (0, 3)


def test_zero_dimensional_array(tmp_path):

    directory = tmp_path / "record"

    save_record(
        directory,
        {
            "scalar": np.array(
                3.14,
                dtype=np.float64,
            )
        },
    )

    restored = load_record(directory)

    assert restored["scalar"].shape == ()

    assert restored["scalar"].item() == 3.14


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_array_rejected(value):

    with pytest.raises(ValueError):

        canonical_array(
            np.array([value])
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_metadata_rejected(value):

    with pytest.raises(ValueError):

        extract_arrays(
            {"metric": value}
        )


def test_object_array_rejected():

    values = np.array(
        [{"invalid": True}],
        dtype=object,
    )

    with pytest.raises(ValueError):

        canonical_array(values)


def test_reserved_metadata_key_rejected():

    with pytest.raises(ValueError):

        extract_arrays(
            {
                "__array_reference__": "invalid"
            }
        )


def test_nonstring_metadata_key_rejected():

    with pytest.raises(TypeError):

        extract_arrays(
            {1: "invalid"}
        )


def test_missing_array_reference_rejected():

    with pytest.raises(ValueError):

        restore_arrays(
            {
                "__array_reference__": "missing"
            },
            {},
        )


def test_fingerprint_reproducibility():

    values = np.arange(
        12,
        dtype=np.float64,
    ).reshape(4, 3)

    assert (
        array_sha256(values)
        == array_sha256(values.copy())
    )


def test_fingerprint_value_change():

    values = np.array(
        [1.0, 2.0, 3.0]
    )

    modified = values.copy()

    modified[0] += 0.001

    assert (
        array_sha256(values)
        != array_sha256(modified)
    )


def test_fingerprint_shape_change():

    values = np.arange(
        12,
        dtype=np.float64,
    )

    assert (
        array_sha256(values)
        != array_sha256(
            values.reshape(4, 3)
        )
    )


def test_fingerprint_dtype_change():

    values = np.array(
        [1.0, 2.0, 3.0],
        dtype=np.float64,
    )

    assert (
        array_sha256(values)
        != array_sha256(
            values.astype(np.float32)
        )
    )


def test_canonical_byte_order():

    little_endian = np.array(
        [1.0, 2.0, 3.0],
        dtype="<f8",
    )

    big_endian = little_endian.astype(
        ">f8"
    )

    assert (
        array_sha256(little_endian)
        == array_sha256(big_endian)
    )


def test_canonical_memory_layout():

    values = np.arange(
        12,
        dtype=np.float64,
    ).reshape(4, 3)

    column_major = np.asfortranarray(
        values
    )

    assert (
        array_sha256(values)
        == array_sha256(column_major)
    )


def test_corrupted_array_archive_rejected(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    archive = directory / "arrays.npz"

    content = bytearray(
        archive.read_bytes()
    )

    content[len(content) // 2] ^= 1

    archive.write_bytes(content)

    with pytest.raises(ValueError):

        load_record(directory)


def test_array_descriptor_tampering_rejected(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    metadata_path = (
        directory / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    first = next(
        iter(metadata["arrays"])
    )

    metadata["arrays"][first]["sha256"] = (
        "0" * 64
    )

    write_json(
        metadata_path,
        metadata,
    )

    with pytest.raises(ValueError):

        load_record(directory)


def test_replaced_array_content_rejected(
    tmp_path,
    numerical_result,
):

    directory = tmp_path / "record"

    save_record(
        directory,
        numerical_result,
    )

    archive_path = directory / "arrays.npz"

    with np.load(
        archive_path,
        allow_pickle=False,
    ) as archive:

        arrays = {
            name: archive[name].copy()
            for name in archive.files
        }

    first = next(iter(arrays))

    arrays[first].flat[0] += 1

    np.savez_compressed(
        archive_path,
        **arrays,
    )

    metadata_path = (
        directory / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    # Update outer archive hash but leave the original
    # numerical array fingerprint unchanged.

    metadata["arrays_file_sha256"] = (
        file_sha256(archive_path)
    )

    metadata["arrays_file_bytes"] = (
        archive_path.stat().st_size
    )

    write_json(
        metadata_path,
        metadata,
    )

    with pytest.raises(ValueError):

        load_record(directory)


def test_store_record_inventory(
    tmp_path,
    numerical_result,
):

    store = P02ArtifactStore(
        tmp_path / "p02"
    )

    store(
        "sampling",
        0,
        numerical_result,
    )

    store(
        "frequency_convergence",
        0,
        numerical_result,
    )

    summary = store.summary()

    assert summary["record_count"] == 2

    assert summary["records_by_study"] == {
        "sampling": 1,
        "frequency_convergence": 1,
        "parameter_sensitivity": 0,
    }

    assert summary["array_count"] == 8

    assert summary["raw_array_bytes"] > 0

    assert summary["serialized_array_bytes"] > 0


def test_duplicate_record_rejected(
    tmp_path,
    numerical_result,
):

    store = P02ArtifactStore(
        tmp_path / "p02"
    )

    store(
        "sampling",
        0,
        numerical_result,
    )

    with pytest.raises(ValueError):

        store(
            "sampling",
            0,
            numerical_result,
        )


def test_invalid_study_rejected(
    tmp_path,
    numerical_result,
):

    store = P02ArtifactStore(
        tmp_path / "p02"
    )

    with pytest.raises(ValueError):

        store(
            "unknown",
            0,
            numerical_result,
        )


@pytest.mark.parametrize(
    "index",
    [-1, True, 0.5, "0"],
)
def test_invalid_record_index(
    tmp_path,
    numerical_result,
    index,
):

    store = P02ArtifactStore(
        tmp_path / "p02"
    )

    with pytest.raises(ValueError):

        store(
            "sampling",
            index,
            numerical_result,
        )


def test_nonempty_output_directory_rejected(
    tmp_path,
):

    root = tmp_path / "p02"

    root.mkdir()

    (root / "existing.txt").write_text(
        "Existing experimental evidence"
    )

    with pytest.raises(ValueError):

        P02ArtifactStore(root)


@pytest.fixture
def manifested_artifacts(
    tmp_path,
    numerical_result,
):

    root = tmp_path / "p02"

    store = P02ArtifactStore(root)

    store(
        "sampling",
        0,
        numerical_result,
    )

    write_json(
        root / "summary.json",
        {"experiment_id": "P02"},
    )

    create_artifact_manifest(root)

    return root


def test_manifest_verification(
    manifested_artifacts,
):

    result = verify_artifact_manifest(
        manifested_artifacts
    )

    assert result["passed"]

    assert result["verified_file_count"] == 3

    assert result["verified_file_bytes"] > 0


def test_manifest_reproducibility(
    manifested_artifacts,
):

    first = create_artifact_manifest(
        manifested_artifacts
    )

    second = create_artifact_manifest(
        manifested_artifacts
    )

    assert first == second


def test_missing_file_detected(
    manifested_artifacts,
):

    (
        manifested_artifacts
        / "summary.json"
    ).unlink()

    with pytest.raises(ValueError):

        verify_artifact_manifest(
            manifested_artifacts
        )


def test_unexpected_file_detected(
    manifested_artifacts,
):

    (
        manifested_artifacts
        / "unexpected.txt"
    ).write_text("unexpected")

    with pytest.raises(ValueError):

        verify_artifact_manifest(
            manifested_artifacts
        )


def test_modified_metadata_detected(
    manifested_artifacts,
):

    write_json(
        manifested_artifacts / "summary.json",
        {"experiment_id": "P99"},
    )

    with pytest.raises(ValueError):

        verify_artifact_manifest(
            manifested_artifacts
        )


def test_manifest_tampering_detected(
    manifested_artifacts,
):

    path = (
        manifested_artifacts
        / "artifact_manifest.json"
    )

    manifest = json.loads(
        path.read_text()
    )

    manifest["file_count"] += 1

    write_json(
        path,
        manifest,
    )

    with pytest.raises(ValueError):

        verify_artifact_manifest(
            manifested_artifacts
        )


def test_empty_manifest_rejected(tmp_path):

    with pytest.raises(ValueError):

        create_artifact_manifest(
            tmp_path
        )
